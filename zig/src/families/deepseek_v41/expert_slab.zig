//! Zero-copy GB10 unified-memory LFU/LRU expert slab cache + O_DIRECT Linux AIO prefetcher
//! for serving DeepSeek-V4.1-Flash EXL3 on a single 128 GB DGX Spark (TP=1).
//!
//! Architecture:
//! - Backbone routed-expert trellises (layers 0..backbone-1, ~158 GiB at 2.5 bpw) are packed
//!   once into a 4 KiB-aligned per-expert file (`experts.nvme` + `experts.idx`) where each
//!   expert's [w1 | w3 | w2] trellises are contiguous so one O_DIRECT read fetches all three.
//! - Dense trunk, suh/svh scales, K2 tables, shared experts, and DSpark MTP layers remain
//!   100% resident in GPU RAM (~19 GiB total).
//! - Pool A (~80 GiB): unified-memory (mmap + CU_MEMHOSTREGISTER_DEVICEMAP) LFU-Clock slab
//!   cache holding ~55% of 2.5 bpw (or ~93% of 1.68 bpw) routed experts. NVMe O_DIRECT AIO
//!   DMAs straight into GPU-mapped LPDDR5X pages with zero cudaMemcpy.
//! - Pool B (~4.4 GiB): double-buffered 2-half prefill streaming ring. Prefill streams cold
//!   experts of layer L+1 in the background into Pool B[(L+1)&1] while GPU computes layer L,
//!   never evicting hot decode experts from Pool A.

const std = @import("std");
const linux = std.os.linux;
const cuda = @import("cuda");
const plan = @import("plan.zig");
const Pack = @import("pack.zig").Pack;
const Config = @import("config.zig").Config;
const run = @import("run.zig");
const calls = @import("block_calls.zig");
const wide = @import("block_wide.zig");
const rg = @import("dsv41_kernels").ops.rg;
const exl3 = cuda.qlinear.block.experts;

const log = std.log.scoped(.dsv41_slab);

pub const magic = "DSV41EX1";
pub const page_size: usize = 4096;
pub const none: u32 = std.math.maxInt(u32);
const sub_io_bytes: usize = 512 << 10; // 512 KiB sub-IOCBs saturate NVMe queues even on 1-2 decode misses
const aio_depth: u32 = 512;
const sparse_prefill_max_rows: usize = 1024; // prompts <= 1024 rows fetch ONLY picked misses instead of all cold experts
const chunk_target_bytes: usize = 2 << 30; // 2 GiB mmap + cuMemHostRegister chunks
const cu_memhostregister_devicemap: c_uint = 0x02;
const max_graph_rows: usize = 64;
const split_ticket_bytes: usize = 512 * 1024; // 131,072 i32s (> 64*9 * 4 * 16 = 36,864 max needed)

fn splitMembersHitOff(tp_stride: usize) usize {
    return std.mem.alignForward(usize, 2 * tp_stride + 2, 16);
}

fn splitMembersMissOff(tp_stride: usize) usize {
    return splitMembersHitOff(tp_stride) + tp_stride * max_graph_rows;
}

fn splitTotalElems(tp_stride: usize) usize {
    return splitMembersMissOff(tp_stride) + tp_stride * max_graph_rows;
}

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn memBarrier() void {
    var v: u32 = 0;
    _ = @atomicRmw(u32, &v, .Xchg, 1, .seq_cst);
}

pub const Header = extern struct {
    magic: [8]u8 = magic.*,
    num_layers: u32,
    num_experts: u32,
    max_io_bytes: u32,
    reserved: u32 = 0,
    total_nvme_bytes: u64,
};

pub const Entry = extern struct {
    file_off: u64,
    io_bytes: u32,
    w1_off: u32,
    w3_off: u32,
    w2_off: u32,
};

// Linux native AIO ABI (linux/aio_abi.h, little-endian)
const aio_context_t = usize;
const cmd_pread: u16 = 0;

const Iocb = extern struct {
    data: u64 = 0,
    key: u32 = 0,
    rw_flags: u32 = 0,
    lio_opcode: u16 = 0,
    reqprio: i16 = 0,
    fildes: u32 = 0,
    buf: u64 = 0,
    nbytes: u64 = 0,
    offset: i64 = 0,
    reserved2: u64 = 0,
    flags: u32 = 0,
    resfd: u32 = 0,
};

const IoEvent = extern struct {
    data: u64,
    obj: u64,
    res: i64,
    res2: i64,
};

fn ioSetup(n: u32, ctx: *aio_context_t) usize {
    return linux.syscall2(.io_setup, n, @intFromPtr(ctx));
}
fn ioDestroy(ctx: aio_context_t) usize {
    return linux.syscall1(.io_destroy, ctx);
}
fn ioSubmit(ctx: aio_context_t, n: usize, cbs: [*]*Iocb) isize {
    return @bitCast(linux.syscall3(.io_submit, ctx, n, @intFromPtr(cbs)));
}
fn ioGetevents(ctx: aio_context_t, min: usize, n: usize, ev: [*]IoEvent, ts: ?*linux.timespec) isize {
    return @bitCast(linux.syscall5(.io_getevents, ctx, min, n, @intFromPtr(ev), @intFromPtr(ts)));
}

const AioCtx = struct {
    ctx: aio_context_t = 0,
    iocbs: []Iocb,
    ptrs: []*Iocb,
    events: []IoEvent,

    fn init(gpa: std.mem.Allocator) !AioCtx {
        var ctx: aio_context_t = 0;
        if (linux.errno(ioSetup(aio_depth, &ctx)) != .SUCCESS) return error.AioUnavailable;
        errdefer _ = ioDestroy(ctx);
        const iocbs = try gpa.alloc(Iocb, aio_depth);
        errdefer gpa.free(iocbs);
        const ptrs = try gpa.alloc(*Iocb, aio_depth);
        errdefer gpa.free(ptrs);
        const events = try gpa.alloc(IoEvent, aio_depth);
        return .{ .ctx = ctx, .iocbs = iocbs, .ptrs = ptrs, .events = events };
    }

    fn deinit(a: *AioCtx, gpa: std.mem.Allocator) void {
        _ = ioDestroy(a.ctx);
        gpa.free(a.iocbs);
        gpa.free(a.ptrs);
        gpa.free(a.events);
        a.* = undefined;
    }

    const ReadReq = struct {
        file_off: u64,
        io_bytes: u32,
        dst_host: [*]u8,
    };

    const AsyncState = struct {
        fd: linux.fd_t,
        reqs: []const ReadReq,
        req_idx: usize = 0,
        req_off: usize = 0,
        in_flight: usize = 0,
        next_slot: usize = 0,
        total_bytes: u64 = 0,
    };

    /// Non-blocking start of batched O_DIRECT AIO reads: submits up to `aio_depth` 1 MiB sub-IOCBs immediately
    /// without waiting for completions so GPU can execute Pool A hit experts in parallel with NVMe DMA.
    fn startAsync(a: *AioCtx, fd: linux.fd_t, reqs: []const ReadReq) !AsyncState {
        var st: AsyncState = .{ .fd = fd, .reqs = reqs };
        var pending_sub: usize = 0;
        while (st.req_idx < reqs.len and st.in_flight < aio_depth) {
            const req = reqs[st.req_idx];
            const chunk = @min(sub_io_bytes, req.io_bytes - st.req_off);
            const idx = st.next_slot % aio_depth;
            a.iocbs[idx] = .{
                .data = @intCast(chunk),
                .lio_opcode = cmd_pread,
                .fildes = @intCast(fd),
                .buf = @intFromPtr(req.dst_host + st.req_off),
                .nbytes = chunk,
                .offset = @intCast(req.file_off + st.req_off),
            };
            a.ptrs[pending_sub] = &a.iocbs[idx];
            pending_sub += 1;
            st.next_slot += 1;
            st.in_flight += 1;
            st.total_bytes += chunk;
            st.req_off += chunk;
            if (st.req_off >= req.io_bytes) {
                st.req_idx += 1;
                st.req_off = 0;
            }
            if (pending_sub >= 64 or st.in_flight == aio_depth) {
                try a.flushSubmit(&pending_sub);
            }
        }
        if (pending_sub > 0) try a.flushSubmit(&pending_sub);
        return st;
    }

    /// Submit any remaining sub-IOCBs (if reqs exceeded aio_depth) and reap all completions.
    fn finishAsync(a: *AioCtx, st: *AsyncState) !u64 {
        var pending_sub: usize = 0;
        var batch_start: usize = 0;
        while (st.req_idx < st.reqs.len) {
            const req = st.reqs[st.req_idx];
            const chunk = @min(sub_io_bytes, req.io_bytes - st.req_off);
            if (st.in_flight == aio_depth) {
                if (pending_sub > 0) try a.flushSubmit(&pending_sub);
                try a.submitAndReap(&batch_start, st.next_slot, &st.in_flight, 1);
            }
            const idx = st.next_slot % aio_depth;
            a.iocbs[idx] = .{
                .data = @intCast(chunk),
                .lio_opcode = cmd_pread,
                .fildes = @intCast(st.fd),
                .buf = @intFromPtr(req.dst_host + st.req_off),
                .nbytes = chunk,
                .offset = @intCast(req.file_off + st.req_off),
            };
            a.ptrs[pending_sub] = &a.iocbs[idx];
            pending_sub += 1;
            st.next_slot += 1;
            st.in_flight += 1;
            st.total_bytes += chunk;
            st.req_off += chunk;
            if (st.req_off >= req.io_bytes) {
                st.req_idx += 1;
                st.req_off = 0;
            }
            if (pending_sub >= 64 or st.in_flight == aio_depth) {
                try a.flushSubmit(&pending_sub);
            }
        }
        if (pending_sub > 0) try a.flushSubmit(&pending_sub);
        while (st.in_flight > 0) {
            const got = ioGetevents(a.ctx, st.in_flight, @min(st.in_flight, aio_depth), a.events.ptr, null);
            if (got < 0) {
                if (got == -@as(isize, @intFromEnum(linux.E.INTR))) continue;
                return error.AioReadFailed;
            }
            const n: usize = @intCast(got);
            for (a.events[0..n]) |ev| {
                if (ev.res != @as(i64, @intCast(ev.data))) return error.AioShortRead;
            }
            st.in_flight -= n;
        }
        return st.total_bytes;
    }

    /// Issue all reads in `reqs` via O_DIRECT Linux AIO (split into 1 MiB sub-IOCBs for QD=16+ NVMe saturation).
    fn readAll(a: *AioCtx, fd: linux.fd_t, reqs: []const ReadReq) !u64 {
        var total_bytes: u64 = 0;
        var in_flight: usize = 0;
        var next_slot: usize = 0;
        var pending_sub: usize = 0;

        // First count total sub-IOCBs needed and submit in waves up to aio_depth
        var batch_start: usize = 0;
        for (reqs) |req| {
            var off: usize = 0;
            while (off < req.io_bytes) {
                const chunk = @min(sub_io_bytes, req.io_bytes - off);
                if (in_flight == aio_depth) {
                    try a.submitAndReap(&batch_start, next_slot, &in_flight, 1);
                }
                const idx = next_slot % aio_depth;
                a.iocbs[idx] = .{
                    .data = @intCast(chunk),
                    .lio_opcode = cmd_pread,
                    .fildes = @intCast(fd),
                    .buf = @intFromPtr(req.dst_host + off),
                    .nbytes = chunk,
                    .offset = @intCast(req.file_off + off),
                };
                a.ptrs[pending_sub] = &a.iocbs[idx];
                pending_sub += 1;
                next_slot += 1;
                in_flight += 1;
                total_bytes += chunk;
                off += chunk;

                if (pending_sub >= 64 or in_flight == aio_depth) {
                    try a.flushSubmit(&pending_sub);
                }
            }
        }
        if (pending_sub > 0) try a.flushSubmit(&pending_sub);
        while (in_flight > 0) {
            const got = ioGetevents(a.ctx, in_flight, @min(in_flight, aio_depth), a.events.ptr, null);
            if (got < 0) {
                if (got == -@as(isize, @intFromEnum(linux.E.INTR))) continue;
                return error.AioReadFailed;
            }
            const n: usize = @intCast(got);
            for (a.events[0..n]) |ev| {
                if (ev.res != @as(i64, @intCast(ev.data))) return error.AioShortRead;
            }
            in_flight -= n;
        }
        return total_bytes;
    }

    fn flushSubmit(a: *AioCtx, pending: *usize) !void {
        var sent: usize = 0;
        const total = pending.*;
        while (sent < total) {
            const r = ioSubmit(a.ctx, total - sent, a.ptrs.ptr + sent);
            if (r < 0) {
                if (r == -@as(isize, @intFromEnum(linux.E.AGAIN))) {
                    // Reap at least 1 completion to make ring space
                    var ev: [16]IoEvent = undefined;
                    const g = ioGetevents(a.ctx, 1, ev.len, &ev, null);
                    if (g < 0 and g != -@as(isize, @intFromEnum(linux.E.INTR))) return error.AioSubmitFailed;
                    continue;
                }
                return error.AioSubmitFailed;
            }
            sent += @intCast(r);
        }
        pending.* = 0;
    }

    fn submitAndReap(a: *AioCtx, _: *usize, _: usize, in_flight: *usize, min_reap: usize) !void {
        const g = ioGetevents(a.ctx, min_reap, @min(in_flight.*, aio_depth), a.events.ptr, null);
        if (g < 0) {
            if (g == -@as(isize, @intFromEnum(linux.E.INTR))) return;
            return error.AioReadFailed;
        }
        const n: usize = @intCast(g);
        for (a.events[0..n]) |ev| {
            if (ev.res != @as(i64, @intCast(ev.data))) return error.AioShortRead;
        }
        in_flight.* -= n;
    }
};

const Chunk = struct {
    host: []align(page_size) u8,
    dev: u64,
    slots: u32,
};

const SlabPool = struct {
    chunks: []Chunk,
    slot_stride: usize,
    slots_per_chunk: u32,
    total_slots: u32,

    fn alloc(gpa: std.mem.Allocator, d: *const cuda.Driver, want_slots: u32, slot_stride: usize) !SlabPool {
        const spc: u32 = @max(1, @as(u32, @intCast(chunk_target_bytes / slot_stride)));
        const n_chunks: usize = (want_slots + spc - 1) / spc;
        const chunks = try gpa.alloc(Chunk, n_chunks);
        var built: usize = 0;
        errdefer {
            for (chunks[0..built]) |ch| {
                _ = d.api.cuMemHostUnregister(ch.host.ptr);
                std.posix.munmap(ch.host);
            }
            gpa.free(chunks);
        }
        var rem: u32 = want_slots;
        for (0..n_chunks) |i| {
            const take = @min(rem, spc);
            const bytes = @as(usize, take) * slot_stride;
            const mem = try std.posix.mmap(
                null,
                bytes,
                .{ .READ = true, .WRITE = true },
                .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
                -1,
                0,
            );
            errdefer std.posix.munmap(mem);
            try d.check(d.api.cuMemHostRegister_v2(mem.ptr, bytes, cu_memhostregister_devicemap), "cuMemHostRegister(slab)");
            var dev: cuda.abi.DevicePtr = 0;
            try d.check(d.api.cuMemHostGetDevicePointer_v2(&dev, mem.ptr, 0), "cuMemHostGetDevicePointer(slab)");
            chunks[i] = .{ .host = mem, .dev = dev, .slots = take };
            built += 1;
            rem -= take;
        }
        return .{ .chunks = chunks, .slot_stride = slot_stride, .slots_per_chunk = spc, .total_slots = want_slots };
    }

    fn deinit(p: *SlabPool, gpa: std.mem.Allocator, d: *const cuda.Driver) void {
        for (p.chunks) |ch| {
            _ = d.api.cuMemHostUnregister(ch.host.ptr);
            std.posix.munmap(ch.host);
        }
        gpa.free(p.chunks);
        p.* = undefined;
    }

    inline fn hostPtr(p: *const SlabPool, slot: u32) [*]u8 {
        const ci = slot / p.slots_per_chunk;
        const si = slot % p.slots_per_chunk;
        return p.chunks[ci].host.ptr + @as(usize, si) * p.slot_stride;
    }

    inline fn devPtr(p: *const SlabPool, slot: u32) u64 {
        const ci = slot / p.slots_per_chunk;
        const si = slot % p.slots_per_chunk;
        return p.chunks[ci].dev + @as(u64, si) * p.slot_stride;
    }
};

const SlotMeta = struct {
    key: u32 = none, // L * num_experts + e
    freq: u16 = 0,
    pin_gen: u64 = 0,
};

const PrefetchHalf = struct {
    layer: u32 = none,
    ready: bool = false,
    failed: bool = false,
    // Maps expert e -> Pool B slot index within this half (or none if resident in Pool A)
    cold_slot: []u32 = &.{},
    ev_gpu_done: ?cuda.Event = null,
    ev_recorded: bool = false,
    nvme_bytes: u64 = 0,
    nvme_ns: u64 = 0,
};

pub const Slab = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    num_layers: u32,
    num_experts: u32,
    slot_stride: usize,
    fd: linux.fd_t,
    entries: []Entry, // [num_layers * num_experts]

    // Pool A: hot decode LFU-Clock cache (protected from prefill eviction)
    pool_a: SlabPool,
    slots: []SlotMeta, // [pool_a.total_slots]
    resident: []u32, // [num_layers * num_experts] -> slot_id or none
    layer_resident: []u32, // [num_layers] count of Pool A slots per layer
    min_per_layer: u32, // invariant: layer_resident[L] >= min_per_layer so Pool B half never overflows
    clock_hand: u32 = 0,
    gen: u64 = 1,

    // Pool B: 2-half double-buffered prefill streaming ring
    pool_b: [2]SlabPool,
    pool_b_half_slots: u32,
    pf: [2]PrefetchHalf = .{ .{}, .{} },

    // Decode AIO (main thread) and Prefill AIO (background thread)
    dec_aio: AioCtx,
    pf_aio: AioCtx,
    pf_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    pf_cv: std.c.pthread_cond_t = .{},
    pf_done_cv: std.c.pthread_cond_t = .{},
    pf_req_layer: u32 = none,
    pf_req_half: u1 = 0,
    pf_in_flight_layer: u32 = none,
    pf_busy: bool = false,
    pf_stop: bool = false,
    pf_thread: ?std.Thread = null,
    /// Set during layer-major multi-segment prefill so all M segments reuse Pool B[L&1] with 0 extra NVMe reads.
    pf_force_dense: bool = false,
    pf_loaded_gm_layer: [2]u32 = .{ none, none },
    pf_reuses: u64 = 0,

    // Reusable host scratch buffers (zero per-step allocations)
    pick_host: []i32, // pinned DEVICEMAP decode window picks (64 * 16)
    wts_host: []f32, // pinned DEVICEMAP decode window router weights (64 * 16)
    pf_pick_host: []i32, // sparse prefill picks (sparse_prefill_max_rows * 8)
    tp_shadow: []u64, // [3 * num_experts] reusable host pointer table buffer (prefill)
    reqs_buf: []AioCtx.ReadReq,
    seen_bits: []u64, // bitset for deduping experts in a layer

    // Zero-copy DEVICEMAP decode pointer tables s.L{L}.ex.tp_{g,u,d} + low-latency event spin-wait
    dec_tp_host: [*]u64, // [num_layers * 3 * (num_experts + 1)]
    dec_tp_dev: u64,
    dec_tp_bound: bool = false,
    dec_ev: ?cuda.Event = null,

    // Split Hit/Miss MoE overlap + Cache-Aware Cold-Expert Tail Pruning buffers (pinned DEVICEMAP)
    split_host: [*]i32,
    split_dev: u64,
    split_pick_host: []i32,
    split_pick_dev: u64,
    split_wts_host: []f32,
    split_wts_dev: u64,
    ticket_gu_miss_dev: u64 = 0,
    cold_prune_max: f32 = 0.0, // TF_DSV41_SLAB_PRUNE_MAX (0=off; e.g. 0.12 prunes cold experts <= 12% routed share)
    cold_prune_cov: f32 = 0.85, // TF_DSV41_SLAB_PRUNE_COV (min retained routed weight fraction per token, >= 3 experts)
    dec_split_overlaps: u64 = 0,
    dec_pruned_misses: u64 = 0,

    // Cross-Layer L->L+1 Look-Ahead Router Prefetch (STBLarge steal #1, 100% lossless)
    la_max: u32 = 0, // TF_DSV41_SLAB_LOOKAHEAD (0=off; default 3 predicted cold experts/layer)
    la_stream: ?cuda.Stream = null,
    la_ev: ?cuda.Event = null,
    la_pick_host: []i32, // pinned DEVICEMAP [64 * 16]
    la_pick_dev: u64 = 0,
    la_wts_host: []f32, // pinned DEVICEMAP [64 * 16]
    la_wts_dev: u64 = 0,
    la_lg_dev: u64 = 0, // [64 * 384] f32 scratch
    la_cnt_dev: u64 = 0, // [128] i32 scratch (self-cleaning)
    la_gate_dev: []u64, // [num_layers] cached L{L}.moe.gate dev ptrs
    la_bias_dev: []u64, // [num_layers] cached L{L}.moe.bias dev ptrs
    la_weights_cached: bool = false,
    la_aio: AioCtx,
    la_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    la_cv: std.c.pthread_cond_t = .{},
    la_done_cv: std.c.pthread_cond_t = .{},
    la_stop: bool = false,
    la_busy: bool = false,
    la_done: std.atomic.Value(bool) = .init(true),
    la_thread: ?std.Thread = null,
    la_active: bool = false,
    la_layer: u32 = none,
    la_n: usize = 0,
    la_experts: [8]u32 = @splat(0),
    la_victims: [8]u32 = @splat(0),
    la_reqs: [8]AioCtx.ReadReq = undefined,
    la_issued: u64 = 0,
    la_used: u64 = 0,

    // Rejected-Draft LFU Heat Rollback (STBLarge steal #2: accept_heat, 100% lossless)
    accept_heat: bool = true, // TF_DSV41_ACCEPT_HEAT (default 1)
    win_picks: []i32, // [num_layers * max_graph_rows * 16]
    win_rows: usize = 0,
    win_slots: usize = 0,
    dec_heat_rollbacks: u64 = 0,

    // Persistent LFU hot-expert frequency table across restarts (`experts.freq`)
    freq_path: [:0]u8,
    global_freq: []u16, // [num_layers * num_experts]

    // Per-layer dirty tracking for decode tp_{g,u,d} tables
    dec_tp_valid: []bool,

    // Stats
    dec_calls: u64 = 0,
    dec_hits: u64 = 0,
    dec_misses: u64 = 0,
    dec_nvme_bytes: u64 = 0,
    dec_nvme_ns: u64 = 0,
    pf_layers: u64 = 0,
    pf_hits: u64 = 0,
    pf_misses: u64 = 0,
    pf_wait_ns: u64 = 0,

    pub fn cacheGibEnv() !?f64 {
        const raw = @import("sys").environment.rawText("TF_DSV41_EXPERT_CACHE_GIB") orelse return null;
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len == 0) return null;
        const v = try std.fmt.parseFloat(f64, trimmed);
        if (!std.math.isFinite(v) or v <= 0) return null;
        return v;
    }

    pub fn packDirEnv(a: std.mem.Allocator, model_dir: []const u8) ![]u8 {
        if (@import("sys").environment.rawText("TF_DSV41_EXPERT_PACK")) |raw| {
            const trimmed = std.mem.trim(u8, raw, " \t\r\n");
            if (trimmed.len > 0) return try a.dupe(u8, trimmed);
        }
        return std.fs.path.join(a, &.{ model_dir, ".dsv41-nvme-experts" });
    }

    fn alignUp(v: usize, al: usize) usize {
        return (v + al - 1) & ~(al - 1);
    }

    /// Ensure `experts.nvme` and `experts.idx` exist for backbone layers 0..num_layers-1; build if missing.
    fn ensurePack(gpa: std.mem.Allocator, io: std.Io, pack_dir: []const u8, pack: *const Pack, pl: *const plan.Plan, cfg: *const Config) !struct { hdr: Header, entries: []Entry, nvme_path: []u8 } {
        const cwd = std.Io.Dir.cwd();
        try cwd.createDirPath(io, pack_dir);
        const idx_path = try std.fs.path.join(gpa, &.{ pack_dir, "experts.idx" });
        defer gpa.free(idx_path);
        const nvme_path = try std.fs.path.join(gpa, &.{ pack_dir, "experts.nvme" });
        errdefer gpa.free(nvme_path);

        const num_layers: u32 = cfg.layers;
        const num_experts: u32 = cfg.expertsOf(0).count;
        const total_ex: usize = @as(usize, num_layers) * num_experts;

        // Try opening existing valid pack first
        if (cwd.readFileAlloc(io, idx_path, gpa, .limited(64 << 20))) |idx_bytes| {
            defer gpa.free(idx_bytes);
            if (idx_bytes.len == @sizeOf(Header) + total_ex * @sizeOf(Entry)) {
                const hdr = std.mem.bytesToValue(Header, idx_bytes[0..@sizeOf(Header)]);
                if (std.mem.eql(u8, &hdr.magic, magic) and hdr.num_layers == num_layers and hdr.num_experts == num_experts) {
                    if (cwd.statFile(io, nvme_path, .{})) |st| {
                        if (st.size == hdr.total_nvme_bytes) {
                            const entries = try gpa.alloc(Entry, total_ex);
                            @memcpy(std.mem.sliceAsBytes(entries), idx_bytes[@sizeOf(Header)..]);
                            log.info("expert_slab: opened existing pack {s} ({d:.2} GiB, {d}x{d} experts, max slot {d:.2} MiB)", .{
                                nvme_path,
                                @as(f64, @floatFromInt(hdr.total_nvme_bytes)) / (1 << 30),
                                num_layers,
                                num_experts,
                                @as(f64, @floatFromInt(hdr.max_io_bytes)) / (1 << 20),
                            });
                            return .{ .hdr = hdr, .entries = entries, .nvme_path = nvme_path };
                        }
                    } else |_| {}
                }
            }
        } else |_| {}

        // Pack does not exist yet: build it once in a streaming pass (~12 MiB host buffer)
        log.info("expert_slab: building 4K-aligned NVMe expert pack at {s} ({d} layers x {d} experts)...", .{ nvme_path, num_layers, num_experts });
        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
        const nvme_tmp = try std.fs.path.join(gpa, &.{ pack_dir, "experts.nvme.tmp" });
        defer gpa.free(nvme_tmp);
        const idx_tmp = try std.fs.path.join(gpa, &.{ pack_dir, "experts.idx.tmp" });
        defer gpa.free(idx_tmp);

        const entries = try gpa.alloc(Entry, total_ex);
        errdefer gpa.free(entries);

        var nvme_file = try cwd.createFile(io, nvme_tmp, .{ .truncate = true });
        defer nvme_file.close(io);

        var max_io: u32 = 0;
        var file_off: u64 = 0;
        var buf: []u8 = try gpa.alloc(u8, 16 << 20);
        defer gpa.free(buf);
        var name_buf: [256]u8 = undefined;

        for (pl.layers) |*lp| {
            if (lp.index >= num_layers) continue; // skip DSpark MTP layers (kept resident)
            const ex_w1 = &lp.experts[0].form.exl3;
            const ex_w2 = &lp.experts[1].form.exl3;
            const ex_w3 = &lp.experts[2].form.exl3;
            if (ex_w1.parts.len != num_experts) return error.BadExpertCount;

            for (0..num_experts) |e| {
                const b1: usize = @intCast(ex_w1.parts[e].trellis.bytes());
                const b3: usize = @intCast(ex_w3.parts[e].trellis.bytes());
                const b2: usize = @intCast(ex_w2.parts[e].trellis.bytes());
                const w1_off: usize = 0;
                const w3_off: usize = alignUp(w1_off + b1, 64);
                const w2_off: usize = alignUp(w3_off + b3, 64);
                const io_len: usize = alignUp(w2_off + b2, page_size);
                if (io_len > buf.len) {
                    gpa.free(buf);
                    buf = try gpa.alloc(u8, io_len);
                }
                @memset(buf[0..io_len], 0);
                try pack.read(io, try pack.need(try std.fmt.bufPrint(&name_buf, "{s}.trellis", .{ex_w1.prefixes[e]})), ex_w1.parts[e].trellis, buf[w1_off..][0..b1]);
                try pack.read(io, try pack.need(try std.fmt.bufPrint(&name_buf, "{s}.trellis", .{ex_w3.prefixes[e]})), ex_w3.parts[e].trellis, buf[w3_off..][0..b3]);
                try pack.read(io, try pack.need(try std.fmt.bufPrint(&name_buf, "{s}.trellis", .{ex_w2.prefixes[e]})), ex_w2.parts[e].trellis, buf[w2_off..][0..b2]);
                try nvme_file.writePositionalAll(io, buf[0..io_len], file_off);

                entries[@as(usize, lp.index) * num_experts + e] = .{
                    .file_off = file_off,
                    .io_bytes = @intCast(io_len),
                    .w1_off = @intCast(w1_off),
                    .w3_off = @intCast(w3_off),
                    .w2_off = @intCast(w2_off),
                };
                file_off += io_len;
                if (io_len > max_io) max_io = @intCast(io_len);
            }
            if ((lp.index + 1) % 8 == 0 or lp.index + 1 == num_layers) {
                log.info("expert_slab: packed layer {d}/{d} ({d:.2} GiB written)", .{ lp.index + 1, num_layers, @as(f64, @floatFromInt(file_off)) / (1 << 30) });
            }
        }
        try nvme_file.sync(io);

        const hdr: Header = .{
            .num_layers = num_layers,
            .num_experts = num_experts,
            .max_io_bytes = max_io,
            .total_nvme_bytes = file_off,
        };
        var idx_file = try cwd.createFile(io, idx_tmp, .{ .truncate = true });
        defer idx_file.close(io);
        try idx_file.writePositionalAll(io, std.mem.asBytes(&hdr), 0);
        try idx_file.writePositionalAll(io, std.mem.sliceAsBytes(entries), @sizeOf(Header));
        try idx_file.sync(io);

        try cwd.rename(nvme_tmp, cwd, nvme_path, io);
        try cwd.rename(idx_tmp, cwd, idx_path, io);
        const secs = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e9;
        log.info("expert_slab: pack complete ({d:.2} GiB in {d:.1}s, {d:.2} GB/s)", .{
            @as(f64, @floatFromInt(file_off)) / (1 << 30),
            secs,
            @as(f64, @floatFromInt(file_off)) / 1e9 / @max(secs, 0.001),
        });
        return .{ .hdr = hdr, .entries = entries, .nvme_path = nvme_path };
    }

    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, model_dir: []const u8, pack: *const Pack, pl: *const plan.Plan, cfg: *const Config, cache_gib: f64) !*Slab {
        const pack_dir = try packDirEnv(gpa, model_dir);
        defer gpa.free(pack_dir);

        const packed_info = try ensurePack(gpa, io, pack_dir, pack, pl, cfg);
        defer gpa.free(packed_info.nvme_path);
        const entries = packed_info.entries;
        errdefer gpa.free(entries);

        const num_layers = packed_info.hdr.num_layers;
        const num_experts = packed_info.hdr.num_experts;
        const total_ex: usize = @as(usize, num_layers) * num_experts;
        const slot_stride: usize = alignUp(packed_info.hdr.max_io_bytes, page_size);

        // Open experts.nvme with O_RDONLY | O_DIRECT
        const path_z = try gpa.allocSentinel(u8, packed_info.nvme_path.len, 0);
        defer gpa.free(path_z);
        @memcpy(path_z, packed_info.nvme_path);
        const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .DIRECT = true }, 0);
        if (linux.errno(open_rc) != .SUCCESS) return error.OpenDirectFailed;
        const fd: linux.fd_t = @intCast(open_rc);
        errdefer _ = linux.close(fd);

        // Compute Pool A (hot decode cache) and Pool B (2-half prefill ring) slot counts
        const budget_bytes: u64 = @intFromFloat(cache_gib * @as(f64, 1 << 30));
        const budget_slots: u32 = @intCast(@min(@as(u64, total_ex), budget_bytes / slot_stride));

        // Target Pool B half = max cold experts per layer; ensure Pool A + 2 * Pool B <= budget_slots
        // If budget_slots >= total_ex, everything fits in Pool A (zero NVMe misses!)
        var pool_a_slots: u32 = undefined;
        var pool_b_half_slots: u32 = undefined;
        var min_per_layer: u32 = undefined;
        if (budget_slots >= total_ex) {
            pool_a_slots = @intCast(total_ex);
            pool_b_half_slots = 1;
            min_per_layer = num_experts;
        } else {
            // Reserve 2 halves for Pool B such that min_per_layer + pool_b_half_slots == num_experts
            // Let a = pool_a_slots / num_layers. Then cold = num_experts - a.
            // We want: num_layers * a + 2 * (num_experts - a) <= budget_slots
            // => a * (num_layers - 2) <= budget_slots - 2 * num_experts
            const denom: i64 = @as(i64, num_layers) - 2;
            const numer: i64 = @as(i64, budget_slots) - 2 * @as(i64, num_experts);
            const per_layer_base: u32 = if (denom > 0 and numer > 0) @intCast(@min(@as(i64, num_experts - 1), @divFloor(numer, denom))) else 0;
            // Give a small 10-slot flexibility margin per layer for LFU skew between layers
            const flex: u32 = @min(per_layer_base / 4, 24);
            min_per_layer = per_layer_base - flex;
            pool_b_half_slots = num_experts - min_per_layer;
            const max_a: u32 = if (budget_slots > 2 * pool_b_half_slots) budget_slots - 2 * pool_b_half_slots else 0;
            pool_a_slots = @max(num_layers * min_per_layer, max_a);
            if (pool_a_slots > total_ex) pool_a_slots = @intCast(total_ex);
        }

        log.info("expert_slab: budget={d:.1} GiB (slot={d:.2} MiB) -> Pool A={d}/{d} slots ({d:.1} GiB, {d:.1}% resident, min {d}/layer), Pool B=2x{d} slots ({d:.1} GiB)", .{
            cache_gib,
            @as(f64, @floatFromInt(slot_stride)) / (1 << 20),
            pool_a_slots,
            total_ex,
            @as(f64, @floatFromInt(@as(u64, pool_a_slots) * slot_stride)) / (1 << 30),
            100.0 * @as(f64, @floatFromInt(pool_a_slots)) / @as(f64, @floatFromInt(total_ex)),
            min_per_layer,
            pool_b_half_slots,
            @as(f64, @floatFromInt(@as(u64, 2 * pool_b_half_slots) * slot_stride)) / (1 << 30),
        });

        var pool_a = try SlabPool.alloc(gpa, d, pool_a_slots, slot_stride);
        errdefer pool_a.deinit(gpa, d);
        var pool_b0 = try SlabPool.alloc(gpa, d, pool_b_half_slots, slot_stride);
        errdefer pool_b0.deinit(gpa, d);
        var pool_b1 = try SlabPool.alloc(gpa, d, pool_b_half_slots, slot_stride);
        errdefer pool_b1.deinit(gpa, d);

        const s = try gpa.create(Slab);
        errdefer gpa.destroy(s);

        const slots = try gpa.alloc(SlotMeta, pool_a_slots);
        @memset(slots, .{});
        const resident = try gpa.alloc(u32, total_ex);
        @memset(resident, none);
        const layer_res = try gpa.alloc(u32, num_layers);
        @memset(layer_res, 0);
        const cold0 = try gpa.alloc(u32, num_experts);
        @memset(cold0, none);
        const cold1 = try gpa.alloc(u32, num_experts);
        @memset(cold1, none);
        const freq_path_raw = try std.fs.path.join(gpa, &.{ pack_dir, "experts.freq" });
        defer gpa.free(freq_path_raw);
        const freq_path = try gpa.allocSentinel(u8, freq_path_raw.len, 0);
        @memcpy(freq_path, freq_path_raw);
        const global_freq = try gpa.alloc(u16, total_ex);
        @memset(global_freq, 0);
        if (std.Io.Dir.cwd().readFileAlloc(io, freq_path, gpa, .limited(4 << 20))) |fb| {
            defer gpa.free(fb);
            if (fb.len == total_ex * @sizeOf(u16)) {
                @memcpy(std.mem.sliceAsBytes(global_freq), fb);
                log.info("expert_slab: loaded persisted LFU frequency table from {s}", .{freq_path});
            }
        } else |_| {}

        // Pinned DEVICEMAP decode pick + wts buffers (zero driver staging copies)
        const pick_len: usize = max_graph_rows * 16;
        var pick_raw: ?*anyopaque = null;
        try d.check(d.api.cuMemHostAlloc(&pick_raw, pick_len * @sizeOf(i32), cu_memhostregister_devicemap), "slab.pick_alloc");
        errdefer _ = d.api.cuMemFreeHost(pick_raw);
        const pick_host: []i32 = @as([*]i32, @ptrCast(@alignCast(pick_raw.?)))[0..pick_len];

        var wts_raw: ?*anyopaque = null;
        try d.check(d.api.cuMemHostAlloc(&wts_raw, pick_len * @sizeOf(f32), cu_memhostregister_devicemap), "slab.wts_alloc");
        errdefer _ = d.api.cuMemFreeHost(wts_raw);
        const wts_host: []f32 = @as([*]f32, @ptrCast(@alignCast(wts_raw.?)))[0..pick_len];

        // DEVICEMAP pruned pick + renormalized wts buffers for Cache-Aware Cold-Expert Tail Pruning
        var spick_raw: ?*anyopaque = null;
        try d.check(d.api.cuMemHostAlloc(&spick_raw, pick_len * @sizeOf(i32), cu_memhostregister_devicemap), "slab.spick_alloc");
        errdefer _ = d.api.cuMemFreeHost(spick_raw);
        var spick_dev: u64 = 0;
        try d.check(d.api.cuMemHostGetDevicePointer_v2(&spick_dev, spick_raw, 0), "slab.spick_devptr");
        const split_pick_host: []i32 = @as([*]i32, @ptrCast(@alignCast(spick_raw.?)))[0..pick_len];

        var swts_raw: ?*anyopaque = null;
        try d.check(d.api.cuMemHostAlloc(&swts_raw, pick_len * @sizeOf(f32), cu_memhostregister_devicemap), "slab.swts_alloc");
        errdefer _ = d.api.cuMemFreeHost(swts_raw);
        var swts_dev: u64 = 0;
        try d.check(d.api.cuMemHostGetDevicePointer_v2(&swts_dev, swts_raw, 0), "slab.swts_devptr");
        const split_wts_host: []f32 = @as([*]f32, @ptrCast(@alignCast(swts_raw.?)))[0..pick_len];

        const cold_prune_max: f32 = @floatCast(std.math.clamp(
            @import("sys").environment.read(f64, "TF_DSV41_SLAB_PRUNE_MAX", 0.0) catch 0.0,
            0.0,
            0.35,
        ));
        const cold_prune_cov: f32 = @floatCast(std.math.clamp(
            @import("sys").environment.read(f64, "TF_DSV41_SLAB_PRUNE_COV", 0.85) catch 0.85,
            0.50,
            1.0,
        ));
        if (cold_prune_max > 0.0) {
            log.info("expert_slab: cache-aware cold-expert tail pruning ON (max_share={d:.3}, min_cov={d:.3}, min_k=3, renorm=1)", .{ cold_prune_max, cold_prune_cov });
        }

        // Zero-copy DEVICEMAP decode pointer tables s.L{L}.ex.tp_{g,u,d} (direct CPU stores, zero cuMemcpyHtoD!)
        const tp_stride: usize = @as(usize, num_experts) + 1;
        const tp_total_elems: usize = @as(usize, num_layers) * 3 * tp_stride;
        var tp_raw: ?*anyopaque = null;
        try d.check(d.api.cuMemHostAlloc(&tp_raw, tp_total_elems * @sizeOf(u64), cu_memhostregister_devicemap), "slab.tp_alloc");
        errdefer _ = d.api.cuMemFreeHost(tp_raw);
        var tp_dev: u64 = 0;
        try d.check(d.api.cuMemHostGetDevicePointer_v2(&tp_dev, tp_raw, 0), "slab.tp_devptr");
        const dec_tp_host: [*]u64 = @ptrCast(@alignCast(tp_raw.?));
        @memset(dec_tp_host[0..tp_total_elems], 0);

        // Pinned DEVICEMAP buffers for Split Hit/Miss MoE GPU+NVMe overlap (~200 KiB) + zeroed gateup miss ticket (512 KiB)
        const split_elems: usize = splitTotalElems(tp_stride);
        var split_raw: ?*anyopaque = null;
        try d.check(d.api.cuMemHostAlloc(&split_raw, split_elems * @sizeOf(i32), cu_memhostregister_devicemap), "slab.split_alloc");
        errdefer _ = d.api.cuMemFreeHost(split_raw);
        var split_dev: u64 = 0;
        try d.check(d.api.cuMemHostGetDevicePointer_v2(&split_dev, split_raw, 0), "slab.split_devptr");
        const split_host: [*]i32 = @ptrCast(@alignCast(split_raw.?));
        @memset(split_host[0..split_elems], -1);

        var ticket_gu_miss_dev: u64 = 0;
        try d.check(d.api.cuMemAlloc_v2(&ticket_gu_miss_dev, split_ticket_bytes), "slab.ticket_alloc");
        errdefer _ = d.api.cuMemFree_v2(ticket_gu_miss_dev);
        try d.check(d.api.cuMemsetD8_v2(ticket_gu_miss_dev, 0, split_ticket_bytes), "slab.ticket_zero");

        // Cross-Layer L->L+1 Look-Ahead Router Prefetch buffers (tiny: ~100 KiB device + 8 KiB DEVICEMAP)
        var lapick_raw: ?*anyopaque = null;
        try d.check(d.api.cuMemHostAlloc(&lapick_raw, pick_len * @sizeOf(i32), cu_memhostregister_devicemap), "slab.lapick_alloc");
        errdefer _ = d.api.cuMemFreeHost(lapick_raw);
        var lapick_dev: u64 = 0;
        try d.check(d.api.cuMemHostGetDevicePointer_v2(&lapick_dev, lapick_raw, 0), "slab.lapick_devptr");
        const la_pick_host: []i32 = @as([*]i32, @ptrCast(@alignCast(lapick_raw.?)))[0..pick_len];

        var lawts_raw: ?*anyopaque = null;
        try d.check(d.api.cuMemHostAlloc(&lawts_raw, pick_len * @sizeOf(f32), cu_memhostregister_devicemap), "slab.lawts_alloc");
        errdefer _ = d.api.cuMemFreeHost(lawts_raw);
        var lawts_dev: u64 = 0;
        try d.check(d.api.cuMemHostGetDevicePointer_v2(&lawts_dev, lawts_raw, 0), "slab.lawts_devptr");
        const la_wts_host: []f32 = @as([*]f32, @ptrCast(@alignCast(lawts_raw.?)))[0..pick_len];

        var la_lg_dev: u64 = 0;
        try d.check(d.api.cuMemAlloc_v2(&la_lg_dev, max_graph_rows * @as(usize, num_experts) * @sizeOf(f32)), "slab.lalg_alloc");
        errdefer _ = d.api.cuMemFree_v2(la_lg_dev);

        var la_cnt_dev: u64 = 0;
        try d.check(d.api.cuMemAlloc_v2(&la_cnt_dev, 128 * @sizeOf(i32)), "slab.lacnt_alloc");
        errdefer _ = d.api.cuMemFree_v2(la_cnt_dev);
        try d.check(d.api.cuMemsetD8_v2(la_cnt_dev, 0, 128 * @sizeOf(i32)), "slab.lacnt_zero");

        const la_gate_dev = try gpa.alloc(u64, num_layers);
        @memset(la_gate_dev, 0);
        errdefer gpa.free(la_gate_dev);
        const la_bias_dev = try gpa.alloc(u64, num_layers);
        @memset(la_bias_dev, 0);
        errdefer gpa.free(la_bias_dev);

        const win_picks = try gpa.alloc(i32, @as(usize, num_layers) * pick_len);
        @memset(win_picks, -1);
        errdefer gpa.free(win_picks);

        const la_max: u32 = @min(@as(u32, 8), @import("sys").environment.read(u32, "TF_DSV41_SLAB_LOOKAHEAD", 3) catch 3);
        const accept_heat: bool = @import("sys").environment.read(bool, "TF_DSV41_ACCEPT_HEAT", true) catch true;
        if (la_max > 0) {
            log.info("expert_slab: cross-layer L->L+1 look-ahead router prefetch ON (max={d} experts/layer, 100% lossless)", .{la_max});
        }
        if (accept_heat) {
            log.info("expert_slab: rejected-draft LFU heat rollback ON (TF_DSV41_ACCEPT_HEAT=1, 100% lossless)", .{});
        }

        s.* = .{
            .gpa = gpa,
            .io = io,
            .d = d,
            .num_layers = num_layers,
            .num_experts = num_experts,
            .slot_stride = slot_stride,
            .fd = fd,
            .entries = entries,
            .pool_a = pool_a,
            .slots = slots,
            .resident = resident,
            .layer_resident = layer_res,
            .min_per_layer = min_per_layer,
            .pool_b = .{ pool_b0, pool_b1 },
            .pool_b_half_slots = pool_b_half_slots,
            .pf = .{ .{ .cold_slot = cold0 }, .{ .cold_slot = cold1 } },
            .dec_aio = try AioCtx.init(gpa),
            .pf_aio = try AioCtx.init(gpa),
            .pick_host = pick_host,
            .wts_host = wts_host,
            .pf_pick_host = try gpa.alloc(i32, sparse_prefill_max_rows * 8),
            .tp_shadow = try gpa.alloc(u64, 3 * num_experts),
            .reqs_buf = try gpa.alloc(AioCtx.ReadReq, num_experts),
            .seen_bits = try gpa.alloc(u64, (num_experts + 63) / 64),
            .dec_tp_host = dec_tp_host,
            .dec_tp_dev = tp_dev,
            .split_host = split_host,
            .split_dev = split_dev,
            .split_pick_host = split_pick_host,
            .split_pick_dev = spick_dev,
            .split_wts_host = split_wts_host,
            .split_wts_dev = swts_dev,
            .ticket_gu_miss_dev = ticket_gu_miss_dev,
            .cold_prune_max = cold_prune_max,
            .cold_prune_cov = cold_prune_cov,
            .la_max = la_max,
            .la_pick_host = la_pick_host,
            .la_pick_dev = lapick_dev,
            .la_wts_host = la_wts_host,
            .la_wts_dev = lawts_dev,
            .la_lg_dev = la_lg_dev,
            .la_cnt_dev = la_cnt_dev,
            .la_gate_dev = la_gate_dev,
            .la_bias_dev = la_bias_dev,
            .la_aio = try AioCtx.init(gpa),
            .accept_heat = accept_heat,
            .win_picks = win_picks,
            .freq_path = freq_path,
            .global_freq = global_freq,
            .dec_tp_valid = try gpa.alloc(bool, num_layers),
        };
        @memset(s.dec_tp_valid, false);
        s.dec_ev = try cuda.Event.init(d, false);
        s.la_stream = try cuda.Stream.initPriority(d, .highest);
        s.la_ev = try cuda.Event.init(d, false);
        s.pf[0].ev_gpu_done = try cuda.Event.init(d, false);
        s.pf[1].ev_gpu_done = try cuda.Event.init(d, false);

        // Pre-warm Pool A round-robin across all 40 layers so every layer starts with >= min_per_layer resident!
        try s.warmPreload();

        // Start background prefill prefetch thread + decode L->L+1 look-ahead thread
        s.pf_thread = try std.Thread.spawn(.{}, prefetchWorker, .{s});
        s.la_thread = try std.Thread.spawn(.{}, lookaheadWorker, .{s});
        return s;
    }

    pub fn deinit(s: *Slab) void {
        s.drainLookahead();
        s.saveFreq();
        if (s.la_thread) |th| {
            _ = std.c.pthread_mutex_lock(&s.la_mu);
            s.la_stop = true;
            _ = std.c.pthread_cond_broadcast(&s.la_cv);
            _ = std.c.pthread_mutex_unlock(&s.la_mu);
            th.join();
        }
        if (s.pf_thread) |th| {
            _ = std.c.pthread_mutex_lock(&s.pf_mu);
            s.pf_stop = true;
            _ = std.c.pthread_cond_broadcast(&s.pf_cv);
            _ = std.c.pthread_mutex_unlock(&s.pf_mu);
            th.join();
        }
        if (s.la_ev) |*ev| ev.deinit();
        if (s.la_stream) |*st| st.deinit();
        if (s.dec_ev) |*ev| ev.deinit();
        if (s.pf[0].ev_gpu_done) |*ev| ev.deinit();
        if (s.pf[1].ev_gpu_done) |*ev| ev.deinit();
        s.la_aio.deinit(s.gpa);
        s.dec_aio.deinit(s.gpa);
        s.pf_aio.deinit(s.gpa);
        s.pool_b[1].deinit(s.gpa, s.d);
        s.pool_b[0].deinit(s.gpa, s.d);
        s.pool_a.deinit(s.gpa, s.d);
        if (s.la_cnt_dev != 0) _ = s.d.api.cuMemFree_v2(s.la_cnt_dev);
        if (s.la_lg_dev != 0) _ = s.d.api.cuMemFree_v2(s.la_lg_dev);
        _ = s.d.api.cuMemFreeHost(@ptrCast(s.la_wts_host.ptr));
        _ = s.d.api.cuMemFreeHost(@ptrCast(s.la_pick_host.ptr));
        if (s.ticket_gu_miss_dev != 0) _ = s.d.api.cuMemFree_v2(s.ticket_gu_miss_dev);
        _ = s.d.api.cuMemFreeHost(@ptrCast(s.split_wts_host.ptr));
        _ = s.d.api.cuMemFreeHost(@ptrCast(s.split_pick_host.ptr));
        _ = s.d.api.cuMemFreeHost(@ptrCast(s.split_host));
        _ = s.d.api.cuMemFreeHost(@ptrCast(s.dec_tp_host));
        _ = s.d.api.cuMemFreeHost(@ptrCast(s.wts_host.ptr));
        _ = s.d.api.cuMemFreeHost(@ptrCast(s.pick_host.ptr));
        _ = linux.close(s.fd);
        s.gpa.free(s.win_picks);
        s.gpa.free(s.la_bias_dev);
        s.gpa.free(s.la_gate_dev);
        s.gpa.free(s.dec_tp_valid);
        s.gpa.free(s.global_freq);
        s.gpa.free(s.freq_path);
        s.gpa.free(s.seen_bits);
        s.gpa.free(s.reqs_buf);
        s.gpa.free(s.tp_shadow);
        s.gpa.free(s.pf_pick_host);
        s.gpa.free(s.pf[1].cold_slot);
        s.gpa.free(s.pf[0].cold_slot);
        s.gpa.free(s.layer_resident);
        s.gpa.free(s.resident);
        s.gpa.free(s.slots);
        s.gpa.free(s.entries);
        const gpa = s.gpa;
        gpa.destroy(s);
    }

    /// Thread-safe raw POSIX save of `experts.freq` (safe to invoke from CUDA Graph Host Node callback thread).
    fn saveFreq(s: *Slab) void {
        const fd_rc = linux.open(s.freq_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, 0o644);
        const fd_i: isize = @bitCast(fd_rc);
        if (fd_i < 0) return;
        const ffd: linux.fd_t = @intCast(fd_i);
        defer _ = linux.close(ffd);
        const bytes = std.mem.sliceAsBytes(s.global_freq);
        var off: usize = 0;
        while (off < bytes.len) {
            const wr: isize = @bitCast(linux.write(ffd, bytes[off..].ptr, bytes.len - off));
            if (wr <= 0) break;
            off += @intCast(wr);
        }
    }

    inline fn decTpHost(s: *const Slab, L: u32, proj: usize) []u64 {
        const stride: usize = @as(usize, s.num_experts) + 1;
        const base = (@as(usize, L) * 3 + proj) * stride;
        return s.dec_tp_host[base .. base + stride];
    }

    inline fn decTpDev(s: *const Slab, L: u32, proj: usize) u64 {
        const stride: usize = @as(usize, s.num_experts) + 1;
        return s.dec_tp_dev + (@as(usize, L) * 3 + proj) * stride * @sizeOf(u64);
    }

    /// Rebind Runner's s.L{L}.ex.tp_{g,u,d} roles to zero-copy DEVICEMAP memory after forms.build() completes.
    pub fn bindDecodeTpTables(s: *Slab, r: *run.Runner) !void {
        const stride: usize = @as(usize, s.num_experts) + 1;
        const bytes = stride * @sizeOf(u64);
        const names = [_][]const u8{ "tp_g", "tp_u", "tp_d" };
        var nb: [64]u8 = undefined;
        var rebound: usize = 0;
        for (0..s.num_layers) |L_us| {
            const L: u32 = @intCast(L_us);
            for (names, 0..) |nm, pi| {
                const role = try std.fmt.bufPrint(&nb, "s.L{d}.ex.{s}", .{ L, nm });
                if (r.addrs.getPtr(role)) |addr_ptr| {
                    const dst = s.decTpHost(L, pi);
                    try r.d.check(r.d.api.cuMemcpyDtoH_v2(dst.ptr, addr_ptr.*, bytes), "slab.bind_tp_copy");
                    addr_ptr.* = s.decTpDev(L, pi);
                    rebound += 1;
                }
            }
            s.dec_tp_valid[L] = true;
        }
        memBarrier();
        s.dec_tp_bound = true;
        log.info("expert_slab: rebound {d} decode pointer tables to zero-copy DEVICEMAP (CUDA Graph Host Nodes ready)", .{rebound});
    }

    fn warmPreload(s: *Slab) !void {
        const t0 = std.Io.Clock.awake.now(s.io).toNanoseconds();
        var slot: u32 = 0;
        var total_bytes: u64 = 0;
        const per_layer: u32 = s.pool_a.total_slots / s.num_layers;
        const extra: u32 = s.pool_a.total_slots % s.num_layers;

        const order = try s.gpa.alloc(u32, s.num_experts);
        defer s.gpa.free(order);

        // Preload top-`want` hottest experts per layer (sorted by persisted global_freq), read in ascending file_off order for peak sequential NVMe speed!
        for (0..s.num_layers) |L_us| {
            const L: u32 = @intCast(L_us);
            const want: u32 = @min(s.num_experts, per_layer + @as(u32, @intFromBool(L < extra)));
            for (0..s.num_experts) |i| order[i] = @intCast(i);
            const layer_freqs = s.global_freq[@as(usize, L) * s.num_experts ..][0..s.num_experts];
            std.mem.sort(u32, order, layer_freqs, struct {
                fn gt(freqs: []const u16, a: u32, b: u32) bool {
                    if (freqs[a] != freqs[b]) return freqs[a] > freqs[b];
                    return a < b;
                }
            }.gt);
            // Sort chosen top-`want` by ascending expert index (= ascending file_off on NVMe)
            std.mem.sort(u32, order[0..want], {}, std.sort.asc(u32));

            var n_reqs: usize = 0;
            for (order[0..want]) |e| {
                const key = L * s.num_experts + e;
                const ent = s.entries[key];
                // Cap boot LFU priority to 3 (matching fresh miss admission) so hot live experts climb immediately
                // while unused boot experts yield on round 1 instead of locking Pool A for 400 rounds.
                const init_freq: u16 = @max(@as(u16, 1), @min(@as(u16, 3), layer_freqs[e] >> 4));
                s.slots[slot] = .{ .key = key, .freq = init_freq, .pin_gen = 0 };
                s.resident[key] = slot;
                s.layer_resident[L] += 1;
                s.reqs_buf[n_reqs] = .{
                    .file_off = ent.file_off,
                    .io_bytes = ent.io_bytes,
                    .dst_host = s.pool_a.hostPtr(slot),
                };
                n_reqs += 1;
                slot += 1;
            }
            if (n_reqs > 0) {
                total_bytes += try s.dec_aio.readAll(s.fd, s.reqs_buf[0..n_reqs]);
            }
        }
        const secs = @as(f64, @floatFromInt(std.Io.Clock.awake.now(s.io).toNanoseconds() - t0)) / 1e9;
        log.info("expert_slab: warm-preloaded {d} experts ({d:.2} GiB in {d:.2}s = {d:.2} GB/s)", .{
            slot,
            @as(f64, @floatFromInt(total_bytes)) / (1 << 30),
            secs,
            @as(f64, @floatFromInt(total_bytes)) / 1e9 / @max(secs, 0.001),
        });
    }

    /// Initial pointer table for forms.build("s.L{d}.ex.tp_{g,u,d}"): resident slots get real dev ptrs, cold get slot 0 dummy (always populated before use).
    pub fn fillInitialTp(s: *const Slab, L: u32, proj_idx: u2, shared_ptr: u64, out: []u8) void {
        const Et: usize = s.num_experts;
        const fallback_dev = s.pool_a.devPtr(0);
        for (0..Et) |e| {
            const key = L * s.num_experts + @as(u32, @intCast(e));
            const ent = s.entries[key];
            const sl = s.resident[key];
            const base = if (sl != none) s.pool_a.devPtr(sl) else fallback_dev;
            const off: u64 = switch (proj_idx) {
                0 => ent.w1_off,
                1 => ent.w2_off,
                2 => ent.w3_off,
                else => unreachable,
            };
            std.mem.writeInt(u64, out[8 * e ..][0..8], base + off, .little);
        }
        std.mem.writeInt(u64, out[8 * Et ..][0..8], shared_ptr, .little);
    }

    /// Pick a victim slot from Pool A using LFU-Clock eviction while preserving `layer_resident >= min_per_layer` and `pin_gen != gen`.
    fn pickVictim(s: *Slab, cur_gen: u64) u32 {
        const n = s.pool_a.total_slots;
        var best_slot: u32 = none;
        var best_freq: u16 = std.math.maxInt(u16);
        var scanned: u32 = 0;
        const probe_limit: u32 = @min(n, 64);

        while (scanned < n) : (scanned += 1) {
            const idx = s.clock_hand;
            s.clock_hand = if (idx + 1 == n) 0 else idx + 1;
            const meta = &s.slots[idx];
            // Protect every expert hit or admitted within the last 2 full forward passes (80 layer calls)
            // so layer L+1 never evicts an expert that layer L just streamed from NVMe.
            if (meta.pin_gen != 0 and cur_gen -| meta.pin_gen < 80) continue;
            if (meta.key == none) return idx;
            const old_L = meta.key / s.num_experts;
            if (s.layer_resident[old_L] <= s.min_per_layer) continue;

            if (meta.freq < best_freq) {
                best_freq = meta.freq;
                best_slot = idx;
                if (best_freq <= 1) break;
            }
            if (scanned >= probe_limit and best_slot != none) break;
        }
        // Fallback if every unpinned layer hit min_per_layer (only possible if cur_L itself is below min_per_layer, which can't happen unless all slots are pinned)
        if (best_slot == none) {
            var i: u32 = 0;
            while (i < n) : (i += 1) {
                if (s.slots[i].pin_gen != cur_gen) {
                    best_slot = i;
                    break;
                }
            }
        }
        return best_slot;
    }

    /// Decode hook: async DtoH of `pick` into pinned DEVICEMAP `pick_host`, low-latency spin-wait on cuEventQuery (~2 us),
    /// O_DIRECT Linux AIO straight into Pool A on misses, and direct CPU writes into DEVICEMAP s.L{L}.ex.tp_{g,u,d}.
    pub fn ensureDecode(s: *Slab, r: *run.Runner, c: *const calls.Call) !void {
        s.drainLookahead();
        const pick_t = c.args[0].arg.t;
        const L: u32 = @intCast(c.args[4].arg.i);
        const n_rows: usize = @intCast(c.args[5].arg.i);
        const n_slots: usize = @intCast(c.args[6].arg.i);
        if (L >= s.num_layers) return;

        const pick_count = n_rows * n_slots;
        const pick_bytes = pick_count * @sizeOf(i32);
        const pick_dev = try r.tensorAddr(pick_t);
        try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(s.pick_host.ptr, pick_dev, pick_bytes, r.stream.handle), "slab.pick_dtoh");

        // Tight spin-wait on event (~2 us latency vs ~50-500 us OS futex wakeup!)
        if (s.dec_ev) |ev| {
            try ev.record(r.stream);
            while (true) {
                const rc = r.d.api.cuEventQuery(ev.handle);
                if (rc == 0) break; // CUDA_SUCCESS
                if (rc != 600) { // CUDA_ERROR_NOT_READY
                    try r.d.check(rc, "slab.pick_event_query");
                    break;
                }
                std.atomic.spinLoopHint();
            }
        } else {
            try r.stream.synchronize();
        }
        memBarrier();

        s.gen += 1;
        const cur_gen = s.gen;
        if ((cur_gen & 2047) == 0) {
            // Periodic LFU aging every ~51 rounds so topic switches (code <-> prose) adapt rapidly
            for (s.slots) |*m| m.freq >>= 1;
        }

        // Deduplicate picked routed experts (< num_experts)
        @memset(s.seen_bits, 0);
        var unique: [512]u32 = undefined;
        var n_unique: usize = 0;
        for (s.pick_host[0..pick_count]) |raw_id| {
            if (raw_id < 0) continue;
            const id: u32 = @intCast(raw_id);
            if (id >= s.num_experts) continue;
            const word = id >> 6;
            const bit = @as(u64, 1) << @intCast(id & 63);
            if ((s.seen_bits[word] & bit) == 0) {
                s.seen_bits[word] |= bit;
                if (n_unique < unique.len) {
                    unique[n_unique] = id;
                    n_unique += 1;
                }
            }
        }

        // First pin all already-resident experts in this layer so none of them can be evicted for misses!
        var misses: [512]u32 = undefined;
        var n_misses: usize = 0;
        for (unique[0..n_unique]) |e| {
            const key = L * s.num_experts + e;
            if (s.global_freq[key] < std.math.maxInt(u16)) s.global_freq[key] += 1;
            const sl = s.resident[key];
            if (sl != none) {
                s.slots[sl].pin_gen = cur_gen;
                if (s.slots[sl].freq < 64) s.slots[sl].freq += 1;
                s.dec_hits += 1;
            } else {
                misses[n_misses] = e;
                n_misses += 1;
                s.dec_misses += 1;
            }
        }

        // Allocate slots and issue one batched O_DIRECT AIO read for all misses
        if (n_misses > 0) {
            s.pf_loaded_gm_layer = .{ none, none };
            const t0 = monotonicNs();
            for (misses[0..n_misses], 0..) |e, mi| {
                const key = L * s.num_experts + e;
                const ent = s.entries[key];
                const victim = s.pickVictim(cur_gen);
                const old_key = s.slots[victim].key;
                if (old_key != none) {
                    const old_L = old_key / s.num_experts;
                    s.resident[old_key] = none;
                    s.layer_resident[old_L] -= 1;
                    s.dec_tp_valid[old_L] = false;
                    // Invalidate Pool B half if it cached prefill cold-slots for old_L before this eviction
                    const old_half: u1 = @intCast(old_L & 1);
                    if (s.pf[old_half].layer == old_L) s.pf[old_half].ready = false;
                }
                // Gentle admission protection (freq=3): newly-active topic experts survive initial clock sweeps
                s.slots[victim] = .{ .key = key, .freq = 3, .pin_gen = cur_gen };
                s.resident[key] = victim;
                s.layer_resident[L] += 1;
                s.reqs_buf[mi] = .{
                    .file_off = ent.file_off,
                    .io_bytes = ent.io_bytes,
                    .dst_host = s.pool_a.hostPtr(victim),
                };
            }
            const rd_bytes = try s.dec_aio.readAll(s.fd, s.reqs_buf[0..n_misses]);
            s.dec_nvme_bytes += rd_bytes;
            s.dec_nvme_ns += monotonicNs() -| t0;
            s.dec_tp_valid[L] = false;
        }

        // Refresh DEVICEMAP s.L{L}.ex.tp_{g,u,d}[0..Et] directly via CPU stores (0 cuMemcpyHtoD, < 0.5 us!)
        if (!s.dec_tp_valid[L] and s.dec_tp_bound) {
            const Et: usize = s.num_experts;
            const fallback = s.pool_a.devPtr(0);
            const tg = s.decTpHost(L, 0);
            const tu = s.decTpHost(L, 1);
            const td = s.decTpHost(L, 2);
            for (0..Et) |e| {
                const key = L * s.num_experts + @as(u32, @intCast(e));
                const ent = s.entries[key];
                const sl = s.resident[key];
                const base = if (sl != none) s.pool_a.devPtr(sl) else fallback;
                tg[e] = base + ent.w1_off;
                tu[e] = base + ent.w3_off;
                td[e] = base + ent.w2_off;
            }
            memBarrier();
            s.dec_tp_valid[L] = true;
        }

        s.dec_calls += 1;
        if (s.dec_calls % 1600 == 0) s.saveFreq();
        if (s.dec_calls % 800 == 0) {
            const tot = s.dec_hits + s.dec_misses;
            const hit_pct = if (tot > 0) 100.0 * @as(f64, @floatFromInt(s.dec_hits)) / @as(f64, @floatFromInt(tot)) else 0.0;
            const avg_ms = if (s.dec_calls > 0) @as(f64, @floatFromInt(s.dec_nvme_ns)) / 1e6 / @as(f64, @floatFromInt(s.dec_calls)) else 0.0;
            const gbps = if (s.dec_nvme_ns > 0) @as(f64, @floatFromInt(s.dec_nvme_bytes)) / @as(f64, @floatFromInt(s.dec_nvme_ns)) else 0.0;
            log.info("expert_slab decode: calls={d} hit={d:.1}% ({d}/{d}) nvme={d:.2} GiB avg={d:.2}ms/layer ({d:.2} GB/s) overlaps={d}", .{
                s.dec_calls,
                hit_pct,
                s.dec_hits,
                tot,
                @as(f64, @floatFromInt(s.dec_nvme_bytes)) / (1 << 30),
                avg_ms,
                gbps,
                s.dec_split_overlaps,
            });
        }
    }

    /// Split Hit/Miss MoE GPU+NVMe Overlap for TF_DSV41_X3LD_EPI=1:
    /// Submits O_DIRECT AIO for cold experts immediately, runs Pool A resident experts (incl. shared expert)
    /// on GPU via x3ld_epi.gateup + x3ld_epi.down while NVMe DMA runs in parallel, then reaps AIO and
    /// launches Pass 2 for cold experts into the SAME down ticket buffer (100% bit-exact reduction!).
    pub fn runDecodeEpiSplit(s: *Slab, r: *run.Runner, c: *const calls.Call) !void {
        const pick_t = c.args[0].arg.t;
        const L: u32 = @intCast(c.args[4].arg.i);
        const n_rows: usize = @intCast(c.args[5].arg.i);
        const n_slots: usize = @intCast(c.args[6].arg.i);

        const members_t = c.args[15].arg.t;
        const uids_t = c.args[13].arg.t;
        const out_t = c.args[23].arg.t;
        const maxm: usize = @intCast(members_t.shape[1]);
        const orig_nexp: usize = @intCast(uids_t.shape[0]);

        const D: usize = @intCast(c.args[25].arg.i);
        const I: usize = @intCast(c.args[26].arg.i);
        const P: usize = @intCast(c.args[27].arg.i);
        const Et: usize = @intCast(c.args[28].arg.i);
        const gu_lo: u32 = @intCast(c.args[29].arg.i);
        const gu_hi: u32 = @intCast(c.args[30].arg.i);
        const dn_lo: u32 = @intCast(c.args[31].arg.i);
        const dn_hi: u32 = @intCast(c.args[32].arg.i);
        const limit: f32 = @floatCast(c.args[33].arg.f);

        const pick_dev = try r.tensorAddr(pick_t);
        const tp_g_dev = try r.tensorAddr(c.args[1].arg.t);
        const tp_u_dev = try r.tensorAddr(c.args[2].arg.t);
        const tp_d_dev = try r.tensorAddr(c.args[3].arg.t);
        const xg_dev = try r.tensorAddr(c.args[7].arg.t);
        const xu_dev = try r.tensorAddr(c.args[8].arg.t);
        const xd_dev = try r.tensorAddr(c.args[9].arg.t);
        const k2_g_dev = try r.tensorAddr(c.args[10].arg.t);
        const k2_u_dev = try r.tensorAddr(c.args[11].arg.t);
        const k2_d_dev = try r.tensorAddr(c.args[12].arg.t);
        const uids_dev = try r.tensorAddr(uids_t);
        const ucount_dev = try r.tensorAddr(c.args[14].arg.t);
        const members_dev = try r.tensorAddr(members_t);
        const z_dev = try r.tensorAddr(c.args[16].arg.t);
        const svh_g_dev = try r.tensorAddr(c.args[17].arg.t);
        const svh_u_dev = try r.tensorAddr(c.args[18].arg.t);
        const suh_d_dev = try r.tensorAddr(c.args[19].arg.t);
        const svh_d_dev = try r.tensorAddr(c.args[20].arg.t);
        const y_dev = try r.tensorAddr(c.args[21].arg.t);
        const cw_dev = try r.tensorAddr(c.args[22].arg.t);
        const out_dev = try r.tensorAddr(out_t);
        const ticket_dev = try r.tensorAddr(c.args[24].arg.t);
        const x_dev: u64 = if (c.args.len > 34) try r.tensorAddr(c.args[34].arg.t) else 0;

        const o = r.kernels.experts(r.stream);
        const down_kind: exl3.EpiKind = if (out_t.dt == .bf16) .dnb else .dn;
        const epi_gu: exl3.Epi = .{
            .pick = pick_dev,
            .sv0 = svh_g_dev,
            .sv1 = svh_u_dev,
            .sd = suh_d_dev,
            .xd = xd_dev,
            .E = @intCast(Et),
            .limit = limit,
            .act_mode = 1,
            .ticket = ticket_dev,
        };
        const epi_dn: exl3.Epi = .{
            .pick = pick_dev,
            .sv0 = svh_d_dev,
            .y = y_dev,
            .wts = cw_dev,
            .out = out_dev,
            .E = @intCast(Et),
            .ticket = ticket_dev,
        };
        const g_gu_orig: exl3.Grouped = .{
            .x0 = xg_dev,
            .x1 = xu_dev,
            .tp0 = tp_g_dev,
            .tp1 = tp_u_dev,
            .k2_0 = k2_g_dev,
            .k2_1 = k2_u_dev,
            .uids = uids_dev,
            .ucount = ucount_dev,
            .members = members_dev,
            .z = z_dev,
            .mats = 2,
            .K = D,
            .N = I,
            .P = P,
            .SK = 4,
            .slots = n_slots,
            .maxm = maxm,
            .nexp = orig_nexp,
            .lo = gu_lo,
            .hi = gu_hi,
        };
        const g_dn_orig: exl3.Grouped = .{
            .x0 = xd_dev,
            .x1 = xd_dev,
            .tp0 = tp_d_dev,
            .tp1 = tp_d_dev,
            .k2_0 = k2_d_dev,
            .k2_1 = k2_d_dev,
            .uids = uids_dev,
            .ucount = ucount_dev,
            .members = members_dev,
            .z = z_dev,
            .mats = 1,
            .K = I,
            .N = D,
            .P = P,
            .SK = 1,
            .slots = n_slots,
            .maxm = maxm,
            .nexp = orig_nexp,
            .lo = dn_lo,
            .hi = dn_hi,
        };

        const pick_count = n_rows * n_slots;
        if (L >= s.num_layers or !s.dec_tp_bound or maxm > max_graph_rows or pick_count > s.pick_host.len or Et > 512) {
            try s.ensureDecode(r, c);
            try o.x3ldEpi(g_gu_orig, .gu, 1, epi_gu);
            try o.x3ldEpi(g_dn_orig, down_kind, 1, epi_dn);
            return;
        }

        // 1. Async DtoH of `pick` (and `cw` if cold-expert pruning is enabled) into pinned DEVICEMAP buffers + ~2 us spin-wait
        try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(s.pick_host.ptr, pick_dev, pick_count * @sizeOf(i32), r.stream.handle), "slab.pick_dtoh");
        const do_prune = s.cold_prune_max > 0.0 and n_slots <= 16;
        if (do_prune) {
            try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(s.wts_host.ptr, cw_dev, pick_count * @sizeOf(f32), r.stream.handle), "slab.wts_dtoh");
        }
        if (s.dec_ev) |ev| {
            try ev.record(r.stream);
            while (true) {
                const rc = r.d.api.cuEventQuery(ev.handle);
                if (rc == 0) break;
                if (rc != 600) {
                    try r.d.check(rc, "slab.pick_event_query");
                    break;
                }
                std.atomic.spinLoopHint();
            }
        } else {
            try r.stream.synchronize();
        }
        memBarrier();

        s.gen += 1;
        const cur_gen = s.gen;
        if ((cur_gen & 2047) == 0) {
            for (s.slots) |*m| m.freq >>= 1;
        }

        // 1a. Record per-position routed picks for STBLarge accept_heat rejected-draft LFU rollback
        if (s.accept_heat and n_rows >= 2 and pick_count <= max_graph_rows * 16) {
            if (L == 0) {
                s.win_rows = n_rows;
                s.win_slots = n_slots;
            }
            if (n_rows == s.win_rows and n_slots == s.win_slots) {
                const off = @as(usize, L) * max_graph_rows * 16;
                @memcpy(s.win_picks[off .. off + pick_count], s.pick_host[0..pick_count]);
            }
        }

        // 1a-2. Commit any completed cross-layer look-ahead prefetch for this layer (0 ms instant Pool A hits!),
        // or identify still-in-flight look-ahead experts for layer L so dec_aio never double-reads them!
        var la_inflight_map: [512]i8 = @splat(-1); // index into s.la_experts if still in-flight for layer L
        var la_waiting_for_L = false;
        if (s.la_active) {
            if (s.la_layer == L) {
                if (s.la_done.load(.acquire)) {
                    s.commitLookahead(cur_gen);
                } else {
                    la_waiting_for_L = true;
                    for (0..s.la_n) |li| la_inflight_map[s.la_experts[li]] = @intCast(li);
                }
            } else {
                // Stale prefetch from an earlier layer/round: drain and commit it cleanly
                s.drainLookahead();
            }
        }

        // 1a-3. Only launch L+1 Look-Ahead Router on zero-miss layers (where SSD is 100% idle -> zero NVMe contention!)
        // Wait until we know n_miss == 0 below before launching so we never waste GPU/LPDDR5X bandwidth on miss layers.

        // 1b. Optional Cache-Aware Cold-Expert Tail Pruning:
        // Never drops RAM-resident experts, never drops shared expert, keeps >= 3 routed experts and >= cold_prune_cov weight,
        // rescues any tentatively-pruned expert needed at higher weight by another row in the batch (free ride!),
        // and renormalizes remaining live routed weights per row so activation norm is preserved.
        var active_pick: []const i32 = s.pick_host[0..pick_count];
        var epi_gu_use = epi_gu;
        var epi_dn_use = epi_dn;
        var any_pruned = false;

        if (do_prune) {
            var has_cold = false;
            for (s.pick_host[0..pick_count]) |raw_id| {
                if (raw_id < 0) continue;
                const id: u32 = @intCast(raw_id);
                if (id < s.num_experts and s.resident[L * s.num_experts + id] == none) {
                    has_cold = true;
                    break;
                }
            }
            if (has_cold) {
                var tent_prune: [max_graph_rows * 16]bool = @splat(false);
                var must_fetch: [512]bool = @splat(false);
                var tent_count: usize = 0;

                for (0..n_rows) |row_i| {
                    const base_i = row_i * n_slots;
                    var routed_sum: f32 = 0.0;
                    var routed_cnt: usize = 0;
                    var cold_q: [16]usize = undefined;
                    var cold_w: [16]f32 = undefined;
                    var n_cold_row: usize = 0;

                    for (0..n_slots) |q| {
                        const raw_id = s.pick_host[base_i + q];
                        if (raw_id < 0) continue;
                        const id: u32 = @intCast(raw_id);
                        if (id >= s.num_experts) continue; // shared expert: never pruned
                        const w = s.wts_host[base_i + q];
                        if (!(w > 0.0)) continue;
                        routed_sum += w;
                        routed_cnt += 1;
                        if (s.resident[L * s.num_experts + id] == none and la_inflight_map[id] < 0) {
                            cold_q[n_cold_row] = q;
                            cold_w[n_cold_row] = w;
                            n_cold_row += 1;
                        }
                    }

                    if (n_cold_row == 0 or !(routed_sum > 0.0)) continue;

                    // Sort this row's cold slots by ascending weight (tiny insertion sort, <= 8 elements)
                    var a_i: usize = 1;
                    while (a_i < n_cold_row) : (a_i += 1) {
                        const kq = cold_q[a_i];
                        const kw = cold_w[a_i];
                        var b_i: usize = a_i;
                        while (b_i > 0 and cold_w[b_i - 1] > kw) : (b_i -= 1) {
                            cold_q[b_i] = cold_q[b_i - 1];
                            cold_w[b_i] = cold_w[b_i - 1];
                        }
                        cold_q[b_i] = kq;
                        cold_w[b_i] = kw;
                    }

                    var kept_sum: f32 = routed_sum;
                    var kept_cnt: usize = routed_cnt;
                    const min_cov_sum: f32 = s.cold_prune_cov * routed_sum;

                    for (0..n_cold_row) |ci| {
                        const q = cold_q[ci];
                        const w = cold_w[ci];
                        const id: u32 = @intCast(s.pick_host[base_i + q]);
                        if (w <= s.cold_prune_max * routed_sum and kept_cnt > 3 and (kept_sum - w) >= min_cov_sum) {
                            tent_prune[base_i + q] = true;
                            kept_sum -= w;
                            kept_cnt -= 1;
                            tent_count += 1;
                        } else {
                            must_fetch[id] = true;
                        }
                    }
                }

                // Free-ride rescue + write DEVICEMAP split_pick / split_wts with per-row renormalization
                if (tent_count > 0) {
                    var real_pruned: usize = 0;
                    for (0..pick_count) |idx| {
                        if (tent_prune[idx]) {
                            const id: u32 = @intCast(s.pick_host[idx]);
                            if (must_fetch[id]) {
                                tent_prune[idx] = false;
                            } else {
                                real_pruned += 1;
                            }
                        }
                    }
                    if (real_pruned > 0) {
                        any_pruned = true;
                        s.dec_pruned_misses += real_pruned;
                        @memcpy(s.split_pick_host[0..pick_count], s.pick_host[0..pick_count]);
                        @memcpy(s.split_wts_host[0..pick_count], s.wts_host[0..pick_count]);
                        for (0..n_rows) |row_i| {
                            const base_i = row_i * n_slots;
                            var row_pruned = false;
                            var orig_sum: f32 = 0.0;
                            var kept_sum: f32 = 0.0;
                            for (0..n_slots) |q| {
                                const raw_id = s.pick_host[base_i + q];
                                if (raw_id < 0) continue;
                                const id: u32 = @intCast(raw_id);
                                if (id >= s.num_experts) continue;
                                const w = s.wts_host[base_i + q];
                                if (!(w > 0.0)) continue;
                                orig_sum += w;
                                if (tent_prune[base_i + q]) {
                                    row_pruned = true;
                                    s.split_pick_host[base_i + q] = -1;
                                    s.split_wts_host[base_i + q] = 0.0;
                                } else {
                                    kept_sum += w;
                                }
                            }
                            if (row_pruned and kept_sum > 0.0) {
                                const renorm: f32 = orig_sum / kept_sum;
                                for (0..n_slots) |q| {
                                    const raw_id = s.split_pick_host[base_i + q];
                                    if (raw_id < 0) continue;
                                    const id: u32 = @intCast(raw_id);
                                    if (id < s.num_experts) s.split_wts_host[base_i + q] *= renorm;
                                }
                            }
                        }
                        // Still credit global_freq for originally-selected experts so truly hot experts still get promoted
                        for (0..pick_count) |idx| {
                            if (tent_prune[idx]) {
                                const id: u32 = @intCast(s.pick_host[idx]);
                                const key = L * s.num_experts + id;
                                if (s.global_freq[key] < std.math.maxInt(u16)) s.global_freq[key] += 1;
                            }
                        }
                        active_pick = s.split_pick_host[0..pick_count];
                        epi_gu_use.pick = s.split_pick_dev;
                        epi_dn_use.pick = s.split_pick_dev;
                        epi_dn_use.wts = s.split_wts_dev;
                    }
                }
            }
        }

        // 2. Partition all unique valid experts (0..Et-1, shared expert placed FIRST at hits[0] like 0011!) into hits and misses
        var exp_pos: [512]i16 = @splat(-1); // >=0: hit u-index; <=-2: miss u-index encoded as -(u + 2)
        var hits: [512]u32 = undefined;
        var misses: [512]u32 = undefined;
        var n_hit: usize = 0;
        var n_miss: usize = 0;

        const tg = s.decTpHost(L, 0);
        const tu = s.decTpHost(L, 1);
        const td = s.decTpHost(L, 2);

        // Put shared expert(s) (id >= num_experts) at hits[0] first so GPU schedules shared CTAs first
        for (active_pick) |raw_id| {
            if (raw_id < 0) continue;
            const id: u32 = @intCast(raw_id);
            if (id < s.num_experts or id >= Et) continue;
            if (exp_pos[id] != -1) continue;
            exp_pos[id] = @intCast(n_hit);
            hits[n_hit] = id;
            n_hit += 1;
        }

        for (active_pick) |raw_id| {
            if (raw_id < 0) continue;
            const id: u32 = @intCast(raw_id);
            if (id >= s.num_experts) continue;
            if (exp_pos[id] != -1) continue;

            const key = L * s.num_experts + id;
            if (s.global_freq[key] < std.math.maxInt(u16)) s.global_freq[key] += 1;
            const sl = s.resident[key];
            if (sl != none) {
                s.slots[sl].pin_gen = cur_gen;
                // Look-ahead hits entered Pool A at freq=1: confirm them to freq=3 and count la_used!
                if (s.slots[sl].freq == 1 and s.la_layer == L) {
                    s.slots[sl].freq = 3;
                    s.la_used += 1;
                } else if (s.slots[sl].freq < 64) {
                    s.slots[sl].freq += 1;
                }
                s.dec_hits += 1;
                // Refresh DEVICEMAP tp_{g,u,d}[id] for this hit right now (< 10 ns)
                const ent = s.entries[key];
                const base = s.pool_a.devPtr(sl);
                tg[id] = base + ent.w1_off;
                tu[id] = base + ent.w3_off;
                td[id] = base + ent.w2_off;
                exp_pos[id] = @intCast(n_hit);
                hits[n_hit] = id;
                n_hit += 1;
            } else {
                s.dec_misses += 1;
                exp_pos[id] = -@as(i16, @intCast(n_miss)) - 2;
                misses[n_miss] = id;
                n_miss += 1;
            }
        }

        // Fast path A: 0 NVMe misses!
        if (n_miss == 0) {
            if (!any_pruned) {
                // Zero split overhead: single launch using GPU's original uids/members/pick/cw
                memBarrier();
                try o.x3ldEpi(g_gu_orig, .gu, 1, epi_gu_use);
                try o.x3ldEpi(g_dn_orig, down_kind, 1, epi_dn_use);
            } else {
                // Pruning eliminated every cold miss in this layer: single GPU pass using DEVICEMAP hit lists!
                const tp_stride: usize = @as(usize, s.num_experts) + 1;
                const off_u_hit: usize = 0;
                const off_c_hit: usize = tp_stride;
                const off_m_hit: usize = splitMembersHitOff(tp_stride);
                const uids_hit_h = s.split_host + off_u_hit;
                const ucount_hit_h = s.split_host + off_c_hit;
                const mem_hit_h = s.split_host + off_m_hit;
                for (hits[0..n_hit], 0..) |e, u| uids_hit_h[u] = @intCast(e);
                ucount_hit_h[0] = @intCast(n_hit);
                var hit_cnt: [512]u16 = undefined;
                @memset(hit_cnt[0..n_hit], 0);
                for (active_pick, 0..) |raw_id, i| {
                    if (raw_id < 0) continue;
                    const id: u32 = @intCast(raw_id);
                    if (id >= Et) continue;
                    const p = exp_pos[id];
                    if (p >= 0) {
                        const u: usize = @intCast(p);
                        const j: usize = hit_cnt[u];
                        if (j < maxm) {
                            mem_hit_h[u * maxm + j] = @intCast((i / n_slots) * 32 + (i % n_slots));
                            hit_cnt[u] = @intCast(j + 1);
                        }
                    }
                }
                for (0..n_hit) |u| {
                    var j: usize = hit_cnt[u];
                    while (j < maxm) : (j += 1) mem_hit_h[u * maxm + j] = -1;
                }
                memBarrier();
                var g_hit_gu = g_gu_orig;
                g_hit_gu.uids = s.split_dev + off_u_hit * @sizeOf(i32);
                g_hit_gu.ucount = s.split_dev + off_c_hit * @sizeOf(i32);
                g_hit_gu.members = s.split_dev + off_m_hit * @sizeOf(i32);
                g_hit_gu.nexp = n_hit;
                var g_hit_dn = g_dn_orig;
                g_hit_dn.uids = g_hit_gu.uids;
                g_hit_dn.ucount = g_hit_gu.ucount;
                g_hit_dn.members = g_hit_gu.members;
                g_hit_dn.nexp = n_hit;
                try o.x3ldEpi(g_hit_gu, .gu, 1, epi_gu_use);
                try o.x3ldEpi(g_hit_dn, down_kind, 1, epi_dn_use);
            }
            _ = r.d.api.cuStreamQuery(r.stream.handle);
            // Zero-contention look-ahead: SSD is 100% idle on this 0-miss layer, so launch L+1 router on la_stream
            // and stream top-1 predicted cold expert (91% hit rate) during L's MoE + L+1's attention (~2.8 ms)!
            if (s.la_max > 0 and x_dev != 0 and L + 1 < s.num_layers and n_rows <= 16 and !la_waiting_for_L) {
                if (s.startLookaheadRouter(r, L + 1, x_dev, n_rows, D, n_slots)) {
                    s.dispatchLookaheadPrefetch(L + 1, n_rows, n_slots, cur_gen);
                }
            }
            s.finishDecodeStats();
            return;
        }

        // Allocate Pool A victims ONLY for misses NOT already being streamed by la_thread!
        s.pf_loaded_gm_layer = .{ none, none };
        const t0 = monotonicNs();
        var n_dec_reqs: usize = 0;
        for (misses[0..n_miss]) |e| {
            if (la_inflight_map[e] >= 0) continue; // already in-flight on la_thread into pre-allocated Pool A slot!
            const key = L * s.num_experts + e;
            const ent = s.entries[key];
            const victim = s.pickVictim(cur_gen);
            const old_key = s.slots[victim].key;
            if (old_key != none) {
                const old_L = old_key / s.num_experts;
                s.resident[old_key] = none;
                s.layer_resident[old_L] -= 1;
                s.dec_tp_valid[old_L] = false;
                const old_half: u1 = @intCast(old_L & 1);
                if (s.pf[old_half].layer == old_L) s.pf[old_half].ready = false;
            }
            s.slots[victim] = .{ .key = key, .freq = 3, .pin_gen = cur_gen };
            s.resident[key] = victim;
            s.layer_resident[L] += 1;
            s.reqs_buf[n_dec_reqs] = .{
                .file_off = ent.file_off,
                .io_bytes = ent.io_bytes,
                .dst_host = s.pool_a.hostPtr(victim),
            };
            n_dec_reqs += 1;
        }

        // Fast path B: 0 hits (all cold, rare) -> synchronous AIO + drain la_thread + single launch
        if (n_hit == 0) {
            if (n_dec_reqs > 0) {
                const rd_bytes = try s.dec_aio.readAll(s.fd, s.reqs_buf[0..n_dec_reqs]);
                s.dec_nvme_bytes += rd_bytes;
                s.dec_nvme_ns += monotonicNs() -| t0;
            }
            if (la_waiting_for_L) {
                s.drainLookahead();
                for (misses[0..n_miss]) |e| {
                    if (la_inflight_map[e] >= 0) {
                        const sl = s.resident[L * s.num_experts + e];
                        if (sl != none) {
                            s.slots[sl].pin_gen = cur_gen;
                            s.slots[sl].freq = 3;
                            s.la_used += 1;
                        }
                    }
                }
            }
            for (misses[0..n_miss]) |e| {
                const key = L * s.num_experts + e;
                const ent = s.entries[key];
                const base = s.pool_a.devPtr(s.resident[key]);
                tg[e] = base + ent.w1_off;
                tu[e] = base + ent.w3_off;
                td[e] = base + ent.w2_off;
            }
            memBarrier();
            try o.x3ldEpi(g_gu_orig, .gu, 1, epi_gu_use);
            try o.x3ldEpi(g_dn_orig, down_kind, 1, epi_dn_use);
            s.finishDecodeStats();
            return;
        }

        // OVERLAP FAST PATH (n_hit > 0 and n_miss > 0):
        // Step 1: Fire non-blocking O_DIRECT Linux AIO for unpredicted cold experts immediately (~10 us)!
        var aio_st: AioCtx.AsyncState = if (n_dec_reqs > 0) try s.dec_aio.startAsync(s.fd, s.reqs_buf[0..n_dec_reqs]) else undefined;

        // Step 2: Build DEVICEMAP uids/ucount/members for Pass 1 (hits) and Pass 2 (misses) (~2 us)
        const tp_stride: usize = @as(usize, s.num_experts) + 1;
        const off_u_hit: usize = 0;
        const off_c_hit: usize = tp_stride;
        const off_u_miss: usize = tp_stride + 1;
        const off_c_miss: usize = 2 * tp_stride + 1;
        const off_m_hit: usize = splitMembersHitOff(tp_stride);
        const off_m_miss: usize = splitMembersMissOff(tp_stride);

        const uids_hit_h = s.split_host + off_u_hit;
        const ucount_hit_h = s.split_host + off_c_hit;
        const uids_miss_h = s.split_host + off_u_miss;
        const ucount_miss_h = s.split_host + off_c_miss;
        const mem_hit_h = s.split_host + off_m_hit;
        const mem_miss_h = s.split_host + off_m_miss;

        for (hits[0..n_hit], 0..) |e, u| uids_hit_h[u] = @intCast(e);
        ucount_hit_h[0] = @intCast(n_hit);
        for (misses[0..n_miss], 0..) |e, u| uids_miss_h[u] = @intCast(e);
        ucount_miss_h[0] = @intCast(n_miss);

        var hit_cnt: [512]u16 = undefined;
        var miss_cnt: [512]u16 = undefined;
        @memset(hit_cnt[0..n_hit], 0);
        @memset(miss_cnt[0..n_miss], 0);

        for (active_pick, 0..) |raw_id, i| {
            if (raw_id < 0) continue;
            const id: u32 = @intCast(raw_id);
            if (id >= Et) continue;
            const p = exp_pos[id];
            const code: i32 = @intCast((i / n_slots) * 32 + (i % n_slots));
            if (p >= 0) {
                const u: usize = @intCast(p);
                const j: usize = hit_cnt[u];
                if (j < maxm) {
                    mem_hit_h[u * maxm + j] = code;
                    hit_cnt[u] = @intCast(j + 1);
                }
            } else if (p <= -2) {
                const u: usize = @intCast(-p - 2);
                const j: usize = miss_cnt[u];
                if (j < maxm) {
                    mem_miss_h[u * maxm + j] = code;
                    miss_cnt[u] = @intCast(j + 1);
                }
            }
        }
        for (0..n_hit) |u| {
            var j: usize = hit_cnt[u];
            while (j < maxm) : (j += 1) mem_hit_h[u * maxm + j] = -1;
        }
        for (0..n_miss) |u| {
            var j: usize = miss_cnt[u];
            while (j < maxm) : (j += 1) mem_miss_h[u * maxm + j] = -1;
        }
        memBarrier();

        // Step 3: Immediately launch Pass 1 (Pool A hits + shared expert) on GPU while NVMe DMA runs in parallel!
        var g_hit_gu = g_gu_orig;
        g_hit_gu.uids = s.split_dev + off_u_hit * @sizeOf(i32);
        g_hit_gu.ucount = s.split_dev + off_c_hit * @sizeOf(i32);
        g_hit_gu.members = s.split_dev + off_m_hit * @sizeOf(i32);
        g_hit_gu.nexp = n_hit;

        var g_hit_dn = g_dn_orig;
        g_hit_dn.uids = g_hit_gu.uids;
        g_hit_dn.ucount = g_hit_gu.ucount;
        g_hit_dn.members = g_hit_gu.members;
        g_hit_dn.nexp = n_hit;

        try o.x3ldEpi(g_hit_gu, .gu, 1, epi_gu_use);
        try o.x3ldEpi(g_hit_dn, down_kind, 1, epi_dn_use);
        // Kick GPU doorbell immediately before CPU enters io_getevents
        _ = r.d.api.cuStreamQuery(r.stream.handle);

        // Step 4: Reap cold-expert NVMe DMA completions on CPU (overlapped with Pass 1 executing on GPU!)
        if (n_dec_reqs > 0) {
            const rd_bytes = try s.dec_aio.finishAsync(&aio_st);
            s.dec_nvme_bytes += rd_bytes;
            s.dec_nvme_ns += monotonicNs() -| t0;
        }
        if (la_waiting_for_L) {
            s.drainLookahead();
            for (misses[0..n_miss]) |e| {
                if (la_inflight_map[e] >= 0) {
                    const sl = s.resident[L * s.num_experts + e];
                    if (sl != none) {
                        s.slots[sl].pin_gen = cur_gen;
                        s.slots[sl].freq = 3;
                        s.la_used += 1;
                    }
                }
            }
        }

        // Update DEVICEMAP tp_{g,u,d}[e] ONLY for misses (strictly disjoint from Pass 1's hits -> zero data race!)
        for (misses[0..n_miss]) |e| {
            const key = L * s.num_experts + e;
            const ent = s.entries[key];
            const base = s.pool_a.devPtr(s.resident[key]);
            tg[e] = base + ent.w1_off;
            tu[e] = base + ent.w3_off;
            td[e] = base + ent.w2_off;
        }
        memBarrier();

        // Step 5: Launch Pass 2 (cold experts) on the same CUDA stream; gateup uses isolated ticket_gu_miss_dev,
        // down shares epi_dn_use.ticket so last arrival reduces all slots [0..slots-1] in fixed order -> exact!
        var g_miss_gu = g_gu_orig;
        g_miss_gu.uids = s.split_dev + off_u_miss * @sizeOf(i32);
        g_miss_gu.ucount = s.split_dev + off_c_miss * @sizeOf(i32);
        g_miss_gu.members = s.split_dev + off_m_miss * @sizeOf(i32);
        g_miss_gu.nexp = n_miss;

        var g_miss_dn = g_dn_orig;
        g_miss_dn.uids = g_miss_gu.uids;
        g_miss_dn.ucount = g_miss_gu.ucount;
        g_miss_dn.members = g_miss_gu.members;
        g_miss_dn.nexp = n_miss;

        var epi_gu_miss = epi_gu_use;
        epi_gu_miss.ticket = s.ticket_gu_miss_dev;

        try o.x3ldEpi(g_miss_gu, .gu, 1, epi_gu_miss);
        try o.x3ldEpi(g_miss_dn, down_kind, 1, epi_dn_use);
        _ = r.d.api.cuStreamQuery(r.stream.handle);

        s.dec_split_overlaps += 1;
        s.finishDecodeStats();
    }

    // ---- STBLarge Steal #1: Cross-Layer L->L+1 Look-Ahead Router Prefetch (100% lossless) ----

    fn lookaheadWorker(s: *Slab) void {
        while (true) {
            _ = std.c.pthread_mutex_lock(&s.la_mu);
            while (!s.la_stop and !s.la_busy) {
                _ = std.c.pthread_cond_wait(&s.la_cv, &s.la_mu);
            }
            if (s.la_stop) {
                _ = std.c.pthread_mutex_unlock(&s.la_mu);
                return;
            }
            const n = s.la_n;
            _ = std.c.pthread_mutex_unlock(&s.la_mu);

            if (n > 0) {
                _ = s.la_aio.readAll(s.fd, s.la_reqs[0..n]) catch {};
            }

            _ = std.c.pthread_mutex_lock(&s.la_mu);
            s.la_busy = false;
            s.la_done.store(true, .release);
            _ = std.c.pthread_cond_broadcast(&s.la_done_cv);
            _ = std.c.pthread_mutex_unlock(&s.la_mu);
        }
    }

    fn drainLookahead(s: *Slab) void {
        if (!s.la_active) return;
        _ = std.c.pthread_mutex_lock(&s.la_mu);
        while (s.la_busy) {
            _ = std.c.pthread_cond_wait(&s.la_done_cv, &s.la_mu);
        }
        _ = std.c.pthread_mutex_unlock(&s.la_mu);
        s.commitLookahead(s.gen);
    }

    fn commitLookahead(s: *Slab, cur_gen: u64) void {
        if (!s.la_active) return;
        const L = s.la_layer;
        for (0..s.la_n) |i| {
            const e = s.la_experts[i];
            const victim = s.la_victims[i];
            const key = L * s.num_experts + e;
            // Already evicted old_key when victim was reserved; now publish into s.resident[] at freq=1!
            s.slots[victim] = .{ .key = key, .freq = 1, .pin_gen = cur_gen };
            s.resident[key] = victim;
            s.layer_resident[L] += 1;
            s.dec_tp_valid[L] = false;
        }
        s.la_active = false;
        s.la_n = 0;
    }

    fn cacheRouterWeights(s: *Slab, r: *const run.Runner) void {
        if (s.la_weights_cached) return;
        var nb: [64]u8 = undefined;
        for (0..s.num_layers) |L| {
            const gname = std.fmt.bufPrint(&nb, "L{d}.moe.gate", .{L}) catch continue;
            if (r.weights.get(gname)) |gw| s.la_gate_dev[L] = gw.ptr;
            const bname = std.fmt.bufPrint(&nb, "L{d}.moe.bias", .{L}) catch continue;
            if (r.weights.get(bname)) |bw| s.la_bias_dev[L] = bw.ptr;
        }
        s.la_weights_cached = true;
    }

    fn startLookaheadRouter(s: *Slab, r: *run.Runner, next_L: u32, x_dev: u64, n_rows: usize, D: usize, n_slots: usize) bool {
        if (s.la_active or next_L >= s.num_layers) return false;
        s.cacheRouterWeights(r);
        const w_dev = s.la_gate_dev[next_L];
        const b_dev = s.la_bias_dev[next_L];
        if (w_dev == 0 or b_dev == 0) return false;
        const st = s.la_stream orelse return false;
        const ev = s.la_ev orelse return false;

        const rc = wide.routerCfg(@intCast(n_rows));
        const a: rg.Args = .{
            .x = x_dev,
            .xs = @intCast(D),
            .w = w_dev,
            .bias = b_dev,
            .pick = s.la_pick_dev,
            .wts = s.la_wts_dev,
            .lg = s.la_lg_dev,
            .cnt = s.la_cnt_dev,
            .R = @intCast(n_rows),
            .E = @intCast(s.num_experts),
            .K = @intCast(n_slots - 1),
            .slots = @intCast(n_slots),
            .select = 1,
            .scale = 1.0,
            .kit = 0,
            .group = 0,
        };
        r.kernels.others(st).route(a, @intCast(rc[0]), @intCast(rc[1]), @intCast(rc[2]), n_rows * s.num_experts, 128) catch return false;
        ev.record(st) catch return false;
        _ = r.d.api.cuStreamQuery(st.handle);
        return true;
    }

    fn dispatchLookaheadPrefetch(s: *Slab, next_L: u32, n_rows: usize, n_slots: usize, cur_gen: u64) void {
        const ev = s.la_ev orelse return;
        // Wait ~15-20 us for the tiny L+1 look-ahead router GEMV to finish writing DEVICEMAP la_pick/la_wts
        while (true) {
            const rc = s.d.api.cuEventQuery(ev.handle);
            if (rc == 0) break;
            if (rc != 600) return;
            std.atomic.spinLoopHint();
        }
        memBarrier();

        // Accumulate router score per predicted cold expert of next_L; skip tiny tail experts if pruning is active!
        var cold_scores: [512]f32 = @splat(0.0);
        var cold_ids: [128]u32 = undefined;
        var n_cold: usize = 0;

        for (0..n_rows) |row_i| {
            const base_i = row_i * n_slots;
            var row_sum: f32 = 0.0;
            for (0..n_slots) |q| {
                const raw = s.la_pick_host[base_i + q];
                if (raw < 0) continue;
                const id: u32 = @intCast(raw);
                if (id >= s.num_experts) continue;
                const w = s.la_wts_host[base_i + q];
                if (w > 0.0) row_sum += w;
            }
            if (!(row_sum > 0.0)) continue;
            for (0..n_slots) |q| {
                const raw = s.la_pick_host[base_i + q];
                if (raw < 0) continue;
                const id: u32 = @intCast(raw);
                if (id >= s.num_experts) continue;
                if (s.resident[next_L * s.num_experts + id] != none) continue;
                const rel = s.la_wts_host[base_i + q] / row_sum;
                // Don't waste NVMe bandwidth prefetching tiny tail experts that cold-expert pruning will skip anyway
                if (s.cold_prune_max > 0.0 and rel <= s.cold_prune_max) continue;
                if (cold_scores[id] == 0.0 and n_cold < cold_ids.len) {
                    cold_ids[n_cold] = id;
                    n_cold += 1;
                }
                cold_scores[id] += rel;
            }
        }
        if (n_cold == 0) return;

        // Pick top-`la_max` highest-scoring predicted cold experts for next_L
        const want = @min(n_cold, @as(usize, s.la_max));
        var chosen_n: usize = 0;
        for (0..want) |_| {
            var best_i: usize = 0;
            var best_sc: f32 = -1.0;
            for (0..n_cold) |ci| {
                const sc = cold_scores[cold_ids[ci]];
                if (sc > best_sc) {
                    best_sc = sc;
                    best_i = ci;
                }
            }
            if (!(best_sc > 0.0)) break;
            const e = cold_ids[best_i];
            cold_scores[e] = -1.0;

            const victim = s.pickVictim(cur_gen);
            const old_key = s.slots[victim].key;
            if (old_key != none) {
                const old_L = old_key / s.num_experts;
                s.resident[old_key] = none;
                s.layer_resident[old_L] -= 1;
                s.dec_tp_valid[old_L] = false;
                const old_half: u1 = @intCast(old_L & 1);
                if (s.pf[old_half].layer == old_L) s.pf[old_half].ready = false;
            }
            // Reserve victim (pin_gen = cur_gen so nothing evicts it while la_thread fills it; key = none until commit)
            s.slots[victim] = .{ .key = none, .freq = 1, .pin_gen = cur_gen };
            const ent = s.entries[next_L * s.num_experts + e];
            s.la_experts[chosen_n] = e;
            s.la_victims[chosen_n] = victim;
            s.la_reqs[chosen_n] = .{
                .file_off = ent.file_off,
                .io_bytes = ent.io_bytes,
                .dst_host = s.pool_a.hostPtr(victim),
            };
            chosen_n += 1;
        }
        if (chosen_n == 0) return;

        s.pf_loaded_gm_layer = .{ none, none };
        s.la_layer = next_L;
        s.la_n = chosen_n;
        s.la_active = true;
        s.la_issued += chosen_n;
        s.la_done.store(false, .release);

        _ = std.c.pthread_mutex_lock(&s.la_mu);
        s.la_busy = true;
        _ = std.c.pthread_cond_broadcast(&s.la_cv);
        _ = std.c.pthread_mutex_unlock(&s.la_mu);
    }

    // ---- STBLarge Steal #2: Rejected-Draft LFU Heat Rollback (accept_heat.h, 100% lossless) ----

    /// Rolls back LFU credit for experts routed ONLY by rejected speculative draft rows (past accepted + 1).
    pub fn rollbackRejectedHeat(s: *Slab, row_start: usize, row_count: usize, accepted: usize) void {
        if (!s.accept_heat or row_count < 2 or s.win_rows == 0 or s.win_slots == 0) return;
        const first_throw = row_start + accepted + 2; // rows [row_start .. row_start+accepted+1] are kept + 1st rejected
        const row_end = @min(row_start + row_count, s.win_rows);
        if (first_throw >= row_end) return;

        const n_slots = s.win_slots;
        const stride = max_graph_rows * 16;
        for (0..s.num_layers) |L_us| {
            const L: u32 = @intCast(L_us);
            const base = L_us * stride;
            var kept_bits: [8]u64 = @splat(0);
            for (row_start..first_throw) |r_i| {
                for (0..n_slots) |q| {
                    const raw = s.win_picks[base + r_i * n_slots + q];
                    if (raw < 0) continue;
                    const id: u32 = @intCast(raw);
                    if (id < s.num_experts) kept_bits[id >> 6] |= @as(u64, 1) << @intCast(id & 63);
                }
            }
            var rolled_bits: [8]u64 = @splat(0);
            for (first_throw..row_end) |r_i| {
                for (0..n_slots) |q| {
                    const raw = s.win_picks[base + r_i * n_slots + q];
                    if (raw < 0) continue;
                    const id: u32 = @intCast(raw);
                    if (id >= s.num_experts) continue;
                    const bit = @as(u64, 1) << @intCast(id & 63);
                    if ((kept_bits[id >> 6] & bit) != 0) continue;
                    if ((rolled_bits[id >> 6] & bit) != 0) continue;
                    rolled_bits[id >> 6] |= bit;

                    const key = L * s.num_experts + id;
                    if (s.global_freq[key] > 0) s.global_freq[key] -= 1;
                    const sl = s.resident[key];
                    if (sl != none and s.slots[sl].freq > 2) {
                        s.slots[sl].freq -= 1;
                        s.dec_heat_rollbacks += 1;
                    }
                }
            }
        }
    }

    fn finishDecodeStats(s: *Slab) void {
        s.dec_calls += 1;
        if (s.dec_calls % 1600 == 0) s.saveFreq();
        if (s.dec_calls % 800 == 0) {
            const tot = s.dec_hits + s.dec_misses;
            const hit_pct = if (tot > 0) 100.0 * @as(f64, @floatFromInt(s.dec_hits)) / @as(f64, @floatFromInt(tot)) else 0.0;
            const avg_ms = if (s.dec_calls > 0) @as(f64, @floatFromInt(s.dec_nvme_ns)) / 1e6 / @as(f64, @floatFromInt(s.dec_calls)) else 0.0;
            const gbps = if (s.dec_nvme_ns > 0) @as(f64, @floatFromInt(s.dec_nvme_bytes)) / @as(f64, @floatFromInt(s.dec_nvme_ns)) else 0.0;
            const la_pct = if (s.la_issued > 0) 100.0 * @as(f64, @floatFromInt(s.la_used)) / @as(f64, @floatFromInt(s.la_issued)) else 0.0;
            log.info("expert_slab decode: calls={d} hit={d:.1}% ({d}/{d}) nvme={d:.2} GiB avg={d:.2}ms/layer ({d:.2} GB/s) overlaps={d} pruned={d} la={d}/{d} ({d:.0}%) heat_rb={d}", .{
                s.dec_calls,
                hit_pct,
                s.dec_hits,
                tot,
                @as(f64, @floatFromInt(s.dec_nvme_bytes)) / (1 << 30),
                avg_ms,
                gbps,
                s.dec_split_overlaps,
                s.dec_pruned_misses,
                s.la_used,
                s.la_issued,
                la_pct,
                s.dec_heat_rollbacks,
            });
        }
    }

    // ---- Prefill double-buffered streaming ring (Pool B) ----

    fn prefetchWorker(s: *Slab) void {
        var reqs = s.gpa.alloc(AioCtx.ReadReq, s.num_experts) catch return;
        defer s.gpa.free(reqs);

        while (true) {
            _ = std.c.pthread_mutex_lock(&s.pf_mu);
            while (!s.pf_stop and s.pf_req_layer == none) {
                _ = std.c.pthread_cond_wait(&s.pf_cv, &s.pf_mu);
            }
            if (s.pf_stop) {
                _ = std.c.pthread_mutex_unlock(&s.pf_mu);
                return;
            }
            const L = s.pf_req_layer;
            const half = s.pf_req_half;
            s.pf_req_layer = none;
            s.pf_in_flight_layer = L;
            s.pf_busy = true;
            _ = std.c.pthread_mutex_unlock(&s.pf_mu);

            const t0 = std.Io.Clock.awake.now(s.io).toNanoseconds();
            @memset(s.pf[half].cold_slot, none);
            var n_reqs: usize = 0;
            var next_slot: u32 = 0;
            var failed = false;

            for (0..s.num_experts) |e_us| {
                const e: u32 = @intCast(e_us);
                const key = L * s.num_experts + e;
                if (s.resident[key] != none) continue; // already in Pool A!
                if (next_slot >= s.pool_b_half_slots) {
                    failed = true;
                    break;
                }
                const ent = s.entries[key];
                s.pf[half].cold_slot[e] = next_slot;
                reqs[n_reqs] = .{
                    .file_off = ent.file_off,
                    .io_bytes = ent.io_bytes,
                    .dst_host = s.pool_b[half].hostPtr(next_slot),
                };
                n_reqs += 1;
                next_slot += 1;
            }

            var rd_bytes: u64 = 0;
            if (!failed and n_reqs > 0) {
                rd_bytes = s.pf_aio.readAll(s.fd, reqs[0..n_reqs]) catch blk: {
                    failed = true;
                    break :blk 0;
                };
            }
            const dt: u64 = @intCast(@max(0, std.Io.Clock.awake.now(s.io).toNanoseconds() - t0));

            _ = std.c.pthread_mutex_lock(&s.pf_mu);
            s.pf[half].layer = L;
            s.pf[half].ready = !failed;
            s.pf[half].failed = failed;
            s.pf[half].nvme_bytes = rd_bytes;
            s.pf[half].nvme_ns = dt;
            s.pf_in_flight_layer = none;
            s.pf_busy = false;
            _ = std.c.pthread_cond_broadcast(&s.pf_done_cv);
            _ = std.c.pthread_mutex_unlock(&s.pf_mu);
        }
    }

    fn kickPrefetch(s: *Slab, L: u32, half: u1) !void {
        // Wait for any previous prefetch to finish before mutating Pool B[half]
        _ = std.c.pthread_mutex_lock(&s.pf_mu);
        while (s.pf_busy or s.pf_req_layer != none) {
            _ = std.c.pthread_cond_wait(&s.pf_done_cv, &s.pf_mu);
        }
        _ = std.c.pthread_mutex_unlock(&s.pf_mu);

        // Synchronize previous GPU read of Pool B[half] on the MAIN thread (valid CUDA context)
        if (s.pf[half].ev_recorded) {
            if (s.pf[half].ev_gpu_done) |ev| try ev.synchronize();
            s.pf[half].ev_recorded = false;
        }

        _ = std.c.pthread_mutex_lock(&s.pf_mu);
        s.pf[half].ready = false;
        s.pf[half].failed = false;
        s.pf_loaded_gm_layer[half] = none;
        s.pf_req_layer = L;
        s.pf_req_half = half;
        _ = std.c.pthread_cond_signal(&s.pf_cv);
        _ = std.c.pthread_mutex_unlock(&s.pf_mu);
    }

    /// Prefill hook (called from gm_ticket):
    /// - In layer-major mode (`pf_force_dense`), segments 1..M-1 reuse Pool B[L&1] with zero NVMe/pointer-table work.
    /// - For short/medium single segments (`pf_rows <= sparse_prefill_max_rows`), reads ONLY the picked cold experts.
    /// - For long prompts (`pf_rows > sparse_prefill_max_rows`), uses the double-buffered Pool B L+1 background AIO ring.
    pub fn ensurePrefillLayer(s: *Slab, r: *run.Runner, L: u32, next_L: ?u32, pf_pick_dev: u64, pf_pick_count: usize, pf_rows: usize) !void {
        s.drainLookahead();
        if (L >= s.num_layers) return;
        const half: u1 = @intCast(L & 1);
        const Et: usize = s.num_experts;

        // Layer-major fast reuse: Pool B[half] and s.L{L}.gm.{tg,tu,td} already hold layer L for segments 1..M-1!
        if (s.pf_force_dense and s.pf_loaded_gm_layer[half] == L and s.pf[half].layer == L and s.pf[half].ready and !s.pf[half].failed) {
            s.pf_reuses += 1;
            return;
        }

        // Fast sparse path for short/medium prompts (e.g. chat prompts, incremental agent turns <= 1024 tokens)
        if (!s.pf_force_dense and pf_rows <= sparse_prefill_max_rows and pf_pick_dev != 0 and pf_pick_count > 0 and pf_pick_count <= s.pf_pick_host.len) {
            const t0 = std.Io.Clock.awake.now(s.io).toNanoseconds();
            // Ensure any previous background prefetcher using Pool B has finished and GPU finished reading Pool B[half]
            _ = std.c.pthread_mutex_lock(&s.pf_mu);
            while (s.pf_busy or s.pf_req_layer != none) _ = std.c.pthread_cond_wait(&s.pf_done_cv, &s.pf_mu);
            s.pf[half].ready = false;
            s.pf[half].layer = none;
            s.pf_loaded_gm_layer[half] = none;
            _ = std.c.pthread_mutex_unlock(&s.pf_mu);

            try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(s.pf_pick_host.ptr, pf_pick_dev, pf_pick_count * @sizeOf(i32), r.stream.handle), "slab.pf_pick_dtoh");
            try r.stream.synchronize();
            s.pf[half].ev_recorded = false; // stream is now synchronized, GPU is 100% done with Pool B[half]

            @memset(s.seen_bits, 0);
            @memset(s.pf[half].cold_slot, none);
            var n_reqs: usize = 0;
            var next_slot: u32 = 0;
            var overflow = false;

            for (s.pf_pick_host[0..pf_pick_count]) |raw_id| {
                if (raw_id < 0) continue;
                const e: u32 = @intCast(raw_id);
                if (e >= s.num_experts) continue;
                const word = e >> 6;
                const bit = @as(u64, 1) << @intCast(e & 63);
                if ((s.seen_bits[word] & bit) != 0) continue;
                s.seen_bits[word] |= bit;

                const key = L * s.num_experts + e;
                if (s.global_freq[key] < std.math.maxInt(u16)) s.global_freq[key] += 1;
                if (s.resident[key] != none) {
                    s.pf_hits += 1;
                } else {
                    s.pf_misses += 1;
                    if (next_slot >= s.pool_b_half_slots) {
                        overflow = true;
                        break;
                    }
                    const ent = s.entries[key];
                    s.pf[half].cold_slot[e] = next_slot;
                    s.reqs_buf[n_reqs] = .{
                        .file_off = ent.file_off,
                        .io_bytes = ent.io_bytes,
                        .dst_host = s.pool_b[half].hostPtr(next_slot),
                    };
                    n_reqs += 1;
                    next_slot += 1;
                }
            }
            if (overflow) return error.PrefillSlabOverflow;
            if (n_reqs > 0) {
                // Sort by file_off for optimal NVMe read ordering
                std.mem.sort(AioCtx.ReadReq, s.reqs_buf[0..n_reqs], {}, struct {
                    fn lt(_: void, a: AioCtx.ReadReq, b: AioCtx.ReadReq) bool {
                        return a.file_off < b.file_off;
                    }
                }.lt);
                _ = try s.dec_aio.readAll(s.fd, s.reqs_buf[0..n_reqs]);
            }
            s.pf_wait_ns += @intCast(@max(0, std.Io.Clock.awake.now(s.io).toNanoseconds() - t0));

            const fallback = s.pool_a.devPtr(0);
            const tg = s.tp_shadow[0..Et];
            const tu = s.tp_shadow[Et .. 2 * Et];
            const td = s.tp_shadow[2 * Et .. 3 * Et];
            for (0..Et) |e| {
                const key = L * s.num_experts + @as(u32, @intCast(e));
                const ent = s.entries[key];
                const res_sl = s.resident[key];
                const cold_sl = s.pf[half].cold_slot[e];
                const base = if (res_sl != none) s.pool_a.devPtr(res_sl) else if (cold_sl != none) s.pool_b[half].devPtr(cold_sl) else fallback;
                tg[e] = base + ent.w1_off;
                tu[e] = base + ent.w3_off;
                td[e] = base + ent.w2_off;
            }
            var nb: [64]u8 = undefined;
            const bytes = Et * @sizeOf(u64);
            if (r.addressOf(try std.fmt.bufPrint(&nb, "s.L{d}.gm.tg", .{L}))) |dst|
                try r.d.check(r.d.api.cuMemcpyHtoDAsync_v2(dst, tg.ptr, bytes, r.stream.handle), "slab.gm_tg");
            if (r.addressOf(try std.fmt.bufPrint(&nb, "s.L{d}.gm.tu", .{L}))) |dst|
                try r.d.check(r.d.api.cuMemcpyHtoDAsync_v2(dst, tu.ptr, bytes, r.stream.handle), "slab.gm_tu");
            if (r.addressOf(try std.fmt.bufPrint(&nb, "s.L{d}.gm.td", .{L}))) |dst|
                try r.d.check(r.d.api.cuMemcpyHtoDAsync_v2(dst, td.ptr, bytes, r.stream.handle), "slab.gm_td");

            s.pf_layers += 1;
            if (s.pf_layers % s.num_layers == 0) {
                const tot = s.pf_hits + s.pf_misses;
                const hit_pct = if (tot > 0) 100.0 * @as(f64, @floatFromInt(s.pf_hits)) / @as(f64, @floatFromInt(tot)) else 0.0;
                log.info("expert_slab prefill (sparse {d} rows): {d} layers, hit={d:.1}% ({d}/{d}), wait={d:.2}s total", .{
                    pf_rows,
                    s.pf_layers,
                    hit_pct,
                    s.pf_hits,
                    tot,
                    @as(f64, @floatFromInt(s.pf_wait_ns)) / 1e9,
                });
            }
            return;
        }

        // Dense path (pf_rows > sparse_prefill_max_rows): double-buffered L+1 background AIO ring
        const t0 = std.Io.Clock.awake.now(s.io).toNanoseconds();
        _ = std.c.pthread_mutex_lock(&s.pf_mu);
        // 1. Wait for any prefetch of a DIFFERENT layer to drain
        while ((s.pf_busy and s.pf_in_flight_layer != L) or (s.pf_req_layer != none and s.pf_req_layer != L)) {
            _ = std.c.pthread_cond_wait(&s.pf_done_cv, &s.pf_mu);
        }
        const need_kick = !(s.pf[half].layer == L and s.pf[half].ready) and !(s.pf_busy and s.pf_in_flight_layer == L) and (s.pf_req_layer != L);
        _ = std.c.pthread_mutex_unlock(&s.pf_mu);

        if (need_kick) {
            try s.kickPrefetch(L, half);
        }

        // 2. L is guaranteed ready, in-flight, or queued; wait until completion
        _ = std.c.pthread_mutex_lock(&s.pf_mu);
        while ((s.pf_busy and s.pf_in_flight_layer == L) or (s.pf_req_layer == L)) {
            _ = std.c.pthread_cond_wait(&s.pf_done_cv, &s.pf_mu);
        }
        const ok = (s.pf[half].layer == L) and s.pf[half].ready and !s.pf[half].failed;
        _ = std.c.pthread_mutex_unlock(&s.pf_mu);
        if (!ok) return error.PrefillSlabReadFailed;
        s.pf_wait_ns += @intCast(@max(0, std.Io.Clock.awake.now(s.io).toNanoseconds() - t0));

        // Build and upload s.L{L}.gm.{tg,tu,td} (9 KiB HtoDAsync)
        const tg = s.tp_shadow[0..Et];
        const tu = s.tp_shadow[Et .. 2 * Et];
        const td = s.tp_shadow[2 * Et .. 3 * Et];
        for (0..Et) |e| {
            const key = L * s.num_experts + @as(u32, @intCast(e));
            const ent = s.entries[key];
            const res_sl = s.resident[key];
            const base = if (res_sl != none) blk: {
                s.pf_hits += 1;
                break :blk s.pool_a.devPtr(res_sl);
            } else blk: {
                s.pf_misses += 1;
                break :blk s.pool_b[half].devPtr(s.pf[half].cold_slot[e]);
            };
            tg[e] = base + ent.w1_off;
            tu[e] = base + ent.w3_off;
            td[e] = base + ent.w2_off;
        }
        var nb: [64]u8 = undefined;
        const bytes = Et * @sizeOf(u64);
        if (r.addressOf(try std.fmt.bufPrint(&nb, "s.L{d}.gm.tg", .{L}))) |dst|
            try r.d.check(r.d.api.cuMemcpyHtoDAsync_v2(dst, tg.ptr, bytes, r.stream.handle), "slab.gm_tg");
        if (r.addressOf(try std.fmt.bufPrint(&nb, "s.L{d}.gm.tu", .{L}))) |dst|
            try r.d.check(r.d.api.cuMemcpyHtoDAsync_v2(dst, tu.ptr, bytes, r.stream.handle), "slab.gm_tu");
        if (r.addressOf(try std.fmt.bufPrint(&nb, "s.L{d}.gm.td", .{L}))) |dst|
            try r.d.check(r.d.api.cuMemcpyHtoDAsync_v2(dst, td.ptr, bytes, r.stream.handle), "slab.gm_td");
        s.pf_loaded_gm_layer[half] = L;

        // Immediately kick background prefetch for next_L into the OTHER Pool B half while GPU runs layer L!
        if (next_L) |nl| {
            if (nl < s.num_layers) {
                try s.kickPrefetch(nl, @intCast(nl & 1));
            }
        }

        s.pf_layers += 1;
        if (s.pf_layers % s.num_layers == 0 or (s.pf_force_dense and L == 19)) {
            const tot = s.pf_hits + s.pf_misses;
            const hit_pct = if (tot > 0) 100.0 * @as(f64, @floatFromInt(s.pf_hits)) / @as(f64, @floatFromInt(tot)) else 0.0;
            log.info("expert_slab prefill (dense {d} rows, lm_reuses={d}): {d} layers, hit={d:.1}%, wait={d:.2}s total", .{
                pf_rows,
                s.pf_reuses,
                s.pf_layers,
                hit_pct,
                @as(f64, @floatFromInt(s.pf_wait_ns)) / 1e9,
            });
        }
    }

    /// Record completion event for layer `L`'s MoE so Pool B[L&1] is safely reusable by layer L+2.
    pub fn markPrefillLayerDone(s: *Slab, r: *run.Runner, L: u32) !void {
        if (L >= s.num_layers) return;
        const half: u1 = @intCast(L & 1);
        if (s.pf[half].ev_gpu_done) |ev| {
            try ev.record(r.stream);
            s.pf[half].ev_recorded = true;
        }
    }
};
