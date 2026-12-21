//! Shared NVMe expert-slab primitives for the EXL3 cache (expert_slab.zig) and the TFQ6 cache (tfq6_slab.zig):
//! - `AioCtx`: Linux native O_DIRECT AIO in 512 KiB sub-IOCBs (refused by name off Linux, so host tests build anywhere).
//! - `SlotPool`: fixed-stride slots in DEVICEMAP pinned RAM (Pool A) or discrete VRAM (Pool V); `ByteSlab`: a byte-bump
//!   DEVICEMAP region (Pool B prefill staging, VRAM move staging).
//! - `SizeClassPlan`: 1 or 2 compact slot size classes, per-pool slot counts, `min_per_layer` and Pool B's worst case.
//! - `Residency`: per-expert location (Pool V / Pool A, class, slot), LFU-Clock victims, Pool A <-> Pool V promotion.
//! - The 4 KiB-aligned per-expert pack (`<base>.nvme` + `<base>.idx`) and the persisted `<base>.freq` LFU table.
//! The plan and the residency are pure host code; slab_core_test.zig runs every invariant without a GPU.

const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const environment = @import("sys").environment;

const log = std.log.scoped(.dsv41_slab);
const is_linux = builtin.os.tag == .linux;

pub const page_size: usize = 4096;
pub const none: u32 = std.math.maxInt(u32);
pub const none64: u64 = std.math.maxInt(u64);
const sub_io_bytes: usize = 512 << 10; // 512 KiB sub-IOCBs saturate NVMe queues even on 1-2 decode misses
const aio_depth: u32 = 512;
const chunk_target_bytes: usize = 2 << 30; // 2 GiB mmap + cuMemHostRegister (or cuMemAlloc) chunks
const cu_memhostregister_devicemap: c_uint = 0x02;
/// A slot hit or admitted within the last `pin_window` layer calls (two forward passes) is never a victim.
pub const pin_window: u64 = 80;
/// A Pool A hit replaces a Pool V resident only when its LFU count leads by this much (hysteresis).
pub const promote_margin: u16 = 6;
/// The LFU count a fresh NVMe admission starts at (survives the first clock sweeps).
pub const admit_freq: u16 = 3;
pub const fd_t = i32;

pub fn memBarrier() void {
    var v: u32 = 0;
    _ = @atomicRmw(u32, &v, .Xchg, 1, .seq_cst);
}

pub fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn dupeZ(gpa: std.mem.Allocator, text: []const u8) ![:0]u8 {
    const z = try gpa.allocSentinel(u8, text.len, 0);
    @memcpy(z, text);
    return z;
}

pub fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

/// `g` GiB in bytes: 0 for NaN or <= 0, saturating at u64 max (no @intFromFloat overflow for any input).
pub fn gibBytes(g: f64) u64 {
    if (!(g > 0)) return 0;
    const b = g * (1 << 30);
    if (!(b < 0x1p64)) return std.math.maxInt(u64);
    return @intFromFloat(b);
}

// ---- Settings (registered in platform/environment_deepseek.zig) ----

/// TF_DSV41_EXPERT_CACHE_GIB: Pool A + Pool B's RAM budget; null (unset, blank, or not positive) keeps the full-VRAM path.
pub fn cacheGibEnv() !?f64 {
    const raw = environment.rawText("TF_DSV41_EXPERT_CACHE_GIB") orelse return null;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    const v = try std.fmt.parseFloat(f64, trimmed);
    if (!std.math.isFinite(v) or v <= 0) return null;
    return v;
}

/// TF_DSV41_VRAM_CACHE_GIB: Pool V's requested budget in discrete VRAM; null (unset or 0) = off.
pub fn vramCacheGibEnv() !?f64 {
    const v = try environment.read(f64, "TF_DSV41_VRAM_CACHE_GIB", 0.0);
    return if (v > 0) v else null;
}

/// TF_DSV41_VRAM_RESERVE_GIB: free VRAM Pool V never takes (KV cache, buffer plan); default 6.
pub fn vramReserveGibEnv() !f64 {
    return environment.read(f64, "TF_DSV41_VRAM_RESERVE_GIB", 6.0);
}

/// TF_DSV41_EXPERT_PACK when set, else `<model_dir>/<default_sub>`; caller owns the result.
pub fn packDirEnv(a: std.mem.Allocator, model_dir: []const u8, default_sub: []const u8) ![]u8 {
    if (environment.rawText("TF_DSV41_EXPERT_PACK")) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len > 0) return try a.dupe(u8, trimmed);
    }
    return std.fs.path.join(a, &.{ model_dir, default_sub });
}

/// Pool V's budget: the request, clamped so `reserve` bytes of free VRAM always stay free.
pub fn clampVramBudget(req_bytes: u64, free_bytes: u64, reserve_bytes: u64) u64 {
    return @min(req_bytes, free_bytes -| reserve_bytes);
}

/// `clampVramBudget` over cuMemGetInfo's free bytes now; 0 when the request is off.
pub fn effectiveVramBudget(d: *const cuda.Driver, req_gib: f64, reserve_gib: f64) !u64 {
    const req = gibBytes(req_gib);
    if (req == 0) return 0;
    var free: usize = 0;
    var total: usize = 0;
    try d.check(d.api.cuMemGetInfo_v2(&free, &total), "cuMemGetInfo(slab vram)");
    return clampVramBudget(req, free, gibBytes(reserve_gib));
}

// ---- Linux native AIO (linux/aio_abi.h, little-endian) ----

pub const Iocb = extern struct {
    data: u64 = 0,
    key: u32 = 0,
    rw_flags: u32 = 0,
    lio_opcode: u16 = 0, // IOCB_CMD_PREAD
    reqprio: i16 = 0,
    fildes: u32 = 0,
    buf: u64 = 0,
    nbytes: u64 = 0,
    offset: i64 = 0,
    reserved2: u64 = 0,
    flags: u32 = 0,
    resfd: u32 = 0,
};

pub const IoEvent = extern struct { data: u64, obj: u64, res: i64, res2: i64 };

pub const e_intr: isize = 4;
pub const e_again: isize = 11;
/// io_submit refusals (EAGAIN) tolerated while none of our reads is in flight to wait on.
const submit_retries: u32 = 1000;

fn ioSetup(n: u32, ctx: *usize) isize {
    if (comptime is_linux) return @bitCast(std.os.linux.syscall2(.io_setup, n, @intFromPtr(ctx))) else unreachable;
}
/// io_destroy(2): cancels the context's queued reads and blocks until any it cannot cancel has completed.
fn ioDestroy(ctx: usize) isize {
    if (comptime is_linux) return @bitCast(std.os.linux.syscall1(.io_destroy, ctx)) else unreachable;
}
fn ioSubmit(ctx: usize, n: usize, cbs: [*]*Iocb) isize {
    if (comptime is_linux) return @bitCast(std.os.linux.syscall3(.io_submit, ctx, n, @intFromPtr(cbs))) else unreachable;
}
fn ioGetevents(ctx: usize, min: usize, n: usize, ev: [*]IoEvent) isize {
    if (comptime is_linux) return @bitCast(std.os.linux.syscall5(.io_getevents, ctx, min, n, @intFromPtr(ev), 0)) else unreachable;
}

pub const AioCtx = struct {
    ctx: usize = 0,
    sys: *const Sys = &native,
    /// Reads were still in flight when reaping kept failing: their DMA may land at any time, so this context
    /// never reads again (`error.AioContextPoisoned`) and their targets are never reused (`Residency.failReads`).
    /// Atomic: the slab threads (decode, look-ahead, prefetch) read one another's contexts.
    poisoned: std.atomic.Value(bool) = .init(false),
    iocbs: []Iocb,
    ptrs: []*Iocb,
    events: []IoEvent,

    /// The syscalls a context runs through (the kernel's, or a test's); `destroy` tears down its ring in `deinit`.
    pub const Sys = struct {
        submit: *const fn (ctx: usize, n: usize, cbs: [*]*Iocb) isize,
        getevents: *const fn (ctx: usize, min: usize, n: usize, ev: [*]IoEvent) isize,
        destroy: ?*const fn (ctx: usize) isize = null,
    };
    const native: Sys = .{ .submit = ioSubmit, .getevents = ioGetevents, .destroy = ioDestroy };

    pub const ReadReq = struct { file_off: u64, io_bytes: u32, dst_host: [*]u8 };
    pub const Error = error{ AioSubmitFailed, AioReadFailed, AioShortRead, AioContextPoisoned };

    pub const AsyncState = struct {
        fd: fd_t,
        reqs: []const ReadReq,
        req_idx: usize = 0,
        req_off: usize = 0,
        /// Built in `ptrs[0..pending]`, not yet submitted.
        pending: usize = 0,
        /// Submitted and not yet reaped: the only reads `io_getevents` may wait for.
        in_flight: usize = 0,
        next_slot: usize = 0,
        total_bytes: u64 = 0,
        short: bool = false,
    };

    pub fn init(gpa: std.mem.Allocator) !AioCtx {
        if (comptime !is_linux) return error.AioUnavailable;
        var ctx: usize = 0;
        if (ioSetup(aio_depth, &ctx) < 0) return error.AioUnavailable;
        errdefer _ = ioDestroy(ctx); // nothing submitted yet
        var a = try initWith(gpa, &native);
        a.ctx = ctx;
        return a;
    }

    /// The buffers over `sys` without a kernel context (tests drive the state machine with fake syscalls).
    pub fn initWith(gpa: std.mem.Allocator, sys: *const Sys) !AioCtx {
        const iocbs = try gpa.alloc(Iocb, aio_depth);
        errdefer gpa.free(iocbs);
        const ptrs = try gpa.alloc(*Iocb, aio_depth);
        errdefer gpa.free(ptrs);
        return .{ .sys = sys, .iocbs = iocbs, .ptrs = ptrs, .events = try gpa.alloc(IoEvent, aio_depth) };
    }

    /// Frees the buffers and destroys the kernel ring, a poisoned one too: io_destroy cancels its stuck reads and
    /// waits for any it cannot cancel, so afterwards none can land. Returns whether the reads' targets (the pinned
    /// pools) may be freed: false only when a poisoned context's io_destroy failed (its reads may still land; the
    /// caller keeps those pools mapped and logs it).
    pub fn deinit(a: *AioCtx, gpa: std.mem.Allocator) bool {
        const was_poisoned = a.isPoisoned();
        var destroyed_ok = true;
        if (a.sys.destroy) |destroy| {
            if (was_poisoned) log.warn("slab aio: destroying a poisoned AIO context (waits for its in-flight reads)", .{});
            var rc = destroy(a.ctx);
            while (rc == -e_intr) rc = destroy(a.ctx);
            if (rc < 0) {
                destroyed_ok = false;
                log.warn("slab aio: io_destroy failed ({d}){s}", .{ rc, if (was_poisoned) "; its reads may still land" else "" });
            }
        }
        gpa.free(a.iocbs);
        gpa.free(a.ptrs);
        gpa.free(a.events);
        a.* = undefined;
        return !was_poisoned or destroyed_ok;
    }

    pub fn isPoisoned(a: *const AioCtx) bool {
        return a.poisoned.load(.acquire);
    }

    /// Non-blocking start: queues sub-IOCBs until the ring is full so the GPU can run Pool A/V hits during the DMA.
    /// On error nothing of it is still in flight.
    pub fn startAsync(a: *AioCtx, fd: fd_t, reqs: []const ReadReq) Error!AsyncState {
        if (a.isPoisoned()) return error.AioContextPoisoned;
        var st: AsyncState = .{ .fd = fd, .reqs = reqs };
        a.pump(&st, false) catch |err| return a.fail(&st, err);
        return st;
    }

    /// Queues what `startAsync` could not and reaps every completion; returns the bytes read. On error (a short read
    /// included) every submitted read has been reaped (no DMA lands in the targets afterwards), or, when reaping
    /// keeps failing, the context is poisoned (error.AioContextPoisoned: the targets must never be reused).
    /// On a poisoned context it refuses at once (a retry never submits the rest nor takes stale completions).
    pub fn finishAsync(a: *AioCtx, st: *AsyncState) Error!u64 {
        if (a.isPoisoned()) return error.AioContextPoisoned;
        a.pump(st, true) catch |err| return a.fail(st, err);
        while (st.in_flight > 0) a.reap(st, st.in_flight) catch |err| return a.fail(st, err);
        if (st.short) return error.AioShortRead;
        return st.total_bytes;
    }

    /// Every read in `reqs`, blocking.
    pub fn readAll(a: *AioCtx, fd: fd_t, reqs: []const ReadReq) Error!u64 {
        var st = try a.startAsync(fd, reqs);
        return a.finishAsync(&st);
    }

    /// `err` after reaping what is in flight; error.AioContextPoisoned (the context marked) when that fails. A
    /// failed reap (AioReadFailed) is itself the first of the 16 hard failures `drain` allows.
    fn fail(a: *AioCtx, st: *AsyncState, err: Error) Error {
        a.drain(st, @intFromBool(err == error.AioReadFailed));
        if (st.in_flight == 0) return err;
        a.poisoned.store(true, .release);
        return error.AioContextPoisoned;
    }

    fn pump(a: *AioCtx, st: *AsyncState, block: bool) Error!void {
        while (st.req_idx < st.reqs.len) {
            if (st.pending + st.in_flight == aio_depth) {
                if (st.pending > 0) {
                    try a.flush(st);
                    continue;
                }
                if (!block) break;
                try a.reap(st, 1); // in_flight == aio_depth > 0
                continue;
            }
            const req = st.reqs[st.req_idx];
            const chunk = @min(sub_io_bytes, req.io_bytes - st.req_off);
            const idx = st.next_slot % aio_depth; // the kernel copies an iocb at submit: reuse needs no completion
            a.iocbs[idx] = .{
                .data = @intCast(chunk),
                .fildes = @intCast(st.fd),
                .buf = @intFromPtr(req.dst_host + st.req_off),
                .nbytes = chunk,
                .offset = @intCast(req.file_off + st.req_off),
            };
            a.ptrs[st.pending] = &a.iocbs[idx];
            st.pending += 1;
            st.next_slot += 1;
            st.total_bytes += chunk;
            st.req_off += chunk;
            if (st.req_off >= req.io_bytes) {
                st.req_idx += 1;
                st.req_off = 0;
            }
            if (st.pending >= 64) try a.flush(st);
        }
        if (st.pending > 0) try a.flush(st);
    }

    /// Submits `ptrs[0..pending]`. A full ring (EAGAIN) waits on one of our own completions; with none in flight
    /// there is nothing to wait on, so it retries a bounded number of times and then fails (never a blocking
    /// io_getevents for reads that were never submitted).
    fn flush(a: *AioCtx, st: *AsyncState) Error!void {
        var sent: usize = 0;
        var stalls: u32 = 0;
        while (sent < st.pending) {
            const r = a.sys.submit(a.ctx, st.pending - sent, a.ptrs.ptr + sent);
            if (r > 0) {
                sent += @intCast(r);
                st.in_flight += @intCast(r);
                stalls = 0;
                continue;
            }
            if (r != 0 and r != -e_again and r != -e_intr) return error.AioSubmitFailed;
            if (st.in_flight > 0) {
                try a.reap(st, 1);
                continue;
            }
            stalls += 1;
            if (stalls > submit_retries) return error.AioSubmitFailed;
            std.Thread.yield() catch {};
        }
        st.pending = 0;
    }

    /// At least `min` (<= in_flight) completions; a short or failed one marks the state, the rest still count.
    fn reap(a: *AioCtx, st: *AsyncState, min: usize) Error!void {
        std.debug.assert(min <= st.in_flight);
        const g = a.sys.getevents(a.ctx, min, @min(st.in_flight, aio_depth), a.events.ptr);
        if (g == -e_intr) return;
        if (g < 0) return error.AioReadFailed;
        const n: usize = @intCast(g);
        for (a.events[0..n]) |ev| {
            if (ev.res != @as(i64, @intCast(ev.data))) st.short = true;
        }
        st.in_flight -= n;
    }

    /// After an error: reaps whatever is still in flight so no read lands in a target the caller reuses. 16 hard
    /// reap failures in a row, counting the `failures` that led here, give up: `fail` then poisons the context.
    fn drain(a: *AioCtx, st: *AsyncState, failures_so_far: u32) void {
        var failures: u32 = failures_so_far;
        while (st.in_flight > 0 and failures < 16) {
            const before = st.in_flight;
            a.reap(st, st.in_flight) catch {
                failures += 1;
                continue;
            };
            if (st.in_flight < before) failures = 0; // progress: the run of failures is broken
        }
        if (st.in_flight > 0) log.warn("slab aio: {d} reads still in flight after an error; the context is poisoned", .{st.in_flight});
    }
};

pub fn closeFd(fd: fd_t) void {
    if (comptime is_linux) _ = std.os.linux.close(fd) else _ = std.c.close(fd);
}

/// `path` opened read-only (O_DIRECT on Linux, for the AIO reads) and its size, measured on that same descriptor.
fn openData(gpa: std.mem.Allocator, path: []const u8) !struct { fd: fd_t, size: u64 } {
    const path_z = try dupeZ(gpa, path);
    defer gpa.free(path_z);
    if (comptime is_linux) {
        const linux = std.os.linux;
        const rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .DIRECT = true }, 0);
        if (linux.errno(rc) != .SUCCESS) return error.OpenDirectFailed;
        const fd: fd_t = @intCast(rc);
        errdefer closeFd(fd);
        const end = linux.lseek(fd, 0, linux.SEEK.END);
        if (linux.errno(end) != .SUCCESS) return error.OpenDirectFailed;
        return .{ .fd = fd, .size = end };
    }
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.OpenDirectFailed;
    errdefer closeFd(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end < 0) return error.OpenDirectFailed;
    return .{ .fd = fd, .size = @intCast(end) };
}

// ---- Pinned RAM and VRAM pools ----

pub const Kind = enum(u1) { ram = 0, vram = 1 };

/// `host` is an mmap result, so it carries the OS page alignment (16 KiB on macOS hosts, 4 KiB on Linux).
const Chunk = struct { host: ?[]align(std.heap.page_size_min) u8, dev: u64, slots: u32 };

/// `bytes` of anonymous memory registered DEVICEMAP: the CPU and the GPU address the same pages.
fn mapPinned(d: *const cuda.Driver, bytes: usize) !Chunk {
    const mem = try std.posix.mmap(null, bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    errdefer std.posix.munmap(mem);
    try d.check(d.api.cuMemHostRegister_v2(mem.ptr, bytes, cu_memhostregister_devicemap), "cuMemHostRegister(slab)");
    errdefer _ = d.api.cuMemHostUnregister(mem.ptr);
    var dev: cuda.abi.DevicePtr = 0;
    try d.check(d.api.cuMemHostGetDevicePointer_v2(&dev, mem.ptr, 0), "cuMemHostGetDevicePointer(slab)");
    return .{ .host = mem, .dev = dev, .slots = 0 };
}

fn freeChunk(d: *const cuda.Driver, ch: Chunk) void {
    if (ch.host) |h| {
        _ = d.api.cuMemHostUnregister(h.ptr);
        std.posix.munmap(h);
    } else if (ch.dev != 0) _ = d.api.cuMemFree_v2(ch.dev);
}

/// Fixed-stride expert slots: Pool A (`.ram`, DEVICEMAP pinned RAM) or Pool V (`.vram`, cuMemAlloc'd GDDR).
pub const SlotPool = struct {
    kind: Kind,
    chunks: []Chunk,
    slot_stride: usize,
    slots_per_chunk: u32,
    total_slots: u32,

    pub fn alloc(gpa: std.mem.Allocator, d: *const cuda.Driver, kind: Kind, want_slots: u32, slot_stride: usize) !SlotPool {
        const spc: u32 = if (slot_stride == 0) 1 else @max(1, @as(u32, @intCast(@min(chunk_target_bytes / slot_stride, std.math.maxInt(u32)))));
        const n_chunks: usize = if (want_slots == 0) 0 else (want_slots + spc - 1) / spc;
        const chunks = try gpa.alloc(Chunk, n_chunks);
        var built: usize = 0;
        errdefer {
            for (chunks[0..built]) |ch| freeChunk(d, ch);
            gpa.free(chunks);
        }
        var rem: u32 = want_slots;
        for (chunks) |*ch| {
            const take = @min(rem, spc);
            const len = @as(usize, take) * slot_stride;
            ch.* = switch (kind) {
                .ram => try mapPinned(d, len),
                .vram => blk: {
                    var dev: cuda.abi.DevicePtr = 0;
                    try d.check(d.api.cuMemAlloc_v2(&dev, len), "cuMemAlloc(slab vram)");
                    break :blk .{ .host = null, .dev = dev, .slots = 0 };
                },
            };
            ch.slots = take;
            built += 1;
            rem -= take;
        }
        return .{ .kind = kind, .chunks = chunks, .slot_stride = slot_stride, .slots_per_chunk = spc, .total_slots = want_slots };
    }

    pub fn deinit(p: *SlotPool, gpa: std.mem.Allocator, d: *const cuda.Driver) void {
        for (p.chunks) |ch| freeChunk(d, ch);
        gpa.free(p.chunks);
        p.* = undefined;
    }

    pub fn bytes(p: *const SlotPool) u64 {
        return @as(u64, p.total_slots) * p.slot_stride;
    }

    /// A Pool A slot's CPU address (O_DIRECT AIO target); Pool V has none.
    pub inline fn hostPtr(p: *const SlotPool, slot: u32) [*]u8 {
        return p.chunks[slot / p.slots_per_chunk].host.?.ptr + @as(usize, slot % p.slots_per_chunk) * p.slot_stride;
    }

    pub inline fn devPtr(p: *const SlotPool, slot: u32) u64 {
        return p.chunks[slot / p.slots_per_chunk].dev + @as(u64, slot % p.slots_per_chunk) * p.slot_stride;
    }
};

/// One contiguous DEVICEMAP region handed out in 4 KiB-aligned byte runs (Pool B: no fixed slot size, no fragmentation).
pub const ByteSlab = struct {
    chunk: Chunk,
    len: usize,
    used: usize = 0,

    pub fn alloc(d: *const cuda.Driver, want: u64) !ByteSlab {
        const len: usize = @intCast(std.mem.alignForward(u64, @max(want, page_size), page_size));
        return .{ .chunk = try mapPinned(d, len), .len = len };
    }

    /// The same bump slab in cuMemAlloc'd GDDR, no host side: the VRAM stage (`stageAt`); null under a page.
    pub fn allocVram(d: *const cuda.Driver, want: u64) !?ByteSlab {
        const len = vramStageLen(want);
        if (len == 0) return null;
        var dev: u64 = 0;
        try d.check(d.api.cuMemAlloc_v2(&dev, len), "cuMemAlloc(slab vram stage)");
        return .{ .chunk = .{ .host = null, .dev = dev, .slots = 0 }, .len = len };
    }

    pub fn deinit(b: *ByteSlab, d: *const cuda.Driver) void {
        freeChunk(d, b.chunk);
        b.* = undefined;
    }

    pub fn reset(b: *ByteSlab) void {
        b.used = 0;
    }

    /// The offset of `n` fresh bytes (rounded up to 4 KiB), or null when they do not fit.
    pub fn bump(b: *ByteSlab, n: u64) ?u64 {
        const off = b.used;
        const end = off + std.mem.alignForward(u64, n, page_size);
        if (end > b.len) return null;
        b.used = @intCast(end);
        return off;
    }

    pub inline fn hostPtr(b: *const ByteSlab, off: u64) [*]u8 {
        return b.chunk.host.?.ptr + @as(usize, @intCast(off));
    }

    pub inline fn devPtr(b: *const ByteSlab, off: u64) u64 {
        return b.chunk.dev + off;
    }
};

/// Where one launch reads an expert whose bytes sit at GPU address `base` (`host`: in pinned RAM, Pool A / Pool B,
/// read over PCIe; else GDDR, Pool V): a host expert that still fits the VRAM stage `st` takes its next bytes (`copy`:
/// the caller's cuMemcpyHtoDAsync of `io_bytes`); anything else keeps `base`. Same bytes either way (bit-exact).
/// The VRAM stage's length for a budget of `want` bytes: whole pages, rounded down (never past the budget).
pub fn vramStageLen(want: u64) usize {
    return @intCast(std.mem.alignBackward(u64, want, page_size));
}

pub const Staged = struct { dev: u64, copy: bool };
pub fn stageAt(st: ?*ByteSlab, host: bool, io_bytes: u64, base: u64) Staged {
    const s = st orelse return .{ .dev = base, .copy = false };
    if (!host) return .{ .dev = base, .copy = false };
    const off = s.bump(io_bytes) orelse return .{ .dev = base, .copy = false };
    return .{ .dev = s.devPtr(off), .copy = true };
}

/// Whether any of a decode call's NVMe `misses` is still being read by the look-ahead (`inflight[e] >= 0`): only
/// then must the call wait for it (expert_slab.zig); a layer whose misses it does not hold never stalls on it.
pub fn anyInflight(inflight: []const i8, misses: []const u32) bool {
    for (misses) |e| if (inflight[e] >= 0) return true;
    return false;
}

/// A split decode call's hits re-split for the VRAM stage (expert_slab.zig, TF_DSV41_DEC_VRAM_STAGE): every hit
/// `ram.isRam(e)` marks (Pool A) moves, in order, behind the `n_miss` misses into pass 2; the rest stay pass 1's,
/// compacted in order. `exp_pos[e]`: a pass-1 index (>= 0) or a pass-2 one u as -(u + 2). Returns the moved count.
pub fn movePass2(hits: []u32, n_hit: *usize, misses: []u32, n_miss: usize, exp_pos: []i16, ram: anytype) usize {
    var n_ram: usize = 0;
    var k: usize = 0;
    for (hits[0..n_hit.*]) |e| {
        if (ram.isRam(e)) {
            misses[n_miss + n_ram] = e;
            exp_pos[e] = -@as(i16, @intCast(n_miss + n_ram)) - 2;
            n_ram += 1;
        } else {
            hits[k] = e;
            exp_pos[e] = @intCast(k);
            k += 1;
        }
    }
    n_hit.* = k;
    return n_ram;
}

// ---- Size classes ----

pub const Budget = struct {
    /// Pool V (discrete VRAM) bytes, after `effectiveVramBudget`; 0 on unified memory (GB10) or when off.
    vram_bytes: u64 = 0,
    /// Pool A + `b_halves` Pool B halves, in pinned RAM.
    ram_bytes: u64,
    /// Pool B halves the RAM budget holds (EXL3: a 2-half double buffer; TFQ6: 1).
    b_halves: u32 = 2,
};

/// Slot sizing: one class when every expert reads the same bytes (or two classes save < 10% of the slot bytes),
/// else Class S (`stride[0]`, experts with io_bytes <= `split`) and Class L (`stride[1]` = the largest expert),
/// the threshold chosen over the distinct sizes to waste the fewest slot bytes. Every pool splits its budget by
/// each class's byte share, so both classes keep the same resident fraction.
pub const SizeClassPlan = struct {
    classes: u2 = 1,
    split: u32 = 0,
    stride: [2]u64 = .{ 0, 0 },
    total: [2]u32 = .{ 0, 0 },
    vram_slots: [2]u32 = .{ 0, 0 },
    ram_slots: [2]u32 = .{ 0, 0 },
    /// Every layer keeps at least min(min_per_layer[c], its class-c experts) resident in Pool V + Pool A.
    min_per_layer: [2]u32 = .{ 0, 0 },
    /// The largest set of one layer's non-resident experts under that floor, 4 KiB-aligned, plus one page.
    pool_b_half_bytes: u64 = page_size,
    all_resident: bool = false,

    pub fn classOf(p: *const SizeClassPlan, io_bytes: u32) u1 {
        return @intFromBool(p.classes == 2 and io_bytes > p.split);
    }

    pub fn slots(p: *const SizeClassPlan, kind: Kind) [2]u32 {
        return if (kind == .vram) p.vram_slots else p.ram_slots;
    }

    pub fn poolBytes(p: *const SizeClassPlan, kind: Kind) u64 {
        const s = p.slots(kind);
        return @as(u64, s[0]) * p.stride[0] + @as(u64, s[1]) * p.stride[1];
    }

    pub fn residentSlots(p: *const SizeClassPlan) u64 {
        return @as(u64, p.vram_slots[0]) + p.vram_slots[1] + p.ram_slots[0] + p.ram_slots[1];
    }

    pub fn compute(gpa: std.mem.Allocator, io_bytes: []const u32, num_layers: u32, num_experts: u32, budget: Budget) !SizeClassPlan {
        if (num_layers == 0 or num_experts == 0 or io_bytes.len != @as(usize, num_layers) * num_experts) return error.InvalidSlabGeometry;
        var p: SizeClassPlan = .{};
        try p.chooseClasses(gpa, io_bytes);

        // Per layer and class: the expert count and the prefix sums of its 4 KiB-aligned sizes, largest first.
        const E: usize = num_experts;
        const cells: usize = @as(usize, num_layers) * 2;
        const n = try gpa.alloc(u32, cells);
        defer gpa.free(n);
        @memset(n, 0);
        const pre = try gpa.alloc(u64, cells * (E + 1));
        defer gpa.free(pre);
        @memset(pre, 0);
        const sizes = try gpa.alloc(u64, E);
        defer gpa.free(sizes);
        var maxn: [2]u32 = .{ 0, 0 };
        for (0..num_layers) |L| for (0..2) |c| {
            var k: usize = 0;
            for (io_bytes[L * E ..][0..E]) |io| if (p.classOf(io) == c) {
                sizes[k] = std.mem.alignForward(u64, io, page_size);
                k += 1;
            };
            std.mem.sort(u64, sizes[0..k], {}, std.sort.desc(u64));
            const row = pre[(L * 2 + c) * (E + 1) ..][0 .. E + 1];
            for (sizes[0..k], 0..) |sz, i| row[i + 1] = row[i] + sz;
            n[L * 2 + c] = @intCast(k);
            p.total[c] += @intCast(k);
            maxn[c] = @max(maxn[c], @as(u32, @intCast(k)));
        };

        const total_alloc: u64 = @as(u64, p.total[0]) * p.stride[0] + @as(u64, p.total[1]) * p.stride[1];
        const share = struct {
            fn of(bytes: u64, count: u32, all: u64) u32 {
                return @intCast(@min(@as(u128, count), @as(u128, bytes) * count / all));
            }
        }.of;
        for (0..2) |c| p.vram_slots[c] = share(budget.vram_bytes, p.total[c], total_alloc);

        // Everything not in Pool V fits Pool A: no NVMe misses, Pool B never used.
        const rest: [2]u32 = .{ p.total[0] - p.vram_slots[0], p.total[1] - p.vram_slots[1] };
        if (@as(u64, rest[0]) * p.stride[0] + @as(u64, rest[1]) * p.stride[1] <= budget.ram_bytes) {
            p.ram_slots = rest;
            p.min_per_layer = maxn;
            p.pool_b_half_bytes = page_size;
            p.all_resident = true;
            return p;
        }

        // Largest floor (fraction k/256 of the widest layer, less a skew margin of a quarter up to 24 a layer) whose
        // Pool B halves still leave Pool A, alone, enough slots for every layer's floor plus one whole layer of each
        // class: a decode call pins at most its own layer, and no victim takes another layer below its floor
        // (Residency.pickVictim), so a mandatory admission always finds a slot wherever Pool V's occupants sit.
        var k: u32 = 256;
        while (true) : (k -= 1) {
            var m: [2]u32 = undefined;
            for (0..2) |c| {
                const base: u32 = @intCast(@as(u64, k) * maxn[c] / 256);
                m[c] = base - @min(base / 4, 24);
            }
            var worst: u64 = 0;
            var req: [2]u64 = .{ 0, 0 };
            for (0..num_layers) |L| {
                var cold: u64 = 0;
                for (0..2) |c| {
                    const cnt = n[L * 2 + c];
                    const floor_c = @min(m[c], cnt);
                    req[c] += floor_c;
                    cold += pre[(L * 2 + c) * (E + 1) + (cnt - floor_c)];
                }
                worst = @max(worst, cold);
            }
            const half = worst + page_size;
            const need = std.math.mul(u64, half, budget.b_halves) catch std.math.maxInt(u64);
            if (need <= budget.ram_bytes) {
                const avail = budget.ram_bytes - need;
                var a: [2]u32 = undefined;
                var ok = true;
                for (0..2) |c| {
                    a[c] = @min(rest[c], share(avail, p.total[c], total_alloc));
                    // a[c] == rest[c]: every class-c expert outside Pool V is resident, nothing of it ever misses
                    if (a[c] < @min(rest[c], req[c] + maxn[c])) ok = false;
                }
                if (ok) {
                    p.ram_slots = a;
                    p.min_per_layer = m;
                    p.pool_b_half_bytes = half;
                    return p;
                }
            }
            if (k == 0) return error.SlabBudgetTooSmall;
        }
    }

    fn chooseClasses(p: *SizeClassPlan, gpa: std.mem.Allocator, io_bytes: []const u32) !void {
        const sorted = try gpa.dupe(u32, io_bytes);
        defer gpa.free(sorted);
        std.mem.sort(u32, sorted, {}, std.sort.asc(u32));
        if (sorted[0] == 0) return error.InvalidSlabGeometry;
        const max_io = sorted[sorted.len - 1];
        const stride_max = std.mem.alignForward(u64, max_io, page_size);
        const count: u128 = sorted.len;
        var sum_all: u128 = 0;
        for (sorted) |v| sum_all += v;
        const alloc1: u128 = count * stride_max;
        const waste1 = alloc1 - sum_all;
        var best_waste = waste1;
        var best_split: u32 = max_io;
        var sum_le: u128 = 0;
        for (sorted, 0..) |v, i| {
            sum_le += v;
            if (v == max_io or sorted[i + 1] == v) continue; // only each distinct size's last occurrence
            const le: u128 = i + 1;
            const waste = le * std.mem.alignForward(u64, v, page_size) - sum_le + (count - le) * stride_max - (sum_all - sum_le);
            if (waste < best_waste) {
                best_waste = waste;
                best_split = v;
            }
        }
        if ((waste1 - best_waste) * 10 >= alloc1 and best_split < max_io) {
            p.classes = 2;
            p.split = best_split;
            p.stride = .{ std.mem.alignForward(u64, best_split, page_size), stride_max };
        } else {
            p.classes = 1;
            p.split = max_io;
            p.stride = .{ stride_max, 0 };
        }
    }
};

// ---- Residency: where each expert lives, LFU-Clock victims and promotion ----

/// A resident location packed in a u32: bit 31 Pool V (else Pool A), bit 30 the size class, bits 0..29 the slot.
pub const Loc = u32;
const vram_bit: u32 = 1 << 31;
const class_bit: u32 = 1 << 30;
const slot_mask: u32 = class_bit - 1;

pub fn loc(kind: Kind, class: u1, slot: u32) Loc {
    std.debug.assert(slot < slot_mask);
    return (@as(u32, @backingInt(kind)) << 31) | (@as(u32, class) << 30) | slot;
}
pub fn locKind(l: Loc) Kind {
    return @fromBackingInt(@intCast(@intFromBool(l & vram_bit != 0)));
}
pub fn locClass(l: Loc) u1 {
    return @intFromBool(l & class_bit != 0);
}
pub fn locSlot(l: Loc) u32 {
    return l & slot_mask;
}

pub const SlotMeta = struct {
    key: u32 = none, // L * num_experts + e
    freq: u16 = 0,
    pin_gen: u64 = 0,
};

/// A reserved slot and what it held (restored by `Residency.unreserve` when no read was issued).
pub const Admitted = struct { loc: Loc, old_key: u32, old: SlotMeta = .{} };
pub const Warm = struct { key: u32, loc: Loc };

/// The cache's bookkeeping (no device memory): every resident expert sits in exactly one slot of Pool V or Pool A of
/// its own size class, and `layer_res[L][c]` counts both pools. Cold NVMe admissions only ever evict Pool A; a
/// promotion swaps a Pool A and a Pool V occupant of one class, so every layer's count is unchanged by it.
pub const Residency = struct {
    num_layers: u32,
    num_experts: u32,
    class_of: []u1, // [key]
    resident: []Loc, // [key] -> loc or none
    layer_res: []u32, // [L * 2 + c] residents in Pool V + Pool A
    layer_n: []u32, // [L * 2 + c] experts of class c in layer L
    min_per_layer: [2]u32,
    metas: [2][2][]SlotMeta, // [kind][class][slot]
    hands: [2][2]u32 = .{ .{ 0, 0 }, .{ 0, 0 } },

    pub fn init(gpa: std.mem.Allocator, p: *const SizeClassPlan, io_bytes: []const u32, num_layers: u32, num_experts: u32) !Residency {
        const total: usize = @as(usize, num_layers) * num_experts;
        std.debug.assert(io_bytes.len == total);
        var r: Residency = .{
            .num_layers = num_layers,
            .num_experts = num_experts,
            .class_of = try gpa.alloc(u1, total),
            .resident = undefined,
            .layer_res = undefined,
            .layer_n = undefined,
            .min_per_layer = p.min_per_layer,
            .metas = undefined,
        };
        errdefer gpa.free(r.class_of);
        r.resident = try gpa.alloc(Loc, total);
        errdefer gpa.free(r.resident);
        r.layer_res = try gpa.alloc(u32, @as(usize, num_layers) * 2);
        errdefer gpa.free(r.layer_res);
        r.layer_n = try gpa.alloc(u32, @as(usize, num_layers) * 2);
        errdefer gpa.free(r.layer_n);
        @memset(r.resident, none);
        @memset(r.layer_res, 0);
        @memset(r.layer_n, 0);
        for (io_bytes, 0..) |io, key| {
            const c = p.classOf(io);
            r.class_of[key] = c;
            r.layer_n[(key / num_experts) * 2 + c] += 1;
        }
        var made: usize = 0;
        errdefer for (0..made) |i| gpa.free(r.metas[i / 2][i % 2]);
        for (0..4) |i| {
            const kind: Kind = @fromBackingInt(@intCast(i / 2));
            r.metas[i / 2][i % 2] = try gpa.alloc(SlotMeta, p.slots(kind)[i % 2]);
            @memset(r.metas[i / 2][i % 2], .{});
            made += 1;
        }
        return r;
    }

    pub fn deinit(r: *Residency, gpa: std.mem.Allocator) void {
        for (r.metas) |per| for (per) |m| gpa.free(m);
        gpa.free(r.layer_n);
        gpa.free(r.layer_res);
        gpa.free(r.resident);
        gpa.free(r.class_of);
        r.* = undefined;
    }

    pub inline fn layerOf(r: *const Residency, key: u32) u32 {
        return key / r.num_experts;
    }

    /// The count layer `L` keeps resident in class `c` (its whole class when it has fewer experts than the floor).
    pub fn floor(r: *const Residency, L: u32, c: u1) u32 {
        return @min(r.min_per_layer[c], r.layer_n[@as(usize, L) * 2 + c]);
    }

    pub fn layerRes(r: *const Residency, L: u32, c: u1) u32 {
        return r.layer_res[@as(usize, L) * 2 + c];
    }

    pub fn meta(r: *const Residency, l: Loc) *SlotMeta {
        return &r.metas[@backingInt(locKind(l))][locClass(l)][locSlot(l)];
    }

    /// Periodic LFU aging of every slot in both pools.
    pub fn age(r: *Residency) void {
        for (r.metas) |per| for (per) |ms| for (ms) |*m| {
            m.freq >>= 1;
        };
    }

    /// A hit: pinned for `pin_window` calls, one more LFU count (capped at 64).
    pub fn touch(r: *Residency, l: Loc, cur_gen: u64) void {
        const m = r.meta(l);
        m.pin_gen = cur_gen;
        if (m.freq < 64) m.freq += 1;
    }

    fn pinned(m: SlotMeta, cur_gen: u64) bool {
        return m.pin_gen != 0 and cur_gen -| m.pin_gen < pin_window;
    }

    /// An empty slot `reserve`d within the pin window: a look-ahead read may still be landing in it.
    fn reservedEmpty(m: SlotMeta, cur_gen: u64) bool {
        return m.key == none and pinned(m, cur_gen);
    }

    fn aboveFloor(r: *const Residency, key: u32, c: u1) bool {
        const L = r.layerOf(key);
        return r.layerRes(L, c) > r.floor(L, c);
    }

    /// LFU-Clock victim slot in `kind`'s class `c` for an admission into layer `for_layer`: an empty or least-frequent
    /// slot of a layer above its floor, not pinned within `pin_window` (64-probe clock sweep); then the least frequent
    /// such slot not pinned this call; last (`allow_own_layer`: mandatory admissions only), `for_layer`'s own least
    /// frequent slot not pinned this call (one out, one in: its count unchanged once the read lands). Never a reserved
    /// empty slot, never another layer's slot at its floor. Null when none qualifies (SizeClassPlan sizes Pool A so a
    /// mandatory decode admission never sees null; a speculative one then simply skips).
    pub fn pickVictim(r: *Residency, kind: Kind, c: u1, cur_gen: u64, for_layer: u32, allow_own_layer: bool) ?u32 {
        const ms = r.metas[@backingInt(kind)][c];
        const n: u32 = @intCast(ms.len);
        if (n == 0) return null;
        const hand = &r.hands[@backingInt(kind)][c];
        var best: ?u32 = null;
        var best_freq: u16 = std.math.maxInt(u16);
        var scanned: u32 = 0;
        while (scanned < n) : (scanned += 1) {
            const idx = hand.*;
            hand.* = if (idx + 1 == n) 0 else idx + 1;
            const m = ms[idx];
            if (pinned(m, cur_gen)) continue;
            if (m.key == none) return idx;
            if (!r.aboveFloor(m.key, c)) continue;
            if (m.freq < best_freq) {
                best_freq = m.freq;
                best = idx;
                if (best_freq <= 1) break;
            }
            if (scanned >= @min(n, 64) and best != null) break;
        }
        if (best) |b| return b;
        for ([_]bool{ false, true }) |own_layer| {
            if (own_layer and !allow_own_layer) break;
            best_freq = std.math.maxInt(u16);
            for (ms, 0..) |m, i| {
                if (m.pin_gen == cur_gen or reservedEmpty(m, cur_gen)) continue;
                if (m.key == none) return @intCast(i);
                const ok = if (own_layer) r.layerOf(m.key) == for_layer else r.aboveFloor(m.key, c);
                if (ok and m.freq < best_freq) {
                    best_freq = m.freq;
                    best = @intCast(i);
                }
            }
            if (best) |b| return b;
        }
        return null;
    }

    /// Empties slot `l`; returns the key it held (or none).
    pub fn release(r: *Residency, l: Loc) u32 {
        const m = r.meta(l);
        const old = m.key;
        if (old != none) {
            r.resident[old] = none;
            r.layer_res[@as(usize, r.layerOf(old)) * 2 + locClass(l)] -= 1;
        }
        m.key = none;
        return old;
    }

    pub fn install(r: *Residency, key: u32, l: Loc, freq: u16, pin_gen: u64) void {
        std.debug.assert(r.class_of[key] == locClass(l) and r.resident[key] == none);
        const m = r.meta(l);
        std.debug.assert(m.key == none);
        m.* = .{ .key = key, .freq = freq, .pin_gen = pin_gen };
        r.resident[key] = l;
        r.layer_res[@as(usize, r.layerOf(key)) * 2 + locClass(l)] += 1;
    }

    /// A Pool A slot of `key`'s class (never Pool V) emptied and held for this call, `key` not yet resident: a read
    /// lands there, then `commit` publishes it or `failReads` frees it. The old occupant is evicted either way.
    /// `mandatory` (a decode miss) may take `key`'s own layer's slot at its floor; a speculative read (look-ahead)
    /// never does, so its failure can never leave a layer under its floor.
    pub fn reserve(r: *Residency, key: u32, cur_gen: u64, mandatory: bool) ?Admitted {
        const c = r.class_of[key];
        const slot = r.pickVictim(.ram, c, cur_gen, r.layerOf(key), mandatory) orelse return null;
        const l = loc(.ram, c, slot);
        const was = r.meta(l).*;
        const old = r.release(l);
        r.meta(l).* = .{ .key = none, .freq = 1, .pin_gen = cur_gen };
        return .{ .loc = l, .old_key = old, .old = was };
    }

    /// Undoes `reserve` before any read was issued into the slot: its old occupant (bytes untouched) back in place.
    pub fn unreserve(r: *Residency, g: Admitted) void {
        r.meta(g.loc).* = .{};
        if (g.old_key != none) r.install(g.old_key, g.loc, g.old.freq, g.old.pin_gen) else r.meta(g.loc).* = g.old;
    }

    /// `reserve` for each of `keys` into `out`, all or nothing: on a refusal every reservation made is undone (the
    /// evicted experts restored: no read was issued) and false returned.
    pub fn reserveAll(r: *Residency, keys: []const u32, cur_gen: u64, out: []Admitted) bool {
        for (keys, 0..) |key, i| out[i] = r.reserve(key, cur_gen, true) orelse {
            var j = i;
            while (j > 0) {
                j -= 1;
                r.unreserve(out[j]);
            }
            return false;
        };
        return true;
    }

    /// Publishes `key` in its reserved slot `l` once its bytes are there (a cold miss starts at `freq`).
    pub fn commit(r: *Residency, key: u32, l: Loc, freq: u16, cur_gen: u64) void {
        r.install(key, l, freq, cur_gen);
    }

    /// Frees reserved slot `l` after its read failed: empty and unpinned, nothing published. The evicted occupant is
    /// gone (its bytes may be overwritten). Only a mandatory admission's last-resort own-layer victim lowers a count,
    /// so that layer can sit under its floor afterwards; its prefill then stops at Pool B's bound (an error).
    pub fn cancel(r: *Residency, l: Loc) void {
        std.debug.assert(r.meta(l).key == none);
        r.meta(l).* = .{};
    }

    /// After a read into reserved slot `l` failed: the slot freed (`cancel`), or, when the read's AIO context is
    /// `poisoned` (the read may still land), quarantined: held empty and pinned forever, never a victim again.
    pub fn failRead(r: *Residency, l: Loc, poisoned: bool) void {
        if (poisoned) r.meta(l).* = .{ .key = none, .pin_gen = std.math.maxInt(u64) } else r.cancel(l);
    }

    /// The Pool V slot a Pool A resident at `a` may take: an empty one, else the least frequent unpinned one when
    /// `a`'s count leads it by `promote_margin`. Null otherwise (or when its class has no Pool V).
    pub fn promotionTarget(r: *Residency, a: Loc, cur_gen: u64) ?Loc {
        std.debug.assert(locKind(a) == .ram);
        const c = locClass(a);
        const ms = r.metas[@backingInt(Kind.vram)][c];
        const n: u32 = @intCast(ms.len);
        if (n == 0) return null;
        const hand = &r.hands[@backingInt(Kind.vram)][c];
        var best: ?u32 = null;
        var best_freq: u16 = std.math.maxInt(u16);
        var scanned: u32 = 0;
        while (scanned < @min(n, 64)) : (scanned += 1) {
            const idx = hand.*;
            hand.* = if (idx + 1 == n) 0 else idx + 1;
            const m = ms[idx];
            if (pinned(m, cur_gen)) continue;
            if (m.key == none) return loc(.vram, c, idx);
            if (m.freq < best_freq) {
                best_freq = m.freq;
                best = idx;
            }
        }
        const v = best orelse return null;
        if (@as(u32, r.meta(a).freq) < @as(u32, best_freq) + promote_margin) return null;
        return loc(.vram, c, v);
    }

    /// Exchanges the occupants of Pool A slot `a` and Pool V slot `v` (same class; `v` may be empty). The caller moves
    /// the bytes; no layer's resident count changes.
    pub fn swap(r: *Residency, a: Loc, v: Loc) void {
        std.debug.assert(locKind(a) == .ram and locKind(v) == .vram and locClass(a) == locClass(v));
        const ma = r.meta(a);
        const mv = r.meta(v);
        std.mem.swap(SlotMeta, ma, mv);
        if (mv.key != none) r.resident[mv.key] = v;
        if (ma.key != none) r.resident[ma.key] = a;
    }

    /// Boot residency from the persisted LFU counts: per layer and class, every layer first gets its floor, the
    /// remaining Pool V + Pool A slots go round-robin across layers; each layer's hottest go to Pool V (its share of
    /// Pool V round-robin), the next hottest to Pool A. Returns the installed (key, loc) pairs, layer by layer.
    pub fn warm(r: *Residency, gpa: std.mem.Allocator, freq: []const u16) ![]Warm {
        const E = r.num_experts;
        const Lc = r.num_layers;
        const order = try gpa.alloc(u32, @as(usize, Lc) * E);
        defer gpa.free(order);
        const Ctx = struct {
            freq: []const u16,
            class_of: []const u1,
            fn lt(ctx: @This(), a: u32, b: u32) bool {
                if (ctx.class_of[a] != ctx.class_of[b]) return ctx.class_of[a] < ctx.class_of[b];
                if (ctx.freq[a] != ctx.freq[b]) return ctx.freq[a] > ctx.freq[b];
                return a < b;
            }
        };
        for (0..Lc) |L| {
            const row = order[L * E ..][0..E];
            for (row, 0..) |*k, e| k.* = @intCast(L * E + e);
            std.mem.sort(u32, row, Ctx{ .freq = freq, .class_of = r.class_of }, Ctx.lt);
        }
        const want = try gpa.alloc(u32, Lc);
        defer gpa.free(want);
        const in_v = try gpa.alloc(u32, Lc);
        defer gpa.free(in_v);
        var out: std.ArrayList(Warm) = .empty;
        errdefer out.deinit(gpa);
        var next: [2][2]u32 = .{ .{ 0, 0 }, .{ 0, 0 } };
        for (0..2) |ci| {
            const c: u1 = @intCast(ci);
            const v_slots: u32 = @intCast(r.metas[1][c].len);
            var left: u64 = v_slots + r.metas[0][c].len;
            for (0..Lc) |L| {
                want[L] = @min(r.floor(@intCast(L), c), @as(u32, @intCast(@min(left, std.math.maxInt(u32)))));
                left -= want[L];
            }
            roundRobin(want, r.layer_n, c, &left);
            @memset(in_v, 0);
            var v_left: u64 = v_slots;
            roundRobin(in_v, want, null, &v_left);
            for (0..Lc) |L| {
                const first: usize = if (c == 0) 0 else r.layer_n[L * 2];
                for (order[L * E + first ..][0..want[L]], 0..) |key, i| {
                    const kind: Kind = if (i < in_v[L]) .vram else .ram;
                    const slot = next[@backingInt(kind)][c];
                    next[@backingInt(kind)][c] += 1;
                    const l = loc(kind, c, slot);
                    r.install(key, l, @max(@as(u16, 1), @min(@as(u16, admit_freq), freq[key] >> 4)), 0);
                    try out.append(gpa, .{ .key = key, .loc = l });
                }
            }
        }
        // layer by layer (stable: Pool V before Pool A, then class order within a layer)
        std.mem.sort(Warm, out.items, r, struct {
            fn lt(res: *const Residency, a: Warm, b: Warm) bool {
                return res.layerOf(a.key) < res.layerOf(b.key) or (res.layerOf(a.key) == res.layerOf(b.key) and a.key < b.key);
            }
        }.lt);
        return out.toOwnedSlice(gpa);
    }

    /// Adds one at a time, layer by layer, while `left` lasts and a layer is below its cap
    /// (`caps[L * 2 + c]` with a class, else `caps[L]`).
    fn roundRobin(counts: []u32, caps: []const u32, class: ?u1, left: *u64) void {
        var grew = true;
        while (left.* > 0 and grew) {
            grew = false;
            for (counts, 0..) |*cnt, L| {
                if (left.* == 0) break;
                const cap = if (class) |c| caps[L * 2 + c] else caps[L];
                if (cnt.* < cap) {
                    cnt.* += 1;
                    left.* -= 1;
                    grew = true;
                }
            }
        }
    }
};

// ---- Device memory of both pools, boot preload and promotion moves ----

/// Pool V and Pool A for both classes (`slots[kind][class]`), plus a pinned staging run for VRAM moves.
pub const Pools = struct {
    slots: [2][2]SlotPool,
    staging: ?ByteSlab = null,

    pub fn alloc(gpa: std.mem.Allocator, d: *const cuda.Driver, p: *const SizeClassPlan) !Pools {
        var out: Pools = .{ .slots = undefined };
        var made: usize = 0;
        errdefer for (0..made) |i| out.slots[i / 2][i % 2].deinit(gpa, d);
        for (0..4) |i| {
            const kind: Kind = @fromBackingInt(@intCast(i / 2));
            out.slots[i / 2][i % 2] = try SlotPool.alloc(gpa, d, kind, p.slots(kind)[i % 2], p.stride[i % 2]);
            made += 1;
        }
        if (p.vram_slots[0] + p.vram_slots[1] > 0) out.staging = try ByteSlab.alloc(d, @max(128 << 20, 2 * @max(p.stride[0], p.stride[1])));
        return out;
    }

    pub fn deinit(p: *Pools, gpa: std.mem.Allocator, d: *const cuda.Driver) void {
        if (p.staging) |*st| st.deinit(d);
        for (&p.slots) |*per| for (per) |*sp| sp.deinit(gpa, d);
        p.* = undefined;
    }

    pub fn of(p: *const Pools, l: Loc) *const SlotPool {
        return &p.slots[@backingInt(locKind(l))][locClass(l)];
    }

    /// The GPU address of the expert at `l` (Pool V's GDDR or Pool A's DEVICEMAP RAM).
    pub fn devPtr(p: *const Pools, l: Loc) u64 {
        return p.of(l).devPtr(locSlot(l));
    }

    /// The CPU address of Pool A slot `l` (the O_DIRECT target of a miss).
    pub fn hostPtr(p: *const Pools, l: Loc) [*]u8 {
        std.debug.assert(locKind(l) == .ram);
        return p.of(l).hostPtr(locSlot(l));
    }

    /// Some mapped expert address for table entries no launch reads (non-resident experts).
    pub fn fallbackDev(p: *const Pools) u64 {
        for (p.slots) |per| for (per) |sp| if (sp.total_slots > 0) return sp.devPtr(0);
        return 0;
    }

    /// Reads `res.warm`'s boot residents: Pool A by O_DIRECT AIO straight into its slots, Pool V through the staging
    /// run (AIO, then cuMemcpyHtoD), each layer in ascending file order.
    pub fn warmLoad(p: *Pools, gpa: std.mem.Allocator, d: *const cuda.Driver, res: *Residency, entries: []const Entry, fd: fd_t, aio: *AioCtx, freq: []const u16) !void {
        const t0 = monotonicNs();
        const items = try res.warm(gpa, freq);
        defer gpa.free(items);
        const reqs = try gpa.alloc(AioCtx.ReadReq, res.num_experts);
        defer gpa.free(reqs);
        const staged = try gpa.alloc(Warm, res.num_experts);
        defer gpa.free(staged);
        var total: u64 = 0;
        var n_v: usize = 0;
        var i: usize = 0;
        while (i < items.len) {
            const L = res.layerOf(items[i].key);
            var j = i;
            var n: usize = 0;
            while (j < items.len and res.layerOf(items[j].key) == L) : (j += 1) if (locKind(items[j].loc) == .ram) {
                const ent = entries[items[j].key];
                reqs[n] = .{ .file_off = ent.file_off, .io_bytes = ent.io_bytes, .dst_host = p.hostPtr(items[j].loc) };
                n += 1;
            };
            if (n > 0) total += try aio.readAll(fd, reqs[0..n]);
            // Pool V: as many as the staging run holds per AIO batch (no Pool V, no staging run: nothing to move)
            var k = i;
            if (p.staging) |*st| while (k < j) {
                var nb: usize = 0;
                var used: u64 = 0;
                while (k < j) : (k += 1) {
                    if (locKind(items[k].loc) != .vram) continue;
                    const ent = entries[items[k].key];
                    if (used + ent.io_bytes > st.len) break;
                    reqs[nb] = .{ .file_off = ent.file_off, .io_bytes = ent.io_bytes, .dst_host = st.hostPtr(used) };
                    staged[nb] = items[k];
                    used += std.mem.alignForward(u64, ent.io_bytes, page_size);
                    nb += 1;
                }
                if (nb == 0) break;
                total += try aio.readAll(fd, reqs[0..nb]);
                for (staged[0..nb], reqs[0..nb]) |w, rq| try d.check(d.api.cuMemcpyHtoD_v2(p.devPtr(w.loc), rq.dst_host, rq.io_bytes), "slab.warm_htod");
                n_v += nb;
            };
            i = j;
        }
        const secs = @as(f64, @floatFromInt(monotonicNs() - t0)) / 1e9;
        log.info("slab: warm-preloaded {d} experts ({d} to Pool V, {d} to Pool A; {d:.2} GiB in {d:.2}s = {d:.2} GB/s)", .{ items.len, n_v, items.len - n_v, gib(total), secs, @as(f64, @floatFromInt(total)) / 1e9 / @max(secs, 0.001) });
    }

    /// Moves Pool A slot `a`'s expert into Pool V slot `v` and `v`'s old expert (if any) into `a`, then swaps their
    /// bookkeeping. Call only while no stream reads either slot (after the decode pick's sync).
    pub fn promote(p: *Pools, d: *const cuda.Driver, res: *Residency, entries: []const Entry, a: Loc, v: Loc) !void {
        const st = &p.staging.?;
        const new_key = res.meta(a).key;
        const old_key = res.meta(v).key;
        const a_host = p.hostPtr(a);
        const v_dev = p.devPtr(v);
        if (old_key != none) try d.check(d.api.cuMemcpyDtoH_v2(st.hostPtr(0), v_dev, entries[old_key].io_bytes), "slab.promote_dtoh");
        try d.check(d.api.cuMemcpyHtoD_v2(v_dev, a_host, entries[new_key].io_bytes), "slab.promote_htod");
        if (old_key != none) @memcpy(a_host[0..entries[old_key].io_bytes], st.hostPtr(0)[0..entries[old_key].io_bytes]);
        res.swap(a, v);
        memBarrier();
    }
};

/// What both slabs build over an opened pack: size classes from its entries, Pool V clamped to free VRAM
/// (TF_DSV41_VRAM_CACHE_GIB less TF_DSV41_VRAM_RESERVE_GIB), the residency and the device pools. The warm preload
/// is the caller's (`Pools.warmLoad`, once its own pointer tables exist).
pub const Sized = struct {
    plan: SizeClassPlan,
    res: Residency,
    pools: Pools,
    vram_budget: u64,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, what: []const u8, entries: []const Entry, num_layers: u32, num_experts: u32, ram_gib: f64, b_halves: u32) !Sized {
        const io_bytes = try gpa.alloc(u32, entries.len);
        defer gpa.free(io_bytes);
        for (entries, io_bytes) |ent, *b| b.* = ent.io_bytes;
        const vram = try effectiveVramBudget(d, (try vramCacheGibEnv()) orelse 0, try vramReserveGibEnv());
        const plan = try SizeClassPlan.compute(gpa, io_bytes, num_layers, num_experts, .{ .vram_bytes = vram, .ram_bytes = gibBytes(ram_gib), .b_halves = b_halves });
        logPlan(what, &plan, vram);
        var res = try Residency.init(gpa, &plan, io_bytes, num_layers, num_experts);
        errdefer res.deinit(gpa);
        return .{ .plan = plan, .res = res, .pools = try Pools.alloc(gpa, d, &plan), .vram_budget = vram };
    }

    pub fn deinit(z: *Sized, gpa: std.mem.Allocator, d: *const cuda.Driver) void {
        z.pools.deinit(gpa, d);
        z.res.deinit(gpa);
        z.* = undefined;
    }
};

// ---- The per-expert NVMe pack ----

/// Bumped whenever the index layout or what `content_hash` covers changes: older packs rebuild.
pub const pack_version: u32 = 3;
pub const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Header = extern struct {
    magic: [8]u8,
    version: u32,
    num_layers: u32,
    num_experts: u32,
    max_io_bytes: u32,
    total_nvme_bytes: u64,
    /// The source checkpoint's expert payload hash (expert_slab.zig, tfq6_slab.zig); its first 16 hex digits name
    /// the files, so packs of different checkpoints never share a path.
    content_hash: [32]u8,
    /// SHA-256 of the serialized `entries[]` that follow.
    entries_sha256: [32]u8,
};

/// One expert's 4 KiB-aligned run: three parts (EXL3 w1 | w3 | w2, TFQ6 gate | up | down), each 64-byte aligned.
pub const Entry = extern struct {
    file_off: u64,
    io_bytes: u32,
    w1_off: u32,
    w3_off: u32,
    w2_off: u32,
};

pub const Layout = struct { offs: [3]u32, io_bytes: u32 };

/// The run for parts of `sizes` bytes: each part 64-byte aligned, the whole padded to 4 KiB.
pub fn expertLayout(sizes: [3]usize) Layout {
    var offs: [3]u32 = undefined;
    var at: usize = 0;
    for (sizes, 0..) |sz, i| {
        at = std.mem.alignForward(usize, at, 64);
        offs[i] = @intCast(at);
        at += sz;
    }
    return .{ .offs = offs, .io_bytes = @intCast(std.mem.alignForward(usize, at, page_size)) };
}

/// The pack's layout exactly: runs back to back in key order from offset 0 to `total` (none aliasing another), each
/// non-empty and 4 KiB-padded, its parts at 0 < w3 < w2 < io_bytes, 64-byte aligned.
pub fn entriesValid(entries: []const Entry, total: u64) bool {
    var at: u64 = 0;
    for (entries) |ent| {
        if (ent.file_off != at or ent.io_bytes == 0 or ent.io_bytes % page_size != 0) return false;
        if (!(ent.w1_off == 0 and ent.w1_off < ent.w3_off and ent.w3_off < ent.w2_off and ent.w2_off < ent.io_bytes)) return false;
        if (ent.w3_off % 64 != 0 or ent.w2_off % 64 != 0) return false;
        at += ent.io_bytes;
    }
    return at == total;
}

/// Every entry has exactly the live checkpoint's layout (`lays`, in key order).
pub fn layoutsMatch(entries: []const Entry, lays: []const Layout) bool {
    if (entries.len != lays.len) return false;
    for (entries, lays) |ent, lay| {
        if (ent.io_bytes != lay.io_bytes or ent.w1_off != lay.offs[0] or ent.w3_off != lay.offs[1] or ent.w2_off != lay.offs[2]) return false;
    }
    return true;
}

/// An opened pack: its index and the data file's descriptor (O_DIRECT on Linux), already checked against each other.
pub const Opened = struct {
    hdr: Header,
    entries: []Entry,
    fd: fd_t,

    pub fn deinit(o: *Opened, gpa: std.mem.Allocator) void {
        closeFd(o.fd);
        gpa.free(o.entries);
        o.* = undefined;
    }
};

/// `<pack_dir>/<base>.<first 16 hex digits of content_hash><ext>`.
fn packPath(gpa: std.mem.Allocator, pack_dir: []const u8, base: []const u8, content_hash: *const [32]u8, ext: []const u8) ![]u8 {
    const name = try std.fmt.allocPrint(gpa, "{s}.{x}{s}", .{ base, content_hash[0..8], ext });
    defer gpa.free(name);
    return std.fs.path.join(gpa, &.{ pack_dir, name });
}

/// The pack built from `content_hash`'s weights (`<pack_dir>/<base>.<hash16>.{idx,nvme}`) when its index is intact
/// (magic, version, geometry, hash, entries hash, exact layout) and the data file it opens is exactly the indexed
/// size (lseek SEEK_END on the very descriptor returned: no path race); null when absent or stale (logged: rebuild it).
pub fn openPack(gpa: std.mem.Allocator, io: std.Io, pack_dir: []const u8, base: []const u8, magic: *const [8]u8, num_layers: u32, num_experts: u32, content_hash: *const [32]u8) !?Opened {
    const total: usize = @as(usize, num_layers) * num_experts;
    const idx_path = try packPath(gpa, pack_dir, base, content_hash, ".idx");
    defer gpa.free(idx_path);
    const nvme_path = try packPath(gpa, pack_dir, base, content_hash, ".nvme");
    defer gpa.free(nvme_path);
    const idx_bytes = std.Io.Dir.cwd().readFileAlloc(io, idx_path, gpa, .limited(64 << 20)) catch return null;
    defer gpa.free(idx_bytes);
    const why: []const u8 = blk: {
        if (idx_bytes.len != @sizeOf(Header) + total * @sizeOf(Entry)) break :blk "index size (older format or other geometry)";
        const hdr = std.mem.bytesToValue(Header, idx_bytes[0..@sizeOf(Header)]);
        if (!std.mem.eql(u8, &hdr.magic, magic) or hdr.version != pack_version) break :blk "format version";
        if (hdr.num_layers != num_layers or hdr.num_experts != num_experts) break :blk "geometry";
        if (!std.mem.eql(u8, &hdr.content_hash, content_hash)) break :blk "content hash";
        const raw = idx_bytes[@sizeOf(Header)..];
        var digest: [32]u8 = undefined;
        Sha256.hash(raw, &digest, .{});
        if (!std.mem.eql(u8, &digest, &hdr.entries_sha256)) break :blk "entries hash (corrupt index)";
        const entries = try gpa.alloc(Entry, total);
        @memcpy(std.mem.sliceAsBytes(entries), raw);
        if (!entriesValid(entries, hdr.total_nvme_bytes)) {
            gpa.free(entries);
            break :blk "entries layout";
        }
        const data = openData(gpa, nvme_path) catch {
            gpa.free(entries);
            break :blk "data file missing";
        };
        if (data.size != hdr.total_nvme_bytes) {
            closeFd(data.fd);
            gpa.free(entries);
            break :blk "data file size";
        }
        log.info("slab pack: opened {s} ({d:.2} GiB, {d}x{d} experts, largest {d:.2} MiB)", .{ nvme_path, gib(hdr.total_nvme_bytes), num_layers, num_experts, @as(f64, @floatFromInt(hdr.max_io_bytes)) / (1 << 20) });
        return .{ .hdr = hdr, .entries = entries, .fd = data.fd };
    };
    log.warn("slab pack: {s} is stale ({s}); rebuilding it", .{ idx_path, why });
    return null;
}

/// Writes one pack: runs appended in key order to a temporary data file private to this writer (pid + clock in its
/// name, so concurrent builders never collide), published by `finish` only when every expert was written: data
/// first, then the index, under the content-addressed names. `deinit` removes anything unpublished.
/// Numbers this process's writers, so two in one clock tick still get distinct temporary names.
var writer_seq = std.atomic.Value(u32).init(0);

pub const PackWriter = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    base: []const u8,
    file: std.Io.File,
    nvme_tmp: []u8,
    idx_tmp: []u8,
    entries: []Entry,
    written: usize = 0,
    file_off: u64 = 0,
    max_io: u32 = 0,
    open: bool = true,
    published: bool = false,
    t0: i96,

    pub fn create(gpa: std.mem.Allocator, io: std.Io, pack_dir: []const u8, base: []const u8, total: usize) !PackWriter {
        const cwd = std.Io.Dir.cwd();
        try cwd.createDirPath(io, pack_dir);
        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
        const pid: i64 = if (comptime is_linux) std.os.linux.getpid() else std.c.getpid();
        const tag = try std.fmt.allocPrint(gpa, "{s}.tmp.{d}.{d}.{d}", .{ base, pid, t0, writer_seq.fetchAdd(1, .monotonic) });
        defer gpa.free(tag);
        const nvme_tmp = try std.fmt.allocPrint(gpa, "{s}/{s}.nvme", .{ pack_dir, tag });
        errdefer gpa.free(nvme_tmp);
        const idx_tmp = try std.fmt.allocPrint(gpa, "{s}/{s}.idx", .{ pack_dir, tag });
        errdefer gpa.free(idx_tmp);
        const entries = try gpa.alloc(Entry, total);
        errdefer gpa.free(entries);
        log.info("slab pack: building 4K-aligned per-expert NVMe pack {s} ({d} experts)...", .{ nvme_tmp, total });
        const file = try cwd.createFile(io, nvme_tmp, .{ .truncate = true, .exclusive = true });
        return .{ .gpa = gpa, .io = io, .pack_dir = pack_dir, .base = base, .file = file, .nvme_tmp = nvme_tmp, .idx_tmp = idx_tmp, .entries = entries, .t0 = t0 };
    }

    /// Closes and frees the writer; temporary files never published are removed.
    pub fn deinit(w: *PackWriter) void {
        if (w.open) w.file.close(w.io);
        if (!w.published) {
            const cwd = std.Io.Dir.cwd();
            cwd.deleteFile(w.io, w.nvme_tmp) catch {};
            cwd.deleteFile(w.io, w.idx_tmp) catch {};
        }
        w.gpa.free(w.entries);
        w.gpa.free(w.idx_tmp);
        w.gpa.free(w.nvme_tmp);
        w.* = undefined;
    }

    /// Appends the next expert's run (key order: `written`), `run.len == lay.io_bytes > 0`.
    pub fn add(w: *PackWriter, run: []const u8, lay: Layout) !void {
        if (lay.io_bytes == 0 or run.len != lay.io_bytes) return error.InvalidPackRun;
        if (w.written == w.entries.len) return error.PackOverfull;
        try w.file.writePositionalAll(w.io, run, w.file_off);
        w.entries[w.written] = .{ .file_off = w.file_off, .io_bytes = lay.io_bytes, .w1_off = lay.offs[0], .w3_off = lay.offs[1], .w2_off = lay.offs[2] };
        w.written += 1;
        w.file_off += lay.io_bytes;
        w.max_io = @max(w.max_io, lay.io_bytes);
    }

    /// Refuses a pack missing any expert (error.IncompletePack), else writes the index (`content_hash`, the entries'
    /// hash) and publishes data then index under `<base>.<hash16>`; reopen it with `openPack`.
    pub fn finish(w: *PackWriter, magic: *const [8]u8, num_layers: u32, num_experts: u32, content_hash: [32]u8) !void {
        if (w.written != w.entries.len or w.entries.len != @as(usize, num_layers) * num_experts) return error.IncompletePack;
        const cwd = std.Io.Dir.cwd();
        const gpa = w.gpa;
        try w.file.sync(w.io);
        w.file.close(w.io);
        w.open = false;
        var hdr: Header = .{ .magic = magic.*, .version = pack_version, .num_layers = num_layers, .num_experts = num_experts, .max_io_bytes = w.max_io, .total_nvme_bytes = w.file_off, .content_hash = content_hash, .entries_sha256 = undefined };
        Sha256.hash(std.mem.sliceAsBytes(w.entries), &hdr.entries_sha256, .{});
        {
            var idx_file = try cwd.createFile(w.io, w.idx_tmp, .{ .truncate = true, .exclusive = true });
            defer idx_file.close(w.io);
            try idx_file.writePositionalAll(w.io, std.mem.asBytes(&hdr), 0);
            try idx_file.writePositionalAll(w.io, std.mem.sliceAsBytes(w.entries), @sizeOf(Header));
            try idx_file.sync(w.io);
        }
        const nvme_path = try packPath(gpa, w.pack_dir, w.base, &content_hash, ".nvme");
        defer gpa.free(nvme_path);
        const idx_path = try packPath(gpa, w.pack_dir, w.base, &content_hash, ".idx");
        defer gpa.free(idx_path);
        try cwd.rename(w.nvme_tmp, cwd, nvme_path, w.io);
        try cwd.rename(w.idx_tmp, cwd, idx_path, w.io);
        w.published = true;
        const secs = @as(f64, @floatFromInt(std.Io.Clock.awake.now(w.io).toNanoseconds() - w.t0)) / 1e9;
        log.info("slab pack: {s} complete ({d:.2} GiB in {d:.1}s, {d:.2} GB/s)", .{ nvme_path, gib(w.file_off), secs, @as(f64, @floatFromInt(w.file_off)) / 1e9 / @max(secs, 0.001) });
    }
};

/// The persisted LFU table `<pack_dir>/<base>.freq` into `out` when its size matches; returns the path (owned).
pub fn loadFreq(gpa: std.mem.Allocator, io: std.Io, pack_dir: []const u8, base: []const u8, out: []u16) ![:0]u8 {
    const raw = try std.fmt.allocPrint(gpa, "{s}/{s}.freq", .{ pack_dir, base });
    defer gpa.free(raw);
    const path = try dupeZ(gpa, raw);
    @memset(out, 0);
    if (std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 << 20))) |fb| {
        defer gpa.free(fb);
        if (fb.len == out.len * @sizeOf(u16)) {
            @memcpy(std.mem.sliceAsBytes(out), fb);
            log.info("slab: loaded persisted LFU frequency table from {s}", .{path});
        }
    } else |_| {}
    return path;
}

/// Raw POSIX save of the LFU table (no allocation, no std.Io: safe from any thread). Linux only.
pub fn saveFreq(path: [:0]const u8, freq: []const u16) void {
    if (comptime !is_linux) return;
    const linux = std.os.linux;
    const fd_i: isize = @bitCast(linux.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, 0o644));
    if (fd_i < 0) return;
    const fd: linux.fd_t = @intCast(fd_i);
    defer _ = linux.close(fd);
    const bytes = std.mem.sliceAsBytes(freq);
    var off: usize = 0;
    while (off < bytes.len) {
        const wr: isize = @bitCast(linux.write(fd, bytes[off..].ptr, bytes.len - off));
        if (wr <= 0) break;
        off += @intCast(wr);
    }
}

/// The startup line's size-class and pool summary.
pub fn logPlan(what: []const u8, p: *const SizeClassPlan, vram_bytes: u64) void {
    log.info("{s}: {d}-class slots (S {d:.2} MiB x{d}{s}{d:.2} MiB x{d}) | Pool V {d}+{d} slots {d:.2} GiB (budget {d:.2} GiB) | Pool A {d}+{d} slots {d:.2} GiB | Pool B half {d:.2} GiB | min/layer {d}+{d}{s}", .{
        what,
        p.classes,
        @as(f64, @floatFromInt(p.stride[0])) / (1 << 20),
        p.total[0],
        if (p.classes == 2) ", L " else ", none ",
        @as(f64, @floatFromInt(p.stride[1])) / (1 << 20),
        p.total[1],
        p.vram_slots[0],
        p.vram_slots[1],
        gib(p.poolBytes(.vram)),
        gib(vram_bytes),
        p.ram_slots[0],
        p.ram_slots[1],
        gib(p.poolBytes(.ram)),
        gib(p.pool_b_half_bytes),
        p.min_per_layer[0],
        p.min_per_layer[1],
        if (p.all_resident) " (100% resident)" else "",
    });
}
