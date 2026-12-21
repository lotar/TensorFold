//! Zero-copy LFU/LRU expert slab cache + O_DIRECT Linux AIO prefetcher for serving DeepSeek-V4.1-Flash EXL3 at TP=1:
//! a 128 GB DGX Spark (unified memory) or a discrete GPU such as the RTX 5090 (GDDR7 + host RAM over PCIe).
//!
//! Architecture (the shared primitives live in slab_core.zig, also used by tfq6_slab.zig):
//! - Backbone routed-expert trellises (layers 0..backbone-1) are packed once into a 4 KiB-aligned per-expert file
//!   (`experts.nvme` + `experts.idx`) where each expert's [w1 | w3 | w2] trellises are contiguous so one O_DIRECT
//!   read fetches all three.
//! - Dense trunk, suh/svh scales, K2 tables, shared experts, and DSpark MTP layers remain resident in GPU memory.
//! - Slots come in 1 or 2 compact size classes (Class S / Class L, slab_core.SizeClassPlan): a uniform pack
//!   (tekosML) keeps one class, a mixed-width pack (Mia-AiLab) two, so many more experts fit the same budget.
//! - Pool V (TF_DSV41_VRAM_CACHE_GIB, discrete GPUs only): the hottest experts in VRAM, filled at boot and by lazy
//!   promotion of hot Pool A experts (at most one swap a layer call, on 0-miss calls, with hysteresis).
//! - Pool A (TF_DSV41_EXPERT_CACHE_GIB): mmap + CU_MEMHOSTREGISTER_DEVICEMAP LFU-Clock slab cache. NVMe O_DIRECT AIO
//!   DMAs straight into GPU-mapped host pages; every cold miss lands here (Pool V is never evicted by a miss).
//! - Pool B: double-buffered 2-half prefill byte-bump ring. Prefill streams cold experts of layer L+1 in the
//!   background into Pool B[(L+1)&1] while GPU computes layer L, never evicting hot decode experts.

const std = @import("std");
const cuda = @import("cuda");
const core = @import("dsv41_kernels").slab_core;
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
pub const page_size = core.page_size;
pub const none = core.none;
pub const Header = core.Header;
pub const Entry = core.Entry;
const AioCtx = core.AioCtx;
const memBarrier = core.memBarrier;
const monotonicNs = core.monotonicNs;
const sparse_prefill_max_rows: usize = 1024; // prompts <= 1024 rows fetch ONLY picked misses instead of all cold experts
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

const PrefetchHalf = struct {
    layer: u32 = none,
    ready: bool = false,
    failed: bool = false,
    // Maps expert e -> its byte offset in this Pool B half (or none64 if resident in Pool V / Pool A)
    cold_off: []u64 = &.{},
    ev_gpu_done: ?cuda.Event = null,
    ev_recorded: bool = false,
    /// Its pointer tables were handed to a layer's routed kernels and no completion event covers them yet.
    staged: bool = false,
    nvme_bytes: u64 = 0,
    nvme_ns: u64 = 0,
};

pub const Slab = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    num_layers: u32,
    num_experts: u32,
    fd: core.fd_t,
    entries: []Entry, // [num_layers * num_experts]

    // Pool V (VRAM) + Pool A (DEVICEMAP RAM) in 1 or 2 size classes; `res.res.resident[key]` packs pool, class and slot.
    // Invariant: every layer keeps >= res.floor(L, c) residents per class so a Pool B half never overflows.
    plan: core.SizeClassPlan,
    res: core.Residency,
    pools: core.Pools,
    gen: u64 = 1,

    // Pool B: 2-half double-buffered prefill streaming ring (byte-bump, per-expert offsets)
    pool_b: [2]core.ByteSlab,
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

    // VRAM stage (TF_DSV41_PF_VRAM_STAGE_MIB, Pool V on): host experts (Pool A / Pool B) a launch reads, copied into
    // GDDR first (core.stageAt). Prefill copies on r.stream (stream order fences every reuse); decode on stage_stream.
    vram_stage: ?core.ByteSlab = null,
    stage_layer: u32 = none, // the prefill layer whose s.L{L}.gm tables point into the stage
    stage_stream: ?cuda.Stream = null, // TF_DSV41_DEC_VRAM_STAGE: decode's pass-2 copies, overlapped with pass 1
    stage_ev: ?cuda.Event = null,
    stage_tp_host: []u64 = &.{}, // pinned DEVICEMAP [3 * num_experts]: pass 2's tables (the persistent dec_tp untouched)
    stage_tp_dev: u64 = 0,

    // Reusable host scratch buffers (zero per-step allocations)
    pick_host: []i32, // pinned DEVICEMAP decode window picks (64 * 16)
    wts_host: []f32, // pinned DEVICEMAP decode window router weights (64 * 16)
    pf_pick_host: []i32, // sparse prefill picks (sparse_prefill_max_rows * 8)
    tp_shadow: []u64, // [3 * num_experts] reusable host pointer table buffer (prefill)
    reqs_buf: []AioCtx.ReadReq,
    pf_reqs: []AioCtx.ReadReq, // the prefetch worker's (allocated at init: the worker never allocates)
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
    la_failed: bool = false, // the last look-ahead read failed (set under la_mu by the worker)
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
    dec_vram_hits: u64 = 0,
    dec_promotions: u64 = 0,
    dec_misses: u64 = 0,
    dec_nvme_bytes: u64 = 0,
    dec_nvme_ns: u64 = 0,
    pf_layers: u64 = 0,
    pf_hits: u64 = 0,
    pf_misses: u64 = 0,
    pf_wait_ns: u64 = 0,

    pub const cacheGibEnv = core.cacheGibEnv;

    pub fn packDirEnv(a: std.mem.Allocator, model_dir: []const u8) ![]u8 {
        return core.packDirEnv(a, model_dir, ".dsv41-nvme-experts");
    }

    /// One pass over every backbone expert in key order: its three trellis parts (w1, w3, w2) read through `pack`
    /// into its zero-padded run (`lays`), which is hashed and, given `w`, appended to the pack. Returns the content
    /// hash: Blake3 over the geometry, every expert tensor's name, shard name, offset, bytes and span, then every run,
    /// i.e. the exact bytes a pack of this checkpoint stores, so a pass that writes `w` proves what it wrote. Any
    /// read error fails the boot: no metadata-only shortcut, so a same-size, same-mtime weight swap hashes differently.
    fn expertPass(gpa: std.mem.Allocator, io: std.Io, pack: *const Pack, by_index: anytype, lays: []const core.Layout, num_experts: u32, w: ?*core.PackWriter) ![32]u8 {
        const num_layers: u32 = @intCast(by_index.len);
        var h = std.crypto.hash.Blake3.init(.{});
        h.update(magic);
        h.update(std.mem.asBytes(&[_]u32{ num_layers, num_experts }));
        var name_buf: [256]u8 = undefined;
        for (by_index) |lp| {
            h.update(std.mem.asBytes(&lp.?.index));
            for (lp.?.experts[0..3]) |*ex| {
                const x = &ex.form.exl3;
                for (x.prefixes[0..num_experts], x.parts[0..num_experts]) |prefix, part| {
                    const info = try pack.need(try std.fmt.bufPrint(&name_buf, "{s}.trellis", .{prefix}));
                    const sp = part.trellis;
                    h.update(prefix);
                    h.update(pack.files.items[info.file]);
                    h.update(std.mem.asBytes(&[_]u64{ info.start, info.nbytes, sp.offset, sp.len, sp.stride, sp.count }));
                }
            }
        }
        var buf: []u8 = &.{};
        defer gpa.free(buf);
        var done: u64 = 0;
        const t0 = core.monotonicNs();
        for (by_index, 0..) |lp, L| {
            const x = &lp.?.experts; // w1, w2, w3
            for (0..num_experts) |e| {
                const lay = lays[L * num_experts + e];
                if (lay.io_bytes > buf.len) {
                    const grown = try gpa.alloc(u8, lay.io_bytes);
                    gpa.free(buf);
                    buf = grown;
                }
                const run_bytes = buf[0..lay.io_bytes];
                @memset(run_bytes, 0);
                for ([_]usize{ 0, 2, 1 }, lay.offs) |xi, off| {
                    const ex = &x[xi].form.exl3;
                    const sp = ex.parts[e].trellis;
                    try pack.read(io, try pack.need(try std.fmt.bufPrint(&name_buf, "{s}.trellis", .{ex.prefixes[e]})), sp, run_bytes[off..][0..@intCast(sp.bytes())]);
                }
                h.update(run_bytes);
                if (w) |wr| try wr.add(run_bytes, lay);
                done += lay.io_bytes;
            }
            if ((L + 1) % 8 == 0 or L + 1 == num_layers) {
                log.info("expert_slab: {s} layer {d}/{d} ({d:.2} GiB, {d:.1}s)", .{ if (w != null) "packed" else "hashed", L + 1, num_layers, core.gib(done), @as(f64, @floatFromInt(core.monotonicNs() - t0)) / 1e9 });
            }
        }
        var out: [32]u8 = undefined;
        h.final(&out);
        return out;
    }

    /// The pack of this checkpoint's backbone experts (`experts.<hash16>.{nvme,idx}`): opened when one with its content
    /// hash exists, else built in a second streaming pass and published only if that pass reproduced the hash (the
    /// checkpoint did not change in between); either way every entry must have exactly the checkpoint's expert
    /// layout. Every backbone layer must be in the plan.
    fn ensurePack(gpa: std.mem.Allocator, io: std.Io, pack_dir: []const u8, pack: *const Pack, pl: *const plan.Plan, cfg: *const Config) !core.Opened {
        const num_layers: u32 = cfg.layers;
        const num_experts: u32 = cfg.expertsOf(0).count;
        const total: usize = @as(usize, num_layers) * num_experts;

        // The plan's backbone layers by index (TF_DSV41_LAYERS or a staged plan may omit some; DSpark MTP layers,
        // index >= num_layers, stay resident) and every expert's layout from them.
        const LayerPlan = std.meta.Elem(@TypeOf(pl.layers));
        const by_index = try gpa.alloc(?*const LayerPlan, num_layers);
        defer gpa.free(by_index);
        @memset(by_index, null);
        for (pl.layers) |*lp| if (lp.index < num_layers) {
            by_index[lp.index] = lp;
        };
        for (by_index, 0..) |lp, L| if (lp == null) {
            log.err("expert_slab: backbone layer {d} is not in the plan; the expert pack needs all {d}", .{ L, num_layers });
            return error.IncompletePack;
        };
        const lays = try gpa.alloc(core.Layout, total);
        defer gpa.free(lays);
        for (by_index, 0..) |lp, L| {
            for (lp.?.experts[0..3]) |*ex| if (ex.form.exl3.parts.len != num_experts or ex.form.exl3.prefixes.len < num_experts) return error.BadExpertCount;
            const x = &lp.?.experts;
            for (0..num_experts) |e| lays[L * num_experts + e] = core.expertLayout(.{
                @intCast(x[0].form.exl3.parts[e].trellis.bytes()),
                @intCast(x[2].form.exl3.parts[e].trellis.bytes()),
                @intCast(x[1].form.exl3.parts[e].trellis.bytes()),
            });
        }

        const hash = try expertPass(gpa, io, pack, by_index, lays, num_experts, null);
        var o = (try core.openPack(gpa, io, pack_dir, "experts", magic, num_layers, num_experts, &hash)) orelse blk: {
            var w = try core.PackWriter.create(gpa, io, pack_dir, "experts", total);
            defer w.deinit(); // removes the temporaries unless published
            const built = try expertPass(gpa, io, pack, by_index, lays, num_experts, &w);
            if (!std.mem.eql(u8, &built, &hash)) {
                log.err("expert_slab: the checkpoint's expert weights changed while the pack was built; not publishing it", .{});
                return error.CheckpointChangedDuringPack;
            }
            try w.finish(magic, num_layers, num_experts, hash);
            break :blk (try core.openPack(gpa, io, pack_dir, "experts", magic, num_layers, num_experts, &hash)) orelse return error.PackPublishFailed;
        };
        if (!core.layoutsMatch(o.entries, lays)) {
            log.err("expert_slab: pack entries disagree with the checkpoint's expert layouts", .{});
            o.deinit(gpa);
            return error.PackLayoutMismatch;
        }
        return o;
    }

    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, model_dir: []const u8, pack: *const Pack, pl: *const plan.Plan, cfg: *const Config, cache_gib: f64) !*Slab {
        const pack_dir = try packDirEnv(gpa, model_dir);
        defer gpa.free(pack_dir);

        const opened = try ensurePack(gpa, io, pack_dir, pack, pl, cfg);
        const entries = opened.entries;
        errdefer gpa.free(entries);
        const fd = opened.fd;
        errdefer core.closeFd(fd);

        const num_layers = opened.hdr.num_layers;
        const num_experts = opened.hdr.num_experts;
        const total_ex: usize = @as(usize, num_layers) * num_experts;

        // Size classes and Pool V / Pool A / Pool B: Pool V from TF_DSV41_VRAM_CACHE_GIB (clamped against free VRAM
        // less TF_DSV41_VRAM_RESERVE_GIB), Pool A + 2 Pool B halves from `cache_gib`. All resident: zero NVMe misses.
        // Cleared by an AIO context's teardown below (errdefers unwind in reverse) when a poisoned one could not be
        // destroyed: its reads may still land, so the pools stay mapped.
        var pools_safe = true;
        // The VRAM stage first, only with Pool V on: clamped like Pool V (TF_DSV41_VRAM_RESERVE_GIB stays free), and
        // Pool V's own clamp below then sees it gone from free VRAM, so stage + Pool V never take the reserve
        const stage_mib = try @import("sys").environment.read(u32, "TF_DSV41_PF_VRAM_STAGE_MIB", 512);
        const stage_bytes = if ((try core.vramCacheGibEnv()) != null) try core.effectiveVramBudget(d, @as(f64, @floatFromInt(stage_mib)) / 1024.0, try core.vramReserveGibEnv()) else 0;
        var vram_stage: ?core.ByteSlab = try core.ByteSlab.allocVram(d, stage_bytes); // whole pages within the budget
        errdefer if (vram_stage) |*v| v.deinit(d);
        const dec_stage = vram_stage != null and try @import("sys").environment.read(bool, "TF_DSV41_DEC_VRAM_STAGE", true);
        if (vram_stage) |v| log.info("expert_slab: VRAM stage {d} MiB for host experts (prefill; decode pass 2: {})", .{ v.len >> 20, dec_stage });
        var sz = try core.Sized.init(gpa, d, "expert_slab", entries, num_layers, num_experts, cache_gib, 2);
        errdefer if (pools_safe) sz.deinit(gpa, d) else sz.res.deinit(gpa);
        const size_plan = sz.plan;
        log.info("expert_slab: budget={d:.1} GiB -> {d}/{d} experts resident ({d:.1}%), Pool B=2x{d:.2} GiB", .{
            cache_gib,
            size_plan.residentSlots(),
            total_ex,
            100.0 * @as(f64, @floatFromInt(size_plan.residentSlots())) / @as(f64, @floatFromInt(total_ex)),
            core.gib(size_plan.pool_b_half_bytes),
        });

        var pool_b0 = try core.ByteSlab.alloc(d, size_plan.pool_b_half_bytes);
        errdefer if (pools_safe) pool_b0.deinit(d);
        var pool_b1 = try core.ByteSlab.alloc(d, size_plan.pool_b_half_bytes);
        errdefer if (pools_safe) pool_b1.deinit(d);

        const s = try gpa.create(Slab);
        errdefer gpa.destroy(s);

        const cold0 = try gpa.alloc(u64, num_experts);
        errdefer gpa.free(cold0);
        @memset(cold0, core.none64);
        const cold1 = try gpa.alloc(u64, num_experts);
        errdefer gpa.free(cold1);
        @memset(cold1, core.none64);
        const global_freq = try gpa.alloc(u16, total_ex);
        errdefer gpa.free(global_freq);
        const freq_path = try core.loadFreq(gpa, io, pack_dir, "experts", global_freq);
        errdefer gpa.free(freq_path);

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

        // Decode pass 2's own pointer tables (pinned DEVICEMAP, 3 x num_experts) when it reads the VRAM stage
        var stage_tp_host: []u64 = &.{};
        var stage_tp_dev: u64 = 0;
        errdefer if (stage_tp_host.len > 0) {
            _ = d.api.cuMemFreeHost(@ptrCast(stage_tp_host.ptr));
        };
        if (dec_stage) {
            var raw: ?*anyopaque = null;
            try d.check(d.api.cuMemHostAlloc(&raw, 3 * @as(usize, num_experts) * @sizeOf(u64), cu_memhostregister_devicemap), "slab.stage_tp_alloc");
            stage_tp_host = @as([*]u64, @ptrCast(@alignCast(raw.?)))[0 .. 3 * @as(usize, num_experts)];
            try d.check(d.api.cuMemHostGetDevicePointer_v2(&stage_tp_dev, raw, 0), "slab.stage_tp_devptr");
        }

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

        var dec_aio = try AioCtx.init(gpa);
        var dec_live: *AioCtx = &dec_aio; // s.dec_aio once moved there (warmLoad reads, and may poison, through it)
        errdefer if (!dec_live.deinit(gpa)) {
            pools_safe = false;
        };
        var pf_aio = try AioCtx.init(gpa); // pf_aio and la_aio read nothing during init
        errdefer _ = pf_aio.deinit(gpa);
        var la_aio = try AioCtx.init(gpa);
        errdefer _ = la_aio.deinit(gpa);
        const pf_pick_host = try gpa.alloc(i32, sparse_prefill_max_rows * 8);
        errdefer gpa.free(pf_pick_host);
        const tp_shadow = try gpa.alloc(u64, 3 * num_experts);
        errdefer gpa.free(tp_shadow);
        const reqs_buf = try gpa.alloc(AioCtx.ReadReq, num_experts);
        errdefer gpa.free(reqs_buf);
        const pf_reqs = try gpa.alloc(AioCtx.ReadReq, num_experts); // the prefetch worker's: it never allocates
        errdefer gpa.free(pf_reqs);
        const seen_bits = try gpa.alloc(u64, (num_experts + 63) / 64);
        errdefer gpa.free(seen_bits);
        const dec_tp_valid = try gpa.alloc(bool, num_layers);
        errdefer gpa.free(dec_tp_valid);

        s.* = .{
            .gpa = gpa,
            .io = io,
            .d = d,
            .num_layers = num_layers,
            .num_experts = num_experts,
            .fd = fd,
            .entries = entries,
            .plan = size_plan,
            .res = sz.res,
            .pools = sz.pools,
            .pool_b = .{ pool_b0, pool_b1 },
            .pf = .{ .{ .cold_off = cold0 }, .{ .cold_off = cold1 } },
            .vram_stage = vram_stage,
            .stage_tp_host = stage_tp_host,
            .stage_tp_dev = stage_tp_dev,
            .dec_aio = dec_aio,
            .pf_aio = pf_aio,
            .pick_host = pick_host,
            .wts_host = wts_host,
            .pf_pick_host = pf_pick_host,
            .tp_shadow = tp_shadow,
            .reqs_buf = reqs_buf,
            .pf_reqs = pf_reqs,
            .seen_bits = seen_bits,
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
            .la_aio = la_aio,
            .accept_heat = accept_heat,
            .win_picks = win_picks,
            .freq_path = freq_path,
            .global_freq = global_freq,
            .dec_tp_valid = dec_tp_valid,
        };
        dec_live = &s.dec_aio;
        @memset(s.dec_tp_valid, false);
        s.dec_ev = try cuda.Event.init(d, false);
        errdefer s.dec_ev.?.deinit();
        s.la_stream = try cuda.Stream.initPriority(d, .highest);
        errdefer s.la_stream.?.deinit();
        s.la_ev = try cuda.Event.init(d, false);
        errdefer s.la_ev.?.deinit();
        s.pf[0].ev_gpu_done = try cuda.Event.init(d, false);
        errdefer s.pf[0].ev_gpu_done.?.deinit();
        s.pf[1].ev_gpu_done = try cuda.Event.init(d, false);
        errdefer s.pf[1].ev_gpu_done.?.deinit();
        if (dec_stage) {
            s.stage_stream = try cuda.Stream.init(d, true);
            s.stage_ev = cuda.Event.init(d, false) catch |e| {
                s.stage_stream.?.deinit();
                return e;
            };
        }
        errdefer if (s.stage_stream) |*st| {
            s.stage_ev.?.deinit();
            st.deinit();
        };

        // Pre-warm Pool V + Pool A round-robin across all layers so every layer starts with >= its floor resident,
        // each layer's hottest (persisted experts.freq) in Pool V
        try s.pools.warmLoad(gpa, d, &s.res, s.entries, s.fd, &s.dec_aio, s.global_freq);

        // Start background prefill prefetch thread + decode L->L+1 look-ahead thread (joined again on a failure)
        s.pf_thread = try std.Thread.spawn(.{}, prefetchWorker, .{s});
        errdefer s.stopPrefetch();
        s.la_thread = try std.Thread.spawn(.{}, lookaheadWorker, .{s});
        return s;
    }

    /// Stops and joins the prefill prefetch thread (after its current read, if any).
    fn stopPrefetch(s: *Slab) void {
        const th = s.pf_thread orelse return;
        _ = std.c.pthread_mutex_lock(&s.pf_mu);
        s.pf_stop = true;
        _ = std.c.pthread_cond_broadcast(&s.pf_cv);
        _ = std.c.pthread_mutex_unlock(&s.pf_mu);
        th.join();
        s.pf_thread = null;
    }

    /// Stops and joins the look-ahead thread.
    fn stopLookahead(s: *Slab) void {
        const th = s.la_thread orelse return;
        _ = std.c.pthread_mutex_lock(&s.la_mu);
        s.la_stop = true;
        _ = std.c.pthread_cond_broadcast(&s.la_cv);
        _ = std.c.pthread_mutex_unlock(&s.la_mu);
        th.join();
        s.la_thread = null;
    }

    pub fn deinit(s: *Slab) void {
        if (s.stage_stream) |st| st.synchronize() catch |e| log.err("expert_slab: stage stream drain failed ({t})", .{e});
        s.drainLookahead();
        s.drainPrefetch();
        s.saveFreq();
        s.stopLookahead();
        s.stopPrefetch();
        if (s.la_ev) |*ev| ev.deinit();
        if (s.la_stream) |*st| st.deinit();
        if (s.dec_ev) |*ev| ev.deinit();
        if (s.pf[0].ev_gpu_done) |*ev| ev.deinit();
        if (s.pf[1].ev_gpu_done) |*ev| ev.deinit();
        if (s.stage_ev) |*ev| ev.deinit();
        if (s.stage_stream) |*st| st.deinit();
        if (s.stage_tp_host.len > 0) _ = s.d.api.cuMemFreeHost(@ptrCast(s.stage_tp_host.ptr));
        if (s.vram_stage) |*v| v.deinit(s.d);
        // A pool is unmapped only once every context that reads into it is torn down (Pool B: sparse prefill's
        // dec_aio and the prefetch's pf_aio; Pool A: decode's dec_aio and look-ahead's la_aio).
        const la_ok = s.la_aio.deinit(s.gpa);
        const dec_ok = s.dec_aio.deinit(s.gpa);
        const pf_ok = s.pf_aio.deinit(s.gpa);
        if (dec_ok and pf_ok) {
            s.pool_b[1].deinit(s.d);
            s.pool_b[0].deinit(s.d);
        } else log.err("expert_slab: Pool B stays mapped: a poisoned AIO context could not be destroyed", .{});
        if (dec_ok and la_ok) s.pools.deinit(s.gpa, s.d) else log.err("expert_slab: Pool A/V stay mapped: a poisoned AIO context could not be destroyed", .{});
        s.res.deinit(s.gpa);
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
        core.closeFd(s.fd);
        s.gpa.free(s.win_picks);
        s.gpa.free(s.la_bias_dev);
        s.gpa.free(s.la_gate_dev);
        s.gpa.free(s.dec_tp_valid);
        s.gpa.free(s.global_freq);
        s.gpa.free(s.freq_path);
        s.gpa.free(s.seen_bits);
        s.gpa.free(s.pf_reqs);
        s.gpa.free(s.reqs_buf);
        s.gpa.free(s.tp_shadow);
        s.gpa.free(s.pf_pick_host);
        s.gpa.free(s.pf[1].cold_off);
        s.gpa.free(s.pf[0].cold_off);
        s.gpa.free(s.entries);
        const gpa = s.gpa;
        gpa.destroy(s);
    }

    /// Thread-safe raw POSIX save of `experts.freq` (safe to invoke from CUDA Graph Host Node callback thread).
    fn saveFreq(s: *Slab) void {
        core.saveFreq(s.freq_path, s.global_freq);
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

    /// Initial pointer table for forms.build("s.L{d}.ex.tp_{g,u,d}"): resident slots get real dev ptrs, cold get slot 0 dummy (always populated before use).
    pub fn fillInitialTp(s: *const Slab, L: u32, proj_idx: u2, shared_ptr: u64, out: []u8) void {
        const Et: usize = s.num_experts;
        const fallback_dev = s.pools.fallbackDev();
        for (0..Et) |e| {
            const key = L * s.num_experts + @as(u32, @intCast(e));
            const ent = s.entries[key];
            const base = s.baseOf(key, fallback_dev);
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

    /// Resident `key`'s GPU address (Pool V or Pool A), else `fallback`.
    inline fn baseOf(s: *const Slab, key: u32, fallback: u64) u64 {
        const l = s.res.resident[key];
        return if (l != none) s.pools.devPtr(l) else fallback;
    }

    /// Resident `l`'s pinned host bytes when it is in Pool A (null in Pool V's GDDR).
    inline fn ramHost(s: *const Slab, l: core.Loc) ?[*]const u8 {
        return if (core.locKind(l) == .ram) s.pools.hostPtr(l) else null;
    }

    /// The VRAM stage emptied for a new call's experts: no layer's tables point into it until a restage of that
    /// layer fully succeeded (stagePrefillTp publishes stage_layer), so a layer-major reuse never reads it early.
    fn resetStage(s: *Slab) void {
        const v = if (s.vram_stage) |*v| v else return;
        v.reset();
        s.stage_layer = none;
    }

    /// `key`'s GPU address for this call's launches: its VRAM-stage copy (cuMemcpyHtoDAsync of its pinned `host`
    /// bytes on `stream`) when it is a host expert that still fits the stage, else `base` (core.stageAt).
    fn stageExpert(s: *Slab, stream: cuda.Stream, key: u32, host: ?[*]const u8, base: u64) !u64 {
        const n = s.entries[key].io_bytes;
        const at = core.stageAt(if (s.vram_stage) |*v| v else null, host != null, n, base);
        if (at.copy) try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(at.dev, host.?, n, stream.handle), "slab.vram_stage");
        return at.dev;
    }

    fn countHit(s: *Slab, l: core.Loc) void {
        s.dec_hits += 1;
        if (core.locKind(l) == .vram) s.dec_vram_hits += 1;
    }

    /// Rewrites resident `key`'s DEVICEMAP decode pointers s.L{L}.ex.tp_{g,u,d}[e] from its current slot.
    fn writeTp(s: *Slab, key: u32) void {
        if (!s.dec_tp_bound) return;
        const L = key / s.num_experts;
        const e = key % s.num_experts;
        const ent = s.entries[key];
        const base = s.pools.devPtr(s.res.resident[key]);
        s.decTpHost(L, 0)[e] = base + ent.w1_off;
        s.decTpHost(L, 1)[e] = base + ent.w3_off;
        s.decTpHost(L, 2)[e] = base + ent.w2_off;
    }

    /// `old_key` left its slot: its layer's decode table and any Pool B half prefetched for that layer are stale.
    fn evicted(s: *Slab, old_key: u32) void {
        if (old_key == none) return;
        const old_L = old_key / s.num_experts;
        s.dec_tp_valid[old_L] = false;
        const old_half: u1 = @intCast(old_L & 1);
        _ = std.c.pthread_mutex_lock(&s.pf_mu);
        defer _ = std.c.pthread_mutex_unlock(&s.pf_mu);
        if (s.pf[old_half].layer == old_L) s.pf[old_half].ready = false;
    }

    /// Cold misses `keys` into reserved Pool A slots `got` (LFU-Clock victims of their size class, never Pool V; the
    /// old occupants evicted) and their read requests into `reqs`. Nothing is published until `commitMisses`.
    fn reserveMisses(s: *Slab, keys: []const u32, got: []core.Admitted, reqs: []AioCtx.ReadReq, cur_gen: u64) !void {
        if (keys.len == 0) return;
        if (s.dec_aio.isPoisoned()) return error.AioContextPoisoned; // before evicting anything: the read would refuse
        if (!s.res.reserveAll(keys, cur_gen, got)) return error.SlabNoVictim;
        for (keys, got, reqs) |key, g, *rq| {
            s.evicted(g.old_key);
            const ent = s.entries[key];
            rq.* = .{ .file_off = ent.file_off, .io_bytes = ent.io_bytes, .dst_host = s.pools.hostPtr(g.loc) };
        }
    }

    /// After their reads succeeded: the misses resident at freq=3 (a gentle admission that survives the first sweeps).
    fn commitMisses(s: *Slab, keys: []const u32, got: []const core.Admitted, cur_gen: u64) void {
        for (keys, got) |key, g| s.res.commit(key, g.loc, core.admit_freq, cur_gen);
    }

    /// After a failed read: the reserved slots freed (quarantined if the AIO context is poisoned: their DMA may still
    /// land), nothing published (the error propagates).
    fn failMisses(s: *Slab, got: []const core.Admitted) void {
        for (got) |g| s.res.failRead(g.loc, s.dec_aio.isPoisoned());
    }

    /// Waits for the prefill prefetch thread to go idle: decode mutates residency only while nothing reads it.
    fn drainPrefetch(s: *Slab) void {
        _ = std.c.pthread_mutex_lock(&s.pf_mu);
        while (s.pf_busy or s.pf_req_layer != none) _ = std.c.pthread_cond_wait(&s.pf_done_cv, &s.pf_mu);
        _ = std.c.pthread_mutex_unlock(&s.pf_mu);
    }

    /// On a 0-miss decode call (the stream idle after the pick sync): at most one Pool A hit of this layer, the
    /// hottest, swapped into Pool V when it leads the Pool V victim by core.promote_margin (both moved experts'
    /// decode pointers rewritten; every layer's resident count unchanged).
    fn promoteHottest(s: *Slab, L: u32, hit_ids: []const u32, cur_gen: u64) !void {
        if (s.plan.vram_slots[0] + s.plan.vram_slots[1] == 0) return;
        var best: core.Loc = none;
        for (hit_ids) |e| {
            if (e >= s.num_experts) continue; // shared expert
            const l = s.res.resident[L * s.num_experts + e];
            if (l == none or core.locKind(l) != .ram) continue;
            if (best == none or s.res.meta(l).freq > s.res.meta(best).freq) best = l;
        }
        if (best == none) return;
        const v = s.res.promotionTarget(best, cur_gen) orelse return;
        const promoted = s.res.meta(best).key;
        const demoted = s.res.meta(v).key;
        try s.pools.promote(s.d, &s.res, s.entries, best, v);
        s.writeTp(promoted);
        if (demoted != none) s.writeTp(demoted);
        memBarrier();
        s.pf_loaded_gm_layer = .{ none, none };
        s.dec_promotions += 1;
    }

    /// Decode hook: async DtoH of `pick` into pinned DEVICEMAP `pick_host`, low-latency spin-wait on cuEventQuery (~2 us),
    /// O_DIRECT Linux AIO straight into Pool A on misses, and direct CPU writes into DEVICEMAP s.L{L}.ex.tp_{g,u,d}.
    pub fn ensureDecode(s: *Slab, r: *run.Runner, c: *const calls.Call) !void {
        s.drainPrefetch();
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
            s.res.age();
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
            const sl = s.res.resident[key];
            if (sl != none) {
                s.res.touch(sl, cur_gen);
                s.countHit(sl);
            } else {
                misses[n_misses] = e;
                n_misses += 1;
                s.dec_misses += 1;
            }
        }

        // Reserve slots and issue one batched O_DIRECT AIO read for all misses; publish them once it succeeded
        if (n_misses > 0) {
            s.pf_loaded_gm_layer = .{ none, none };
            s.dec_tp_valid[L] = false;
            const t0 = monotonicNs();
            var keys: [512]u32 = undefined;
            var got: [512]core.Admitted = undefined;
            for (misses[0..n_misses], keys[0..n_misses]) |e, *k| k.* = L * s.num_experts + e;
            try s.reserveMisses(keys[0..n_misses], got[0..n_misses], s.reqs_buf[0..n_misses], cur_gen);
            const rd_bytes = s.dec_aio.readAll(s.fd, s.reqs_buf[0..n_misses]) catch |err| {
                s.failMisses(got[0..n_misses]);
                return err;
            };
            s.commitMisses(keys[0..n_misses], got[0..n_misses], cur_gen);
            s.dec_nvme_bytes += rd_bytes;
            s.dec_nvme_ns += monotonicNs() -| t0;
            s.dec_tp_valid[L] = false;
        } else try s.promoteHottest(L, unique[0..n_unique], cur_gen);

        // Refresh DEVICEMAP s.L{L}.ex.tp_{g,u,d}[0..Et] directly via CPU stores (0 cuMemcpyHtoD, < 0.5 us!)
        if (!s.dec_tp_valid[L] and s.dec_tp_bound) {
            const Et: usize = s.num_experts;
            const fallback = s.pools.fallbackDev();
            const tg = s.decTpHost(L, 0);
            const tu = s.decTpHost(L, 1);
            const td = s.decTpHost(L, 2);
            for (0..Et) |e| {
                const key = L * s.num_experts + @as(u32, @intCast(e));
                const ent = s.entries[key];
                const base = s.baseOf(key, fallback);
                tg[e] = base + ent.w1_off;
                tu[e] = base + ent.w3_off;
                td[e] = base + ent.w2_off;
            }
            memBarrier();
            s.dec_tp_valid[L] = true;
        }

        s.finishDecodeStats();
    }

    /// Split Hit/Miss MoE GPU+NVMe Overlap for TF_DSV41_X3LD_EPI=1:
    /// Submits O_DIRECT AIO for cold experts immediately, runs Pass 1 (the resident hits + shared expert; with the
    /// VRAM stage, TF_DSV41_DEC_VRAM_STAGE, Pool V hits only) on GPU via x3ld_epi.gateup + x3ld_epi.down while NVMe DMA
    /// (and the Pool A hits' stage copies) run in parallel, then reaps AIO and launches Pass 2 (the cold experts, and
    /// the staged Pool A hits even on a 0-miss layer) into the SAME down ticket buffer (100% bit-exact reduction!).
    pub fn runDecodeEpiSplit(s: *Slab, r: *run.Runner, c: *const calls.Call) !void {
        s.drainPrefetch();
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
        var ticket_words: usize = 1; // i32 arrival counters (block_moe.zig `.epi`)
        for (c.args[24].arg.t.shape) |n| ticket_words *= @intCast(n);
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
            s.res.age();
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
                if (id < s.num_experts and s.res.resident[L * s.num_experts + id] == none) {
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
                        if (s.res.resident[L * s.num_experts + id] == none and la_inflight_map[id] < 0) {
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
            const sl = s.res.resident[key];
            if (sl != none) {
                s.res.meta(sl).pin_gen = cur_gen;
                // Look-ahead hits entered Pool A at freq=1: confirm them to freq=3 and count la_used!
                if (s.res.meta(sl).freq == 1 and s.la_layer == L) {
                    s.res.meta(sl).freq = 3;
                    s.la_used += 1;
                } else if (s.res.meta(sl).freq < 64) {
                    s.res.meta(sl).freq += 1;
                }
                s.countHit(sl);
                // Refresh DEVICEMAP tp_{g,u,d}[id] for this hit right now (< 10 ns)
                const ent = s.entries[key];
                const base = s.pools.devPtr(sl);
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

        // 0 NVMe misses: the stream is idle since the pick sync, so one lazy Pool A -> Pool V promotion first
        if (n_miss == 0) try s.promoteHottest(L, hits[0..n_hit], cur_gen);

        // TF_DSV41_DEC_VRAM_STAGE: Pool A hits (placed after the promotion) move behind the misses into pass 2, which
        // reads them from the VRAM stage copied on stage_stream while pass 1 (Pool V hits + shared expert) runs.
        // Pass 2 = misses[0..n_miss] (NVMe) ++ misses[n_miss..n_p2] (Pool A hits); the down ticket counts every live
        // slot of a row across both passes and its last arrival sums them in slot order: any split is bit-exact.
        const n_ram: usize = if (s.stage_stream == null) 0 else core.movePass2(&hits, &n_hit, &misses, n_miss, &exp_pos, struct {
            s: *const Slab,
            L: u32,
            pub fn isRam(q: @This(), e: u32) bool { // the shared expert (e >= num_experts) stays in pass 1
                return e < q.s.num_experts and core.locKind(q.s.res.resident[q.L * q.s.num_experts + e]) == .ram;
            }
        }{ .s = s, .L = L });
        const n_p2 = n_miss + n_ram;

        // Fast path A: 0 NVMe misses and nothing to stage
        if (n_p2 == 0) {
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
            if (!la_waiting_for_L) s.lookaheadAfter(r, L, x_dev, n_rows, D, n_slots, cur_gen);
            s.finishDecodeStats();
            return;
        }

        // Reserve Pool A victims ONLY for misses NOT already being streamed by la_thread (Pool A of each one's size
        // class, never Pool V); they are published only once their reads succeed, else freed (errdefer below).
        s.pf_loaded_gm_layer = .{ none, none };
        const t0 = monotonicNs();
        var n_dec_reqs: usize = 0;
        var dec_keys: [512]u32 = undefined;
        var dec_got: [512]core.Admitted = undefined;
        for (misses[0..n_miss]) |e| {
            if (la_inflight_map[e] >= 0) continue; // already in-flight on la_thread into pre-allocated Pool A slot!
            dec_keys[n_dec_reqs] = L * s.num_experts + e;
            n_dec_reqs += 1;
        }
        try s.reserveMisses(dec_keys[0..n_dec_reqs], dec_got[0..n_dec_reqs], s.reqs_buf[0..n_dec_reqs], cur_gen);
        var dec_pending: usize = n_dec_reqs; // reserved, not yet published
        var aio_live = false;
        var aio_st: AioCtx.AsyncState = undefined;
        errdefer if (dec_pending > 0) {
            if (aio_live) _ = s.dec_aio.finishAsync(&aio_st) catch 0; // reaped, or the context poisoned
            s.failMisses(dec_got[0..dec_pending]);
        };

        // Fast path B: no pass-1 hits (all cold, rare) -> synchronous AIO + drain la_thread + single launch
        if (n_hit == 0) {
            if (n_dec_reqs > 0) {
                const rd_bytes = try s.dec_aio.readAll(s.fd, s.reqs_buf[0..n_dec_reqs]);
                s.commitMisses(dec_keys[0..n_dec_reqs], dec_got[0..n_dec_reqs], cur_gen);
                dec_pending = 0;
                s.dec_nvme_bytes += rd_bytes;
                s.dec_nvme_ns += monotonicNs() -| t0;
            }
            if (la_waiting_for_L and core.anyInflight(&la_inflight_map, misses[0..n_miss])) {
                s.drainLookahead();
                for (misses[0..n_miss]) |e| {
                    if (la_inflight_map[e] >= 0) {
                        const sl = s.res.resident[L * s.num_experts + e];
                        if (sl != none) {
                            s.res.meta(sl).pin_gen = cur_gen;
                            s.res.meta(sl).freq = 3;
                            s.la_used += 1;
                        }
                    }
                }
            }
            try s.requireResident(L, misses[0..n_miss]);
            for (misses[0..n_miss]) |e| {
                const key = L * s.num_experts + e;
                const ent = s.entries[key];
                const base = s.pools.devPtr(s.res.resident[key]);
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

        // OVERLAP FAST PATH (n_hit > 0 and n_p2 > 0: NVMe misses and/or staged Pool A hits):
        // Step 1: Fire non-blocking O_DIRECT Linux AIO for unpredicted cold experts immediately (~10 us)!
        if (n_dec_reqs > 0) {
            aio_st = try s.dec_aio.startAsync(s.fd, s.reqs_buf[0..n_dec_reqs]);
            aio_live = true;
        }

        // Step 2: Build DEVICEMAP uids/ucount/members for Pass 1 (hits) and Pass 2 (misses + staged Pool A hits) (~2 us)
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
        for (misses[0..n_p2], 0..) |e, u| uids_miss_h[u] = @intCast(e);
        ucount_miss_h[0] = @intCast(n_p2);

        var hit_cnt: [512]u16 = undefined;
        var miss_cnt: [512]u16 = undefined;
        @memset(hit_cnt[0..n_hit], 0);
        @memset(miss_cnt[0..n_p2], 0);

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
        for (0..n_p2) |u| {
            var j: usize = miss_cnt[u];
            while (j < maxm) : (j += 1) mem_miss_h[u * maxm + j] = -1;
        }
        memBarrier();

        // The Pool A hits' copies into the VRAM stage on stage_stream, overlapped with pass 1 and the NVMe reads (the
        // pick sync above drained r.stream: no launch still reads the stage), into pass 2's own tables
        const stp = s.stage_tp_host;
        const Ne: usize = s.num_experts;
        // until r.stream waits on stage_ev, an error return must not leave stage_stream copying (Pool A -> stage)
        var stage_live = false;
        errdefer if (stage_live) s.stage_stream.?.synchronize() catch |e| log.err("expert_slab: stage stream drain failed ({t})", .{e});
        if (n_ram > 0) {
            stage_live = true;
            s.resetStage();
            for (misses[n_miss..n_p2]) |e| {
                const key = L * s.num_experts + e;
                const ent = s.entries[key];
                const sl = s.res.resident[key];
                const base = try s.stageExpert(s.stage_stream.?, key, s.ramHost(sl), s.pools.devPtr(sl));
                stp[e] = base + ent.w1_off;
                stp[Ne + e] = base + ent.w3_off;
                stp[2 * Ne + e] = base + ent.w2_off;
            }
            try s.stage_ev.?.record(s.stage_stream.?);
            _ = r.d.api.cuStreamQuery(s.stage_stream.?.handle);
        }

        // Step 3: Immediately launch Pass 1 (the hits, Pool V only when staged, + shared expert) while NVMe DMA runs!
        // Pass 1 leaves the shared down ticket mid-count until Pass 2 arrives: an error in between zeroes both tickets
        // after Pass 1 (stream order), so the next call's reduction starts from zero.
        var ticket_dirty = true;
        errdefer if (ticket_dirty) {
            const a = r.d.api.cuMemsetD8Async(ticket_dev, 0, ticket_words * @sizeOf(i32), r.stream.handle);
            const b = r.d.api.cuMemsetD8Async(s.ticket_gu_miss_dev, 0, split_ticket_bytes, r.stream.handle);
            if (a != 0 or b != 0) log.err("expert_slab: could not reset the split-decode tickets after an error", .{});
        };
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
            const done = s.dec_aio.finishAsync(&aio_st);
            aio_live = false; // reaped either way
            const rd_bytes = try done;
            s.commitMisses(dec_keys[0..n_dec_reqs], dec_got[0..n_dec_reqs], cur_gen);
            dec_pending = 0;
            s.dec_nvme_bytes += rd_bytes;
            s.dec_nvme_ns += monotonicNs() -| t0;
        }
        if (la_waiting_for_L and core.anyInflight(&la_inflight_map, misses[0..n_miss])) {
            s.drainLookahead();
            for (misses[0..n_miss]) |e| {
                if (la_inflight_map[e] >= 0) {
                    const sl = s.res.resident[L * s.num_experts + e];
                    if (sl != none) {
                        s.res.meta(sl).pin_gen = cur_gen;
                        s.res.meta(sl).freq = 3;
                        s.la_used += 1;
                    }
                }
            }
        }
        try s.requireResident(L, misses[0..n_miss]);

        // Update DEVICEMAP tp_{g,u,d}[e] ONLY for misses (strictly disjoint from Pass 1's hits -> zero data race!)
        for (misses[0..n_miss]) |e| {
            const key = L * s.num_experts + e;
            const ent = s.entries[key];
            const base = s.pools.devPtr(s.res.resident[key]);
            tg[e] = base + ent.w1_off;
            tu[e] = base + ent.w3_off;
            td[e] = base + ent.w2_off;
            if (n_ram > 0) {
                stp[e] = tg[e];
                stp[Ne + e] = tu[e];
                stp[2 * Ne + e] = td[e];
            }
        }
        memBarrier();

        // Step 5: Launch Pass 2 (cold experts + staged Pool A hits) on the same CUDA stream; gateup uses isolated ticket_gu_miss_dev,
        // down shares epi_dn_use.ticket so last arrival reduces all slots [0..slots-1] in fixed order -> exact!
        var g_miss_gu = g_gu_orig;
        g_miss_gu.uids = s.split_dev + off_u_miss * @sizeOf(i32);
        g_miss_gu.ucount = s.split_dev + off_c_miss * @sizeOf(i32);
        g_miss_gu.members = s.split_dev + off_m_miss * @sizeOf(i32);
        g_miss_gu.nexp = n_p2;

        var g_miss_dn = g_dn_orig;
        g_miss_dn.uids = g_miss_gu.uids;
        g_miss_dn.ucount = g_miss_gu.ucount;
        g_miss_dn.members = g_miss_gu.members;
        g_miss_dn.nexp = n_p2;
        if (n_ram > 0) {
            // pass 2 reads its own tables, after the stage copies (a GPU-side wait: no host stall)
            g_miss_gu.tp0 = s.stage_tp_dev;
            g_miss_gu.tp1 = s.stage_tp_dev + Ne * @sizeOf(u64);
            g_miss_dn.tp0 = s.stage_tp_dev + 2 * Ne * @sizeOf(u64);
            g_miss_dn.tp1 = g_miss_dn.tp0;
            try r.stream.wait(s.stage_ev.?);
            stage_live = false; // r.stream orders everything after the copies now
        }

        var epi_gu_miss = epi_gu_use;
        epi_gu_miss.ticket = s.ticket_gu_miss_dev;

        try o.x3ldEpi(g_miss_gu, .gu, 1, epi_gu_miss);
        try o.x3ldEpi(g_miss_dn, down_kind, 1, epi_dn_use);
        ticket_dirty = false;
        _ = r.d.api.cuStreamQuery(r.stream.handle);
        if (n_miss == 0 and !la_waiting_for_L) s.lookaheadAfter(r, L, x_dev, n_rows, D, n_slots, cur_gen); // Pool A hits staged

        if (n_miss > 0) s.dec_split_overlaps += 1;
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

            var failed = false;
            if (n > 0) {
                _ = s.la_aio.readAll(s.fd, s.la_reqs[0..n]) catch {
                    failed = true;
                };
            }

            _ = std.c.pthread_mutex_lock(&s.la_mu);
            s.la_failed = failed;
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

    /// Publishes the finished look-ahead reads (freq=1), or on a failed read frees their reserved slots: unread
    /// bytes are never published (those experts stay misses).
    fn commitLookahead(s: *Slab, cur_gen: u64) void {
        if (!s.la_active) return;
        const L = s.la_layer;
        for (0..s.la_n) |i| {
            const e = s.la_experts[i];
            const victim = s.la_victims[i];
            const key = L * s.num_experts + e;
            // old_key was evicted when the victim was reserved
            if (s.la_failed) s.res.failRead(victim, s.la_aio.isPoisoned()) else s.res.commit(key, victim, 1, cur_gen);
            s.dec_tp_valid[L] = false;
        }
        if (s.la_failed) log.warn("expert_slab: a look-ahead read for layer {d} failed; its experts stay cold", .{L});
        s.la_failed = false;
        s.la_active = false;
        s.la_n = 0;
    }

    /// After the look-ahead drained: every miss of layer `L` this call resident (a failed look-ahead read leaves
    /// one cold, and its unread slot is never launched).
    fn requireResident(s: *const Slab, L: u32, es: []const u32) !void {
        for (es) |e| if (s.res.resident[L * s.num_experts + e] == none) return error.ExpertReadFailed;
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

    /// Zero-contention look-ahead after a 0-miss layer's launches: the SSD is 100% idle, so launch the L+1 router on
    /// la_stream and stream its top predicted cold experts (91% hit rate) during L's MoE + L+1's attention (~2.8 ms)!
    fn lookaheadAfter(s: *Slab, r: *run.Runner, L: u32, x_dev: u64, n_rows: usize, D: usize, n_slots: usize, cur_gen: u64) void {
        if (s.la_max > 0 and x_dev != 0 and L + 1 < s.num_layers and n_rows <= 16) {
            if (s.startLookaheadRouter(r, L + 1, x_dev, n_rows, D, n_slots)) {
                s.dispatchLookaheadPrefetch(L + 1, n_rows, n_slots, cur_gen);
            }
        }
    }

    fn startLookaheadRouter(s: *Slab, r: *run.Runner, next_L: u32, x_dev: u64, n_rows: usize, D: usize, n_slots: usize) bool {
        if (s.la_active or next_L >= s.num_layers or s.la_aio.isPoisoned()) return false; // poisoned: no more reads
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
                if (s.res.resident[next_L * s.num_experts + id] != none) continue;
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

            // Reserve a Pool A slot of e's size class (pin_gen = cur_gen so nothing evicts it while la_thread fills
            // it; key = none until commit)
            const key = next_L * s.num_experts + e;
            const got = s.res.reserve(key, cur_gen, false) orelse break; // speculative: never below any floor
            s.evicted(got.old_key);
            const ent = s.entries[key];
            s.la_experts[chosen_n] = e;
            s.la_victims[chosen_n] = got.loc;
            s.la_reqs[chosen_n] = .{
                .file_off = ent.file_off,
                .io_bytes = ent.io_bytes,
                .dst_host = s.pools.hostPtr(got.loc),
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
                    const sl = s.res.resident[key];
                    if (sl != none and s.res.meta(sl).freq > 2) {
                        s.res.meta(sl).freq -= 1;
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
            log.info("expert_slab decode: calls={d} hit={d:.1}% ({d}/{d}: vram {d}, ram {d}, nvme miss {d}) promotions={d} nvme={d:.2} GiB avg={d:.2}ms/layer ({d:.2} GB/s) overlaps={d} pruned={d} la={d}/{d} ({d:.0}%) heat_rb={d}", .{
                s.dec_calls,
                hit_pct,
                s.dec_hits,
                tot,
                s.dec_vram_hits,
                s.dec_hits - s.dec_vram_hits,
                s.dec_misses,
                s.dec_promotions,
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
        const reqs = s.pf_reqs;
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
            @memset(s.pf[half].cold_off, core.none64);
            s.pool_b[half].reset();
            var n_reqs: usize = 0;
            var failed = false;

            for (0..s.num_experts) |e_us| {
                const e: u32 = @intCast(e_us);
                const key = L * s.num_experts + e;
                if (s.res.resident[key] != none) continue; // already in Pool V / Pool A!
                const ent = s.entries[key];
                const off = s.pool_b[half].bump(ent.io_bytes) orelse {
                    failed = true;
                    break;
                };
                s.pf[half].cold_off[e] = off;
                reqs[n_reqs] = .{
                    .file_off = ent.file_off,
                    .io_bytes = ent.io_bytes,
                    .dst_host = s.pool_b[half].hostPtr(off),
                };
                n_reqs += 1;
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

    /// A context that reads into Pool B (sparse prefill: dec_aio; dense prefetch: pf_aio) was poisoned: its reads
    /// may still land there, so no prefill may stage or use Pool B again.
    fn poolBPoisoned(s: *const Slab) bool {
        return s.dec_aio.isPoisoned() or s.pf_aio.isPoisoned();
    }

    fn kickPrefetch(s: *Slab, L: u32, half: u1) !void {
        // Wait for any previous prefetch to finish before mutating Pool B[half]
        _ = std.c.pthread_mutex_lock(&s.pf_mu);
        while (s.pf_busy or s.pf_req_layer != none) {
            _ = std.c.pthread_cond_wait(&s.pf_done_cv, &s.pf_mu);
        }
        _ = std.c.pthread_mutex_unlock(&s.pf_mu);
        if (s.poolBPoisoned()) return error.AioContextPoisoned; // the prefetch just waited on may have poisoned pf_aio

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
        if (s.poolBPoisoned()) return error.AioContextPoisoned;
        const half: u1 = @intCast(L & 1);
        const Et: usize = s.num_experts;

        // Fence: a half staged for an earlier layer had all of that layer's routed kernels enqueued on r.stream
        // before this layer's gm_ticket, whichever op consumed them (moe_sum, or combine_add when it records no
        // event), so an event here covers their reads before the half is refilled (kickPrefetch waits on it).
        for (&s.pf) |*h| if (h.staged and h.layer != L) {
            try h.ev_gpu_done.?.record(r.stream);
            h.ev_recorded = true;
            h.staged = false;
        };

        // Layer-major fast reuse: Pool B[half] and s.L{L}.gm.{tg,tu,td} already hold layer L for segments 1..M-1!
        // (and, with a VRAM stage, the stage still holds layer L: nothing staged another layer since)
        if (s.pf_force_dense and s.pf_loaded_gm_layer[half] == L and s.pf[half].layer == L and s.pf[half].ready and !s.pf[half].failed and (s.vram_stage == null or s.stage_layer == L)) {
            s.pf_reuses += 1;
            return;
        }

        // Fast sparse path for short/medium prompts (e.g. chat prompts, incremental agent turns <= 1024 tokens)
        if (!s.pf_force_dense and pf_rows <= sparse_prefill_max_rows and pf_pick_dev != 0 and pf_pick_count > 0 and pf_pick_count <= s.pf_pick_host.len) {
            const t0 = std.Io.Clock.awake.now(s.io).toNanoseconds();
            // Ensure any previous background prefetcher using Pool B has finished and GPU finished reading Pool B[half]
            _ = std.c.pthread_mutex_lock(&s.pf_mu);
            while (s.pf_busy or s.pf_req_layer != none) _ = std.c.pthread_cond_wait(&s.pf_done_cv, &s.pf_mu);
            if (s.poolBPoisoned()) { // the prefetch just waited on may have poisoned pf_aio
                _ = std.c.pthread_mutex_unlock(&s.pf_mu);
                return error.AioContextPoisoned;
            }
            s.pf[half].ready = false;
            s.pf[half].layer = none;
            s.pf_loaded_gm_layer[half] = none;
            _ = std.c.pthread_mutex_unlock(&s.pf_mu);

            try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(s.pf_pick_host.ptr, pf_pick_dev, pf_pick_count * @sizeOf(i32), r.stream.handle), "slab.pf_pick_dtoh");
            try r.stream.synchronize();
            s.pf[half].ev_recorded = false; // stream is now synchronized, GPU is 100% done with Pool B[half]

            @memset(s.seen_bits, 0);
            @memset(s.pf[half].cold_off, core.none64);
            s.pool_b[half].reset();
            var n_reqs: usize = 0;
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
                if (s.res.resident[key] != none) {
                    s.pf_hits += 1;
                } else {
                    s.pf_misses += 1;
                    const ent = s.entries[key];
                    const off = s.pool_b[half].bump(ent.io_bytes) orelse {
                        overflow = true;
                        break;
                    };
                    s.pf[half].cold_off[e] = off;
                    s.reqs_buf[n_reqs] = .{
                        .file_off = ent.file_off,
                        .io_bytes = ent.io_bytes,
                        .dst_host = s.pool_b[half].hostPtr(off),
                    };
                    n_reqs += 1;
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

            _ = try s.stagePrefillTp(r, L, half, s.seen_bits);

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
        if (s.poolBPoisoned()) return error.AioContextPoisoned;
        if (!ok) return error.PrefillSlabReadFailed;
        s.pf_wait_ns += @intCast(@max(0, std.Io.Clock.awake.now(s.io).toNanoseconds() - t0));

        // Build and upload s.L{L}.gm.{tg,tu,td} (9 KiB HtoDAsync)
        const resident = try s.stagePrefillTp(r, L, half, null);
        s.pf_hits += resident;
        s.pf_misses += Et - resident;
        s.pf_loaded_gm_layer[half] = L;

        // Immediately kick background prefetch for next_L into the OTHER Pool B half while GPU runs layer L (only if
        // it is the other half: a same-parity next_L, e.g. an explicit layer permutation, would overwrite L's half)
        if (next_L) |nl| {
            if (nl < s.num_layers and (nl & 1) != (L & 1)) {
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

    /// Layer L's s.L{L}.gm.{tg,tu,td} on r.stream: each expert's GPU address (Pool V / Pool A resident, else its Pool
    /// B[half] copy, else an address no launch reads), the host ones that fit staged into the VRAM stage first.
    /// `picked` (sparse prefill's bitset): only those are staged; null (dense): every expert. Returns the residents.
    fn stagePrefillTp(s: *Slab, r: *run.Runner, L: u32, half: u1, picked: ?[]const u64) !usize {
        // the copies below read Pool B[half]: fenced from the first one on, even if a later one fails; and no reuse of
        // this half's tables or the stage is authorized until every copy and upload below succeeded
        s.pf[half].staged = true;
        s.pf_loaded_gm_layer[half] = none;
        s.resetStage();
        const Et: usize = s.num_experts;
        const fallback = s.pools.fallbackDev();
        const tg = s.tp_shadow[0..Et];
        const tu = s.tp_shadow[Et .. 2 * Et];
        const td = s.tp_shadow[2 * Et .. 3 * Et];
        var resident: usize = 0;
        for (0..Et) |e| {
            const key = L * s.num_experts + @as(u32, @intCast(e));
            const ent = s.entries[key];
            const res_sl = s.res.resident[key];
            const cold = s.pf[half].cold_off[e];
            const want = if (picked) |bits| bits[e >> 6] & (@as(u64, 1) << @intCast(e & 63)) != 0 else true;
            const host: ?[*]const u8 = if (!want) null else if (res_sl != none) s.ramHost(res_sl) else if (cold != core.none64) s.pool_b[half].hostPtr(cold) else null;
            const base = try s.stageExpert(r.stream, key, host, if (res_sl != none) s.pools.devPtr(res_sl) else if (cold != core.none64) s.pool_b[half].devPtr(cold) else fallback);
            if (res_sl != none) resident += 1;
            tg[e] = base + ent.w1_off;
            tu[e] = base + ent.w3_off;
            td[e] = base + ent.w2_off;
        }
        // uploadAsync owns a pinned copy of each table until the stream passes it: tp_shadow is free to rewrite at once
        var nb: [64]u8 = undefined;
        const bytes = Et * @sizeOf(u64);
        for ([_][]const u8{ "tg", "tu", "td" }, [_][]u64{ tg, tu, td }) |nm, tab| {
            if (r.addressOf(try std.fmt.bufPrint(&nb, "s.L{d}.gm.{s}", .{ L, nm }))) |dst|
                try cuda.DeviceBuffer.uploadAsync(.{ .d = r.d, .ptr = dst, .len = bytes }, 0, std.mem.sliceAsBytes(tab), r.stream.handle);
        }
        if (s.vram_stage != null) s.stage_layer = L; // every copy and upload in: the stage holds layer L
        return resident;
    }

    /// Record completion event for layer `L`'s MoE so Pool B[L&1] is safely reusable by layer L+2 (the earliest
    /// point, on the moe_sum path; every other path is covered by ensurePrefillLayer's fence).
    pub fn markPrefillLayerDone(s: *Slab, r: *run.Runner, L: u32) !void {
        if (L >= s.num_layers) return;
        const half: u1 = @intCast(L & 1);
        if (s.pf[half].ev_gpu_done) |ev| {
            try ev.record(r.stream);
            s.pf[half].ev_recorded = true;
            s.pf[half].staged = false;
        }
    }
};
