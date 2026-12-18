//! Sequential Layer-Major Multi-Segment Prefill (`TF_DSV41_PF_LM_BATCH`, default 8 with NVMe expert slab).
//!
//! For prompts spanning M >= 2 CED encoder segments (e.g. 8K..64K+ tokens), standard segment-major prefill
//! streams all ~180 cold experts of layers 0..19 from NVMe M separate times (56 GiB x M).
//! Layer-major prefill flips the loop: at each layer L (0..D), Pool B loads L's cold experts ONCE and all
//! M segments execute layer L sequentially (strictly causal KV writes + per-layer ratio-2 carry handoff),
//! while layer L+1 streams into the other Pool B half in the background.
//!
//! All M segments share the single K4 workspace for intra-layer scratch; only the ~225 MiB per-segment
//! cross-layer carrier roles (w.x0, L.recv.moe, w.c0/c1, w.pos*, w.lo, w.sel*/cnt*, w.cand) are swapped
//! via zero-copy pointer updates in Runner.addrs before each segment's layer slice.

const std = @import("std");
const quiet = @import("builtin").is_test;
const cuda = @import("cuda");
const calls = @import("block_calls.zig");
const buffers = @import("buffers.zig");
const block_prefill = @import("block_prefill.zig");
const image_opts = @import("image_opts.zig");
const longpf = @import("longpf.zig");
const graphs = @import("graphs.zig");
const fwd = @import("forward.zig");
const pf = @import("forward_prefill.zig");
const pf_k4 = @import("forward_prefill_k4.zig");
const pf_glue = @import("forward_prefill_glue.zig");
const pf_finish = @import("forward_prefill_finish.zig");
const Forward = fwd.Forward;
const K4 = pf_k4.K4;

const log = std.log.scoped(.dsv41);

pub const max_batch: usize = 16;
const min_seg_rows: usize = 33; // > split_rows (32) so mhc_pf runs in-place on w.x0 (no w.x1)

/// Configured layer-major macro-batch size (segments per NVMe sweep). 1 = off (standard segment-major).
pub fn batchSize(f: *const Forward) u32 {
    const def: u32 = if (f.expert_slab != null) 8 else 1;
    const raw = @import("sys").environment.read(u32, "TF_DSV41_PF_LM_BATCH", def) catch def;
    if (raw <= 1) return 1;
    return @min(raw, @as(u32, max_batch));
}

const RoleSlot = struct {
    name: []const u8, // bound role name in r.addrs (either bare or k4~)
    offset: u64,
    bytes: u64,
};

/// Lazily allocated per-segment carrier buffers for layer-major prefill.
pub const Bank = struct {
    roles: std.ArrayList(RoleSlot) = .empty,
    per_seg_bytes: u64 = 0,
    segs: [max_batch]?cuda.DeviceBuffer = @splat(null),
    built: bool = false,
    batches_run: u64 = 0,

    pub fn deinit(b: *Bank, gpa: std.mem.Allocator) void {
        b.releaseBuffers();
        for (b.roles.items) |rs| gpa.free(rs.name);
        b.roles.deinit(gpa);
        b.built = false;
        b.per_seg_bytes = 0;
    }

    pub fn releaseBuffers(b: *Bank) void {
        for (&b.segs) |*slot| {
            if (slot.*) |*buf| buf.free();
            slot.* = null;
        }
    }

    fn addRole(b: *Bank, gpa: std.mem.Allocator, r: *const @import("run.zig").Runner, keep: *const block_prefill.Keep, wp: *const buffers.Plan, bare: []const u8, fallback_bytes: u64) !void {
        const use_bare = keep.contains(bare);
        const owned_name = if (use_bare) try gpa.dupe(u8, bare) else try block_prefill.ownRole(gpa, bare, K4.tag);
        errdefer gpa.free(owned_name);
        if (r.addressOf(owned_name) == null) {
            // Try the opposite form just in case
            gpa.free(owned_name);
            const alt = if (use_bare) try block_prefill.ownRole(gpa, bare, K4.tag) else try gpa.dupe(u8, bare);
            if (r.addressOf(alt) == null) {
                gpa.free(alt);
                return;
            }
            const sz = @max(wp.sizes.get(alt) orelse 0, fallback_bytes);
            const off = b.per_seg_bytes;
            b.per_seg_bytes += std.mem.alignForward(u64, @max(sz, 256), 256);
            try b.roles.append(gpa, .{ .name = alt, .offset = off, .bytes = sz });
            return;
        }
        const sz = @max(wp.sizes.get(owned_name) orelse 0, fallback_bytes);
        const off = b.per_seg_bytes;
        b.per_seg_bytes += std.mem.alignForward(u64, @max(sz, 256), 256);
        try b.roles.append(gpa, .{ .name = owned_name, .offset = off, .bytes = sz });
    }

    fn ensureLayout(b: *Bank, f: *Forward) !void {
        if (b.built) return;
        const st = pf.state(f);
        const wp = &(st.k4ws.plan orelse return error.Unsupported);
        const r = f.runner;
        const keep = &st.k4ws.keep;
        const gpa = f.gpa;
        const n: u64 = K4.rows;
        const D: u64 = f.cfg.hidden;
        const W: u64 = f.comm.world();
        const k: u64 = f.cfg.index_topk;
        const cb: u64 = f.cfg.candidate_blocks;

        try b.addRole(gpa, r, keep, wp, "w.x0", n * 4 * D * 2);
        try b.addRole(gpa, r, keep, wp, "L.recv.moe", W * n * D * 2);
        try b.addRole(gpa, r, keep, wp, "w.c0.pre", n * 4 * 4);
        try b.addRole(gpa, r, keep, wp, "w.c0.post", n * 4 * 4);
        try b.addRole(gpa, r, keep, wp, "w.c0.comb", n * 16 * 4);
        try b.addRole(gpa, r, keep, wp, "w.c1.pre", n * 4 * 4);
        try b.addRole(gpa, r, keep, wp, "w.c1.post", n * 4 * 4);
        try b.addRole(gpa, r, keep, wp, "w.c1.comb", n * 16 * 4);
        try b.addRole(gpa, r, keep, wp, "w.pos", 4);
        try b.addRole(gpa, r, keep, wp, "w.pos64", n * 8);
        try b.addRole(gpa, r, keep, wp, "w.lo", n * 4);
        try b.addRole(gpa, r, keep, wp, "w.cand", n * cb * 4);

        var nb: [32]u8 = undefined;
        for (f.cfg.index_sources.items()) |src| {
            const sel = try std.fmt.bufPrint(&nb, "w.sel{d}", .{src});
            try b.addRole(gpa, r, keep, wp, sel, n * k * 4);
            const cnt = try std.fmt.bufPrint(&nb, "w.cnt{d}", .{src});
            try b.addRole(gpa, r, keep, wp, cnt, n * 4);
        }
        b.built = true;
    }

    fn ensureCapacity(b: *Bank, d: *const cuda.Driver, want_m: usize, floor_gib: f64) !usize {
        var ready_m: usize = 0;
        for (0..want_m) |j| {
            if (b.segs[j] != null) {
                ready_m = j + 1;
                continue;
            }
            const need_gib = @as(f64, @floatFromInt(b.per_seg_bytes)) / (1 << 30);
            if (graphs.memAvailableGiB()) |avail| {
                if (avail - need_gib < floor_gib) break;
            }
            b.segs[j] = cuda.DeviceBuffer.alloc(d, b.per_seg_bytes) catch break;
            ready_m = j + 1;
        }
        return ready_m;
    }
};

const SegMeta = struct {
    ids: []const u32,
    start: u64,
    n: u32,
    tail: pf.Tail,
    cs: []calls.Call,
    marks: std.ArrayList(usize),
};

/// Try running M >= 2 consecutive CED encoder segments from `ids` in sequential layer-major order.
/// Returns the number of tokens consumed, or null to fall back to standard single-segment prefill.
pub fn segmentBatch(f: *Forward, ids: []const u32, seg: usize) !?usize {
    const st = pf.state(f);
    const slab = f.expert_slab orelse return null;
    if (st.mode != .replay or !st.k4 or !st.ws_ok or f.front_stage or f.comm.world() != 1) return null;
    const want_max: usize = batchSize(f);
    if (want_max < 2) return null;
    if (ids.len <= min_seg_rows) return null;

    // Plan up to want_max consecutive segments (each > 32 rows so mhc_pf runs in-place on w.x0).
    var lens: [max_batch]usize = undefined;
    var total_n: usize = 0;
    var m_plan: usize = 0;
    while (m_plan < want_max and total_n < ids.len) {
        const left = ids.len - total_n;
        const n_j = pf.singleRows(left, st.mode, f.opts.prefill_rows, seg);
        if (n_j < min_seg_rows) break;
        if (image_opts.hasImage(ids[total_n .. total_n + n_j])) break;
        lens[m_plan] = n_j;
        total_n += n_j;
        m_plan += 1;
    }
    if (m_plan < 2) return null;

    // Acquire K4 workspace first so all k4~ roles are bound in r.addrs.
    try pf_k4.k4Acquire(f);
    try st.lm.ensureLayout(f);
    const hard_floor = (try pf_k4.wsFloorGiB()) + 0.5;
    const m = try st.lm.ensureCapacity(f.runner.d, m_plan, hard_floor);
    if (m < 2) return null;

    // Recompute exact total tokens for the actually available M segments.
    total_n = 0;
    for (lens[0..m]) |nj| total_n += nj;
    const batch_ids = ids[0..total_n];

    var sa = std.heap.ArenaAllocator.init(f.gpa);
    defer sa.deinit();
    const a = sa.allocator();
    const layers = try pf.encoderLayers(f, try f.backbone(a));
    if (layers.len < 2) return null;

    const batch_start = f.slot.pos;
    try pf.reserve(f, batch_start + total_n);

    // Emit each segment's marked program into K4 namespace and compute its Engram lookback tail.
    var segs: [max_batch]SegMeta = undefined;
    var cur_off: usize = 0;
    var sim_slot = f.slot;
    for (0..m) |j| {
        const nj = lens[j];
        const seg_ids = batch_ids[cur_off .. cur_off + nj];
        const seg_start = batch_start + cur_off;
        var tail: pf.Tail = .{ .len = sim_slot.tail_len };
        @memcpy(tail.ids[0..tail.len], sim_slot.tail[0..sim_slot.tail_len]);
        if (f.engram) |h| pf_finish.tailOf(&sim_slot, seg_ids, h.max_ngram - 1);

        const o = pf_k4.k4Options(image_opts.segmentOptions(f, seg_ids));
        var marks: std.ArrayList(usize) = .empty;
        const plain = block_prefill.emitReplayMarked(a, f.cfg, f.widths, o, layers, @intCast(nj), @intCast(seg_start), .encoder, &marks) catch |e| switch (e) {
            error.Unsupported => return null,
            else => return e,
        };
        // Expect 2*(layers.len - 1) marks: MoE of layer 0, then (attn, moe) of layers 1..layers.len-2, then attn of layer D.
        if (marks.items.len != 2 * (layers.len - 1)) return null;
        const cs = try block_prefill.ownCallsKeep(a, plain, K4.tag, &st.k4ws.keep);
        if (st.k4ws.alias) try @import("prefill_scratch.zig").validate(cs);

        segs[j] = .{
            .ids = seg_ids,
            .start = seg_start,
            .n = @intCast(nj),
            .tail = tail,
            .cs = cs,
            .marks = marks,
        };
        cur_off += nj;
    }

    // Save original r.addrs entries for all swapped carrier roles and restore unconditionally on exit.
    const n_roles = st.lm.roles.items.len;
    const saved_addrs = try a.alloc(u64, n_roles);
    for (st.lm.roles.items, 0..) |rs, ri| {
        saved_addrs[ri] = f.runner.addressOf(rs.name) orelse return error.Unbound;
    }
    defer {
        for (st.lm.roles.items, 0..) |rs, ri| {
            if (f.runner.addrs.getPtr(rs.name)) |ptr| ptr.* = saved_addrs[ri];
        }
    }

    // Swap K4 workspace send / gathered buffers while the batch runs.
    std.mem.swap(?cuda.DeviceBuffer, &f.send, &st.k4ws.send);
    std.mem.swap(?cuda.DeviceBuffer, &f.gathered, &st.k4ws.gathered);
    defer {
        std.mem.swap(?cuda.DeviceBuffer, &f.send, &st.k4ws.send);
        std.mem.swap(?cuda.DeviceBuffer, &f.gathered, &st.k4ws.gathered);
    }

    const orig_tail_len = f.slot.tail_len;
    const orig_tail = f.slot.tail;
    errdefer {
        f.slot.pending = null;
        f.slot.tail_len = orig_tail_len;
        @memcpy(f.slot.tail[0..orig_tail_len], orig_tail[0..orig_tail_len]);
    }

    // Map VMM paged RoPE chunks covering the entire M-segment batch before entering the layer-major loop.
    if (f.paged_rope != null) {
        try f.ensureRopeRanges(&.{.{ .lo = batch_start, .hi = batch_start + cur_off }});
    }

    // Enable layer-major dense Pool B reuse across segments 0..M-1!
    slab.pf_force_dense = true;
    defer slab.pf_force_dense = false;

    // Only layers[0 .. layers.len - 1] run MoE in .encoder (layers[layers.len - 1] is CED encoderEnd: site+compressor only).
    st.layers = layers[0 .. layers.len - 1];
    f.runner.glue = .{ .ctx = f, .run = pf_glue.glueFn };

    const carry_row_bytes: usize = 4 * 2 * @as(usize, f.cfg.head_dim);
    var nb: [64]u8 = undefined;

    // Layer-major outer loop: read layer L's cold experts ONCE, run all M segments through layer L!
    for (layers, 0..) |L, i| {
        const is_r2_source = (i + 1 < layers.len) and f.cfg.isKvSource(L) and f.cfg.compressRatio(L) == 2;
        const proj_addr: u64 = if (is_r2_source)
            f.runner.addressOf(try std.fmt.bufPrint(&nb, "w." ++ K4.tag ++ "L{d}.proj", .{L})) orelse
                f.runner.addressOf(try std.fmt.bufPrint(&nb, "w.L{d}.proj", .{L})) orelse return error.Unbound
        else
            0;
        const carry_addr: u64 = if (is_r2_source)
            f.runner.addressOf(try std.fmt.bufPrint(&nb, "s.L{d}.carry", .{L})) orelse return error.Unbound
        else
            0;

        for (0..m) |j| {
            // Bind segment j's carrier buffers into r.addrs (zero GPU copies, ~50ns CPU).
            const base = st.lm.segs[j].?.ptr;
            for (st.lm.roles.items) |rs| {
                f.runner.addrs.getPtr(rs.name).?.* = base + rs.offset;
            }

            // Set segment j's host view (ids, pending positions, Engram lookback tail, layer index).
            const sg = &segs[j];
            f.ids = sg.ids;
            f.slot.pending = .{ .start = sg.start, .n = sg.n };
            f.slot.tail_len = sg.tail.len;
            @memcpy(f.slot.tail[0..sg.tail.len], sg.tail.items());
            st.moe = i;
            st.layer = L;

            // Slice segment j's calls for layer i.
            const c0: usize = if (i == 0) 0 else sg.marks.items[2 * i - 1];
            const c1: usize = if (i + 1 < layers.len) sg.marks.items[2 * i + 1] else sg.cs.len;
            try longpf.window(&st.long, f.gpa, f.runner, f.kv, sg.start, sg.cs[c0..c1]);

            // Propagate ratio-2 KV compressor carry from segment j's last row so segment j+1 (and commit) sees it!
            if (is_r2_source) {
                try pf_glue.copy(f.runner, carry_addr, proj_addr + (@as(u64, sg.n) - 1) * carry_row_bytes, carry_row_bytes);
            }
        }
    }

    if (f.runner.prof) |pr| pr.prefillRows(@intCast(total_n), false);

    // Commit the entire M-segment batch identically to commitRoles (carries are already updated from seg M-1!).
    f.ids = batch_ids;
    f.slot.pending = .{ .start = batch_start, .n = @intCast(total_n) };
    if (f.sess) |x| if (x.reserve) |reserve_fn| try reserve_fn(x.ptr, batch_ids);
    if (f.engram) |h| {
        f.slot.tail_len = orig_tail_len;
        @memcpy(f.slot.tail[0..orig_tail_len], orig_tail[0..orig_tail_len]);
        pf_finish.tailOf(&f.slot, batch_ids, h.max_ngram - 1);
    }
    f.slot.pos = batch_start + total_n;
    f.slot.pending = null;
    if (f.sess) |x| try x.commit(x.ptr, batch_ids);
    f.slot.ced.extend(batch_start, batch_ids);
    f.last_rows = 0;
    st.taps_at = batch_start;
    st.taps_rows = 0;

    st.lm.batches_run += 1;
    if (!quiet and (st.lm.batches_run <= 8 or st.lm.batches_run % 16 == 0)) {
        log.info("prefill layer-major: batch #{d} ran {d} segments ({d} tokens, carrier {d} MiB x {d}) in 1 NVMe sweep", .{
            st.lm.batches_run,
            m,
            total_n,
            st.lm.per_seg_bytes >> 20,
            m,
        });
    }
    return total_n;
}
