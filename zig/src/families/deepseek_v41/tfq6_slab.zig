//! NVMe expert slab for TFQ6 MoE checkpoints (`moe_L??.tffp6`, e.g. TFQ-Micro v2) at TP=1, behind
//! TF_DSV41_EXPERT_CACHE_GIB: Kernels.loadTfq6Moe keeps its full-VRAM upload when that is unset.
//!
//! - Each expert's [gate | up | down] words sit 64-byte aligned in one 4 KiB-aligned run of `tfq6_experts.nvme`
//!   (index `tfq6_experts.idx`, built once from the shards, checked against them on every boot).
//! - Each layer's scales and S_u/S_v stay in VRAM; its `ExpertMeta[experts]` lives in DEVICEMAP memory, and
//!   `MoeLayer.words` is the constant `word_base_addr`: an expert resident at GPU address `base` (Pool V, Pool A or
//!   Pool B) gets `word_off = (base + part_off - word_base_addr) / 4`, so the unchanged kernels' `words + word_off`
//!   lands on it (64-bit offsets, no kernel change).
//! - `ensureLayer` runs before each layer's `launchMoe` (kernels_replay_release.zig): it reads the picks back, keeps
//!   Pool V / Pool A hits, reads decode misses (<= 64 rows) into Pool A (LFU-Clock, never evicting Pool V) and a
//!   prefill's cold experts into Pool B, then rewrites the picked experts' word offsets. A picked expert's meta is
//!   always rewritten before its launch, so a stale Pool B or evicted address is never read.

const std = @import("std");
const cuda = @import("cuda");
const core = @import("slab_core.zig");
const fmt = cuda.tfq6_format;
const moe_rt = cuda.tfq6.moe_rt;

const log = std.log.scoped(.dsv41_slab);

pub const magic = "DSV41TQ6";
pub const pack_base = "tfq6_experts";
/// `MoeLayer.words` under the slab: every expert's words are addressed relative to it.
pub const word_base_addr: u64 = 4096;
/// Up to this many rows a call is decode (misses fill Pool A); above it, prefill (cold experts stream via Pool B).
pub const decode_max_rows: usize = 64;

/// The word offset `words + word_off` (u32 words from `word_base_addr`) that addresses byte `base_dev + part_off`.
pub fn wordOff(base_dev: u64, part_off: u32) u64 {
    const addr = base_dev + part_off;
    std.debug.assert(addr >= word_base_addr and addr % 4 == 0);
    return (addr - word_base_addr) >> 2;
}

pub const Tfq6Slab = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    num_layers: u32,
    num_experts: u32,
    fd: core.fd_t,
    entries: []core.Entry,
    plan: core.SizeClassPlan,
    res: core.Residency,
    pools: core.Pools,
    pool_b: core.ByteSlab,
    pool_b_ev: cuda.Event,
    pool_b_pending: bool = false,
    aio: core.AioCtx,
    metas: []cuda.HostBuffer, // [layer] DEVICEMAP ExpertMeta[num_experts]
    scales: []cuda.DeviceBuffer,
    su_sv: []?cuda.DeviceBuffer,
    pick_host: ?cuda.HostBuffer = null,
    pick_ev: cuda.Event,
    reqs: []core.AioCtx.ReadReq,
    seen: []u64,
    uniq: []u32,
    keys: []u32, // a decode call's missed keys
    got: []core.Admitted, // their reserved Pool A slots
    uploaded: u32 = 0, // layers whose scales, S_u/S_v and metas are uploaded
    freq_path: [:0]u8,
    global_freq: []u16,
    gen: u64 = 1,

    calls: u64 = 0,
    vram_hits: u64 = 0,
    ram_hits: u64 = 0,
    misses: u64 = 0,
    promotions: u64 = 0,
    nvme_bytes: u64 = 0,
    nvme_ns: u64 = 0,
    pf_cold: u64 = 0,

    /// Builds or opens the pack under TF_DSV41_EXPERT_PACK (else `<pack_dir>/.dsv41-nvme-tfq6`), uploads each layer's
    /// scales and S_u/S_v, sizes the pools from `cache_gib` (+ TF_DSV41_VRAM_CACHE_GIB) and fills `layers`. A pack
    /// whose layout or content hash disagrees with the shards is rebuilt from them.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, model_dir: []const u8, num_layers: u32, num_experts: u32, dims: u32, inter: u32, cache_gib: f64, layers: []cuda.tfq6.MoeLayer) !*Tfq6Slab {
        std.debug.assert(layers.len == num_layers);
        const total: usize = @as(usize, num_layers) * num_experts;
        const pack_dir = try core.packDirEnv(gpa, model_dir, ".dsv41-nvme-tfq6");
        defer gpa.free(pack_dir);

        const s = try gpa.create(Tfq6Slab);
        errdefer gpa.destroy(s);
        s.* = .{ .gpa = gpa, .d = d, .num_layers = num_layers, .num_experts = num_experts, .fd = -1, .entries = &.{}, .plan = undefined, .res = undefined, .pools = undefined, .pool_b = undefined, .pool_b_ev = undefined, .aio = undefined, .metas = &.{}, .scales = &.{}, .su_sv = &.{}, .pick_ev = undefined, .reqs = &.{}, .seen = &.{}, .uniq = &.{}, .keys = &.{}, .got = &.{}, .freq_path = undefined, .global_freq = &.{} };

        s.metas = try gpa.alloc(cuda.HostBuffer, num_layers);
        errdefer gpa.free(s.metas);
        s.scales = try gpa.alloc(cuda.DeviceBuffer, num_layers);
        errdefer gpa.free(s.scales);
        s.su_sv = try gpa.alloc(?cuda.DeviceBuffer, num_layers);
        errdefer gpa.free(s.su_sv);
        errdefer s.freeLayers();

        // One pass uploads every layer and yields the checkpoint's content hash and expert layouts; the pack named by
        // that hash is opened, or (absent / stale) built by a second, write-only pass and published under it.
        const lays = try gpa.alloc(core.Layout, total);
        defer gpa.free(lays);
        const hash = try s.shardPass(io, model_dir, dims, inter, null, lays, layers);
        var pk = (try core.openPack(gpa, io, pack_dir, pack_base, magic, num_layers, num_experts, &hash)) orelse blk: {
            var w = try core.PackWriter.create(gpa, io, pack_dir, pack_base, total);
            defer w.deinit();
            const again = try s.shardPass(io, model_dir, dims, inter, &w, lays, null);
            if (!std.mem.eql(u8, &again, &hash)) return error.Tfq6ShardsChangedDuringPack;
            try w.finish(magic, num_layers, num_experts, hash);
            break :blk (try core.openPack(gpa, io, pack_dir, pack_base, magic, num_layers, num_experts, &hash)) orelse return error.PackPublishFailed;
        };
        if (!core.layoutsMatch(pk.entries, lays)) {
            log.err("tfq6 slab: pack entries disagree with the shards' expert layouts in {s}", .{model_dir});
            pk.deinit(gpa);
            return error.PackLayoutMismatch;
        }
        s.entries = pk.entries;
        errdefer gpa.free(s.entries);
        s.fd = pk.fd;
        errdefer core.closeFd(s.fd);
        // Cleared by the AIO context's teardown below (errdefers unwind in reverse) when warmLoad poisoned it and it
        // could not be destroyed: its reads may still land, so the pools stay mapped.
        var pools_safe = true;
        var sz = try core.Sized.init(gpa, d, "tfq6 slab", s.entries, num_layers, num_experts, cache_gib, 1);
        errdefer if (pools_safe) sz.deinit(gpa, d) else sz.res.deinit(gpa);
        s.plan = sz.plan;
        s.res = sz.res;
        s.pools = sz.pools;
        s.pool_b = try core.ByteSlab.alloc(d, s.plan.pool_b_half_bytes);
        errdefer if (pools_safe) s.pool_b.deinit(d);
        s.pool_b_ev = try cuda.Event.init(d, false);
        errdefer s.pool_b_ev.deinit();
        s.pick_ev = try cuda.Event.init(d, false);
        errdefer s.pick_ev.deinit();
        s.aio = try core.AioCtx.init(gpa);
        errdefer if (!s.aio.deinit(gpa)) {
            pools_safe = false;
        };
        s.reqs = try gpa.alloc(core.AioCtx.ReadReq, num_experts);
        errdefer gpa.free(s.reqs);
        s.seen = try gpa.alloc(u64, (num_experts + 63) / 64);
        errdefer gpa.free(s.seen);
        s.uniq = try gpa.alloc(u32, num_experts);
        errdefer gpa.free(s.uniq);
        s.keys = try gpa.alloc(u32, num_experts);
        errdefer gpa.free(s.keys);
        s.got = try gpa.alloc(core.Admitted, num_experts);
        errdefer gpa.free(s.got);
        s.global_freq = try gpa.alloc(u16, total);
        errdefer gpa.free(s.global_freq);
        s.freq_path = try core.loadFreq(gpa, io, pack_dir, pack_base, s.global_freq);
        errdefer gpa.free(s.freq_path);

        try s.pools.warmLoad(gpa, d, &s.res, s.entries, s.fd, &s.aio, s.global_freq);
        const fallback = s.pools.fallbackDev();
        for (0..num_layers) |L| for (0..num_experts) |e| {
            const key: u32 = @intCast(L * num_experts + e);
            const l = s.res.resident[key];
            s.setMeta(key, if (l != core.none) s.pools.devPtr(l) else fallback);
        };
        core.memBarrier();
        return s;
    }

    /// One pass over the `moe_L??.tffp6` shards, each read once and freed: validates it, records every expert's
    /// layout in `lays`, writes its run to `w` (if any) and, given `layers`, uploads the layer's scales, S_u/S_v and
    /// metas and fills `layers`. Returns the checkpoint's content hash (geometry, every shard's header, tensor
    /// table, scales and S_u/S_v).
    fn shardPass(s: *Tfq6Slab, io: std.Io, model_dir: []const u8, dims: u32, inter: u32, w: ?*core.PackWriter, lays: []core.Layout, layers: ?[]cuda.tfq6.MoeLayer) ![32]u8 {
        const gpa = s.gpa;
        const d = s.d;
        const num_experts = s.num_experts;
        var h = core.Sha256.init(.{});
        h.update(magic);
        h.update(std.mem.asBytes(&[_]u32{ s.num_layers, num_experts, dims, inter }));
        var slot: [1]@import("kernels.zig").ShardSlot = .{.{}};
        defer slot[0].deinit(gpa, io);
        var run: []u8 = &.{};
        defer gpa.free(run);
        const t0 = core.monotonicNs();
        for (0..s.num_layers) |L| {
            const path = (try moe_rt.findMoeShard(gpa, io, model_dir, L)) orelse return error.MissingTfq6MoeShard;
            if (slot[0].path.len > 0) gpa.free(slot[0].path);
            slot[0].path = path;
            try @import("kernels.zig").readShardBatch(gpa, io, &slot, &.{path});
            const parsed = try fmt.validateTfp6Shard(slot[0].buf[0..slot[0].len]);
            if (!try moe_rt.shardHasGate(parsed, num_experts)) return error.Tfq6SlabNeedsGate;
            h.update(std.fs.path.basename(path));
            h.update(std.mem.asBytes(&parsed.header));
            h.update(std.mem.sliceAsBytes(parsed.metas));
            h.update(std.mem.sliceAsBytes(parsed.scales));
            h.update(std.mem.sliceAsBytes(parsed.su_sv));
            const tmpl = try moe_rt.buildMoeMetas(gpa, parsed, num_experts, dims, inter, 0, num_experts);
            defer gpa.free(tmpl);
            var a8 = true;
            var nb: [32]u8 = undefined;
            for (0..num_experts) |e| {
                a8 = a8 and (tmpl[e].flags & 64) != 0;
                var words: [3][]align(1) const u32 = undefined;
                for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, pi| {
                    const m = parsed.find(try std.fmt.bufPrint(&nb, "e{d:0>3}.{s}", .{ e, proj })) orelse return error.InvalidTfq6Shard;
                    words[pi] = parsed.tensorWords(m);
                }
                const lay = core.expertLayout(.{ words[0].len * 4, words[1].len * 4, words[2].len * 4 });
                lays[L * num_experts + e] = lay;
                if (w) |wr| {
                    if (run.len < lay.io_bytes) {
                        const grown = try gpa.alloc(u8, lay.io_bytes);
                        gpa.free(run);
                        run = grown;
                    }
                    @memset(run[0..lay.io_bytes], 0);
                    for (words, lay.offs) |ws, off| @memcpy(run[off..][0 .. ws.len * 4], std.mem.sliceAsBytes(ws));
                    try wr.add(run[0..lay.io_bytes], lay);
                }
            }
            if (layers) |out_layers| {
                var sc = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(parsed.scales));
                errdefer sc.free();
                var sv: ?cuda.DeviceBuffer = if (parsed.su_sv.len > 0) try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(parsed.su_sv)) else null;
                errdefer if (sv) |*b| b.free();
                var mb = try cuda.HostBuffer.allocMapped(d, num_experts * @sizeOf(fmt.ExpertMeta));
                errdefer mb.free();
                const metas_dev = try mb.device();
                @memcpy(mb.slice(fmt.ExpertMeta)[0..num_experts], tmpl);
                s.scales[L] = sc;
                s.su_sv[L] = sv;
                s.metas[L] = mb;
                s.uploaded += 1; // freeLayers owns them from here
                out_layers[L] = .{
                    .words = word_base_addr,
                    .scales = sc.ptr,
                    .su_sv = if (sv) |b| b.ptr else 0,
                    .metas = metas_dev,
                    .dims = dims,
                    .inter = inter,
                    .experts = num_experts,
                    .first_expert = 0,
                    .total_experts = num_experts,
                    .has_gate = true,
                    .prefers_a8 = a8,
                };
            }
            if ((L + 1) % 8 == 0 or L + 1 == s.num_layers) log.info("tfq6 slab: {d}/{d} shards {s} ({d:.1}s)", .{ L + 1, s.num_layers, if (w != null) "packed" else "uploaded", @as(f64, @floatFromInt(core.monotonicNs() - t0)) / 1e9 });
        }
        var out: [32]u8 = undefined;
        h.final(&out);
        return out;
    }

    /// Frees the layers `shardPass` uploaded.
    fn freeLayers(s: *Tfq6Slab) void {
        for (s.metas[0..s.uploaded], s.scales[0..s.uploaded], s.su_sv[0..s.uploaded]) |*m, *sc, *sv| {
            m.free();
            sc.free();
            if (sv.*) |*b| b.free();
        }
        s.uploaded = 0;
    }

    pub fn deinit(s: *Tfq6Slab) void {
        const gpa = s.gpa;
        core.saveFreq(s.freq_path, s.global_freq);
        if (s.pick_host) |*h| h.free();
        gpa.free(s.freq_path);
        gpa.free(s.global_freq);
        gpa.free(s.got);
        gpa.free(s.keys);
        gpa.free(s.uniq);
        gpa.free(s.seen);
        gpa.free(s.reqs);
        const aio_ok = s.aio.deinit(gpa); // the only context reading into Pool A and Pool B
        s.pick_ev.deinit();
        s.pool_b_ev.deinit();
        if (aio_ok) {
            s.pool_b.deinit(s.d);
            s.pools.deinit(gpa, s.d);
        } else log.err("tfq6 slab: Pools A/V/B stay mapped: a poisoned AIO context could not be destroyed", .{});
        s.res.deinit(gpa);
        core.closeFd(s.fd);
        gpa.free(s.entries);
        s.freeLayers();
        gpa.free(s.su_sv);
        gpa.free(s.scales);
        gpa.free(s.metas);
        gpa.destroy(s);
    }

    fn layerMetas(s: *const Tfq6Slab, L: u32) []fmt.ExpertMeta {
        return s.metas[L].slice(fmt.ExpertMeta)[0..s.num_experts];
    }

    /// Points expert `key`'s three word offsets at its run starting at GPU address `base`.
    fn setMeta(s: *const Tfq6Slab, key: u32, base: u64) void {
        const ent = s.entries[key];
        const m = &s.layerMetas(key / s.num_experts)[key % s.num_experts];
        m.gate_word_off = wordOff(base, ent.w1_off);
        m.up_word_off = wordOff(base, ent.w3_off);
        m.down_word_off = wordOff(base, ent.w2_off);
    }

    /// Before layer `L`'s launchMoe on `stream`: every picked expert resident (decode) or staged in Pool B (prefill),
    /// and its DEVICEMAP meta pointing at it.
    pub fn ensureLayer(s: *Tfq6Slab, stream: cuda.Stream, L: u32, pick_dev: u64, pick_stride: u32, m: usize, topk: u32) !void {
        if (L >= s.num_layers or m == 0) return;
        var status: cuda.abi.CaptureStatus = .none;
        try s.d.check(s.d.api.cuStreamIsCapturing(stream.handle, &status), "tfq6 slab capture query");
        if (status != .none) return error.Tfq6SlabInGraphCapture; // the picks are read on the host each call

        // 1. The picks (m rows of `pick_stride`, the first `topk` read) into pinned memory: ~2 us event spin.
        const n_picks = (m - 1) * pick_stride + topk;
        if (s.pick_host == null or s.pick_host.?.bytes.len < n_picks * @sizeOf(i32)) {
            if (s.pick_host) |*h| h.free();
            s.pick_host = null;
            s.pick_host = try cuda.HostBuffer.alloc(s.d, @max(n_picks, 64 * 16) * @sizeOf(i32));
        }
        const picks = s.pick_host.?.slice(i32);
        try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(picks.ptr, pick_dev, n_picks * @sizeOf(i32), stream.handle), "tfq6 slab pick dtoh");
        try s.pick_ev.record(stream);
        while (true) {
            const rc = s.d.api.cuEventQuery(s.pick_ev.handle);
            if (rc == cuda.abi.success) break;
            if (rc != cuda.abi.error_not_ready) return s.d.check(rc, "tfq6 slab pick event");
            std.atomic.spinLoopHint();
        }
        core.memBarrier();
        s.gen += 1;
        const cur_gen = s.gen;
        if ((cur_gen & 2047) == 0) s.res.age();

        // 2. Unique picked experts: hits stay put (pinned), misses listed.
        @memset(s.seen, 0);
        var n_u: usize = 0;
        for (0..m) |row| for (picks[row * pick_stride ..][0..topk]) |raw| {
            if (raw < 0 or raw >= s.num_experts) continue;
            const e: u32 = @intCast(raw);
            const bit = @as(u64, 1) << @intCast(e & 63);
            if (s.seen[e >> 6] & bit != 0) continue;
            s.seen[e >> 6] |= bit;
            s.uniq[n_u] = e;
            n_u += 1;
        };
        var n_miss: usize = 0;
        var best_a: u32 = core.none; // the hottest Pool A hit, a promotion candidate
        for (s.uniq[0..n_u]) |e| {
            const key = L * s.num_experts + e;
            if (s.global_freq[key] < std.math.maxInt(u16)) s.global_freq[key] += 1;
            const l = s.res.resident[key];
            if (l == core.none) {
                s.uniq[n_miss] = e; // misses compact to the front; hits need no later pass
                n_miss += 1;
                continue;
            }
            s.res.touch(l, cur_gen);
            s.setMeta(key, s.pools.devPtr(l));
            if (core.locKind(l) == .vram) s.vram_hits += 1 else {
                s.ram_hits += 1;
                if (best_a == core.none or s.res.meta(l).freq > s.res.meta(best_a).freq) best_a = l;
            }
        }
        s.misses += n_miss;

        const t0 = core.monotonicNs();
        if (m <= decode_max_rows) {
            // 3a. Decode: misses into reserved Pool A slots (LFU-Clock victims of their own class; Pool V is never a
            // victim), published only once their reads succeed (a failed read frees its slot, publishes nothing).
            const keys = s.keys[0..n_miss];
            const got = s.got[0..n_miss];
            for (s.uniq[0..n_miss], keys) |e, *k| k.* = L * s.num_experts + e;
            if (n_miss > 0 and s.aio.isPoisoned()) return error.AioContextPoisoned; // before evicting anything
            if (!s.res.reserveAll(keys, cur_gen, got)) return error.SlabNoVictim;
            for (keys, got, 0..) |key, g, i| {
                const ent = s.entries[key];
                s.reqs[i] = .{ .file_off = ent.file_off, .io_bytes = ent.io_bytes, .dst_host = s.pools.hostPtr(g.loc) };
            }
            if (n_miss > 0) s.nvme_bytes += s.aio.readAll(s.fd, s.reqs[0..n_miss]) catch |err| {
                for (got) |g| s.res.failRead(g.loc, s.aio.isPoisoned()); // poisoned: quarantined, their DMA may still land
                return err;
            };
            for (keys, got) |key, g| {
                s.res.commit(key, g.loc, core.admit_freq, cur_gen);
                s.setMeta(key, s.pools.devPtr(g.loc));
            }
            // 0-miss call, stream idle: at most one Pool A -> Pool V promotion (hysteresis in promotionTarget)
            if (n_miss == 0 and best_a != core.none) if (s.res.promotionTarget(best_a, cur_gen)) |v| {
                const demoted = s.res.meta(v).key;
                const promoted = s.res.meta(best_a).key;
                try s.pools.promote(s.d, &s.res, s.entries, best_a, v);
                s.setMeta(promoted, s.pools.devPtr(v));
                if (demoted != core.none) s.setMeta(demoted, s.pools.devPtr(best_a));
                s.promotions += 1;
            };
        } else {
            // 3b. Prefill: hits untouched; the cold picks into Pool B once the GPU has finished its last read.
            if (s.pool_b_pending) {
                try s.pool_b_ev.synchronize();
                s.pool_b_pending = false;
            }
            s.pool_b.reset();
            for (s.uniq[0..n_miss], 0..) |e, i| {
                const ent = s.entries[L * s.num_experts + e];
                const off = s.pool_b.bump(ent.io_bytes) orelse return error.PrefillSlabOverflow;
                s.reqs[i] = .{ .file_off = ent.file_off, .io_bytes = ent.io_bytes, .dst_host = s.pool_b.hostPtr(off) };
                s.setMeta(L * s.num_experts + e, s.pool_b.devPtr(off)); // read before launchMoe: the GPU sees it after
            }
            if (n_miss > 0) s.nvme_bytes += try s.aio.readAll(s.fd, s.reqs[0..n_miss]);
            s.pf_cold += n_miss;
        }
        core.memBarrier();
        s.nvme_ns += core.monotonicNs() -| t0;

        s.calls += 1;
        if (s.calls % 1600 == 0) core.saveFreq(s.freq_path, s.global_freq);
        if (s.calls % 800 == 0) {
            const hits = s.vram_hits + s.ram_hits;
            const all = hits + s.misses;
            log.info("tfq6 slab: calls={d} hit={d:.1}% (vram {d}, ram {d}, nvme miss {d}, prefill cold {d}) promotions={d} nvme={d:.2} GiB ({d:.2} GB/s)", .{
                s.calls,
                if (all > 0) 100.0 * @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(all)) else 0.0,
                s.vram_hits,
                s.ram_hits,
                s.misses - s.pf_cold,
                s.pf_cold,
                s.promotions,
                core.gib(s.nvme_bytes),
                if (s.nvme_ns > 0) @as(f64, @floatFromInt(s.nvme_bytes)) / @as(f64, @floatFromInt(s.nvme_ns)) else 0.0,
            });
        }
    }

    /// After a prefill layer's launchMoe: Pool B is reused only once the GPU has read it.
    pub fn markPrefillDone(s: *Tfq6Slab, stream: cuda.Stream, L: u32, m: usize) !void {
        if (L >= s.num_layers or m <= decode_max_rows) return;
        try s.pool_b_ev.record(stream);
        s.pool_b_pending = true;
    }
};
