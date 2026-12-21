//! Host checks (no GPU) of the expert slabs' shared core: size classes, Pool B's worst case, residency, LFU-Clock,
//! Pool A <-> Pool V promotion, the VRAM budget clamp and TFQ6's 64-bit word offsets (zig build test-dsv41-slab-host).
const std = @import("std");
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const core = dk.slab_core;
const tfq6_slab = dk.tfq6_slab;
const t = std.testing;

const MiB: u64 = 1 << 20;
const GiB: u64 = 1 << 30;
const layers: u32 = 43;
const experts: u32 = 256;

fn page(bytes: u64) u32 {
    return @intCast(std.mem.alignForward(u64, bytes, core.page_size));
}

/// tekosML-like: every routed expert reads the same 6.4 MiB.
fn uniformPack(a: std.mem.Allocator) ![]u32 {
    const io = try a.alloc(u32, layers * experts);
    @memset(io, page(sixPointFour()));
    return io;
}

/// Mia-AiLab-like mixed K: ~80% small (6.2 MiB) and ~20% large (10.3 MiB) experts, unevenly spread over layers.
fn mixedPack(a: std.mem.Allocator, seed: u64, small: u64, large: u64, large_pct: u32) ![]u32 {
    var rng = std.Random.DefaultPrng.init(seed);
    const io = try a.alloc(u32, layers * experts);
    for (io) |*v| v.* = page(if (rng.random().uintLessThan(u32, 100) < large_pct) large else small);
    return io;
}

fn sixPointFour() u64 {
    return @intFromFloat(6.4 * @as(f64, MiB));
}

test "slab plan: a uniform pack (tekosML) collapses to one class" {
    const a = t.allocator;
    const io = try uniformPack(a);
    defer a.free(io);
    const p = try core.SizeClassPlan.compute(a, io, layers, experts, .{ .vram_bytes = 12 * GiB, .ram_bytes = 40 * GiB });
    try t.expectEqual(@as(u2, 1), p.classes);
    try t.expectEqual(@as(u64, page(sixPointFour())), p.stride[0]);
    try t.expectEqual([2]u32{ layers * experts, 0 }, p.total);
    try t.expectEqual(@as(u32, 0), p.vram_slots[1] + p.ram_slots[1]);
    try t.expect(p.poolBytes(.vram) <= 12 * GiB and p.poolBytes(.ram) + 2 * p.pool_b_half_bytes <= 40 * GiB);
    try t.expect(!p.all_resident and p.min_per_layer[0] > 0);
}

test "slab plan: a mixed-K pack (Mia-AiLab) takes two classes and keeps >= 30% more experts resident" {
    const a = t.allocator;
    const io = try mixedPack(a, 7, @intFromFloat(6.2 * @as(f64, MiB)), @intFromFloat(10.3 * @as(f64, MiB)), 20);
    defer a.free(io);
    const budget: core.Budget = .{ .vram_bytes = 12 * GiB, .ram_bytes = 40 * GiB };
    const p = try core.SizeClassPlan.compute(a, io, layers, experts, budget);
    try t.expectEqual(@as(u2, 2), p.classes);
    try t.expect(p.stride[0] < p.stride[1]);
    try t.expectEqual(@as(u64, page(@intFromFloat(10.3 * @as(f64, MiB)))), p.stride[1]);
    for (io) |v| try t.expect(v <= p.stride[p.classOf(v)]);
    try t.expect(p.poolBytes(.vram) <= budget.vram_bytes and p.poolBytes(.ram) + 2 * p.pool_b_half_bytes <= budget.ram_bytes);
    // the same pack laid out at one max_io stride
    const padded = try a.alloc(u32, io.len);
    defer a.free(padded);
    @memset(padded, std.mem.max(u32, io));
    const one = try core.SizeClassPlan.compute(a, padded, layers, experts, budget);
    try t.expectEqual(@as(u2, 1), one.classes);
    try t.expect(p.residentSlots() * 100 >= one.residentSlots() * 130);
}

test "slab plan: edge cases (unified memory, everything resident, tiny budgets, skewed classes)" {
    const a = t.allocator;
    const io = try mixedPack(a, 11, 6 * MiB, 10 * MiB, 20);
    defer a.free(io);
    var total: u64 = 0;
    for (io) |v| total += v;
    // DGX Spark: no Pool V
    const spark = try core.SizeClassPlan.compute(a, io, layers, experts, .{ .ram_bytes = 60 * GiB });
    try t.expectEqual([2]u32{ 0, 0 }, spark.vram_slots);
    // a budget past the pack: 100% resident, Pool B a single page
    const all = try core.SizeClassPlan.compute(a, io, layers, experts, .{ .ram_bytes = total + GiB });
    try t.expect(all.all_resident);
    try t.expectEqual(@as(u64, layers * experts), all.residentSlots());
    try t.expectEqual(@as(u64, core.page_size), all.pool_b_half_bytes);
    // VRAM alone holds the pack: Pool A empty
    const in_v = try core.SizeClassPlan.compute(a, io, layers, experts, .{ .vram_bytes = 2 * total, .ram_bytes = GiB });
    try t.expect(in_v.all_resident and in_v.ram_slots[0] + in_v.ram_slots[1] == 0);
    // too small for two Pool B halves of a layer: refused by name
    try t.expectError(error.SlabBudgetTooSmall, core.SizeClassPlan.compute(a, io, layers, experts, .{ .ram_bytes = 2 * GiB }));
    try t.expectError(error.InvalidSlabGeometry, core.SizeClassPlan.compute(a, io[1..], layers, experts, .{ .ram_bytes = 60 * GiB }));
    // heavily skewed: 95% at 1 MiB, 5% at 16 MiB
    const skew = try mixedPack(a, 13, MiB, 16 * MiB, 5);
    defer a.free(skew);
    const sp = try core.SizeClassPlan.compute(a, skew, layers, experts, .{ .ram_bytes = 8 * GiB, .b_halves = 1 });
    try t.expectEqual(@as(u2, 2), sp.classes);
    try t.expectEqual(@as(u64, MiB), sp.stride[0]);
    try t.expect(sp.ram_slots[1] > 0 and sp.ram_slots[0] > 0);
    // two sizes 2% apart: savings under 10% keep one class
    const close = try mixedPack(a, 17, 10 * MiB, 10 * MiB + 200 * 1024, 50);
    defer a.free(close);
    try t.expectEqual(@as(u2, 1), (try core.SizeClassPlan.compute(a, close, layers, experts, .{ .ram_bytes = 40 * GiB })).classes);
}

/// The cold bytes of layer `L` when exactly `keep[c]` experts of each class are resident, the smallest ones kept
/// (the adversarial choice: the largest experts are the cold ones).
fn worstCold(a: std.mem.Allocator, p: *const core.SizeClassPlan, io: []const u32, L: usize, keep: [2]u32) !u64 {
    var cold: u64 = 0;
    for (0..2) |c| {
        var sizes: std.ArrayList(u32) = .empty;
        defer sizes.deinit(a);
        for (io[L * experts ..][0..experts]) |v| if (p.classOf(v) == c) try sizes.append(a, v);
        std.mem.sort(u32, sizes.items, {}, std.sort.asc(u32));
        for (sizes.items[@min(keep[c], sizes.items.len)..]) |v| cold += page(v);
    }
    return cold;
}

test "slab plan: Pool B's half holds every cold expert of any layer at the per-class floor" {
    const a = t.allocator;
    var rng = std.Random.DefaultPrng.init(23);
    for ([_]u64{ 7, 29, 31 }) |seed| for ([_]u64{ 24, 40, 56 }) |ram_gib| for ([_]u64{ 0, 8 }) |vram_gib| {
        const io = try mixedPack(a, seed, 3 * MiB + 77 * 4096, 9 * MiB, 10 + @as(u32, @intCast(seed % 30)));
        defer a.free(io);
        const p = core.SizeClassPlan.compute(a, io, layers, experts, .{ .vram_bytes = vram_gib * GiB, .ram_bytes = ram_gib * GiB }) catch |e| {
            try t.expectEqual(error.SlabBudgetTooSmall, e);
            continue;
        };
        var res = try core.Residency.init(a, &p, io, layers, experts);
        defer res.deinit(a);
        for (0..layers) |L| {
            const floor: [2]u32 = .{ res.floor(@intCast(L), 0), res.floor(@intCast(L), 1) };
            try t.expect(try worstCold(a, &p, io, L, floor) + core.page_size <= p.pool_b_half_bytes);
            // any residency at or above the floor needs no more
            const more: [2]u32 = .{ floor[0] + rng.random().uintAtMost(u32, 8), floor[1] + rng.random().uintAtMost(u32, 8) };
            try t.expect(try worstCold(a, &p, io, L, more) <= try worstCold(a, &p, io, L, floor));
        }
        // Pool A alone holds every floor plus a whole layer of each class (or everything outside Pool V)
        try checkPoolAHeadroom(&p, &res);
    };
}

/// SizeClassPlan's guarantee behind every mandatory decode admission: per class, Pool A holds every layer's floor
/// plus the widest layer, or every expert outside Pool V.
fn checkPoolAHeadroom(p: *const core.SizeClassPlan, res: *const core.Residency) !void {
    for (0..2) |c| {
        var need: u64 = 0;
        var widest: u64 = 0;
        for (0..res.num_layers) |L| {
            need += res.floor(@intCast(L), @intCast(c));
            widest = @max(widest, res.layer_n[L * 2 + c]);
        }
        try t.expect(p.ram_slots[c] >= @min(p.total[c] - p.vram_slots[c], need + widest));
    }
}

/// A cold miss the way the slabs take one: a reserved Pool A slot, then (its read done) published at admit_freq.
fn admit(res: *core.Residency, key: u32, gen: u64) ?core.Admitted {
    const got = res.reserve(key, gen, true) orelse return null;
    res.commit(key, got.loc, core.admit_freq, gen);
    return got;
}

fn checkFloors(res: *const core.Residency) !void {
    for (0..res.num_layers) |L| for (0..2) |c| {
        try t.expect(res.layerRes(@intCast(L), @intCast(c)) >= res.floor(@intCast(L), @intCast(c)));
    };
}

/// Every resident maps to a slot that maps back to it, and each layer's counts match.
fn checkConsistent(a: std.mem.Allocator, res: *const core.Residency) !void {
    const counts = try a.alloc(u32, res.layer_res.len);
    defer a.free(counts);
    @memset(counts, 0);
    for (res.resident, 0..) |l, key| if (l != core.none) {
        try t.expectEqual(@as(u32, @intCast(key)), res.meta(l).key);
        try t.expectEqual(res.class_of[key], core.locClass(l));
        counts[res.layerOf(@intCast(key)) * 2 + core.locClass(l)] += 1;
    };
    try t.expectEqualSlices(u32, res.layer_res, counts);
}

test "slab residency: warm preload, cold misses only into Pool A, pins and floors hold under random decode" {
    const a = t.allocator;
    const io = try mixedPack(a, 41, 6 * MiB, 10 * MiB, 20);
    defer a.free(io);
    const p = try core.SizeClassPlan.compute(a, io, layers, experts, .{ .vram_bytes = 10 * GiB, .ram_bytes = 30 * GiB });
    var res = try core.Residency.init(a, &p, io, layers, experts);
    defer res.deinit(a);
    const freq = try a.alloc(u16, io.len);
    defer a.free(freq);
    var rng = std.Random.DefaultPrng.init(5);
    for (freq) |*f| f.* = rng.random().int(u16);
    const items = try res.warm(a, freq);
    defer a.free(items);
    try checkFloors(&res);
    try checkConsistent(a, &res);
    // every slot of both pools filled, layer by layer, Pool V holding each layer's hottest of its class
    try t.expectEqual(p.residentSlots(), items.len);
    for (items[1..], items[0 .. items.len - 1]) |w, prev| try t.expect(res.layerOf(prev.key) <= res.layerOf(w.key));
    for (0..layers) |L| for (0..experts) |e| {
        const key: u32 = @intCast(L * experts + e);
        const l = res.resident[key];
        if (l == core.none or core.locKind(l) != .vram) continue;
        for (0..experts) |o| {
            const other: u32 = @intCast(L * experts + o);
            if (res.class_of[other] == res.class_of[key] and res.resident[other] == core.none) try t.expect(freq[other] <= freq[key]);
        }
    };

    const vram_before = try a.alloc(core.SlotMeta, res.metas[1][0].len + res.metas[1][1].len);
    defer a.free(vram_before);
    @memcpy(vram_before[0..res.metas[1][0].len], res.metas[1][0]);
    @memcpy(vram_before[res.metas[1][0].len..], res.metas[1][1]);
    var gen: u64 = 1;
    var picked: [6 * 4]u32 = undefined;
    for (0..4000) |_| {
        gen += 1;
        const L: u32 = rng.random().uintLessThan(u32, layers);
        var n: usize = 0;
        for (0..picked.len) |_| {
            const cand = L * experts + rng.random().uintLessThan(u32, experts);
            if (std.mem.indexOfScalar(u32, picked[0..n], cand) == null) {
                picked[n] = cand;
                n += 1;
            }
        }
        for (picked[0..n]) |key| if (res.resident[key] != core.none) res.touch(res.resident[key], gen);
        for (picked[0..n]) |key| if (res.resident[key] == core.none) {
            const got = admit(&res, key, gen).?;
            try t.expectEqual(core.Kind.ram, core.locKind(got.loc));
            // never one of this call's picks
            if (got.old_key != core.none) try t.expect(std.mem.indexOfScalar(u32, picked[0..n], got.old_key) == null);
        };
        for (picked[0..n]) |key| try t.expect(res.resident[key] != core.none);
        try checkFloors(&res);
    }
    try checkConsistent(a, &res);
    // Pool V's occupants never changed: cold misses do not evict it
    for (res.metas[1][0], vram_before[0..res.metas[1][0].len]) |now, was| try t.expectEqual(was.key, now.key);
    for (res.metas[1][1], vram_before[res.metas[1][0].len..]) |now, was| try t.expectEqual(was.key, now.key);
}

test "slab residency: a slot touched within the pin window is never the victim while another is free to go" {
    const a = t.allocator;
    const io = try uniformPack(a);
    defer a.free(io);
    const p = try core.SizeClassPlan.compute(a, io, layers, experts, .{ .ram_bytes = 60 * GiB });
    var res = try core.Residency.init(a, &p, io, layers, experts);
    defer res.deinit(a);
    const freq = try a.alloc(u16, io.len);
    defer a.free(freq);
    @memset(freq, 0);
    a.free(try res.warm(a, freq));
    // the coldest slot of all (in a layer above its floor), pinned at gen 100
    var s0: u32 = 0;
    while (true) : (s0 += 1) {
        const L = res.layerOf(res.metas[0][0][s0].key);
        if (res.layerRes(L, 0) > res.floor(L, 0)) break;
    }
    const pinned = core.loc(.ram, 0, s0);
    for (res.metas[0][0]) |*m| m.freq = 9;
    res.touch(pinned, 100);
    res.meta(pinned).freq = 0;
    var gen: u64 = 100;
    while (gen < 100 + core.pin_window - 1) : (gen += 1) {
        const v = res.pickVictim(.ram, 0, gen + 1, core.none, false).?;
        try t.expect(v != s0);
        const L = res.layerOf(res.metas[0][0][v].key);
        try t.expect(res.layerRes(L, 0) > res.floor(L, 0)); // never a layer at its floor
    }
    // out of the window, the coldest goes first (the clock reaches it within a sweep)
    var seen = false;
    for (0..res.metas[0][0].len) |_| {
        if (res.pickVictim(.ram, 0, 100 + core.pin_window, core.none, false) == s0) seen = true;
    }
    try t.expect(seen);
}

test "slab residency: promotion's hysteresis and the swap keep every layer's resident count" {
    const a = t.allocator;
    const io = try mixedPack(a, 3, 6 * MiB, 10 * MiB, 20);
    defer a.free(io);
    const p = try core.SizeClassPlan.compute(a, io, layers, experts, .{ .vram_bytes = 6 * GiB, .ram_bytes = 40 * GiB });
    var res = try core.Residency.init(a, &p, io, layers, experts);
    defer res.deinit(a);
    const freq = try a.alloc(u16, io.len);
    defer a.free(freq);
    @memset(freq, 1);
    a.free(try res.warm(a, freq));
    for (res.metas) |per| for (per) |ms| for (ms) |*m| {
        m.freq = 10;
        m.pin_gen = 0;
    };
    // a Pool A expert of class 0 from a different layer than Pool V's slot 0
    const v0 = core.loc(.vram, 0, 0);
    const v_key = res.meta(v0).key;
    var a_loc: core.Loc = core.none;
    for (res.metas[0][0], 0..) |m, i| if (m.key != core.none and res.layerOf(m.key) != res.layerOf(v_key)) {
        a_loc = core.loc(.ram, 0, @intCast(i));
        break;
    };
    try t.expect(a_loc != core.none);
    const a_key = res.meta(a_loc).key;
    const gen: u64 = 1000;
    res.meta(a_loc).freq = 10 + core.promote_margin - 1;
    try t.expect(res.promotionTarget(a_loc, gen) == null); // leads by 5: stays
    res.meta(a_loc).freq = 10 + core.promote_margin;
    for (res.metas[1][0]) |*m| m.pin_gen = gen - 1; // every Pool V slot pinned within the window
    try t.expect(res.promotionTarget(a_loc, gen) == null);
    for (res.metas[1][0]) |*m| m.pin_gen = gen - core.pin_window; // all unpinned again
    res.meta(v0).freq = 0;
    for (res.metas[1][0][1..]) |*m| m.freq = 10;
    res.hands[1][0] = 0;
    const v = res.promotionTarget(a_loc, gen).?;
    try t.expectEqual(v0, v);
    const before = try a.dupe(u32, res.layer_res);
    defer a.free(before);
    res.swap(a_loc, v);
    try t.expectEqualSlices(u32, before, res.layer_res);
    try t.expectEqual(v, res.resident[a_key]);
    try t.expectEqual(a_loc, res.resident[v_key]);
    try t.expectEqual(core.Kind.vram, core.locKind(res.resident[a_key]));
    try checkConsistent(a, &res);
    try checkFloors(&res);
    // an empty Pool V slot is taken without the margin; the move empties the Pool A slot, the counts unchanged
    var a2: core.Loc = core.none;
    for (res.metas[0][0], 0..) |m, i| if (m.key != core.none) {
        a2 = core.loc(.ram, 0, @intCast(i));
        break;
    };
    const k2 = res.meta(a2).key;
    res.meta(a2).freq = 0;
    const v1 = core.loc(.vram, 0, 1);
    const evicted = res.release(v1); // a Pool V slot freed (test setup only: the cache never evicts Pool V)
    res.meta(v1).pin_gen = 0;
    res.hands[1][0] = 1;
    try t.expectEqual(v1, res.promotionTarget(a2, gen).?);
    const counts = try a.dupe(u32, res.layer_res);
    defer a.free(counts);
    res.swap(a2, v1);
    try t.expectEqualSlices(u32, counts, res.layer_res);
    try t.expectEqual(v1, res.resident[k2]);
    try t.expectEqual(core.none, res.meta(a2).key);
    try t.expectEqual(core.none, res.resident[evicted]);
    try checkConsistent(a, &res);
}

test "slab locations pack Pool, class and slot into one u32 and the pack layout aligns every part" {
    for ([_]core.Kind{ .ram, .vram }) |kind| for ([_]u1{ 0, 1 }) |c| for ([_]u32{ 0, 1, 12345, (1 << 30) - 2 }) |slot| {
        const l = core.loc(kind, c, slot);
        try t.expect(l != core.none);
        try t.expectEqual(kind, core.locKind(l));
        try t.expectEqual(c, core.locClass(l));
        try t.expectEqual(slot, core.locSlot(l));
    };
    const lay = core.expertLayout(.{ 1000, 3, 4096 });
    try t.expectEqual([3]u32{ 0, 1024, 1088 }, lay.offs);
    try t.expectEqual(@as(u32, 8192), lay.io_bytes);
}

test "slab TFQ6 word offsets round-trip 64-bit VRAM and UVA RAM addresses" {
    var rng = std.Random.DefaultPrng.init(99);
    for ([_]u64{ 0x7f10_0000_0000, 0x7f80_0000_0000, 0x7fff_ffff_0000, 0x1_0000_0000, tfq6_slab.word_base_addr }) |base0| {
        for (0..256) |i| {
            const base = base0 + @as(u64, i) * 10 * MiB; // 4 KiB-aligned slot bases
            const lay = core.expertLayout(.{ rng.random().uintLessThan(usize, 4 << 20) * 4 + 4, rng.random().uintLessThan(usize, 4 << 20) * 4 + 4, rng.random().uintLessThan(usize, 4 << 20) * 4 + 4 });
            for (lay.offs) |off| {
                const w = tfq6_slab.wordOff(base, off);
                try t.expectEqual(base + off, tfq6_slab.word_base_addr + w * 4);
                try t.expect(w > std.math.maxInt(u32) or base < (16 << 30)); // past u32 for every 48-bit base
            }
        }
    }
}

test "slab VRAM budget: the request clamped to free VRAM less the reserve" {
    try t.expectEqual(@as(u64, 12 * GiB), core.clampVramBudget(12 * GiB, 20 * GiB, 6 * GiB));
    try t.expectEqual(@as(u64, 4 * GiB), core.clampVramBudget(12 * GiB, 10 * GiB, 6 * GiB));
    try t.expectEqual(@as(u64, 0), core.clampVramBudget(12 * GiB, 6 * GiB, 6 * GiB));
    try t.expectEqual(@as(u64, 0), core.clampVramBudget(12 * GiB, 2 * GiB, 6 * GiB));
    const abi = cuda.abi;
    const Fake = struct {
        var free: usize = 0;
        fn info(f: *usize, total: *usize) callconv(.c) abi.Result {
            f.* = free;
            total.* = 32 * GiB;
            return abi.success;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuMemGetInfo_v2 = Fake.info;
    Fake.free = 20 * GiB;
    try t.expectEqual(@as(u64, 10 * GiB), try core.effectiveVramBudget(&driver, 10, 6));
    Fake.free = 14 * GiB;
    try t.expectEqual(@as(u64, 8 * GiB), try core.effectiveVramBudget(&driver, 10, 6));
    Fake.free = 5 * GiB;
    try t.expectEqual(@as(u64, 0), try core.effectiveVramBudget(&driver, 10, 6));
    try t.expectEqual(@as(u64, 0), try core.effectiveVramBudget(&driver, 0, 6)); // off: no query
}

test "slab AIO is refused by name off Linux" {
    if (@import("builtin").os.tag == .linux) return error.SkipZigTest;
    try t.expectError(error.AioUnavailable, core.AioCtx.init(t.allocator));
}

// ---- Fix loop 1: floors, rollback, pack identity, AIO state machine ----

/// Codex's 40x384 geometry: 256 small experts of 6,635,520 B and 128 large of 11,059,200 B per layer.
const cx_layers: u32 = 40;
const cx_experts: u32 = 384;
const cx_small: u32 = 6_635_520;
const cx_large: u32 = 11_059_200;

fn codexPack(a: std.mem.Allocator) ![]u32 {
    const io = try a.alloc(u32, cx_layers * cx_experts);
    for (io, 0..) |*v, i| v.* = if (i % cx_experts < 256) cx_small else cx_large;
    return io;
}

/// Layer `L`'s cold bytes (4 KiB-aligned) under the residency now: what one Pool B half must hold for it.
fn coldBytes(res: *const core.Residency, io: []const u32, L: u32) u64 {
    var cold: u64 = 0;
    for (0..res.num_experts) |e| {
        const key = L * res.num_experts + @as(u32, @intCast(e));
        if (res.resident[key] == core.none) cold += page(io[key]);
    }
    return cold;
}

fn checkPoolB(p: *const core.SizeClassPlan, res: *const core.Residency, io: []const u32) !void {
    for (0..res.num_layers) |L| try t.expect(coldBytes(res, io, @intCast(L)) <= p.pool_b_half_bytes);
}

test "slab floors: Codex's 40x384 counterexample (16 GiB RAM + 9 GiB VRAM, surplus 0) never drops a layer below its floor" {
    const a = t.allocator;
    const io = try codexPack(a);
    defer a.free(io);
    // The sizing Codex found: Pool A 1206/603, Pool V 794/397, floor 50/25, zero surplus over the floors.
    var p: core.SizeClassPlan = .{ .classes = 2, .split = cx_small, .stride = .{ cx_small, cx_large }, .total = .{ 256 * cx_layers, 128 * cx_layers }, .vram_slots = .{ 794, 397 }, .ram_slots = .{ 1206, 603 }, .min_per_layer = .{ 50, 25 } };
    p.pool_b_half_bytes = (256 - 50) * @as(u64, cx_small) + (128 - 25) * @as(u64, cx_large) + core.page_size;
    var res = try core.Residency.init(a, &p, io, cx_layers, cx_experts);
    defer res.deinit(a);
    const freq = try a.alloc(u16, io.len);
    defer a.free(freq);
    @memset(freq, 1);
    a.free(try res.warm(a, freq));
    try checkFloors(&res);
    try checkPoolB(&p, &res, io);
    for (0..cx_layers) |L| try t.expectEqual(@as(u32, 50), res.layerRes(@intCast(L), 0)); // every layer at its floor
    // L1 decode, 6 cold small experts: the old fallback took L0's slot (L0 at 49, Pool B short 6,631,424 B); now each
    // victim is one of L1's own (its count unchanged) or the admission is refused.
    var gen: u64 = 1000;
    var cold: [6]u32 = undefined;
    var n: usize = 0;
    for (0..256) |e| if (n < cold.len and res.resident[1 * cx_experts + e] == core.none) {
        cold[n] = @intCast(1 * cx_experts + e);
        n += 1;
    };
    for (cold) |key| if (admit(&res, key, gen)) |got| {
        if (got.old_key != core.none) try t.expectEqual(@as(u32, 1), res.layerOf(got.old_key));
    };
    try checkFloors(&res);
    try checkPoolB(&p, &res, io);
    // L1 picks more cold small experts in one call than it holds in Pool A: refused (null), never another layer's
    gen += 1;
    var keys: [256]u32 = undefined;
    var nk: usize = 0;
    for (0..256) |e| if (res.resident[1 * cx_experts + e] == core.none) {
        keys[nk] = @intCast(1 * cx_experts + e);
        nk += 1;
    };
    var got: [256]core.Admitted = undefined;
    const before = try a.dupe(u32, res.layer_res);
    defer a.free(before);
    try t.expect(!res.reserveAll(keys[0..nk], gen, &got));
    try checkConsistent(a, &res);
    try checkFloors(&res);
    for (0..cx_layers) |L| if (L != 1) try t.expectEqual(before[L * 2], res.layer_res[L * 2]);
    // The planner never sizes it that way: Pool A alone holds every floor plus a whole layer per class.
    const planned = try core.SizeClassPlan.compute(a, io, cx_layers, cx_experts, .{ .vram_bytes = 9 * GiB, .ram_bytes = 16 * GiB });
    var res2 = try core.Residency.init(a, &planned, io, cx_layers, cx_experts);
    defer res2.deinit(a);
    try checkPoolAHeadroom(&planned, &res2);
    try t.expect(planned.poolBytes(.ram) + 2 * planned.pool_b_half_bytes <= 16 * GiB);
}

test "slab floors: the planned 40x384 cache admits every decode (up to a whole layer per call) and keeps Pool B's bound" {
    const a = t.allocator;
    const io = try codexPack(a);
    defer a.free(io);
    for ([_][2]u64{ .{ 9, 16 }, .{ 0, 16 }, .{ 9, 24 }, .{ 20, 12 } }) |b| {
        const p = try core.SizeClassPlan.compute(a, io, cx_layers, cx_experts, .{ .vram_bytes = b[0] * GiB, .ram_bytes = b[1] * GiB });
        var res = try core.Residency.init(a, &p, io, cx_layers, cx_experts);
        defer res.deinit(a);
        const freq = try a.alloc(u16, io.len);
        defer a.free(freq);
        var rng = std.Random.DefaultPrng.init(b[0] * 100 + b[1]);
        for (freq) |*f| f.* = rng.random().int(u16);
        a.free(try res.warm(a, freq));
        try checkFloors(&res);
        try checkPoolB(&p, &res, io);
        var gen: u64 = 1;
        var keys: [cx_experts]u32 = undefined;
        var got: [cx_experts]core.Admitted = undefined;
        for (0..1500) |step| {
            gen += 1;
            const L: u32 = rng.random().uintLessThan(u32, cx_layers);
            // mostly 1-16 rows of top-6, every 50th call a whole 64-row batch touching all 384 experts
            const picks: usize = if (step % 50 == 0) cx_experts else 6 * (1 + rng.random().uintLessThan(usize, 16));
            var n: usize = 0;
            var nm: usize = 0;
            var seen = std.StaticBitSet(cx_experts).empty;
            for (0..picks) |i| {
                const e: u32 = if (picks == cx_experts) @intCast(i) else rng.random().uintLessThan(u32, cx_experts);
                if (seen.isSet(e)) continue;
                seen.set(e);
                n += 1;
                const key = L * cx_experts + e;
                if (res.resident[key] != core.none) res.touch(res.resident[key], gen) else {
                    keys[nm] = key;
                    nm += 1;
                }
            }
            try t.expect(res.reserveAll(keys[0..nm], gen, got[0..nm])); // a mandatory admission always finds a slot
            for (keys[0..nm], got[0..nm]) |key, g| res.commit(key, g.loc, core.admit_freq, gen);
            try checkFloors(&res);
            if (step % 25 == 0) try checkPoolB(&p, &res, io);
        }
        try checkConsistent(a, &res);
        try checkPoolB(&p, &res, io);
    }
}

test "slab residency: zero Pool V (VRAM budget 0) warms Pool A only" {
    const a = t.allocator;
    const io = try mixedPack(a, 43, 6 * MiB, 10 * MiB, 20);
    defer a.free(io);
    const p = try core.SizeClassPlan.compute(a, io, layers, experts, .{ .vram_bytes = 0, .ram_bytes = 30 * GiB });
    try t.expectEqual([2]u32{ 0, 0 }, p.vram_slots);
    try t.expectEqual(@as(u64, 0), p.poolBytes(.vram)); // Pools.alloc makes no staging run, warmLoad moves nothing to VRAM
    var res = try core.Residency.init(a, &p, io, layers, experts);
    defer res.deinit(a);
    const freq = try a.alloc(u16, io.len);
    defer a.free(freq);
    @memset(freq, 7);
    const items = try res.warm(a, freq);
    defer a.free(items);
    try t.expectEqual(p.residentSlots(), items.len);
    for (items) |w| try t.expectEqual(core.Kind.ram, core.locKind(w.loc));
    try checkFloors(&res);
}

test "slab residency: a failed read never publishes (reserve, cancel; reserveAll rolls back)" {
    const a = t.allocator;
    const io = try mixedPack(a, 47, 6 * MiB, 10 * MiB, 20);
    defer a.free(io);
    const p = try core.SizeClassPlan.compute(a, io, layers, experts, .{ .vram_bytes = 4 * GiB, .ram_bytes = 30 * GiB });
    var res = try core.Residency.init(a, &p, io, layers, experts);
    defer res.deinit(a);
    const freq = try a.alloc(u16, io.len);
    defer a.free(freq);
    @memset(freq, 3);
    a.free(try res.warm(a, freq));
    const gen: u64 = 500;
    var keys: [6]u32 = undefined;
    var n: usize = 0;
    for (0..experts) |e| if (n < keys.len and res.resident[5 * experts + e] == core.none) {
        keys[n] = @intCast(5 * experts + e);
        n += 1;
    };
    var got: [6]core.Admitted = undefined;
    try t.expect(res.reserveAll(&keys, gen, &got));
    for (keys, got) |key, g| {
        try t.expectEqual(core.none, res.resident[key]); // reserved, not resident: no pointer may name it yet
        try t.expectEqual(core.none, res.meta(g.loc).key);
        if (g.old_key != core.none) try t.expectEqual(core.none, res.resident[g.old_key]); // evicted either way
    }
    // a second reservation this call never takes a reserved slot
    for (0..64) |_| if (res.pickVictim(.ram, res.class_of[keys[0]], gen, 5, true)) |v| {
        for (got) |g| if (core.locClass(g.loc) == res.class_of[keys[0]]) try t.expect(v != core.locSlot(g.loc));
    };
    // the read failed: cancel, nothing published, slots free again
    for (got) |g| res.cancel(g.loc);
    for (keys, got) |key, g| {
        try t.expectEqual(core.none, res.resident[key]);
        try t.expectEqual(core.SlotMeta{}, res.meta(g.loc).*);
    }
    try checkConsistent(a, &res);
    try checkFloors(&res);
    // every Pool A slot of class 0 pinned this call: reserveAll refuses and leaves nothing reserved
    for (res.metas[0][0]) |*m| m.pin_gen = gen + 1;
    var k0: [3]u32 = undefined;
    var n0: usize = 0;
    for (0..experts) |e| if (n0 < k0.len and res.class_of[7 * experts + e] == 0 and res.resident[7 * experts + e] == core.none) {
        k0[n0] = @intCast(7 * experts + e);
        n0 += 1;
    };
    const metas_before = try a.dupe(core.SlotMeta, res.metas[0][0]);
    defer a.free(metas_before);
    var g0: [3]core.Admitted = undefined;
    try t.expect(!res.reserveAll(k0[0..n0], gen + 1, g0[0..n0]));
    try t.expectEqualSlices(core.SlotMeta, metas_before, res.metas[0][0]);
}

test "slab GiB settings convert without overflow" {
    try t.expectEqual(@as(u64, 0), core.gibBytes(0));
    try t.expectEqual(@as(u64, 0), core.gibBytes(-3));
    try t.expectEqual(@as(u64, 0), core.gibBytes(std.math.nan(f64)));
    try t.expectEqual(@as(u64, 6 * GiB), core.gibBytes(6));
    try t.expectEqual(@as(u64, GiB / 2), core.gibBytes(0.5));
    try t.expectEqual(@as(u64, std.math.maxInt(u64)), core.gibBytes(17179869184)); // 2^34 GiB = 2^64 B
    try t.expectEqual(@as(u64, std.math.maxInt(u64)), core.gibBytes(1e300));
    try t.expectEqual(@as(u64, std.math.maxInt(u64)), core.gibBytes(std.math.inf(f64)));
}

/// A fake kernel AIO ring: io_submit takes what fits in `cap`, or refuses (EAGAIN) while `again` lasts;
/// io_getevents fails the test instead of blocking when asked for more completions than were submitted.
const FakeAio = struct {
    var queue: [4096]u64 = undefined; // submitted iocbs' `data` (their byte counts)
    var queued: usize = 0;
    var cap: usize = 4096;
    var again: usize = 0; // EAGAINs still to return
    var short_at: ?usize = null; // the completion index that comes back short
    var completed: usize = 0;
    var would_block: bool = false;
    var submits: usize = 0;
    var hard_errors: usize = 0; // io_getevents calls still to fail with EIO
    var getevents_calls: usize = 0;
    var script: []const isize = &.{}; // then, per io_getevents call: < 0 fails with it, > 0 completes at most that many
    var script_at: usize = 0;
    var destroy_rcs: []const isize = &.{}; // io_destroy's results in turn (then 0)
    var destroys: usize = 0;

    fn reset() void {
        queued = 0;
        cap = 4096;
        again = 0;
        short_at = null;
        completed = 0;
        would_block = false;
        submits = 0;
        hard_errors = 0;
        getevents_calls = 0;
        script = &.{};
        script_at = 0;
        destroy_rcs = &.{};
        destroys = 0;
    }
    fn destroy(_: usize) isize {
        defer destroys += 1;
        return if (destroys < destroy_rcs.len) destroy_rcs[destroys] else 0;
    }
    fn submit(_: usize, n: usize, cbs: [*]*core.Iocb) isize {
        submits += 1;
        if (again > 0) {
            again -= 1;
            return -core.e_again;
        }
        const take = @min(n, cap - queued);
        if (take == 0) return -core.e_again;
        for (cbs[0..take]) |cb| {
            queue[queued] = cb.data;
            queued += 1;
        }
        return @intCast(take);
    }
    fn getevents(_: usize, min: usize, n: usize, ev: [*]core.IoEvent) isize {
        getevents_calls += 1;
        if (hard_errors > 0) {
            hard_errors -= 1;
            return -5;
        }
        var cap_n = n;
        if (script_at < script.len) {
            const step = script[script_at];
            script_at += 1;
            if (step < 0) return step;
            cap_n = @min(n, @as(usize, @intCast(step)));
        }
        if (min > queued) {
            would_block = true; // a real io_getevents would never return
            return -22;
        }
        const k = @min(cap_n, queued);
        for (0..k) |i| {
            const data = queue[queued - 1 - i];
            const short = short_at != null and short_at.? == completed;
            ev[i] = .{ .data = data, .obj = 0, .res = if (short) @as(i64, @intCast(data)) - 512 else @intCast(data), .res2 = 0 };
            completed += 1;
        }
        queued -= k;
        return @intCast(k);
    }
};

test "slab AIO: EAGAIN with nothing in flight retries instead of blocking; errors leave nothing in flight" {
    const a = t.allocator;
    const sys: core.AioCtx.Sys = .{ .submit = FakeAio.submit, .getevents = FakeAio.getevents };
    var aio = try core.AioCtx.initWith(a, &sys);
    defer _ = aio.deinit(a);
    var buf: [4096]u8 = undefined;
    const sub: u32 = 512 << 10;
    // 3 MiB in 6 sub-reads; the first submits refused while none of ours is in flight
    FakeAio.reset();
    FakeAio.again = 3;
    const reqs = [_]core.AioCtx.ReadReq{.{ .file_off = 0, .io_bytes = 6 * sub, .dst_host = &buf }};
    try t.expectEqual(@as(u64, 6 * sub), try aio.readAll(3, &reqs));
    try t.expect(!FakeAio.would_block);
    try t.expectEqual(@as(usize, 0), FakeAio.queued);
    // a ring that never takes anything: a named error, never a blocking reap
    FakeAio.reset();
    FakeAio.cap = 0;
    try t.expectError(error.AioSubmitFailed, aio.readAll(3, &reqs));
    try t.expect(!FakeAio.would_block);
    // a tiny ring (8) under a 600-sub-read request (past the 512-deep iocb ring): EAGAIN reaps our own completions
    FakeAio.reset();
    FakeAio.cap = 8;
    const big = [_]core.AioCtx.ReadReq{.{ .file_off = 0, .io_bytes = 600 * sub, .dst_host = &buf }};
    try t.expectEqual(@as(u64, 600 * sub), try aio.readAll(3, &big));
    try t.expect(!FakeAio.would_block);
    try t.expectEqual(@as(usize, 600), FakeAio.completed);
    // a short read: a named error, and every submitted read reaped before it returns
    FakeAio.reset();
    FakeAio.short_at = 2;
    try t.expectError(error.AioShortRead, aio.readAll(3, &reqs));
    try t.expectEqual(@as(usize, 0), FakeAio.queued);
    try t.expectEqual(@as(usize, 6), FakeAio.completed);
    // the split path's start / finish pair reports the same
    FakeAio.reset();
    FakeAio.short_at = 0;
    var st = try aio.startAsync(3, &reqs);
    try t.expectError(error.AioShortRead, aio.finishAsync(&st));
    try t.expectEqual(@as(usize, 0), st.in_flight);
}

// ---- Fix loop 2: speculative floors, AIO poisoning, pack v3 ----

test "slab floors: Codex's 381+3 look-ahead sequence never takes the destination layer below its floor" {
    const a = t.allocator;
    // 40 layers x (381 small @ 6,635,520 B + 3 large @ 11,059,200 B), 38 GiB RAM, 0 VRAM, look-ahead 2
    const io = try a.alloc(u32, 40 * 384);
    defer a.free(io);
    for (io, 0..) |*v, i| v.* = if (i % 384 < 381) 6_635_520 else 11_059_200;
    const p = try core.SizeClassPlan.compute(a, io, 40, 384, .{ .vram_bytes = 0, .ram_bytes = 38 * GiB });
    try t.expectEqual(@as(u32, 2), p.classes);
    try t.expectEqual(@as(u32, 1), p.min_per_layer[1]); // Pool A: 40 floors + 3 surplus large slots
    var res = try core.Residency.init(a, &p, io, 40, 384);
    defer res.deinit(a);
    const freq = try a.alloc(u16, io.len);
    defer a.free(freq);
    @memset(freq, 50);
    a.free(try res.warm(a, freq));
    // Decode misses of other layers' large experts take L1's surplus until L1 holds just its floor (each admission
    // may only take an unpinned large slot of a layer above its floor: here, only L1's)
    var gen: u64 = 500;
    while (res.layerRes(1, 1) > res.floor(1, 1)) : (gen += 1) {
        for (res.metas[0][1]) |*m| if (m.key != core.none and res.layerOf(m.key) != 1) {
            m.pin_gen = gen;
        };
        var key: u32 = 2 * 384 + 381;
        while (res.resident[key] != core.none) key += if (key % 384 == 383) 382 else 1;
        const g = admit(&res, key, gen).?;
        try t.expectEqual(@as(u32, 1), res.layerOf(g.old_key));
    }
    try t.expectEqual(res.floor(1, 1), res.layerRes(1, 1));
    try checkFloors(&res);
    try checkPoolB(&p, &res, io);
    // this step every other layer's large slot is pinned (in use): no victim above its floor exists elsewhere
    gen = 1000;
    for (res.metas[0][1]) |*m| if (m.key != core.none and res.layerOf(m.key) != 1) {
        m.pin_gen = gen;
    };
    // look-ahead 2 predicts L1's two cold large experts: speculative, so both are skipped (never L1's own slot) ...
    var la: [2]core.Admitted = undefined;
    var n_la: usize = 0;
    var n_cold: usize = 0;
    for ([_]u32{ 384 + 381, 384 + 382, 384 + 383 }) |key| if (res.resident[key] == core.none) {
        n_cold += 1;
        if (res.reserve(key, gen, false)) |g| {
            la[n_la] = g;
            n_la += 1;
        }
    };
    try t.expectEqual(@as(usize, 2), n_cold);
    try t.expectEqual(@as(usize, 0), n_la);
    // ... whereas a mandatory decode miss may still take it (one out, one in once its read lands)
    try t.expect(res.pickVictim(.ram, 1, gen, 1, true) != null);
    // the look-ahead read "fails": nothing to release, L1 still at its floor and Pool B still holds its cold bytes
    for (la[0..n_la]) |g| res.failRead(g.loc, false);
    try t.expect(res.layerRes(1, 1) >= res.floor(1, 1));
    try checkFloors(&res);
    try checkPoolB(&p, &res, io);
    // with one surplus slot free to go, a speculative reservation takes it (a layer above its floor), and its
    // failed read leaves every layer at or above its floor
    var freed = false;
    for (res.metas[0][1]) |*m| if (!freed and m.key != core.none and res.layerRes(res.layerOf(m.key), 1) > res.floor(res.layerOf(m.key), 1)) {
        m.pin_gen = 0;
        freed = true;
    };
    try t.expect(freed);
    var cold_l1: u32 = 384 + 381;
    while (res.resident[cold_l1] != core.none) cold_l1 += 1;
    const g = res.reserve(cold_l1, gen, false).?;
    try t.expect(res.layerOf(g.old_key) != 1);
    res.failRead(g.loc, false);
    try checkFloors(&res);
    try checkPoolB(&p, &res, io);
    try checkConsistent(a, &res);
}

test "slab residency: a read into a poisoned AIO context quarantines its slot for good" {
    const a = t.allocator;
    const io = try mixedPack(a, 53, 6 * MiB, 10 * MiB, 20);
    defer a.free(io);
    const p = try core.SizeClassPlan.compute(a, io, layers, experts, .{ .vram_bytes = 0, .ram_bytes = 30 * GiB });
    var res = try core.Residency.init(a, &p, io, layers, experts);
    defer res.deinit(a);
    const freq = try a.alloc(u16, io.len);
    defer a.free(freq);
    @memset(freq, 3);
    a.free(try res.warm(a, freq));
    var key: u32 = 9 * experts;
    while (res.resident[key] != core.none or res.class_of[key] != 0) key += 1;
    const g = res.reserve(key, 10, true).?;
    res.failRead(g.loc, true); // its DMA may still land there
    try t.expectEqual(core.none, res.resident[key]);
    try t.expectEqual(core.none, res.meta(g.loc).key);
    // never handed out again, however far the clock runs
    for (0..4 * res.metas[0][0].len) |i| {
        const v = res.pickVictim(.ram, 0, 10_000 + i, core.none, true) orelse continue;
        try t.expect(v != core.locSlot(g.loc));
    }
}

test "slab AIO: 15 hard reap failures in a row still recover, the 16th poisons; a poisoned context refuses at once" {
    const a = t.allocator;
    const sys: core.AioCtx.Sys = .{ .submit = FakeAio.submit, .getevents = FakeAio.getevents };
    var buf: [4096]u8 = undefined;
    const reqs = [_]core.AioCtx.ReadReq{.{ .file_off = 0, .io_bytes = 6 * (512 << 10), .dst_host = &buf }};

    // 15 (the failed reap itself counts as the first): the 16th io_getevents reaps all 6, a plain read error
    {
        var aio = try core.AioCtx.initWith(a, &sys);
        defer _ = aio.deinit(a);
        FakeAio.reset();
        FakeAio.hard_errors = 15;
        try t.expectError(error.AioReadFailed, aio.readAll(3, &reqs));
        try t.expect(!aio.isPoisoned());
        try t.expectEqual(@as(usize, 0), FakeAio.queued);
        try t.expectEqual(@as(usize, 16), FakeAio.getevents_calls);
        try t.expectEqual(@as(u64, 6 * (512 << 10)), try aio.readAll(3, &reqs)); // and the context reads on
    }
    // 16 in a row: the 6 reads stay queued in the "kernel", so the context is poisoned
    {
        var aio = try core.AioCtx.initWith(a, &sys);
        defer _ = aio.deinit(a);
        FakeAio.reset();
        FakeAio.hard_errors = 16;
        try t.expectError(error.AioContextPoisoned, aio.readAll(3, &reqs));
        try t.expect(aio.isPoisoned());
        try t.expectEqual(@as(usize, 6), FakeAio.queued); // still in flight: their targets must never be reused
        try t.expectEqual(@as(usize, 16), FakeAio.getevents_calls);
        const submits = FakeAio.submits;
        // even once the ring would answer again, the stale completions are never taken
        try t.expectError(error.AioContextPoisoned, aio.readAll(3, &reqs));
        try t.expectError(error.AioContextPoisoned, aio.startAsync(3, &reqs));
        try t.expectEqual(submits, FakeAio.submits);
        try t.expectEqual(@as(usize, 16), FakeAio.getevents_calls);
        try t.expectEqual(@as(usize, 6), FakeAio.queued);
    }
    // > 512 sub-reads: startAsync fills the ring, finishAsync poisons it; retrying finishAsync on the same state
    // submits none of the remaining sub-reads and reaps nothing
    {
        var aio = try core.AioCtx.initWith(a, &sys);
        defer _ = aio.deinit(a);
        FakeAio.reset();
        const big = [_]core.AioCtx.ReadReq{.{ .file_off = 0, .io_bytes = 600 * (512 << 10), .dst_host = &buf }};
        var st = try aio.startAsync(3, &big);
        try t.expectEqual(@as(usize, 512), FakeAio.queued);
        FakeAio.hard_errors = 16;
        try t.expectError(error.AioContextPoisoned, aio.finishAsync(&st));
        try t.expect(aio.isPoisoned());
        const submits = FakeAio.submits;
        const reaps = FakeAio.getevents_calls;
        FakeAio.hard_errors = 0;
        for (0..3) |_| try t.expectError(error.AioContextPoisoned, aio.finishAsync(&st));
        try t.expectEqual(submits, FakeAio.submits);
        try t.expectEqual(reaps, FakeAio.getevents_calls);
        try t.expectEqual(@as(usize, 512), FakeAio.queued);
        try t.expectEqual(@as(usize, 0), FakeAio.completed);
    }
}

fn exists(io: std.Io, path: []const u8) bool {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

fn writeFile(io: std.Io, path: []const u8, bytes: []const u8) !void {
    var f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer f.close(io);
    try f.writePositionalAll(io, bytes, 0);
}

fn buildPack(a: std.mem.Allocator, io: std.Io, dir: []const u8, run: []const u8, lay: core.Layout, hash: [32]u8) !void {
    var w = try core.PackWriter.create(a, io, dir, "experts", 4);
    defer w.deinit();
    for (0..4) |_| try w.add(run, lay);
    try w.finish("TESTPACK", 2, 2, hash);
}

test "slab pack v3: content-addressed names, private temporaries, entries hash and exact layouts guard every open" {
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path, "pack" });
    defer a.free(dir);
    const magic = "TESTPACK";
    const lay = core.expertLayout(.{ 100, 200, 300 });
    const run = try a.alloc(u8, lay.io_bytes);
    defer a.free(run);
    @memset(run, 0xab);
    const h1: [32]u8 = @splat(1);
    const h2: [32]u8 = @splat(2);

    // bad runs refused; a pack missing an expert never publishes and leaves no temporary behind
    {
        var w = try core.PackWriter.create(a, io, dir, "experts", 4);
        const tmp_nvme = try a.dupe(u8, w.nvme_tmp);
        defer a.free(tmp_nvme);
        try t.expect(exists(io, tmp_nvme));
        try t.expectError(error.InvalidPackRun, w.add(run[0..0], .{ .offs = .{ 0, 0, 0 }, .io_bytes = 0 }));
        try t.expectError(error.InvalidPackRun, w.add(run, .{ .offs = lay.offs, .io_bytes = 2 * lay.io_bytes }));
        for (0..3) |_| try w.add(run, lay);
        try t.expectError(error.IncompletePack, w.finish(magic, 2, 2, h1));
        try w.add(run, lay);
        try t.expectError(error.PackOverfull, w.add(run, lay));
        w.deinit();
        try t.expect(!exists(io, tmp_nvme));
    }
    try t.expect((try core.openPack(a, io, dir, "experts", magic, 2, 2, &h1)) == null);

    // two writers at once: private temporaries, the same published (content-addressed) result
    {
        var w1 = try core.PackWriter.create(a, io, dir, "experts", 4);
        defer w1.deinit();
        var w2 = try core.PackWriter.create(a, io, dir, "experts", 4);
        defer w2.deinit();
        try t.expect(!std.mem.eql(u8, w1.nvme_tmp, w2.nvme_tmp) and !std.mem.eql(u8, w1.idx_tmp, w2.idx_tmp));
        for (0..4) |_| {
            try w1.add(run, lay);
            try w2.add(run, lay);
        }
        try w1.finish(magic, 2, 2, h1);
        try w2.finish(magic, 2, 2, h1);
    }
    const nvme_path = try std.fmt.allocPrint(a, "{s}/experts.0101010101010101.nvme", .{dir});
    defer a.free(nvme_path);
    const idx_path = try std.fmt.allocPrint(a, "{s}/experts.0101010101010101.idx", .{dir});
    defer a.free(idx_path);
    try t.expect(exists(io, nvme_path) and exists(io, idx_path));
    {
        var o = (try core.openPack(a, io, dir, "experts", magic, 2, 2, &h1)).?;
        defer o.deinit(a);
        try t.expectEqual(core.pack_version, o.hdr.version);
        try t.expectEqual(@as(u64, 4 * lay.io_bytes), o.hdr.total_nvme_bytes);
        try t.expect(core.layoutsMatch(o.entries, &.{ lay, lay, lay, lay }));
        try t.expect(!core.layoutsMatch(o.entries, &.{ lay, lay, lay, core.expertLayout(.{ 100, 200, 4000 }) }));
    }
    // another checkpoint's hash names other files; another magic or geometry under this name is stale
    try t.expect((try core.openPack(a, io, dir, "experts", magic, 2, 2, &h2)) == null);
    try t.expect((try core.openPack(a, io, dir, "experts", "OTHERPAK", 2, 2, &h1)) == null);
    try t.expect((try core.openPack(a, io, dir, "experts", magic, 4, 1, &h1)) == null);

    // a corrupted entry (here: one run aliasing another) fails the entries hash
    const idx = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(1 << 20));
    defer a.free(idx);
    const bad = try a.dupe(u8, idx);
    defer a.free(bad);
    std.mem.bytesAsValue(core.Entry, bad[@sizeOf(core.Header) + @sizeOf(core.Entry) ..][0..@sizeOf(core.Entry)]).file_off = 0;
    try writeFile(io, idx_path, bad);
    try t.expect((try core.openPack(a, io, dir, "experts", magic, 2, 2, &h1)) == null);
    try writeFile(io, idx_path, idx);
    var reopened = (try core.openPack(a, io, dir, "experts", magic, 2, 2, &h1)).?;
    reopened.deinit(a);
    // a data file of another size (truncated, or replaced) is refused on the descriptor it opened
    try writeFile(io, nvme_path, run);
    try t.expect((try core.openPack(a, io, dir, "experts", magic, 2, 2, &h1)) == null);
    try buildPack(a, io, dir, run, lay, h1);
    var rebuilt = (try core.openPack(a, io, dir, "experts", magic, 2, 2, &h1)).?;
    rebuilt.deinit(a);

    // the exact layout rule: back to back from 0 to the total, each run non-empty, 4 KiB-padded, parts in order
    const e0: core.Entry = .{ .file_off = 0, .io_bytes = 4096, .w1_off = 0, .w3_off = 128, .w2_off = 384 };
    const e1: core.Entry = .{ .file_off = 4096, .io_bytes = 8192, .w1_off = 0, .w3_off = 64, .w2_off = 4160 };
    try t.expect(core.entriesValid(&.{ e0, e1 }, 12288));
    try t.expect(!core.entriesValid(&.{ e0, e1 }, 16384)); // trailing bytes
    var x = e1;
    x.file_off = 0; // aliases e0
    try t.expect(!core.entriesValid(&.{ e0, x }, 12288));
    x = e1;
    x.file_off = 8192; // a gap
    try t.expect(!core.entriesValid(&.{ e0, x }, 16384));
    for ([_]core.Entry{
        .{ .file_off = 0, .io_bytes = 0, .w1_off = 0, .w3_off = 0, .w2_off = 0 },
        .{ .file_off = 0, .io_bytes = 5000, .w1_off = 0, .w3_off = 64, .w2_off = 128 },
        .{ .file_off = 0, .io_bytes = 4096, .w1_off = 64, .w3_off = 128, .w2_off = 192 },
        .{ .file_off = 0, .io_bytes = 4096, .w1_off = 0, .w3_off = 0, .w2_off = 128 },
        .{ .file_off = 0, .io_bytes = 4096, .w1_off = 0, .w3_off = 128, .w2_off = 128 },
        .{ .file_off = 0, .io_bytes = 4096, .w1_off = 0, .w3_off = 128, .w2_off = 4096 },
        .{ .file_off = 0, .io_bytes = 4096, .w1_off = 0, .w3_off = 100, .w2_off = 192 },
    }) |bad_e| try t.expect(!core.entriesValid(&.{bad_e}, bad_e.io_bytes));
}

// ---- Fix loop 4: teardown of a poisoned context, consecutive-failure reset ----

/// A context poisoned the way the slabs see it: 16 hard reap failures with its 6 reads still queued.
fn poisonedCtx(a: std.mem.Allocator, sys: *const core.AioCtx.Sys, buf: *[4096]u8) !core.AioCtx {
    var aio = try core.AioCtx.initWith(a, sys);
    errdefer _ = aio.deinit(a);
    FakeAio.reset();
    FakeAio.hard_errors = 16;
    const reqs = [_]core.AioCtx.ReadReq{.{ .file_off = 0, .io_bytes = 6 * (512 << 10), .dst_host = buf }};
    try t.expectError(error.AioContextPoisoned, aio.readAll(3, &reqs));
    try t.expect(aio.isPoisoned());
    return aio;
}

test "slab AIO teardown: a poisoned context is still destroyed; its pools may go only if that succeeded" {
    const a = t.allocator;
    const sys: core.AioCtx.Sys = .{ .submit = FakeAio.submit, .getevents = FakeAio.getevents, .destroy = FakeAio.destroy };
    var buf: [4096]u8 = undefined;
    // io_destroy interrupted twice, then done: retried, and the targets are safe to free (no ring leaked)
    {
        var aio = try poisonedCtx(a, &sys, &buf);
        FakeAio.destroy_rcs = &.{ -core.e_intr, -core.e_intr, 0 };
        try t.expect(aio.deinit(a));
        try t.expectEqual(@as(usize, 3), FakeAio.destroys);
    }
    // io_destroy fails (EINVAL): its reads may still land, so the caller must keep the pools mapped
    {
        var aio = try poisonedCtx(a, &sys, &buf);
        FakeAio.destroy_rcs = &.{-22};
        try t.expect(!aio.deinit(a));
        try t.expectEqual(@as(usize, 1), FakeAio.destroys);
    }
    // an unpoisoned context's targets are always free to go (nothing is in flight), even if io_destroy fails
    {
        var aio = try core.AioCtx.initWith(a, &sys);
        FakeAio.reset();
        FakeAio.destroy_rcs = &.{-22};
        try t.expect(aio.deinit(a));
        try t.expectEqual(@as(usize, 1), FakeAio.destroys);
    }
    // no destroy syscall (a test context): nothing to tear down
    {
        const bare: core.AioCtx.Sys = .{ .submit = FakeAio.submit, .getevents = FakeAio.getevents };
        var aio = try poisonedCtx(a, &bare, &buf);
        try t.expect(aio.deinit(a));
        try t.expectEqual(@as(usize, 0), FakeAio.destroys);
    }
}

test "slab AIO: a reap that makes progress resets the run of failures (10, 1 done, 10, done: never poisoned)" {
    const a = t.allocator;
    const sys: core.AioCtx.Sys = .{ .submit = FakeAio.submit, .getevents = FakeAio.getevents };
    var aio = try core.AioCtx.initWith(a, &sys);
    defer _ = aio.deinit(a);
    var buf: [4096]u8 = undefined;
    const reqs = [_]core.AioCtx.ReadReq{.{ .file_off = 0, .io_bytes = 6 * (512 << 10), .dst_host = &buf }};
    FakeAio.reset();
    const fail10: [10]isize = @splat(-5);
    FakeAio.script = &(fail10 ++ [_]isize{1} ++ fail10);
    try t.expectError(error.AioReadFailed, aio.readAll(3, &reqs)); // 20 failures in all, never 16 in a row
    try t.expect(!aio.isPoisoned());
    try t.expectEqual(@as(usize, 0), FakeAio.queued);
    try t.expectEqual(@as(usize, 6), FakeAio.completed);
    try t.expectEqual(@as(usize, 10 + 1 + 10 + 1), FakeAio.getevents_calls);
}

// ---- VRAM stage (TF_DSV41_PF_VRAM_STAGE_MIB / TF_DSV41_DEC_VRAM_STAGE): placement only, no device ----

const stage_dev: u64 = 0x7000_0000_0000; // a fake GDDR base: the stage's chunk is never dereferenced here
const pool_dev: u64 = 0x1000_0000_0000; // the experts' own (Pool V / Pool A / Pool B) addresses

fn fakeStage(cap: u64) core.ByteSlab {
    return .{ .chunk = .{ .host = null, .dev = stage_dev, .slots = 0 }, .len = @intCast(cap) };
}

/// One layer staged as ensurePrefillLayer does: `host[e]` false = Pool V; returns the bytes copied.
fn stageLayer(st: ?*core.ByteSlab, io: []const u32, host: []const bool, at: []core.Staged) u64 {
    if (st) |v| v.reset();
    var copied: u64 = 0;
    for (io, host, at, 0..) |n, h, *a, e| {
        a.* = core.stageAt(st, h, n, pool_dev + e * 16 * MiB);
        if (a.copy) copied += n;
    }
    return copied;
}

test "vram stage: every expert of a layer gets exactly one address; Pool V zero-copy; host experts fill the cap" {
    const a = t.allocator;
    const io = try mixedPack(a, 7, 6 * MiB + 123, 10 * MiB + 5, 20);
    defer a.free(io);
    const lay = io[0..experts];
    var host: [experts]bool = undefined;
    for (&host, 0..) |*h, e| h.* = e % 3 != 0; // every third expert in Pool V
    const cap: u64 = 256 * MiB;
    var st = fakeStage(cap);
    var at: [experts]core.Staged = undefined;
    const copied = stageLayer(&st, lay, &host, &at);
    try t.expect(copied > 0 and st.used <= cap);
    var staged_bytes: u64 = 0;
    var spilled = false;
    for (at, host, lay, 0..) |s, h, n, e| {
        const own = pool_dev + e * 16 * MiB;
        if (!h) {
            try t.expect(!s.copy); // Pool V: its own GDDR, never copied
            try t.expectEqual(own, s.dev);
            continue;
        }
        if (!s.copy) {
            try t.expectEqual(own, s.dev); // past the cap: its own pinned bytes (DEVICEMAP), same bits
            spilled = true;
            continue;
        }
        // staged: inside the stage, page-aligned, disjoint from every other staged expert
        try t.expect(s.dev >= stage_dev and s.dev + n <= stage_dev + cap);
        try t.expectEqual(@as(u64, 0), (s.dev - stage_dev) % core.page_size);
        for (at[0..e], host[0..e], lay[0..e]) |o, oh, on| {
            if (!oh or !o.copy) continue;
            try t.expect(s.dev + n <= o.dev or o.dev + on <= s.dev);
        }
        staged_bytes += std.mem.alignForward(u64, n, core.page_size);
    }
    try t.expect(spilled); // ~170 host experts x 6-10 MiB never fit 256 MiB
    try t.expectEqual(@as(u64, st.used), staged_bytes);
}

test "vram stage: no host experts copy nothing; stage off keeps every address" {
    const io = [_]u32{ page(6 * MiB), page(10 * MiB), page(6 * MiB) };
    var at: [3]core.Staged = undefined;
    var st = fakeStage(512 * MiB);
    try t.expectEqual(@as(u64, 0), stageLayer(&st, &io, &.{ false, false, false }, &at));
    try t.expectEqual(@as(usize, 0), st.used);
    for (at, 0..) |s, e| try t.expectEqual(core.Staged{ .dev = pool_dev + e * 16 * MiB, .copy = false }, s);
    try t.expectEqual(@as(u64, 0), stageLayer(null, &io, &.{ true, true, true }, &at)); // TF_DSV41_PF_VRAM_STAGE_MIB=0
    for (at, 0..) |s, e| try t.expectEqual(core.Staged{ .dev = pool_dev + e * 16 * MiB, .copy = false }, s);
}

test "vram stage: each call restarts at the stage's base; a too-big expert is skipped, a later one still fits" {
    const io = [_]u32{ page(200 * MiB), page(100 * MiB), page(50 * MiB) };
    var at: [3]core.Staged = undefined;
    var st = fakeStage(256 * MiB);
    _ = stageLayer(&st, &io, &.{ true, true, true }, &at);
    try t.expectEqual(stage_dev, at[0].dev);
    try t.expect(!at[1].copy); // 200 + 100 > 256
    try t.expectEqual(stage_dev + 200 * MiB, at[2].dev);
    _ = stageLayer(&st, io[1..], &.{ true, true }, at[0..2]); // the next call (layer or decode) reuses from 0
    try t.expectEqual(stage_dev, at[0].dev);
    try t.expectEqual(stage_dev + 100 * MiB, at[1].dev);
}

const RamSet = struct {
    ram: []const bool,
    pub fn isRam(q: @This(), e: u32) bool {
        return e < q.ram.len and q.ram[e];
    }
};

test "decode vram stage: Pool A hits move behind the misses into pass 2, Pool V hits + shared stay in pass 1" {
    const E = 8; // id 8 = the shared expert (never Pool A)
    var ram = [_]bool{ false, true, false, true, true, false, false, false };
    var hits: [16]u32 = @splat(0);
    hits[0..6].* = .{ 8, 0, 1, 2, 3, 4 };
    var misses: [16]u32 = @splat(0);
    misses[0..2].* = .{ 6, 7 };
    var exp_pos: [E + 1]i16 = @splat(-1);
    for (hits[0..6], 0..) |e, u| exp_pos[e] = @intCast(u);
    for (misses[0..2], 0..) |e, u| exp_pos[e] = -@as(i16, @intCast(u)) - 2;
    var n_hit: usize = 6;
    const n_ram = core.movePass2(&hits, &n_hit, &misses, 2, &exp_pos, RamSet{ .ram = &ram });
    try t.expectEqual(@as(usize, 3), n_ram);
    try t.expectEqualSlices(u32, &.{ 8, 0, 2 }, hits[0..n_hit]); // pass 1: shared first, order kept
    try t.expectEqualSlices(u32, &.{ 6, 7, 1, 3, 4 }, misses[0 .. 2 + n_ram]); // pass 2: misses, then Pool A hits
    // every picked expert in exactly one pass, exp_pos naming its slot there (members are built from it)
    for (hits[0..n_hit], 0..) |e, u| try t.expectEqual(@as(i16, @intCast(u)), exp_pos[e]);
    for (misses[0 .. 2 + n_ram], 0..) |e, u| try t.expectEqual(-@as(i16, @intCast(u)) - 2, exp_pos[e]);
    try t.expectEqual(@as(i16, -1), exp_pos[5]); // never picked
}

test "decode vram stage: no Pool A hits (or the stage off) leaves both passes as they were" {
    var hits: [8]u32 = @splat(0);
    hits[0..3].* = .{ 8, 0, 2 };
    var misses: [8]u32 = @splat(0);
    var exp_pos: [9]i16 = @splat(-1);
    for (hits[0..3], 0..) |e, u| exp_pos[e] = @intCast(u);
    var n_hit: usize = 3;
    try t.expectEqual(@as(usize, 0), core.movePass2(&hits, &n_hit, &misses, 0, &exp_pos, RamSet{ .ram = &.{ false, false, false } }));
    try t.expectEqual(@as(usize, 3), n_hit);
    try t.expectEqualSlices(u32, &.{ 8, 0, 2 }, hits[0..3]);
    for (hits[0..3], 0..) |e, u| try t.expectEqual(@as(i16, @intCast(u)), exp_pos[e]);
}

test "vram stage: its length rounds the budget down to whole pages (0 under a page: no stage)" {
    try t.expectEqual(@as(usize, 0), core.vramStageLen(0));
    try t.expectEqual(@as(usize, 0), core.vramStageLen(core.page_size - 1));
    try t.expectEqual(@as(usize, core.page_size), core.vramStageLen(core.page_size));
    for ([_]u64{ 512 * MiB, 512 * MiB + 1, 3 * GiB + 4095, 777_777_777 }) |want| {
        const len = core.vramStageLen(want);
        try t.expect(len <= want and want - len < core.page_size);
        try t.expectEqual(@as(usize, 0), len % core.page_size);
    }
}

test "decode look-ahead: a call waits only when one of its NVMe misses is still in flight there" {
    var inflight: [16]i8 = @splat(-1);
    inflight[5] = 0;
    inflight[9] = 1;
    try t.expect(!core.anyInflight(&inflight, &.{})); // 0-miss layer (Pool A hits staged): never stalls
    try t.expect(!core.anyInflight(&inflight, &.{ 1, 2, 3 })); // disjoint
    try t.expect(core.anyInflight(&inflight, &.{ 2, 9 }));
}

test "vram stage: a failed restage leaves no layer published (no layer-major reuse of a half-written stage)" {
    const src = @embedFile("expert_slab.zig");
    const reset = src[std.mem.indexOf(u8, src, "    fn resetStage(s: *Slab) void {").?..];
    const reset_body = reset[0..std.mem.indexOf(u8, reset, "\n    }\n").?];
    try t.expect(std.mem.indexOf(u8, reset_body, "s.stage_layer = none;") != null); // every reset unpublishes
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, src, "s.stage_layer = L;")); // one publisher
    const fn_at = std.mem.indexOf(u8, src, "    fn stagePrefillTp(").?;
    const body = src[fn_at..][0..std.mem.indexOf(u8, src[fn_at..], "\n    }\n").?];
    const first_try = std.mem.indexOf(u8, body, "try ").?;
    // invalidated before anything can fail ...
    try t.expect(std.mem.indexOf(u8, body, "s.pf_loaded_gm_layer[half] = none;").? < first_try);
    try t.expect(std.mem.indexOf(u8, body, "s.resetStage();").? < first_try);
    // ... published only after the last copy / upload that can fail
    const publish = std.mem.indexOf(u8, body, "s.stage_layer = L;").?;
    try t.expect(std.mem.lastIndexOf(u8, body, "try ").? < publish);
    // and the reuse is gated on it
    try t.expect(std.mem.indexOf(u8, src, "(s.vram_stage == null or s.stage_layer == L)") != null);
}
