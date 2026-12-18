const std = @import("std");
const cuda = @import("cuda");
const mock = @import("load_mock.zig");
const ws = @import("forward_prefill_k4.zig");
const fwd = @import("forward.zig");
const pf = @import("forward_prefill.zig");
const run = @import("run.zig");
const t = std.testing;
test "Completion ownership: workspace completion failure retains its published owner and retries before use" {
    var d = mock.init();
    var runner: run.Runner = .{ .gpa = t.allocator, .d = &d, .stream = .{ .d = &d, .handle = null }, .kernels = undefined, .triton = undefined, .weights = undefined };
    defer runner.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var plan: @import("buffers.zig").Plan = .{ .a = arena.allocator() };
    try plan.sizes.put(arena.allocator(), "w.k4~one", 64);
    var state: pf.State = .{};
    state.k4ws = .{ .plan = plan, .allocs = 4, .releases = 4 };
    var f: fwd.Forward = undefined;
    f.prefill_state = &state;
    f.runner = &runner;
    defer {
        mock.fail_sync = false;
        runner.stream.synchronize() catch unreachable;
        if (state.k4ws.buf) |*b| {
            if (mock.live[b.ptr / 256]) b.free();
        }
    }
    mock.fail_sync = true;
    try t.expectError(error.NotReady, ws.k4Acquire(&f));
    try t.expect(state.k4ws.buf != null);
    try t.expect(mock.live[state.k4ws.buf.?.ptr / 256]);
    try t.expectEqual(@as(usize, 0), mock.early_free);
    try t.expectError(error.NotReady, ws.k4Acquire(&f));
    mock.fail_sync = false;
    try ws.k4Acquire(&f);
    try ws.k4Release(&f);
    try t.expect(runner.addressOf("w.k4~one") == null);
    try t.expectEqual(mock.allocated, mock.freed);
    try t.expectEqual(@as(usize, 0), mock.double_free);
}
test "Completion ownership: device growth preserves the old owner on replacement failure" {
    var d = mock.init();
    var b: ?cuda.DeviceBuffer = try cuda.DeviceBuffer.alloc(&d, 256);
    const old = b.?.ptr;
    defer if (b) |*x| {
        if (mock.live[x.ptr / 256]) x.free();
    };
    mock.fail_alloc = true;
    try t.expectError(error.NotReady, @import("forward_prefill_glue.zig").grow(&b, &d, 512));
    try t.expectEqual(old, b.?.ptr);
    try t.expect(mock.live[old / 256]);
    mock.fail_alloc = false;
    _ = try @import("forward_prefill_glue.zig").grow(&b, &d, 512);
    b.?.free();
    b = null;
    try t.expectEqual(mock.allocated, mock.freed);
    try t.expectEqual(@as(usize, 0), mock.double_free);
}

test "Completion ownership: borrowed upload caller can unwind after failed completion while its copy remains retained" {
    var d = mock.init();
    var runner: run.Runner = .{ .gpa = t.allocator, .d = &d, .stream = .{ .d = &d, .handle = null }, .kernels = undefined, .triton = undefined, .weights = undefined };
    var cfg: @import("config.zig").Config = .{};
    var widths: @import("block.zig").Widths = .{};
    var f = fwd.Forward.init(t.allocator, &cfg, &widths, .{}, &runner, undefined);
    var dst = try cuda.DeviceBuffer.alloc(&d, 16);
    defer {
        mock.fail_sync = false;
        runner.stream.synchronize() catch unreachable;
        f.uploads.close() catch unreachable;
        dst.free();
        f.arena.deinit();
    }
    mock.fail_sync = true;
    {
        const source = try t.allocator.dupe(u8, &@as([16]u8, @splat(0x7b)));
        defer t.allocator.free(source);
        try t.expectError(error.NotReady, f.upload(dst.ptr, source));
    }
    try t.expect(f.uploads.pending);
    try t.expect(mock.pinned != null);
    try t.expect(std.mem.allEqual(u8, mock.pinned.?[0..16], 0x7b));
    try t.expectEqual(@as(usize, 0), mock.early_free);
    mock.fail_sync = false;
    try f.uploads.close();
    try t.expect(mock.pinned == null);
}

fn mappingCase(a: std.mem.Allocator) !void {
    var d = mock.init();
    var runner: run.Runner = .{ .gpa = a, .d = &d, .stream = .{ .d = &d, .handle = null }, .kernels = undefined, .triton = undefined, .weights = undefined };
    defer runner.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var plan: @import("buffers.zig").Plan = .{ .a = arena.allocator() };
    try plan.sizes.put(arena.allocator(), "w.k4~one", 16);
    try plan.sizes.put(arena.allocator(), "w.k4~two", 16);
    var state: pf.State = .{};
    state.k4ws = .{ .plan = plan, .allocs = 4, .releases = 4 };
    var f: fwd.Forward = undefined;
    f.prefill_state = &state;
    f.runner = &runner;
    defer {
        runner.stream.synchronize() catch unreachable;
        ws.k4Release(&f) catch unreachable;
    }
    ws.k4Acquire(&f) catch |e| {
        try t.expect(runner.addressOf("w.k4~one") == null);
        try t.expect(runner.addressOf("w.k4~two") == null);
        try t.expect(state.k4ws.buf != null);
        try t.expect(mock.live[state.k4ws.buf.?.ptr / 256]);
        return e;
    };
}
test "Completion ownership: failed workspace mapping publication unwinds every partial external binding" {
    try t.checkAllAllocationFailures(t.allocator, mappingCase, .{});
}

test "Completion ownership: K4 acquire binds the alias layout and releases every name after completion" {
    const scratch = @import("prefill_scratch.zig");
    var d = mock.init();
    var runner: run.Runner = .{ .gpa = t.allocator, .d = &d, .stream = .{ .d = &d, .handle = null }, .kernels = undefined, .triton = undefined, .weights = undefined };
    defer runner.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var plan: @import("buffers.zig").Plan = .{ .a = arena.allocator() };
    for (scratch.members, [_]u64{ 64, 512, 128, 256, 1024 }) |role, bytes|
        try plan.sizes.put(arena.allocator(), role, bytes);
    var state: pf.State = .{};
    state.k4ws = .{ .plan = plan, .alias = true, .allocs = 4, .releases = 4 };
    var f: fwd.Forward = undefined;
    f.prefill_state = &state;
    f.runner = &runner;
    defer {
        mock.fail_sync = false;
        ws.k4Release(&f) catch unreachable;
    }
    try ws.k4Acquire(&f);
    try t.expectEqual(@as(u64, 1536), state.k4ws.bytes);
    try t.expectEqual(runner.addressOf(scratch.members[0]), runner.addressOf(scratch.members[1]));
    try t.expectEqual(runner.addressOf(scratch.members[0]), runner.addressOf(scratch.members[2]));
    try t.expectEqual(runner.addressOf(scratch.members[3]), runner.addressOf(scratch.members[4]));
    mock.fail_sync = true;
    try t.expectError(error.NotReady, ws.k4Release(&f));
    for (scratch.members) |role| try t.expect(runner.addressOf(role) != null);
    try t.expect(state.k4ws.buf != null);
    mock.fail_sync = false;
    try ws.k4Release(&f);
    for (scratch.members) |role| try t.expect(runner.addressOf(role) == null);
    try t.expectEqual(mock.allocated, mock.freed);
    try t.expectEqual(@as(usize, 0), mock.early_free);
}

test "K4 remainder splitting caps sub-4K replay tails at prefill_rows bounded by seg" {
    try t.expectEqual(@as(usize, 4096), pf.singleRows(6000, .replay, 2048, 4096));
    try t.expectEqual(@as(usize, 2048), pf.singleRows(3500, .replay, 2048, 4096));
    try t.expectEqual(@as(usize, 1452), pf.singleRows(1452, .replay, 2048, 4096));
    try t.expectEqual(@as(usize, 3500), pf.singleRows(3500, .full, 2048, 4096));
    try t.expectEqual(@as(usize, 1024), pf.singleRows(1500, .replay, 2048, 1024));
    try t.expectApproxEqAbs(@as(f64, 6.5), try ws.retainFloorGiB(), 1e-9);
}

test "K4 retention respects retain floor, re-checks memory in wsAgreedWith, and evicts on graph pressure" {
    const graphs = @import("graphs.zig");
    const FakeAgree = struct {
        peer_ok: bool = true,
        calls: usize = 0,
        last_vote: bool = false,
        fn all(ctx: *anyopaque, ok: bool) anyerror!bool {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.calls += 1;
            s.last_vote = ok;
            return ok and s.peer_ok;
        }
    };
    var d = mock.init();
    var runner: run.Runner = .{ .gpa = t.allocator, .d = &d, .stream = .{ .d = &d, .handle = null }, .kernels = undefined, .triton = undefined, .weights = undefined };
    defer runner.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var plan: @import("buffers.zig").Plan = .{ .a = arena.allocator() };
    try plan.sizes.put(arena.allocator(), "w.k4~one", 256);
    var state: pf.State = .{ .ws_fallbacks = 4 };
    state.k4ws = .{ .plan = plan, .allocs = 4, .releases = 4 };
    var f: fwd.Forward = undefined;
    f.prefill_state = &state;
    f.runner = &runner;
    ws.registerEvict(&f);
    defer {
        ws.unregisterEvict(&f);
        ws.k4FreeNow(&f) catch unreachable;
    }

    var fa: FakeAgree = .{};
    const ag: graphs.gc.Agree = .{ .ctx = &fa, .all = FakeAgree.all };

    // Retain above retain floor (6.5 GiB); free below retain floor even if above wsFloor (4.75 GiB).
    try ws.k4Acquire(&f);
    try ws.k4ReleaseWith(&f, 6.80, 6.50, ag);
    try t.expect(state.k4ws.buf != null);
    try t.expect(runner.addressOf("w.k4~one") != null);
    try t.expectEqual(@as(usize, 0), mock.freed);

    // wsAgreedWith re-checks memory even while retained, freeing workspace when a rank dips below hard floor.
    try t.expect(try ws.wsAgreedWith(&f, 5.20, 4.75, ag));
    try t.expect(state.k4ws.buf != null);
    try t.expect(!(try ws.wsAgreedWith(&f, 4.50, 4.75, ag)));
    try t.expect(state.k4ws.buf == null);
    try t.expect(runner.addressOf("w.k4~one") == null);
    try t.expectEqual(mock.allocated, mock.freed);

    // Below retain floor frees on release; peer disagreement frees on release.
    try ws.k4Acquire(&f);
    try ws.k4ReleaseWith(&f, 5.80, 6.50, ag);
    try t.expect(state.k4ws.buf == null);
    try ws.k4Acquire(&f);
    fa.peer_ok = false;
    try ws.k4ReleaseWith(&f, 7.50, 6.50, ag);
    try t.expect(state.k4ws.buf == null);
    fa.peer_ok = true;

    // Graph pressure triggers k4Evict; in_use blocks it; evicted rank still joins k4Release collective.
    try ws.k4Acquire(&f);
    state.k4ws.in_use = true;
    try t.expect(!ws.k4Evict(&f));
    try t.expect(state.k4ws.buf != null);
    state.k4ws.in_use = false;

    const Probe = struct {
        var k4: *ws.K4 = undefined;
        fn avail() ?f64 {
            return if (k4.buf != null) 4.50 else 6.80;
        }
    };
    Probe.k4 = &state.k4ws;
    const saved_rule = graphs.rule;
    defer graphs.rule = saved_rule;
    graphs.rule = .{ .keep_gib = 4.8125, .cost_gib = 0.0625 };
    try t.expect(graphs.roomWith(Probe.avail));
    try t.expect(state.k4ws.buf == null);
    try t.expect(state.k4ws.evicted);
    try t.expectEqual(mock.allocated, mock.freed);

    const calls_before = fa.calls;
    try ws.k4ReleaseWith(&f, 7.50, 6.50, ag);
    try t.expectEqual(calls_before + 1, fa.calls);
    try t.expect(!fa.last_vote);
    try t.expect(!state.k4ws.evicted);
}
