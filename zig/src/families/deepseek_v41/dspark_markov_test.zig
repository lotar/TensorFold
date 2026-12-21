//! DSpark's host Markov mirror (126 MiB): downloaded once, kept while a host chain runs every round, released only
//! after the device chain passed its check rounds (zig build test-dsv41-device-host).
const std = @import("std");
const GpuPass = @import("dspark_gpu.zig").GpuPass;

test "dspark markov: repeated host-chain rounds reuse the cached mirror (no download, no allocation)" {
    var w1 = [_]u16{ 1, 2, 3, 4 };
    var w2 = [_]u16{ 5, 6, 7, 8 };
    // any allocation (a re-download allocates both halves first) fails the round
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    var x: GpuPass = undefined;
    x.gpa = failing.allocator();
    x.w1 = &w1;
    x.w2 = &w2;
    x.markov.w1 = &w1;
    x.markov.w2 = &w2;
    for (0..122) |_| try x.ensureHostMarkov(); // the baseline's 122 decode rounds
    try std.testing.expectEqual(@as(usize, 0), failing.allocations);
    try std.testing.expectEqual(@as([*]u16, &w1), x.w1.ptr);
    try std.testing.expectEqual(@as([*]u16, &w2), x.w2.ptr);
}

fn calls(src: []const u8) usize {
    return std.mem.count(u8, src, "releaseHostMarkov();");
}

test "dspark markov: the mirror is released only at the device chain's passed verdict, never per round" {
    // GpuPass.finish and SlotPass's host chains (every round without a device chain) never release it
    try std.testing.expectEqual(@as(usize, 0), calls(@embedFile("dspark_gpu.zig")));
    try std.testing.expectEqual(@as(usize, 0), calls(@embedFile("dspark_slots.zig")));
    const dev = @embedFile("dspark_slots_device.zig");
    try std.testing.expectEqual(@as(usize, 1), calls(dev));
    const at = std.mem.indexOf(u8, dev, "releaseHostMarkov();").?;
    const line_start = std.mem.lastIndexOfScalar(u8, dev[0..at], '\n').? + 1;
    try std.testing.expect(std.mem.indexOf(u8, dev[line_start..at], "if (!ch.off)") != null);
    try std.testing.expect(std.mem.indexOf(u8, dev[0..line_start], "if (ch.stats.rounds == dsd.Chain.check_rounds) {\n            ch.verdict();\n") != null);
}

fn mirrored(gpa: std.mem.Allocator) !GpuPass {
    var x: GpuPass = undefined;
    x.gpa = gpa;
    x.host_markov_pinned = false;
    x.w1 = try gpa.alloc(u16, 4);
    x.w2 = try gpa.alloc(u16, 4);
    x.markov.w1 = x.w1;
    x.markov.w2 = x.w2;
    return x;
}

test "dspark markov: a lent mirror (sibling trees) survives the device chain's passed verdict" {
    const gpa = std.testing.allocator;
    var x = try mirrored(gpa);
    const m = x.pass().markov().?; // draft/lanes.zig's borrow, before propose (check round 8 releases inside it)
    x.releaseHostMarkov();
    try std.testing.expect(x.host_markov_pinned);
    try std.testing.expectEqual(m.w1.ptr, x.w1.ptr); // not freed: the borrow still reads it
    try std.testing.expectEqual(@as(usize, 4), x.markov.w2.len);
    gpa.free(x.w1);
    gpa.free(x.w2);
}

test "dspark markov: an unlent mirror is released at the verdict (testing allocator: freed, no leak)" {
    var x = try mirrored(std.testing.allocator);
    x.releaseHostMarkov();
    try std.testing.expectEqual(@as(usize, 0), x.w1.len);
    try std.testing.expectEqual(@as(usize, 0), x.markov.w2.len);
}
