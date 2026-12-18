//! The EXL3 decode-row linear (exl3/linear.cu's device code): the plan, a layer's tensors, and the two kernels.
const std = @import("std");
const candidate = @import("exl3_candidate.zig");
const platform = @import("sys");
const driver = @import("driver.zig");
const abi = @import("abi.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const memory = @import("memory.zig");
const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

/// x's and y's element types (linear.cu DType).
pub const DType = enum(i32) { f16 = 0, bf16 = 1, f32 = 2 };

/// The three codebooks (exl3_format.zig's, numbered as the kernel's).
pub const Codebook = enum(u3) { inst3 = 0, mcg = 1, mul1 = 2 };

/// One compiled kernel: 2 * bits halves, a codebook, and the warps one block runs.
pub const Variant = struct { halves: u32, codebook: Codebook, warps: u32 };

/// Every instantiation of exl3_linear.cu: every width (whole bits, the mul1 half steps), 2, 4 and 8 warps.
pub const variants = blk: {
    var vs: [90]Variant = undefined;
    var i: usize = 0;
    const counts = [_]u32{ 4, 8, 2 }; // 2 last: the 4- and 8-warp indices stay as they were
    for (counts) |warps| {
        for ([_]u32{ 2, 1, 0 }) |cbi| {
            const cb: Codebook = @fromBackingInt(@intCast(cbi));
            var halves: u32 = 2;
            while (halves <= 16) : (halves += 2) {
                vs[i] = .{ .halves = halves, .codebook = cb, .warps = warps };
                i += 1;
            }
            if (cb != .mul1) continue; // the half steps exist only with mul1
            halves = 3;
            while (halves <= 13) : (halves += 2) { // the mul1 half steps, 1.5 to 6.5 bits (format.py's BITS)
                vs[i] = .{ .halves = halves, .codebook = cb, .warps = warps };
                i += 1;
            }
        }
    }
    break :blk vs;
};

/// The kernel's extern "C" name for an instantiation (linear.cu's TF_EXL3_LINEAR macro).
pub fn symbol(comptime halves: u32, comptime codebook: Codebook, comptime warps: u32) [:0]const u8 {
    return std.fmt.comptimePrint("tf_exl3_linear_{d}_{d}_{d}", .{ halves, @backingInt(codebook), warps });
}

pub const rot_in_symbol = "tf_exl3_rot_in";

const midm_tables = @import("exl3_midm.zig");
pub const Mpg = midm_tables.Mpg;
pub const mpg_variants = midm_tables.mpg_variants;
pub const Wc = midm_tables.Wc;
pub const wc_variants = midm_tables.wc_variants;
pub const wcPick = midm_tables.wcPick;
const wcShared = midm_tables.wcShared;
const mpgIndex = midm_tables.mpgIndex;

pub fn variantIndex(halves: u32, codebook: Codebook, warps: u32) ?usize {
    for (variants, 0..) |v, i| {
        if (v.halves == halves and v.codebook == codebook and v.warps == warps) return i;
    }
    return null;
}

/// From this many 128-column blocks a shape plans one K split, so a view that wide keeps the whole matrix's bits.
pub const wide_blocks = 64;

/// The kernel matmul launches after the rotation: a linear_wc, a mid-M kernel or the linear, by index.
pub const Pick = union(enum) { wc: usize, mpg: usize, linear: usize };

/// matmul's choice for m rows of `w` (null: no kernel for its width); a family's fixed plan keeps the linear.
pub fn pick(w: Weight, m: usize, midm: bool, use_wc: bool, min_rows: usize) ?Pick {
    const p = planOf(w);
    const idx = variantIndex(w.halves, w.codebook, p.wk) orelse return null;
    if (!midm or w.sk != 0) return .{ .linear = idx };
    if (use_wc) if (wcPick(w, m, p.sk, p.wk, min_rows)) |wi| return .{ .wc = wi };
    // 17-48 rows: 16-row groups; 49-128: 32-row groups, each group's tiles decoded once (linear.cu's dispatch)
    if (m >= min_rows) if (mpgIndex(w.halves, w.codebook, p.wk, if (m > 48) 2 else 1)) |mi| return .{ .mpg = mi };
    return .{ .linear = idx };
}

/// What one shape launches, from the shape alone so a row's bits never depend on the row count (linear.py plan).
pub fn plan(k: usize, n: usize, blocks: usize, min_tiles: usize) struct { sk: u32, wk: u32 } {
    const kt = k / 16;
    const nb = n / 128;
    var sk: usize = 1;
    var wk: usize = if (nb >= wide_blocks) 8 else 4;
    if (nb < wide_blocks) {
        while (nb * sk < blocks and sk < 64) sk *= 2;
    }
    while ((wk > 4 or sk > 1) and (kt % (sk * wk) != 0 or kt / (sk * wk) < min_tiles)) {
        if (wk > 4) wk = 4 else if (sk > 1) sk /= 2 else break;
    }
    return .{ .sk = @intCast(sk), .wk = @intCast(wk) };
}

/// Words between k tiles and 128-column blocks of one layout: strips [N/128, K/16, 8, W] or stored [K/16, N/16, W].
pub fn strides(k: usize, n: usize, halves: usize, strips: bool) struct { k: usize, nb: usize } {
    const words = halves * 4;
    return if (strips)
        .{ .k = 8 * words, .nb = (k / 16) * 8 * words }
    else
        .{ .k = (n / 16) * words, .nb = 8 * words };
}

/// One layer's tensors on the device: the trellis words, the Hadamard scales, the optional bias, shape and layout.
pub const Weight = struct {
    trellis: u64, // u32 words, `stride_k` and `stride_nb` apart
    suh: u64, // fp16 [k]
    svh: u64, // fp16 [n]
    bias: u64 = 0, // fp16 [n], 0 when the layer has none
    k: u32,
    n: u32,
    halves: u32, // 2 * bits, odd for the mul1 half steps
    codebook: Codebook,
    stride_k: u64,
    stride_nb: u64,
    sk: u32 = 0, // the K splits and warps a program the family fixed for this shape; 0: plan()'s
    wk: u32 = 0,

    /// Columns [from, from + n) as a view of the stored matrix: whole 128-column blocks, the parent's strides.
    pub fn columns(w: Weight, from: u32, n: u32) !Weight {
        if (from % 128 != 0 or n % 128 != 0 or n == 0 or @as(u64, from) + n > w.n) return error.Exl3Shape;
        var v = w;
        v.n = n;
        v.sk = 0; // a narrower view plans as its own shape
        v.wk = 0;
        v.trellis = w.trellis + @as(u64, from / 128) * w.stride_nb * 4;
        v.svh = w.svh + @as(u64, from) * 2;
        if (w.bias != 0) v.bias = w.bias + @as(u64, from) * 2;
        return v;
    }

    /// `columns` that launches the parent's (sk, wk) as it plans for the whole matrix, so each column keeps its bits.
    pub fn pinnedColumns(w: Weight, from: u32, n: u32) !Weight {
        var v = try w.columns(from, n);
        const p = planOf(w);
        v.sk = p.sk;
        v.wk = p.wk;
        return v;
    }
};

/// A weight's launch: the family's fixed (sk, wk) when given, else plan()'s; either is the shape's alone.
pub fn planOf(w: Weight) struct { sk: u32, wk: u32 } {
    if (w.sk != 0) return .{ .sk = w.sk, .wk = w.wk };
    if (w.codebook == .mul1 and (w.halves == 10 or w.halves == 12 or w.halves == 16)) {
        // GB10 (48 SMs): 128-block target keeps NB=32 at sk=4; 4 warps on all NB>=64;
        // sk=4, wk=4 on NB=16 K=4096 halves z traffic vs sk=8 while saturating all 48 SMs.
        var p = plan(w.k, w.n, 128, 8);
        const nb = w.n / 128;
        if (nb >= wide_blocks) {
            p.wk = 4;
        } else if (nb == 40 and w.k >= 10240) {
            // Ripple down_proj (k=40960,n=5120) & o_proj (k=10240,n=5120): sk=4 saturates all 48 SMs on 16-row verify windows.
            const sk2 = if (platform.c.getenv("TF_EXL3_NB40_SK2")) |v| v[0] == '1' else false;
            p.sk = if (sk2) 2 else 4;
            p.wk = 4;
        } else if (nb == 16 and w.k == 4096) {
            p.sk = 4;
            p.wk = 4;
        }
        return .{ .sk = p.sk, .wk = p.wk };
    }
    const p = plan(w.k, w.n, 192, 8);
    return .{ .sk = p.sk, .wk = p.wk };
}

/// Whether the current context's device takes programmatic dependent launches (compute capability 9.0 or newer).
fn dependentLaunches(d: *const Driver) bool {
    var dev: abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == abi.success and major >= 9;
}

/// The module and its kernels.
pub const Linear = struct {
    mod: Module,
    fns: [variants.len]Function,
    rot_in: Function,
    mpg: [mpg_variants.len]Function = undefined,
    group: [2]Function = undefined, // tf_exl3_group_8_2_{4,8}: projection groups of 4-bit mul1 layers
    rot_group: Function = undefined,
    rot_in_fp8: Function = undefined,
    rot_group_fp8: Function = undefined,
    silu_clamp_rot_in_fp8: Function = undefined,
    silu_clamp_rot_in: Function = undefined,
    wc: [wc_variants.len]Function = undefined,
    /// 17-128 rows of 4- and 6-bit mul1 layers on linear_wc (false: the mid-M kernels; the same bits either way).
    use_wc: bool = true,
    /// Programmatic dependent launch for the rotations and the decode-row linears (TF_EXL3_PDL=0: plain launches).
    pdl: bool = true,
    /// 17-128 rows on the mid-M kernels where a width has them (false: the linear at every row count, same bits).
    midm: bool = true,
    /// The least rows the mid-M kernels and linear_wc take (the kernel contract: 1, proving their bits at every count).
    min_rows: usize = 17,

    pub fn load(d: *const Driver) !Linear {
        @setEvalBranchQuota(60000);
        if (!kernels.available) return error.BuiltWithoutKernels;
        var l: Linear = .{ .mod = try Module.load(d, kernels.exl3_linear), .fns = undefined, .rot_in = undefined };
        errdefer l.mod.unload();
        l.rot_in = try l.mod.function(rot_in_symbol);
        inline for (0..variants.len) |i| {
            l.fns[i] = try l.mod.function(symbol(variants[i].halves, variants[i].codebook, variants[i].warps));
        }
        inline for (mpg_variants, 0..) |v, i| {
            l.mpg[i] = try l.mod.function(std.fmt.comptimePrint("tf_exl3_mpg_{d}_{d}_{d}", .{ v.halves, v.warps, v.p }));
        }
        inline for (wc_variants, 0..) |v, i| {
            l.wc[i] = try l.mod.function(std.fmt.comptimePrint("tf_exl3_wc_{d}_{d}_{d}_{d}", .{ v.halves, v.mt, v.ks, @intFromBool(v.fold) }));
            try l.wc[i].allowDynamicShared(wcShared(v));
        }
        l.group = .{ try l.mod.function("tf_exl3_group_8_2_4"), try l.mod.function("tf_exl3_group_8_2_8") };
        l.rot_group = try l.mod.function("tf_exl3_rot_group");
        l.rot_in_fp8 = try l.mod.function("tf_exl3_rot_in_fp8");
        l.rot_group_fp8 = try l.mod.function("tf_exl3_rot_group_fp8");
        l.silu_clamp_rot_in_fp8 = try l.mod.function("tf_exl3_silu_clamp_rot_in_fp8");
        l.silu_clamp_rot_in = try l.mod.function("tf_exl3_silu_clamp_rot_in");
        l.pdl = dependentLaunches(d); // sm_90 and newer; the kernels' waits compile to nothing below
        if (platform.c.getenv("TF_EXL3_PDL")) |v| l.pdl = !std.mem.eql(u8, std.mem.span(v), "0");
        return l;
    }

    pub fn unload(l: *Linear) void {
        l.mod.unload();
    }

    /// Shared bytes one call needs: WK * min(m, 8) * 128 floats of warp sums, or per-warp weight staging for vectorized 5/6-bit mul1.
    pub fn sharedBytes(w: Weight, m: usize) u32 {
        const p = planOf(w);
        const red = p.wk * @min(m, 8) * 128 * 4;
        if (w.codebook == .mul1 and (w.halves == 10 or w.halves == 12 or w.halves == 16)) {
            const wsh = p.wk * 8 * 4 * w.halves * 4;
            return @intCast(@max(red, wsh));
        }
        return @intCast(red);
    }

    /// Split partials one call needs (fp32 [sk, m, n]) when the plan splits K, else 0.
    pub fn zBytes(w: Weight, m: usize) usize {
        const p = planOf(w);
        return if (p.sk > 1) @as(usize, p.sk) * m * w.n * 4 else 0;
    }

    /// Counter bytes one call needs: per pass and block, zeroed (fill8(0), never zeros()).
    pub fn counterBytes(w: Weight) usize {
        return 8 * (w.n / 128) * 4;
    }

    /// y [m, n] = x [m, k] through the weight; `xh` is fp16 [m, k] scratch, `z` the split partials, `counters` zeroed.
    pub fn matmul(l: *const Linear, s: Stream, w: Weight, x: u64, x_dtype: DType, m: usize, y: u64, y_dtype: DType, xh: u64, z: u64, counters: u64) !void {
        return l.matmulStrided(s, w, x, x_dtype, m, y, y_dtype, 0, xh, z, counters);
    }

    pub fn matmulStrided(l: *const Linear, s: Stream, w: Weight, x: u64, x_dtype: DType, m: usize, y: u64, y_dtype: DType, o_stride: usize, xh: u64, z: u64, counters: u64) !void {
        // Shapes the loader admits (linear.py's k % 128 and n % 128, 1..128 rows) are returned errors here too.
        if (m < 1 or m > 128) return error.Exl3Shape;
        if (w.k % 128 != 0 or w.n % 128 != 0) return error.Exl3Shape;
        const p = planOf(w);
        if ((w.k / 16) % (p.sk * p.wk) != 0) return error.Exl3Shape;
        const how = pick(w, m, l.midm, l.use_wc, l.min_rows) orelse return error.UnsupportedExl3Width;
        if (p.sk > 1 and z == 0) return error.Exl3Scratch;

        var r: launch_.Args = .{};
        r.add(x);
        r.add(w.suh);
        r.add(xh);
        r.add(@as(i32, @backingInt(x_dtype)));
        r.add(@as(i32, @intCast(m)));
        r.add(@as(i32, @intCast(w.k)));
        try launch_.launch(l.rot_in, .{
            .grid = .{ .x = @intCast((w.k / 128 + 3) / 4), .y = @intCast(m), .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
            .shared = 0,
            .pdl = l.pdl, // tf_exl3_rot_in waits for the previous kernel's rows itself
        }, s, &r);

        var args: launch_.Args = .{};
        args.add(xh);
        args.add(w.trellis);
        args.add(@as(i64, @intCast(w.stride_k)));
        args.add(@as(i64, @intCast(w.stride_nb)));
        args.add(w.svh);
        args.add(w.bias);
        args.add(y);
        args.add(if (p.sk > 1) z else @as(u64, 0));
        args.add(counters);
        args.add(@as(i32, @backingInt(y_dtype)));
        args.add(@as(i32, @intCast(w.n)));
        args.add(@as(i32, @intCast(p.sk)));
        args.add(@as(i32, @intCast(m)));
        args.add(@as(i32, @intCast(w.k)));
        args.add(@as(i32, @intCast(o_stride)));
        switch (how) {
            .wc => |wi| {
                const v = wc_variants[wi];
                args.add(@as(i32, @intCast(p.wk))); // WcArgs: LinearArgs, then the plan's warps
                const rg = 16 * v.mt;
                try launch_.launch(l.wc[wi], .{
                    .grid = .{ .x = @intCast(w.n / 128 * ((m + rg - 1) / rg)), .y = if (v.fold) 1 else p.sk, .z = 1 },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                    .shared = wcShared(v),
                }, s, &args);
            },
            .mpg => |mi| {
                const rg = 16 * mpg_variants[mi].p;
                try launch_.launch(l.mpg[mi], .{
                    .grid = .{ .x = @intCast(w.n / 128 * ((m + rg - 1) / rg)), .y = p.sk, .z = 1 },
                    .block = .{ .x = @intCast(p.wk * 32), .y = 1, .z = 1 },
                    .shared = sharedBytes(w, m),
                }, s, &args);
            },
            .linear => |idx| try launch_.launch(l.fns[idx], .{
                .grid = .{ .x = @intCast(w.n / 128 * p.sk), .y = 1, .z = 1 },
                .block = .{ .x = @intCast(p.wk * 32), .y = 1, .z = 1 },
                .shared = sharedBytes(w, m),
                .pdl = l.pdl, // prefetches its weights, then waits for the rotation
            }, s, &args),
        }
    }

    /// y_i = x through each of `ws` in one rotation and one launch (a member's own bits); scratch back to back, zeroed.
    pub fn matmulGroup(l: *const Linear, s: Stream, ws: []const Weight, x: u64, x_dtype: DType, m: usize, ys: []const u64, y_dtype: DType, xh: u64, z: u64, counters: u64) !void {
        if (!groupable(ws, m) or ys.len != ws.len) return error.Exl3Group;
        const k = ws[0].k;
        var rot: RotGroupC = .{ .x = x, .suh = @splat(0), .xh = @splat(0), .x_dtype = @backingInt(x_dtype), .m = @intCast(m), .k = @intCast(k), .count = @intCast(ws.len) };
        var g: GroupArgsC = .{ .l = undefined, .ends = @splat(0) };
        var zat = z;
        var cat = counters;
        var end: i32 = 0;
        for (ws, ys, 0..) |w, y, i| {
            const p = planOf(w);
            if (p.sk > 1 and z == 0) return error.Exl3Scratch;
            rot.suh[i] = w.suh;
            rot.xh[i] = xh + i * m * k * 2;
            g.l[i] = .{ .xh = rot.xh[i], .t = w.trellis, .stride_k = @intCast(w.stride_k), .stride_nb = @intCast(w.stride_nb), .svh = w.svh, .bias = w.bias, .y = y, .z = if (p.sk > 1) zat else 0, .counters = cat, .y_dtype = @backingInt(y_dtype), .n = @intCast(w.n), .sk = @intCast(p.sk), .m = @intCast(m), .k = @intCast(k) };
            zat += zBytes(w, m);
            cat += counterBytes(w);
            end += @intCast(w.n / 128 * p.sk);
            g.ends[i] = end;
        }
        for (ws.len..3) |i| g.ends[i] = end;
        var ra: launch_.Args = .{};
        ra.add(rot);
        try launch_.launch(l.rot_group, .{ .grid = .{ .x = @intCast((k / 128 + 3) / 4), .y = @intCast(m), .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 }, .pdl = l.pdl }, s, &ra);
        var ga: launch_.Args = .{};
        ga.add(g);
        const wk = planOf(ws[0]).wk;
        try launch_.launch(l.group[if (wk == 4) 0 else 1], .{ .grid = .{ .x = @intCast(end), .y = 1, .z = 1 }, .block = .{ .x = wk * 32, .y = 1, .z = 1 }, .shared = sharedBytes(ws[0], m), .pdl = l.pdl }, s, &ga);
    }

    /// Launch exl3_linear/wc/mpg using already-rotated `xh` (e.g. after `rotGroup`).
    pub fn matmulPreRotStrided(l: *const Linear, s: Stream, w: Weight, m: usize, y: u64, y_dtype: DType, o_stride: usize, xh: u64, z: u64, counters: u64) !void {
        if (m < 1 or m > 128) return error.Exl3Shape;
        if (w.k % 128 != 0 or w.n % 128 != 0) return error.Exl3Shape;
        const p = planOf(w);
        if ((w.k / 16) % (p.sk * p.wk) != 0) return error.Exl3Shape;
        const how = pick(w, m, l.midm, l.use_wc, l.min_rows) orelse return error.UnsupportedExl3Width;
        if (p.sk > 1 and z == 0) return error.Exl3Scratch;

        var args: launch_.Args = .{};
        args.add(xh);
        args.add(w.trellis);
        args.add(@as(i64, @intCast(w.stride_k)));
        args.add(@as(i64, @intCast(w.stride_nb)));
        args.add(w.svh);
        args.add(w.bias);
        args.add(y);
        args.add(if (p.sk > 1) z else @as(u64, 0));
        args.add(counters);
        args.add(@as(i32, @backingInt(y_dtype)));
        args.add(@as(i32, @intCast(w.n)));
        args.add(@as(i32, @intCast(p.sk)));
        args.add(@as(i32, @intCast(m)));
        args.add(@as(i32, @intCast(w.k)));
        args.add(@as(i32, @intCast(o_stride)));
        switch (how) {
            .wc => |wi| {
                const v = wc_variants[wi];
                args.add(@as(i32, @intCast(p.wk)));
                const rg = 16 * v.mt;
                try launch_.launch(l.wc[wi], .{
                    .grid = .{ .x = @intCast(w.n / 128 * ((m + rg - 1) / rg)), .y = if (v.fold) 1 else p.sk, .z = 1 },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                    .shared = wcShared(v),
                }, s, &args);
            },
            .mpg => |mi| {
                const rg = 16 * mpg_variants[mi].p;
                try launch_.launch(l.mpg[mi], .{
                    .grid = .{ .x = @intCast(w.n / 128 * ((m + rg - 1) / rg)), .y = p.sk, .z = 1 },
                    .block = .{ .x = @intCast(p.wk * 32), .y = 1, .z = 1 },
                    .shared = sharedBytes(w, m),
                }, s, &args);
            },
            .linear => |idx| try launch_.launch(l.fns[idx], .{
                .grid = .{ .x = @intCast(w.n / 128 * p.sk), .y = 1, .z = 1 },
                .block = .{ .x = @intCast(p.wk * 32), .y = 1, .z = 1 },
                .shared = sharedBytes(w, m),
                .pdl = l.pdl,
            }, s, &args),
        }
    }

    /// Single-pass FP16 rotation for 2 or 3 weights sharing `x`: slot `j` at `xh + j*m*k*2`.
    pub fn rotGroup(l: *const Linear, s: Stream, ws: []const Weight, x: u64, x_dtype: DType, m: usize, xh: u64) !void {
        if (ws.len < 2 or ws.len > 3 or m == 0 or xh == 0) return error.Exl3Shape;
        const k = ws[0].k;
        if ((k & 127) != 0) return error.Exl3Shape;
        var rot: RotGroupC = .{ .x = x, .suh = @splat(0), .xh = @splat(0), .x_dtype = @backingInt(x_dtype), .m = @intCast(m), .k = @intCast(k), .count = @intCast(ws.len) };
        for (ws, 0..) |w, i| {
            if (w.k != k) return error.Exl3Shape;
            rot.suh[i] = w.suh;
            rot.xh[i] = xh + i * m * k * 2;
        }
        var ra: launch_.Args = .{};
        ra.add(rot);
        try launch_.launch(l.rot_group, .{ .grid = .{ .x = @intCast((k / 128 + 3) / 4), .y = @intCast(m), .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 }, .pdl = l.pdl }, s, &ra);
    }

    /// Single-pass FP8 rotation for 2 or 3 weights sharing `x` (K <= 16384): slot `j` at `xh + j*m*k*2` holds `x8` + aligned `xsc`.
    pub fn rotGroupFp8(l: *const Linear, s: Stream, ws: []const Weight, x: u64, x_dtype: DType, m: usize, xh: u64) !void {
        if (ws.len < 2 or ws.len > 3 or m == 0 or xh == 0) return error.Exl3Shape;
        const k = ws[0].k;
        if (k > 16384 or (k & 127) != 0) return error.Exl3Shape;
        const sc_off: usize = ((m * k + 255) / 256) * 256;
        var rot: RotGroupFp8C = .{ .x = x, .suh = @splat(0), .x8 = @splat(0), .xsc = @splat(0), .x_dtype = @backingInt(x_dtype), .m = @intCast(m), .k = @intCast(k), .count = @intCast(ws.len) };
        for (ws, 0..) |w, i| {
            if (w.k != k) return error.Exl3Shape;
            const slot = xh + i * m * k * 2;
            rot.suh[i] = w.suh;
            rot.x8[i] = slot;
            rot.xsc[i] = slot + sc_off;
        }
        const threads: u32 = if (k > 8192) 512 else 256;
        var ra: launch_.Args = .{};
        ra.add(rot);
        try launch_.launch(l.rot_group_fp8, .{ .grid = .{ .x = @intCast(m), .y = 1, .z = 1 }, .block = .{ .x = threads, .y = 1, .z = 1 }, .pdl = l.pdl }, s, &ra);
    }
};

var pfdense_fp8_tc_mode: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=off, 2=on
pub fn pfdenseFp8TcOn() bool {
    const v = pfdense_fp8_tc_mode.load(.monotonic);
    if (v != 0) return v == 2;
    const raw = platform.c.getenv("TF_PFDENSE_FP8_TC") orelse platform.c.getenv("TF_GLM_PFDENSE_FP8_TC");
    const mode: u8 = if (raw) |s| (if (s[0] == '0') 1 else 2) else 2;
    pfdense_fp8_tc_mode.store(mode, .monotonic);
    return mode == 2;
}

/// Prefill dense EXL3 GEMM (4x2 BF16 + sm_121 QMMA.16832 FP8 Tensor Core) for 5-bit (k2=10) and 6-bit (k2=12) mul1.
pub const Pfdense = struct {
    mod_k10: Module,
    mod_k12: Module,
    fn_k10: Function,
    fn_k12: Function,
    fn_fp8_k10: Function,
    fn_fp8_k12: Function,

    const ArgsC = extern struct {
        xh: u64,
        t: u64,
        stride_k: i64,
        stride_nb: i64,
        svh: u64,
        bias: u64,
        out: u64,
        o_stride: i64,
        m: c_int,
        k: c_int,
        n: c_int,
        group: c_int,
        out_type: c_int,
    };

    pub fn load(d: *const Driver) !Pfdense {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod_k10 = try Module.load(d, kernels.exl3_pfdense_k10);
        errdefer mod_k10.unload();
        var mod_k12 = try Module.load(d, kernels.exl3_pfdense_k12);
        errdefer mod_k12.unload();
        const fn_k10 = try mod_k10.function("_ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi128ELi4ELi2ELi2ELi2EEEEEvNS_4ArgsE");
        const fn_k12 = try mod_k12.function("_ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi128ELi4ELi2ELi2ELi2EEEEEvNS_4ArgsE");
        const fn_fp8_k10 = try mod_k10.function("tf_exl3_pfd_fp8_k10");
        const fn_fp8_k12 = try mod_k12.function("tf_exl3_pfd_fp8_k12");
        try fn_fp8_k10.allowDynamicShared(43008);
        try fn_fp8_k12.allowDynamicShared(45056);
        return .{ .mod_k10 = mod_k10, .mod_k12 = mod_k12, .fn_k10 = fn_k10, .fn_k12 = fn_k12, .fn_fp8_k10 = fn_fp8_k10, .fn_fp8_k12 = fn_fp8_k12 };
    }

    pub fn unload(p: *Pfdense) void {
        p.mod_k10.unload();
        p.mod_k12.unload();
    }

    pub fn supports(w: Weight) bool {
        return w.codebook == .mul1 and (w.halves == 10 or w.halves == 12) and w.k % 128 == 0 and w.n % 128 == 0 and w.sk == 0;
    }

    pub fn supportsFp8(w: Weight) bool {
        return supports(w) and pfdenseFp8TcOn();
    }

    pub fn matmulPreRot(p: *const Pfdense, s: Stream, w: Weight, m: usize, y: u64, y_dtype: DType, o_stride: usize, xh: u64, pdl: bool) !void {
        return p.launchPreRot(s, w, m, y, @backingInt(y_dtype), o_stride, xh, pdl);
    }

    pub fn matmulPreRotFp8(p: *const Pfdense, s: Stream, w: Weight, m: usize, y: u64, y_dtype: DType, o_stride: usize, xh: u64, pdl: bool) !void {
        const sc_off: usize = ((m * w.k + 255) / 256) * 256;
        return p.launchPreRotFp8(s, w, m, y, @backingInt(y_dtype), o_stride, xh, xh + sc_off, pdl);
    }

    pub fn matmul(p: *const Pfdense, lin: *const Linear, s: Stream, w: Weight, x: u64, x_dtype: DType, m: usize, y: u64, y_dtype: DType, o_stride: usize, xh: u64) !void {
        if (!supports(w) or m == 0 or xh == 0) return error.Exl3Shape;
        if (pfdenseFp8TcOn()) {
            const sc_off: usize = ((m * w.k + 255) / 256) * 256;
            const xsc = xh + sc_off;
            const threads: u32 = if (w.k > 8192) 512 else 256;
            var r: launch_.Args = .{};
            r.add(RotInFp8C{
                .x = x,
                .suh = w.suh,
                .x8 = xh,
                .xsc = xsc,
                .x_dtype = @backingInt(x_dtype),
                .m = @intCast(m),
                .k = @intCast(w.k),
            });
            try launch_.launch(lin.rot_in_fp8, .{
                .grid = .{ .x = @intCast(m), .y = 1, .z = 1 },
                .block = .{ .x = threads, .y = 1, .z = 1 },
                .shared = 0,
                .pdl = lin.pdl,
            }, s, &r);
            return p.launchPreRotFp8(s, w, m, y, @backingInt(y_dtype), o_stride, xh, xsc, lin.pdl);
        }
        var r: launch_.Args = .{};
        r.add(x);
        r.add(w.suh);
        r.add(xh);
        r.add(@as(i32, @backingInt(x_dtype)));
        r.add(@as(i32, @intCast(m)));
        r.add(@as(i32, @intCast(w.k)));
        try launch_.launch(lin.rot_in, .{
            .grid = .{ .x = @intCast((w.k / 128 + 3) / 4), .y = @intCast(m), .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
            .shared = 0,
            .pdl = lin.pdl,
        }, s, &r);
        return p.launchPreRot(s, w, m, y, @backingInt(y_dtype), o_stride, xh, lin.pdl);
    }

    fn launchPreRotFp8(p: *const Pfdense, s: Stream, w: Weight, m: usize, y: u64, out_type: c_int, o_stride: usize, x8: u64, xsc: u64, pdl: bool) !void {
        if (!supports(w) or m == 0 or x8 == 0 or xsc == 0) return error.Exl3Shape;
        const fn_k = if (w.halves == 10) p.fn_fp8_k10 else p.fn_fp8_k12;
        const smem: u32 = if (w.halves == 10) 43008 else 45056;
        const group: c_int = if (w.n >= 4096 and m >= 1024) 16 else if (w.n >= 16384) 8 else if (w.n >= 4096) 4 else 1;
        var args: launch_.Args = .{};
        args.add(ArgsC{
            .xh = x8,
            .t = w.trellis,
            .stride_k = @intCast(w.stride_k),
            .stride_nb = @intCast(w.stride_nb),
            .svh = w.svh,
            .bias = w.bias,
            .out = y,
            .o_stride = @intCast(o_stride),
            .m = @intCast(m),
            .k = @intCast(w.k),
            .n = @intCast(w.n),
            .group = group,
            .out_type = out_type,
        });
        args.add(xsc);
        try launch_.launch(fn_k, .{
            .grid = .{ .x = @intCast(((m + 127) / 128) * (w.n >> 7)), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
            .shared = smem,
            .pdl = pdl,
        }, s, &args);
    }

    fn launchPreRot(p: *const Pfdense, s: Stream, w: Weight, m: usize, y: u64, out_type: c_int, o_stride: usize, xh: u64, pdl: bool) !void {
        if (!supports(w) or m == 0 or xh == 0) return error.Exl3Shape;
        const fn_k = if (w.halves == 10) p.fn_k10 else p.fn_k12;
        const smem: u32 = if (w.halves == 10) 37888 else 38912;
        const group: c_int = if (w.n >= 4096 and m >= 1024) 16 else if (w.n >= 16384) 8 else if (w.n >= 4096) 4 else 1;
        var args: launch_.Args = .{};
        args.add(ArgsC{
            .xh = xh,
            .t = w.trellis,
            .stride_k = @intCast(w.stride_k),
            .stride_nb = @intCast(w.stride_nb),
            .svh = w.svh,
            .bias = w.bias,
            .out = y,
            .o_stride = @intCast(o_stride),
            .m = @intCast(m),
            .k = @intCast(w.k),
            .n = @intCast(w.n),
            .group = group,
            .out_type = out_type,
        });
        try launch_.launch(fn_k, .{
            .grid = .{ .x = @intCast(((m + 127) / 128) * (w.n >> 7)), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
            .shared = smem,
            .pdl = pdl,
        }, s, &args);
    }
};

/// Members one group launch takes: 2 or 3 4-bit mul1 layers of one K and one warp count, at 1 to 16 rows.
pub fn groupable(ws: []const Weight, m: usize) bool {
    if (ws.len < 2 or ws.len > 3 or m < 1 or m > 16) return false;
    const wk = planOf(ws[0]).wk;
    if (wk != 4 and wk != 8) return false;
    for (ws) |w| {
        if (w.halves != 8 or w.codebook != .mul1 or w.k != ws[0].k or planOf(w).wk != wk) return false;
        if (w.k % 128 != 0 or w.n % 128 != 0 or (w.k / 16) % (planOf(w).sk * wk) != 0) return false;
    }
    return true;
}

/// linear.cu's LinearArgs, GroupArgs and RotGroupArgs as the kernels read them.
const LinearArgsC = extern struct { xh: u64, t: u64, stride_k: i64, stride_nb: i64, svh: u64, bias: u64, y: u64, z: u64, counters: u64, y_dtype: i32, n: i32, sk: i32, m: i32, k: i32, o_stride: i32 = 0 };
const GroupArgsC = extern struct { l: [3]LinearArgsC, ends: [3]i32 };
const RotGroupC = extern struct { x: u64, suh: [3]u64, xh: [3]u64, x_dtype: i32, m: i32, k: i32, count: i32 };
const RotInFp8C = extern struct { x: u64, suh: u64, x8: u64, xsc: u64, x_dtype: i32, m: i32, k: i32 };
const RotGroupFp8C = extern struct { x: u64, suh: [3]u64, x8: [3]u64, xsc: [3]u64, x_dtype: i32, m: i32, k: i32, count: i32 };
const SiluClampRotInFp8C = extern struct { gu: u64, suh: u64, tmp: u64, x8: u64, xsc: u64, limit: f32, m: i32, k: i32 };
const SiluClampRotInC = extern struct { gu: u64, suh: u64, xh: u64, limit: f32, m: i32, k: i32 };

/// The loaded kernels plus the scratch one stream's dense calls share; prompt rows run in 128-row blocks (forward.py).
pub const Dense = struct {
    d: *const Driver,
    lin: Linear,
    pfd: ?Pfdense = null,
    xh: ?memory.DeviceBuffer = null, // the rotated inputs, sized for prompt chunks or decode groups
    z: ?memory.DeviceBuffer = null, // the split partials, 128 rows at most
    candidate_mod: ?Module = null,
    candidate_k: ?candidate.Kernels = null,
    implementation: enum { reference, tiles } = .reference,
    counters: ?memory.DeviceBuffer = null, // per pass and block: zeroed on the calls' stream, reset by the kernel

    pub fn load(d: *const Driver) !Dense {
        var lin = try Linear.load(d);
        errdefer lin.unload();
        const pfd = Pfdense.load(d) catch null;
        return .{ .d = d, .lin = lin, .pfd = pfd };
    }

    pub fn unload(de: *Dense) void {
        if (de.pfd) |*p| p.unload();
        de.pfd = null;
        if (de.candidate_k) |*k| k.deinit();
        if (de.candidate_mod) |*m| m.unload();
        de.lin.unload();
        const slots = [_]*?memory.DeviceBuffer{ &de.xh, &de.z, &de.counters };
        for (slots) |slot| {
            if (slot.* != null) slot.*.?.free();
            slot.* = null;
        }
    }

    /// A scratch buffer's address, grown when a layer needs more than it holds.
    fn scratch(de: *Dense, slot: *?memory.DeviceBuffer, bytes: usize) !u64 {
        if (slot.* != null and slot.*.?.len >= bytes) return slot.*.?.ptr;
        const replacement = try memory.DeviceBuffer.alloc(de.d, bytes);
        if (slot.* != null) slot.*.?.free();
        slot.* = replacement;
        return slot.*.?.ptr;
    }

    /// Grow every scratch buffer to what 128 rows of `w` need on `s`, so a call in a graph capture allocates nothing.
    pub fn reserve(de: *Dense, s: Stream, w: Weight) !void {
        if (planOf(w).sk > 1) _ = try de.scratch(&de.z, Linear.zBytes(w, 128));
        _ = try de.grownCounters(s, Linear.counterBytes(w));
        _ = try de.scratch(&de.xh, 128 * w.k * 2);
    }

    /// The counters, zeroed on `s` when they grow: each block's last arriving program resets its own.
    fn grownCounters(de: *Dense, s: Stream, bytes: usize) !u64 {
        if (de.counters != null and de.counters.?.len >= bytes) return de.counters.?.ptr;
        const ptr = try de.scratch(&de.counters, bytes);
        try de.counters.?.fill8(0, s.handle);
        return ptr;
    }

    /// `reserve` for a group `decodeGroup` launches at once: its members' scratch side by side, at 16 rows.
    pub fn reserveGroup(de: *Dense, s: Stream, ws: []const Weight) !void {
        if (groupable(ws, 16)) _ = try de.groupScratch(s, ws, 16);
    }

    /// A group's scratch at `rows`: its members' split partials, counters and rotated inputs side by side.
    pub fn groupScratch(de: *Dense, s: Stream, ws: []const Weight, rows: usize) !struct { z: u64, counters: u64, xh: u64 } {
        var zb: usize = 0;
        var cb: usize = 0;
        for (ws) |w| {
            zb += Linear.zBytes(w, 128);
            cb += Linear.counterBytes(w);
        }
        return .{
            .z = if (zb > 0) try de.scratch(&de.z, zb) else 0,
            .counters = try de.grownCounters(s, cb),
            .xh = try de.scratch(&de.xh, ws.len * rows * ws[0].k * 2),
        };
    }

    /// Grow `xh` scratch for whole-chunk prompt Pfdense (or grouped rotations) up to `max_rows`.
    pub fn reserveXh(de: *Dense, bytes: usize) !void {
        _ = try de.scratch(&de.xh, bytes);
    }

    /// Decode rows: one call (the kernel takes 1..128), any count above in 128-row blocks.
    pub fn decode(de: *Dense, s: Stream, w: Weight, x: u64, x_dtype: DType, rows: usize, y: u64, y_dtype: DType) !void {
        if (de.implementation == .tiles) return de.tiles(s, w, x, x_dtype, rows, y, y_dtype, false);
        return de.blocksStrided(s, w, x, x_dtype, rows, y, y_dtype, 0);
    }

    /// Fused decode silu_clamp + rot_in + exl3_linear for down_proj (eliminates standalone siluClamp + b.act traffic).
    pub fn decodeSiluClampDown(de: *Dense, s: Stream, w: Weight, gu: u64, rows: usize, y: u64, limit: f32) !bool {
        if (rows == 0 or rows > 128 or de.implementation == .tiles) return false;
        const p = planOf(w);
        const xh = try de.scratch(&de.xh, rows * w.k * 2);
        const z: u64 = if (p.sk > 1) try de.scratch(&de.z, Linear.zBytes(w, 128)) else 0;
        const counters = try de.grownCounters(s, Linear.counterBytes(w));
        var r: launch_.Args = .{};
        r.add(SiluClampRotInC{
            .gu = gu,
            .suh = w.suh,
            .xh = xh,
            .limit = limit,
            .m = @intCast(rows),
            .k = @intCast(w.k),
        });
        try launch_.launch(de.lin.silu_clamp_rot_in, .{
            .grid = .{ .x = @intCast((w.k / 128 + 3) / 4), .y = @intCast(rows), .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
            .shared = 0,
            .pdl = de.lin.pdl,
        }, s, &r);
        try de.lin.matmulPreRotStrided(s, w, rows, y, .bf16, 0, xh, z, counters);
        return true;
    }

    /// Decode rows writing with explicit output row stride `o_stride` (elements; 0 -> w.n).
    pub fn decodeStrided(de: *Dense, s: Stream, w: Weight, x: u64, x_dtype: DType, rows: usize, y: u64, y_dtype: DType, o_stride: usize) !void {
        if (o_stride == 0 and de.implementation == .tiles) return de.tiles(s, w, x, x_dtype, rows, y, y_dtype, false);
        return de.blocksStrided(s, w, x, x_dtype, rows, y, y_dtype, o_stride);
    }

    /// Decode 2 or 3 weights sharing input `x` with a single `rot_group` pass and optional output row stride `o_stride`.
    pub fn decodeGroupStrided(de: *Dense, s: Stream, ws: []const Weight, x: u64, x_dtype: DType, rows: usize, ys: []const u64, y_dtype: DType, o_stride: usize) !void {
        if (ws.len < 2 or ws.len > 3 or ys.len != ws.len or rows == 0 or rows > 128 or de.implementation == .tiles) {
            for (ws, ys) |w, y| try de.decodeStrided(s, w, x, x_dtype, rows, y, y_dtype, o_stride);
            return;
        }
        const k = ws[0].k;
        const xh = try de.scratch(&de.xh, ws.len * rows * k * 2);
        try de.lin.rotGroup(s, ws, x, x_dtype, rows, xh);
        for (ws, ys, 0..) |w, y, i| {
            const p = planOf(w);
            const z: u64 = if (p.sk > 1) try de.scratch(&de.z, Linear.zBytes(w, 128)) else 0;
            const counters = try de.grownCounters(s, Linear.counterBytes(w));
            try de.lin.matmulPreRotStrided(s, w, rows, y, y_dtype, o_stride, xh + i * rows * k * 2, z, counters);
        }
    }

    /// Prompt rows: whole-chunk Pfdense (FP8-TC or 4x2 BF16) for 5/6-bit mul1, else 128-row blocks.
    pub fn prompt(de: *Dense, s: Stream, w: Weight, x: u64, x_dtype: DType, rows: usize, y: u64, y_dtype: DType) !void {
        if (de.implementation == .tiles) return de.tiles(s, w, x, x_dtype, rows, y, y_dtype, true);
        return de.promptStrided(s, w, x, x_dtype, rows, y, y_dtype, 0);
    }

    /// Fused Ripple silu_clamp + FP8 rotation + Pfdense for down_proj (returns true if handled, false if caller should fall back).
    pub fn promptSiluClampDown(de: *Dense, s: Stream, w: Weight, gu: u64, tmp_act: u64, rows: usize, y: u64, limit: f32) !bool {
        if (de.pfd) |*pfd| {
            if (Pfdense.supportsFp8(w) and rows >= 32) {
                const xh = try de.scratch(&de.xh, rows * w.k * 2);
                const sc_off: usize = ((rows * w.k + 255) / 256) * 256;
                const xsc = xh + sc_off;
                var r: launch_.Args = .{};
                r.add(SiluClampRotInFp8C{
                    .gu = gu,
                    .suh = w.suh,
                    .tmp = tmp_act,
                    .x8 = xh,
                    .xsc = xsc,
                    .limit = limit,
                    .m = @intCast(rows),
                    .k = @intCast(w.k),
                });
                const threads: u32 = if (w.k > 8192) 512 else 256;
                try launch_.launch(de.lin.silu_clamp_rot_in_fp8, .{
                    .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 },
                    .block = .{ .x = threads, .y = 1, .z = 1 },
                    .shared = 0,
                    .pdl = de.lin.pdl,
                }, s, &r);
                try pfd.matmulPreRotFp8(s, w, rows, y, .bf16, w.n, xh, de.lin.pdl);
                return true;
            }
        }
        return false;
    }

    /// Prompt rows with explicit output row stride `o_stride` (0 -> w.n).
    pub fn promptStrided(de: *Dense, s: Stream, w: Weight, x: u64, x_dtype: DType, rows: usize, y: u64, y_dtype: DType, o_stride: usize) !void {
        if (de.pfd) |*pfd| {
            if (Pfdense.supports(w) and rows >= 32) {
                const xh = try de.scratch(&de.xh, rows * w.k * 2);
                const stride = if (o_stride > 0) o_stride else w.n;
                return pfd.matmul(&de.lin, s, w, x, x_dtype, rows, y, y_dtype, stride, xh);
            }
        }
        return de.blocksStrided(s, w, x, x_dtype, rows, y, y_dtype, o_stride);
    }

    /// Prompt 2 or 3 weights sharing `x` with a single grouped rotation + whole-chunk Pfdense.
    pub fn promptGroupStrided(de: *Dense, s: Stream, ws: []const Weight, x: u64, x_dtype: DType, rows: usize, ys: []const u64, y_dtype: DType, o_stride: usize) !void {
        if (ws.len >= 2 and ws.len <= 3 and ys.len == ws.len and rows >= 32 and de.pfd != null) {
            const pfd = &de.pfd.?;
            var all_ok = true;
            for (ws) |w| {
                if (!Pfdense.supports(w) or w.k != ws[0].k) all_ok = false;
            }
            if (all_ok) {
                const k = ws[0].k;
                const xh = try de.scratch(&de.xh, ws.len * rows * k * 2);
                if (k <= 16384 and pfdenseFp8TcOn()) {
                    try de.lin.rotGroupFp8(s, ws, x, x_dtype, rows, xh);
                    for (ws, ys, 0..) |w, y, i| {
                        const stride = if (o_stride > 0) o_stride else w.n;
                        try pfd.matmulPreRotFp8(s, w, rows, y, y_dtype, stride, xh + i * rows * k * 2, de.lin.pdl);
                    }
                    return;
                }
                try de.lin.rotGroup(s, ws, x, x_dtype, rows, xh);
                for (ws, ys, 0..) |w, y, i| {
                    const stride = if (o_stride > 0) o_stride else w.n;
                    try pfd.matmulPreRot(s, w, rows, y, y_dtype, stride, xh + i * rows * k * 2, de.lin.pdl);
                }
                return;
            }
        }
        for (ws, ys) |w, y| try de.promptStrided(s, w, x, x_dtype, rows, y, y_dtype, o_stride);
    }
    pub fn candidateWeight(w: Weight) !candidate.Matrix {
        const st = strides(w.k, w.n, w.halves, false);
        if (w.halves % 2 != 0 or w.bias != 0 or w.stride_k != st.k or w.stride_nb != st.nb)
            return error.CandidateFormat;
        const m: candidate.Matrix = .{ .trellis = w.trellis, .suh = w.suh, .svh = w.svh, .k = w.k, .n = w.n, .bits = w.halves / 2, .codebook = @fromBackingInt(@intCast(@backingInt(w.codebook))) };
        try m.check();
        return m;
    }

    fn tiles(de: *Dense, s: Stream, w: Weight, x: u64, xd: DType, rows: usize, y: u64, yd: DType, prompt_path: bool) !void {
        const m = try candidateWeight(w);
        if (xd != .bf16 or yd == .f16) return error.CandidateFormat;
        if (de.candidate_k == null or de.candidate_k.?.k_max < w.k) {
            if (!kernels.available) return error.BuiltWithoutKernels;
            var mod = try Module.load(de.d, kernels.exl3_candidate);
            errdefer mod.unload();
            const replacement = try candidate.Kernels.resolve(de.d, mod, w.k);
            if (de.candidate_k) |*k| k.deinit();
            if (de.candidate_mod) |*old| old.unload();
            de.candidate_mod = mod;
            de.candidate_k = replacement;
        }
        const k = &de.candidate_k.?;
        if (prompt_path) return k.prompt(s, x, w.k, m, y, rows, yd == .f32);
        return k.rows(s, x, w.k, m, y, rows, yd == .f32);
    }

    /// Decode rows of a projection group in one launch where `groupable`, else member by member (the same bits).
    pub fn decodeGroup(de: *Dense, s: Stream, ws: []const Weight, x: u64, x_dtype: DType, rows: usize, ys: []const u64, y_dtype: DType) !void {
        if (!groupable(ws, rows)) {
            for (ws, ys) |w, y| try de.decode(s, w, x, x_dtype, rows, y, y_dtype);
            return;
        }
        const sc = try de.groupScratch(s, ws, rows);
        try de.lin.matmulGroup(s, ws, x, x_dtype, rows, ys, y_dtype, sc.xh, sc.z, sc.counters);
    }

    fn blocksStrided(de: *Dense, s: Stream, w: Weight, x: u64, x_dtype: DType, rows: usize, y: u64, y_dtype: DType, o_stride: usize) !void {
        const p = planOf(w);
        const z: u64 = if (p.sk > 1) try de.scratch(&de.z, Linear.zBytes(w, 128)) else 0;
        const counters = try de.grownCounters(s, Linear.counterBytes(w));
        const xe: u64 = if (x_dtype == .f32) 4 else 2;
        const ye: u64 = if (y_dtype == .f32) 4 else 2;
        const y_row_elems: u64 = if (o_stride > 0) o_stride else w.n;
        var r: usize = 0;
        while (r < rows) : (r += 128) {
            const m = @min(rows - r, 128);
            const xh = try de.scratch(&de.xh, m * w.k * 2);
            try de.lin.matmulStrided(s, w, x + @as(u64, r) * w.k * xe, x_dtype, m, y + @as(u64, r) * y_row_elems * ye, y_dtype, o_stride, xh, z, counters);
        }
    }
};

test "the plan matches linear.py's for known shapes" {
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 8, .wk = 4 }), plan(4096, 1024, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 2, .wk = 4 }), plan(1024, 4096, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 4, .wk = 4 }), plan(2048, 512, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 1, .wk = 4 }), plan(512, 1024, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 1, .wk = 4 }), plan(512, 512, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 4, .wk = 4 }), plan(2048, 4096, 192, 8));
}

test "the stored and strips strides of one layout" {
    try std.testing.expectEqual(@as(@TypeOf(strides(0, 0, 0, false)), .{ .k = 4096, .nb = 256 }), strides(4096, 2048, 8, false));
    try std.testing.expectEqual(@as(@TypeOf(strides(0, 0, 0, true)), .{ .k = 256, .nb = 65536 }), strides(4096, 2048, 8, true));
}

test "every variant's symbol is its instantiation's name" {
    try std.testing.expectEqualStrings("tf_exl3_linear_8_2_4", symbol(8, .mul1, 4));
    try std.testing.expectEqualStrings("tf_exl3_linear_7_2_8", symbol(7, .mul1, 8));
    try std.testing.expectEqualStrings("tf_exl3_linear_8_0_4", symbol(8, .inst3, 4));
    try std.testing.expectEqual(@as(?usize, 5), variantIndex(12, .mul1, 4));
    try std.testing.expectEqual(@as(?usize, 2), variantIndex(6, .mul1, 4));
    try std.testing.expectEqual(@as(?usize, null), variantIndex(3, .mcg, 4)); // the half steps are mul1's alone
}

test "matmul refuses shapes the loader would refuse, before any launch" {
    const l: Linear = .{ .mod = undefined, .fns = undefined, .rot_in = undefined };
    const s: Stream = undefined; // never reached: the refusal comes first
    const st = strides(4096, 1024, 8, false);
    const w: Weight = .{ .trellis = 0, .suh = 0, .svh = 0, .bias = 0, .k = 4096, .n = 1024, .halves = 8, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb };
    try std.testing.expectError(error.Exl3Shape, l.matmul(s, w, 0, .bf16, 0, 0, .bf16, 0, 0, 0));
    try std.testing.expectError(error.Exl3Shape, l.matmul(s, w, 0, .bf16, 129, 0, .bf16, 0, 0, 0));
    var kbad = w;
    kbad.k = 144; // k % 16 == 0 but not a multiple of 128
    try std.testing.expectError(error.Exl3Shape, l.matmul(s, kbad, 0, .bf16, 8, 0, .bf16, 0, 0, 0));
    var nbad = w;
    nbad.n = 100;
    try std.testing.expectError(error.Exl3Shape, l.matmul(s, nbad, 0, .bf16, 8, 0, .bf16, 0, 0, 0));
    try std.testing.expectError(error.Exl3Scratch, l.matmul(s, w, 0, .bf16, 8, 0, .bf16, 0, 0, 0)); // plan(4096, 1024) splits K
}

test "a failed scratch allocation keeps the old scratch owned" {
    const mock = @import("exl3_mock.zig");
    var d = mock.init();
    var de: Dense = .{ .d = &d, .lin = undefined };
    var slot: ?memory.DeviceBuffer = try memory.DeviceBuffer.alloc(&d, 16);
    defer {
        if (mock.frees == 0) slot.?.free();
        slot = null;
    }
    mock.fail = true;
    try std.testing.expectError(error.NotReady, de.scratch(&slot, 32));
    try std.testing.expectEqual(@as(usize, 0), mock.frees);
    try std.testing.expectEqual(@as(usize, 16), slot.?.len);
}

test "a column view keeps the parent's strides and moves to its first 128-column block" {
    for ([_]bool{ false, true }) |strips| {
        const st = strides(256, 1024, 6, strips);
        const w: Weight = .{ .trellis = 0x1000, .suh = 0x2000, .svh = 0x3000, .bias = 0x4000, .k = 256, .n = 1024, .halves = 6, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb };
        const v = try w.columns(384, 512);
        try std.testing.expectEqual(@as(u32, 512), v.n);
        try std.testing.expectEqual(w.trellis + 3 * st.nb * 4, v.trellis);
        try std.testing.expectEqual(w.svh + 384 * 2, v.svh);
        try std.testing.expectEqual(w.bias + 384 * 2, v.bias);
        try std.testing.expectEqual(w.suh, v.suh);
        try std.testing.expectEqual(w.stride_k, v.stride_k);
        try std.testing.expectEqual(w.stride_nb, v.stride_nb);
        try std.testing.expectEqual(w, try w.columns(0, 1024));
        try std.testing.expectError(error.Exl3Shape, w.columns(64, 128));
        try std.testing.expectError(error.Exl3Shape, w.columns(0, 192));
        try std.testing.expectError(error.Exl3Shape, w.columns(896, 256));
    }
}

test "the counters are zeroed on the calls' stream only as they grow" {
    const mock = @import("exl3_mock.zig");
    var d = mock.init();
    var de: Dense = .{ .d = &d, .lin = undefined };
    defer if (de.counters) |*c| c.free();
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(0x5100) };
    _ = try de.grownCounters(s, 64);
    try std.testing.expectEqual(@as(usize, 1), mock.memsets);
    try std.testing.expectEqual(s.handle, mock.memset_stream);
    _ = try de.grownCounters(s, 64);
    _ = try de.grownCounters(s, 32);
    try std.testing.expectEqual(@as(usize, 1), mock.memsets);
    _ = try de.grownCounters(s, 128);
    try std.testing.expectEqual(@as(usize, 2), mock.memsets);
    try std.testing.expectEqual(@as(usize, 0), mock.legacy_memsets);
}

test "candidate selection refuses layouts it cannot represent" {
    const st = strides(128, 256, 8, false);
    var w: Weight = .{ .trellis = 1, .suh = 2, .svh = 3, .k = 128, .n = 256, .halves = 8, .codebook = .mcg, .stride_k = st.k, .stride_nb = st.nb };
    try std.testing.expectEqual(@as(u32, 4), (try Dense.candidateWeight(w)).bits);
    w.halves = 7;
    try std.testing.expectError(error.CandidateFormat, Dense.candidateWeight(w));
    w.halves = 8;
    w.bias = 4;
    try std.testing.expectError(error.CandidateFormat, Dense.candidateWeight(w));
    w.bias = 0;
    w.stride_k = 0;
    try std.testing.expectError(error.CandidateFormat, Dense.candidateWeight(w));
}

pub const block = @import("exl3_block.zig");
pub const proj_group = @import("exl3_group.zig");

test {
    _ = proj_group;
    _ = @import("exl3_dense_test.zig");
}
