//! cuBLASLt BF16 Tensor Core GEMM for TF_DSV41_FLOAT_LINEAR `.plain` projections.
//! Replaces the 1-element-per-CTA FP64 Triton `_plain` kernel with FP32-accumulating BF16 GEMM.

const std = @import("std");
const cuda = @import("cuda");
const lt_mod = cuda.cublaslt;

pub const PlainBlas = struct {
    const capacity = 256;
    const max_streams = 4;
    const workspace_bytes: usize = 8 * 1024 * 1024;

    const Key = struct {
        m: u64,
        n: u64,
        k: u64,
        x_rs: u64,
        y_rs: u64,
        out_dt: lt_mod.DataType,
    };

    const Entry = struct {
        key: Key,
        gemm: lt_mod.Gemm,
    };

    lt: lt_mod.Library,
    handle: lt_mod.Handle,
    // One pre-allocated workspace per distinct CUDA stream (e.g., main + TF_DSV41_BRANCHES side stream)
    // so concurrent cublasLtMatmul calls never collide on split-K workspace memory, and no allocations
    // happen during CUDA graph capture.
    ws: [max_streams]cuda.DeviceBuffer,
    streams: [max_streams]cuda.abi.Stream = @splat(null),
    n_streams: usize = 0,
    entries: [capacity]Entry = undefined,
    len: usize = 0,
    next_evict: usize = 0,

    pub fn init(d: *const cuda.Driver) !*PlainBlas {
        const pb = try std.heap.page_allocator.create(PlainBlas);
        errdefer std.heap.page_allocator.destroy(pb);
        pb.lt = try lt_mod.Library.open();
        errdefer pb.lt.close();
        pb.handle = try lt_mod.createHandle(&pb.lt);
        errdefer _ = pb.lt.api.cublasLtDestroy(pb.handle);
        var allocated: usize = 0;
        errdefer for (pb.ws[0..allocated]) |*b| b.free();
        for (&pb.ws) |*b| {
            b.* = try cuda.DeviceBuffer.alloc(d, workspace_bytes);
            allocated += 1;
        }
        pb.streams = @splat(null);
        pb.n_streams = 0;
        pb.len = 0;
        pb.next_evict = 0;
        // Tiny warmup on scratch inside ws[0] so cuBLASLt initializes its context before any graph capture.
        if (lt_mod.Gemm.init(&pb.lt, pb.handle, .{
            .ta = .t,
            .tb = .n,
            .m = 16,
            .n = 16,
            .k = 16,
            .a = .bf16,
            .b = .bf16,
            .c = .bf16,
            .lda = 16,
            .ldb = 16,
            .ldc = 16,
        }, workspace_bytes - 4096)) |warm_val| {
            var warm = warm_val;
            defer warm.deinit();
            warm.run(1.0, pb.ws[0].ptr, pb.ws[0].ptr + 1024, 0.0, pb.ws[0].ptr + 2048, pb.ws[0].ptr + 4096, workspace_bytes - 4096, null) catch {};
            d.synchronize() catch {};
        } else |_| {}
        std.log.scoped(.dsv41).info("plain_blas: cuBLASLt BF16 Tensor Core GEMM enabled ({d}x{d} MiB per-stream workspaces)", .{ max_streams, workspace_bytes >> 20 });
        return pb;
    }

    pub fn deinit(pb: *PlainBlas) void {
        for (pb.entries[0..pb.len]) |*e| e.gemm.deinit();
        for (&pb.ws) |*b| b.free();
        _ = pb.lt.api.cublasLtDestroy(pb.handle);
        pb.lt.close();
        std.heap.page_allocator.destroy(pb);
    }

    fn workspaceFor(pb: *PlainBlas, stream: cuda.Stream) !cuda.DeviceBuffer {
        for (pb.streams[0..pb.n_streams], 0..) |h, i| {
            if (h == stream.handle) return pb.ws[i];
        }
        if (pb.n_streams < max_streams) {
            const idx = pb.n_streams;
            pb.streams[idx] = stream.handle;
            pb.n_streams += 1;
            return pb.ws[idx];
        }
        return error.TooManyBlasStreams;
    }

    /// Row-major OUT[m, n] (stride y_rs) = X[m, k] (stride x_rs) @ W[n, k]^T (stride k), BF16 inputs, FP32 accumulate.
    pub fn run(pb: *PlainBlas, stream: cuda.Stream, x: u64, w: u64, out: u64, m: u64, n: u64, k: u64, x_rs: u64, y_rs: u64) !void {
        return pb.runTyped(stream, x, w, out, m, n, k, x_rs, y_rs, .bf16);
    }

    pub fn runF32(pb: *PlainBlas, stream: cuda.Stream, x: u64, w: u64, out: u64, m: u64, n: u64, k: u64, x_rs: u64, y_rs: u64) !void {
        return pb.runTyped(stream, x, w, out, m, n, k, x_rs, y_rs, .f32);
    }

    fn runTyped(pb: *PlainBlas, stream: cuda.Stream, x: u64, w: u64, out: u64, m: u64, n: u64, k: u64, x_rs: u64, y_rs: u64, out_dt: lt_mod.DataType) !void {
        const ws = try pb.workspaceFor(stream);
        const key: Key = .{ .m = m, .n = n, .k = k, .x_rs = x_rs, .y_rs = y_rs, .out_dt = out_dt };
        for (pb.entries[0..pb.len]) |*e| {
            if (std.meta.eql(e.key, key)) {
                return e.gemm.run(1.0, w, x, 0.0, out, ws.ptr, ws.len, stream.handle);
            }
        }
        const gemm = try lt_mod.Gemm.init(&pb.lt, pb.handle, .{
            .ta = .t,
            .tb = .n,
            .m = n,
            .n = m,
            .k = k,
            .a = .bf16,
            .b = .bf16,
            .c = out_dt,
            .lda = k,
            .ldb = x_rs,
            .ldc = y_rs,
        }, ws.len);
        const slot = if (pb.len < capacity) blk: {
            const idx = pb.len;
            pb.len += 1;
            break :blk idx;
        } else blk: {
            const idx = pb.next_evict;
            pb.entries[idx].gemm.deinit();
            pb.next_evict = (pb.next_evict + 1) % capacity;
            break :blk idx;
        };
        pb.entries[slot] = .{ .key = key, .gemm = gemm };
        return pb.entries[slot].gemm.run(1.0, w, x, 0.0, out, ws.ptr, ws.len, stream.handle);
    }
};
