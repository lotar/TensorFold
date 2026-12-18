//! VMM-backed sparse FP32 RoPE tables (TF_DSV41_PAGED_ROPE=1): reserves full 513 MiB virtual ranges
//! for `s.rope.main` and `s.rope.comp` (stable addresses for captured CUDA graphs & Triton kernels)
//! while backing only active 2 MiB position windows (default 64 MiB = 32 chunks) paged on demand from rope.bin.
const std = @import("std");
const cuda = @import("cuda");
const boot_mem = @import("boot_mem.zig");

const log = std.log.scoped(.dsv41);

pub fn enabled() !bool {
    return @import("sys").environment.read(bool, "TF_DSV41_PAGED_ROPE", false);
}

pub fn poolMibEnv() !u32 {
    return @import("sys").environment.read(u32, "TF_DSV41_PAGED_ROPE_MIB", 64);
}

pub const Range = struct { lo: u64, hi: u64 };

const Prop = extern struct {
    type: c_int = 1, // CU_MEM_ALLOCATION_TYPE_PINNED
    handle_types: c_int = 0,
    loc_type: c_int = 1, // CU_MEM_LOCATION_TYPE_DEVICE
    loc_id: c_int,
    win32: ?*anyopaque = null,
    compression: u8 = 0,
    rdma: u8 = 0,
    usage: u16 = 0,
    reserved: [4]u8 = .{ 0, 0, 0, 0 },
};

const AccessDesc = extern struct {
    loc_type: c_int = 1,
    loc_id: c_int,
    flags: c_int = 3, // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
};

comptime {
    std.debug.assert(@sizeOf(Prop) == 32 and @offsetOf(Prop, "compression") == 24 and @sizeOf(AccessDesc) == 12);
}

const VmmApi = struct {
    reserve: *const fn (*u64, usize, usize, u64, u64) callconv(.c) c_int,
    addressFree: *const fn (u64, usize) callconv(.c) c_int,
    create: *const fn (*u64, usize, *const Prop, u64) callconv(.c) c_int,
    release: *const fn (u64) callconv(.c) c_int,
    map: *const fn (u64, usize, usize, u64, u64) callconv(.c) c_int,
    unmap: *const fn (u64, usize) callconv(.c) c_int,
    setAccess: *const fn (u64, usize, *const AccessDesc, usize) callconv(.c) c_int,
    granularity: *const fn (*usize, *const Prop, c_int) callconv(.c) c_int,
};

const posix_fadvise_fn = @extern(?*const fn (c_int, i64, i64, c_int) callconv(.c) c_int, .{ .name = "posix_fadvise", .linkage = .weak });
const POSIX_FADV_DONTNEED: c_int = 4;

const Slot = struct {
    handle: u64 = 0,
    mapped: bool = false,
    table: u8 = 0,
    chunk: u32 = 0,
    last_tick: u64 = 0,
};

const empty_slot: u16 = std.math.maxInt(u16);

pub const PagedRope = struct {
    gpa: std.mem.Allocator,
    driver: *const cuda.Driver,
    device: cuda.abi.Device,
    lib: std.DynLib,
    api: VmmApi,
    prop: Prop,
    chunk_bytes: usize,
    rows_per_chunk: u64,
    want_bytes: usize,
    half_bytes: usize,
    va_len: usize,
    n_chunks: u32,
    va: [2]u64 = .{ 0, 0 },
    fd: std.c.fd_t = -1,
    slots: []Slot,
    slot_of: [2][]u16,
    staging: []u8,
    tick: u64 = 1,
    misses: u64 = 0,
    evictions: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, device: cuda.abi.Device, path: []const u8, want_bytes: usize, pool_mib: u32) !*PagedRope {
        var vmm_ok: c_int = 0;
        if (d.api.cuDeviceGetAttribute(&vmm_ok, .virtual_memory_management_supported, device) != cuda.abi.success or vmm_ok == 0)
            return error.VmmUnsupported;

        var lib = std.DynLib.open("libcuda.so.1") catch return error.DriverUnavailable;
        errdefer lib.close();
        var api: VmmApi = undefined;
        const names = .{
            .{ "reserve", "cuMemAddressReserve" },
            .{ "addressFree", "cuMemAddressFree" },
            .{ "create", "cuMemCreate" },
            .{ "release", "cuMemRelease" },
            .{ "map", "cuMemMap" },
            .{ "unmap", "cuMemUnmap" },
            .{ "setAccess", "cuMemSetAccess" },
            .{ "granularity", "cuMemGetAllocationGranularity" },
        };
        inline for (names) |n| @field(api, n[0]) = lib.lookup(@FieldType(VmmApi, n[0]), n[1]) orelse return error.MissingSymbol;

        const prop: Prop = .{ .loc_id = device };
        var gran: usize = 0;
        if (api.granularity(&gran, &prop, 1) != cuda.abi.success or gran == 0) return error.VmmUnsupported;
        const chunk_bytes = @max(gran, 2 << 20);
        const rows_per_chunk: u64 = chunk_bytes / 256; // 64 f32 = 256 bytes/row
        const va_len = std.mem.alignForward(usize, want_bytes, chunk_bytes);
        const n_chunks: u32 = @intCast(va_len / chunk_bytes);

        const path_z = try gpa.dupeSentinel(u8, path, 0);
        defer gpa.free(path_z);
        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY });
        if (fd < 0) return error.RopeOpenFailed;
        errdefer _ = std.c.close(fd);
        const end_off = std.c.lseek(fd, 0, std.c.SEEK.END);
        if (end_off < boot_mem.rope_header) return error.RopeTooShort;
        const file_size: usize = @intCast(end_off);
        const half_bytes = (file_size - boot_mem.rope_header) / 2;
        if (half_bytes < want_bytes) return error.RopeTooShort;

        const want_pool_bytes = @max(@as(usize, @max(pool_mib, 16)) << 20, 8 * chunk_bytes);
        const pool_chunks = @min(2 * @as(usize, n_chunks), want_pool_bytes / chunk_bytes);

        const pr = try gpa.create(PagedRope);
        errdefer gpa.destroy(pr);

        var va: [2]u64 = .{ 0, 0 };
        for (0..2) |ti| {
            if (api.reserve(&va[ti], va_len, chunk_bytes, 0, 0) != cuda.abi.success) {
                if (ti == 1) _ = api.addressFree(va[0], va_len);
                return error.VmmReserveFailed;
            }
        }
        errdefer for (va) |v| { _ = api.addressFree(v, va_len); };

        const slots = try gpa.alloc(Slot, pool_chunks);
        errdefer gpa.free(slots);
        @memset(slots, .{});
        var created: usize = 0;
        errdefer for (slots[0..created]) |s| { _ = api.release(s.handle); };
        for (slots) |*s| {
            if (api.create(&s.handle, chunk_bytes, &prop, 0) != cuda.abi.success) return error.VmmCreateFailed;
            created += 1;
        }

        const m0 = try gpa.alloc(u16, n_chunks);
        errdefer gpa.free(m0);
        const m1 = try gpa.alloc(u16, n_chunks);
        errdefer gpa.free(m1);
        @memset(m0, empty_slot);
        @memset(m1, empty_slot);

        const staging = try gpa.alloc(u8, chunk_bytes);
        errdefer gpa.free(staging);

        pr.* = .{
            .gpa = gpa,
            .driver = d,
            .device = device,
            .lib = lib,
            .api = api,
            .prop = prop,
            .chunk_bytes = chunk_bytes,
            .rows_per_chunk = rows_per_chunk,
            .want_bytes = want_bytes,
            .half_bytes = half_bytes,
            .va_len = va_len,
            .n_chunks = n_chunks,
            .va = va,
            .fd = fd,
            .slots = slots,
            .slot_of = .{ m0, m1 },
            .staging = staging,
        };
        // Pre-map chunk 0 of both tables (covers positions 0..8191 / 0..16383)
        try pr.ensureRanges(&.{.{ .lo = 0, .hi = 1 }});
        const full_mib = (2 * want_bytes) >> 20;
        const phys_mib = (pool_chunks * chunk_bytes) >> 20;
        log.info("paged rope: VMM {d} MiB virtual backed by {d} MiB physical ({d} x {d} MiB chunks, {d} MiB saved)", .{
            full_mib, phys_mib, pool_chunks, chunk_bytes >> 20, full_mib -| phys_mib,
        });
        return pr;
    }

    pub fn deinit(pr: *PagedRope) void {
        for (pr.slots) |s| {
            if (s.mapped) {
                const addr = pr.va[s.table] + @as(u64, s.chunk) * pr.chunk_bytes;
                _ = pr.api.unmap(addr, pr.chunk_bytes);
            }
            if (s.handle != 0) { _ = pr.api.release(s.handle); }
        }
        for (pr.va) |v| { if (v != 0) { _ = pr.api.addressFree(v, pr.va_len); } }
        if (pr.fd >= 0) { _ = std.c.close(pr.fd); }
        pr.lib.close();
        pr.gpa.free(pr.staging);
        pr.gpa.free(pr.slot_of[0]);
        pr.gpa.free(pr.slot_of[1]);
        pr.gpa.free(pr.slots);
        pr.gpa.destroy(pr);
    }

    pub fn mainAddr(pr: *const PagedRope) u64 {
        return pr.va[0];
    }

    pub fn compAddr(pr: *const PagedRope) u64 {
        return pr.va[1];
    }

    /// Ensure every RoPE chunk needed for `[r.lo, r.hi + 64]` (both `s.rope.main` and `s.rope.comp` indexed by `pos`) is mapped.
    pub fn ensureRanges(pr: *PagedRope, ranges: []const Range) !void {
        if (ranges.len == 0) return;
        pr.tick += 1;
        const now = pr.tick;

        const Need = struct { table: u8, chunk: u32 };
        var needed: [64]Need = undefined;
        var n_needed: usize = 0;
        var any_miss = false;

        for (ranges) |r| {
            const hi_pad = r.hi + 64;
            const c_lo: u32 = @intCast(@min(r.lo / pr.rows_per_chunk, pr.n_chunks - 1));
            const c_hi: u32 = @intCast(@min(hi_pad / pr.rows_per_chunk, pr.n_chunks - 1));

            const pairs = [_]struct { u8, u32, u32 }{ .{ 0, c_lo, c_hi }, .{ 1, c_lo, c_hi } };
            for (pairs) |pair| {
                const t = pair[0];
                var c = pair[1];
                while (c <= pair[2]) : (c += 1) {
                    const si = pr.slot_of[t][c];
                    if (si != empty_slot) {
                        pr.slots[si].last_tick = now;
                    } else {
                        any_miss = true;
                        var dup = false;
                        for (needed[0..n_needed]) |x| {
                            if (x.table == t and x.chunk == c) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup and n_needed < needed.len) {
                            needed[n_needed] = .{ .table = t, .chunk = c };
                            n_needed += 1;
                        }
                    }
                }
            }
        }
        if (!any_miss) return;

        var synced = false;
        const acc: AccessDesc = .{ .loc_id = pr.device };
        for (needed[0..n_needed]) |nd| {
            if (pr.slot_of[nd.table][nd.chunk] != empty_slot) {
                pr.slots[pr.slot_of[nd.table][nd.chunk]].last_tick = now;
                continue;
            }
            // Pick a free physical slot, or LRU slot not touched at `now`.
            var pick: ?usize = null;
            var best_tick: u64 = std.math.maxInt(u64);
            for (pr.slots, 0..) |s, idx| {
                if (!s.mapped) {
                    pick = idx;
                    break;
                }
                if (s.last_tick < now and s.last_tick < best_tick) {
                    best_tick = s.last_tick;
                    pick = idx;
                }
            }
            const si = pick orelse return error.RopePoolExhausted;
            var sl = &pr.slots[si];
            if (sl.mapped) {
                if (!synced) {
                    try pr.driver.synchronize();
                    synced = true;
                }
                const old_va = pr.va[sl.table] + @as(u64, sl.chunk) * pr.chunk_bytes;
                if (pr.api.unmap(old_va, pr.chunk_bytes) != cuda.abi.success) return error.VmmUnmapFailed;
                pr.slot_of[sl.table][sl.chunk] = empty_slot;
                sl.mapped = false;
                pr.evictions += 1;
            }
            const new_va = pr.va[nd.table] + @as(u64, nd.chunk) * pr.chunk_bytes;
            if (pr.api.map(new_va, pr.chunk_bytes, 0, sl.handle, 0) != cuda.abi.success) return error.VmmMapFailed;
            if (pr.api.setAccess(new_va, pr.chunk_bytes, &acc, 1) != cuda.abi.success) {
                _ = pr.api.unmap(new_va, pr.chunk_bytes);
                return error.VmmAccessFailed;
            }
            const byte_off: usize = @as(usize, nd.chunk) * pr.chunk_bytes;
            const to_read: usize = @min(pr.chunk_bytes, pr.want_bytes -| byte_off);
            if (to_read > 0) {
                const file_off: i64 = @intCast(boot_mem.rope_header + @as(usize, nd.table) * pr.half_bytes + byte_off);
                var got: usize = 0;
                while (got < to_read) {
                    const n = std.c.pread(pr.fd, pr.staging.ptr + got, to_read - got, file_off + @as(i64, @intCast(got)));
                    if (n <= 0) return error.RopeReadFailed;
                    got += @intCast(n);
                }
                if (to_read < pr.chunk_bytes) @memset(pr.staging[to_read..], 0);
                try (cuda.DeviceBuffer{ .d = pr.driver, .ptr = new_va, .len = pr.chunk_bytes }).upload(0, pr.staging[0..to_read]);
                if (@import("builtin").os.tag == .linux) {
                    if (posix_fadvise_fn) |fa| _ = fa(pr.fd, file_off, @intCast(to_read), POSIX_FADV_DONTNEED);
                }
            }
            sl.mapped = true;
            sl.table = nd.table;
            sl.chunk = nd.chunk;
            sl.last_tick = now;
            pr.slot_of[nd.table][nd.chunk] = @intCast(si);
            pr.misses += 1;
        }
    }
};
