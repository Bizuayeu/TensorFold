//! TF_GLM_EMBED_FILE=1: the token table stays in its checkpoint file, mapped read-only, and the GPU reads it there.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const safetensors = @import("core").safetensors;

pub const Table = struct {
    map: []align(std.heap.page_size_min) const u8,
    rows: []const u8, // the table's bytes in it
    row: usize, // bytes a token's row takes

    /// `at` mapped as a table of `row`-byte rows, on a GPU that reads the host's own pages.
    pub fn open(d: *const cuda.Driver, at: safetensors.Location, row: usize) !Table {
        if (comptime builtin.os.tag == .windows) return error.TableNotReadable; // no mmap
        var shared: c_int = 0;
        var dev: cuda.abi.Device = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        try d.check(d.api.cuDeviceGetAttribute(&shared, .pageable_memory_access_uses_host_page_tables, dev), "cuDeviceGetAttribute");
        if (shared == 0) return error.TableNotReadable;
        return view(at.file.handle, at.offset, at.len, row);
    }

    fn view(file: std.posix.fd_t, offset: u64, len: usize, row: usize) !Table {
        if (row == 0 or len == 0 or len % row != 0 or offset % 2 != 0) return error.UnexpectedTensor; // bf16 values
        const from = std.mem.alignBackward(u64, offset, std.heap.pageSize());
        const skip: usize = @intCast(offset - from);
        const all = try std.posix.mmap(null, skip + len, .{ .READ = true }, .{ .TYPE = .SHARED }, file, from);
        return .{ .map = all, .rows = all[skip..], .row = row };
    }

    pub fn close(t: *Table) void {
        if (comptime builtin.os.tag != .windows) std.posix.munmap(t.map);
        t.* = undefined;
    }

    /// All of it read once: a token new to a chat would wait for an SSD gone idle. Files read later can push it out.
    pub fn warm(t: *const Table) void {
        touch(@intFromPtr(t.map.ptr), t.map.len);
    }

    /// Where a kernel reads row 0.
    pub fn address(t: *const Table) u64 {
        return @intFromPtr(t.rows.ptr);
    }

    /// The pages row `id` lies on.
    fn pages(t: *const Table, id: usize) struct { usize, usize } {
        const page = std.heap.pageSize();
        const at = @intFromPtr(t.rows.ptr) + id * t.row;
        const lo = std.mem.alignBackward(usize, at, page);
        return .{ lo, std.mem.alignForward(usize, at + t.row, page) - lo };
    }

    /// `ids`' rows asked for together, then a byte of each page read: a page no core has touched still faults on the GPU.
    pub fn ahead(t: *const Table, ids: []const i32) void {
        if (comptime builtin.os.tag != .linux) return;
        for (ids) |id| {
            const lo, const len = t.pages(@intCast(id));
            _ = std.c.madvise(@ptrFromInt(lo), len, std.c.MADV.WILLNEED); // advice: refused, the read below waits alone
        }
        for (ids) |id| {
            const lo, const len = t.pages(@intCast(id));
            touch(lo, len);
        }
    }

    /// A byte of each page from `lo` on, read by this core.
    fn touch(lo: usize, len: usize) void {
        var at = lo;
        while (at < lo + len) : (at += std.heap.pageSize()) _ = @as(*const volatile u8, @ptrFromInt(at)).*;
    }
};

test "GLM embedding: a table left in its file maps its own rows at any even offset, and other shapes are refused" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(t.io, "t", .{ .read = true });
    defer file.close(t.io);
    var bytes: [9002 + 3 * 6000]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @truncate(i * 7 + i / 251);
    try file.writeStreamingAll(t.io, &bytes);
    for ([_]usize{ 0, 2, 4096, 9002 }) |offset| {
        var x = try Table.view(file.handle, offset, 3 * 6000, 6000);
        defer x.close();
        x.warm();
        x.ahead(&.{ 2, 0, 2 });
        try t.expectEqualSlices(u8, bytes[offset..][0 .. 3 * 6000], x.rows);
        try t.expectEqual(@intFromPtr(x.map.ptr) + offset % std.heap.pageSize(), x.address());
        const lo, const len = x.pages(2);
        try t.expect(lo % std.heap.pageSize() == 0 and lo <= x.address() + 12000 and lo + len >= x.address() + 18000 and lo + len < x.address() + 18000 + std.heap.pageSize());
    }
    try t.expectError(error.UnexpectedTensor, Table.view(file.handle, 3, 6000, 6000));
    try t.expectError(error.UnexpectedTensor, Table.view(file.handle, 0, 6001, 6000));
}
