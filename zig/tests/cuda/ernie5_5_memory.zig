//! `ernie5_5-memory`: mERNIE's memory file (memory.zig) on the fixture. A kept prefix's DSA rows are written as rank 0
//! and rank 1 would, read back, loaded on the device, and they are a longer prompt's first rows however it is fed, on a
//! stream's own buffer and on shuffled pages.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const check = @import("check.zig");

/// ernie5_5-model's layers: HCA with the dense feed-forward, then HCA and DSA with MoE.
const edits = [_]ernie.load.config_edit.Edit{
    .{ "num_hidden_layers", "3" },         .{ "compress_ratios", "[128, 128, -2]" },
    .{ "first_k_dense_replace", "1" },     .{ "vocab_size", "2048" },
    .{ "dspark_target_layer_ids", "[2]" },
};
const dir = ".zig-cache/tmp/ernie5_5-memory";
const out = ".zig-cache/tmp/ernie5_5-memory-files";
const rows = 256;
const positions = 4096;
/// The memory: past a 512-row page, and short of the 2,048 rows a branch reads whole.
const count = 700;
/// A longer prompt: its first `count` rows are the memory's.
const longer = 1500;
/// Past the most rows a memory holds: its dump writes nothing.
const over = ernie.memory.max_rows + 52;

/// Every DSA layer's latent rows after `ids` fed in `cuts` (the rest whole), from the stream's kept state.
fn latentAfter(a: std.mem.Allocator, m: *ernie.model.Model, ids: []const u32, cuts: []const usize) ![]u8 {
    var st = try m.open();
    defer m.close(&st);
    var at: usize = 0;
    for (cuts) |n| {
        try m.feed(&st, ids[at..][0..n]);
        at += n;
    }
    if (at < ids.len) try m.feed(&st, ids[at..]);
    const k = try ernie.snap.save(a, m, &st, ids.len);
    defer ernie.snap.drop(a, k);
    var buf: [64]u32 = undefined;
    const layers = ernie.memory.dsaLayers(m, &buf);
    const got = try a.alloc(u8, layers.len * ids.len * ernie.memory.rowBytes(m));
    try ernie.snap.latent(a, m, &st, k, got);
    return got;
}

/// Whether each layer's first `n` rows of `long` (layers of `total` rows) are `mem`'s (layers of `n` rows).
fn prefixOf(mem: []const u8, long: []const u8, layers: usize, n: usize, total: usize, row: usize) bool {
    for (0..layers) |l| if (!std.mem.eql(u8, mem[l * n * row ..][0 .. n * row], long[l * total * row ..][0 .. n * row])) return false;
    return true;
}

fn readFile(a: std.mem.Allocator, io: std.Io, name: []const u8) ![]u8 {
    const path = try std.fs.path.join(a, &.{ out, name });
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(ernie.memory.max_file));
}

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();
    for ([_][]const u8{ dir, out }) |p| cwd.deleteTree(gpu.io, p) catch {};
    defer for ([_][]const u8{ dir, out }) |p| cwd.deleteTree(gpu.io, p) catch {};
    var folder = try cwd.createDirPathOpen(gpu.io, dir, .{});
    try ernie.load.fixture.write(gpu.gpa, gpu.io, folder, try ernie.load.config_edit.edited(a, &edits), true);
    folder.close(gpu.io);
    var files = try cwd.createDirPathOpen(gpu.io, out, .{});
    files.close(gpu.io);
    var w = try ernie.weights.load(gpu.gpa, gpu.io, gpu.d, dir, null);
    defer w.deinit();
    var k = try ernie.model.Kernels.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer k.unload();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var m = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer m.deinit();
    const P = ernie.model.Paging;
    var mp = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer mp.deinit();
    try mp.page(2 * P.pages(positions) + 3);
    mp.shufflePages(5);

    var prng = std.Random.DefaultPrng.init(0x6d65_6d6f);
    const ids = try a.alloc(u32, over);
    for (ids) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);
    const id = try ernie.memory.ident(a, gpu.io, dir);
    m.dump = try ernie.memory.dumping(gpu.gpa, gpu.io, out, id);
    var buf: [64]u32 = undefined;
    const layers = ernie.memory.dsaLayers(&m, &buf);
    const rb: usize = ernie.memory.rowBytes(&m);
    try check.expect(layers.len == 1 and layers[0] == 2, "ernie5_5-memory: the fixture's DSA layers are {any}, not [2]", .{layers});

    // the memory: the prompt's first `count` rows fed whole and kept, written as rank 0 (with its tokens) and rank 1
    {
        var st = try m.open();
        defer m.close(&st);
        try m.feed(&st, ids[0..count]);
        const kept = try ernie.snap.save(a, &m, &st, count);
        defer ernie.snap.drop(a, kept);
        try ernie.memory.write(a, &m, &st, kept, m.dump.?, 1, 0, ids);
        try ernie.memory.write(a, &m, &st, kept, m.dump.?, 1, 1, null);
    }
    const bytes = try readFile(a, gpu.io, "s1.mem");
    const f = try ernie.memory.decode(a, bytes);
    try ernie.memory.check(&f, layers, @intCast(rb), id);
    try check.expect(f.count == count and std.mem.eql(u32, f.tokens, ids[0..count]), "ernie5_5-memory: the file holds {d} rows and other tokens", .{f.count});
    const r0 = try readFile(a, gpu.io, "s1.r0.rows");
    const r1 = try readFile(a, gpu.io, "s1.r1.rows");
    try check.expect(std.mem.eql(u8, r0, f.rows) and std.mem.eql(u8, r1, f.rows), "ernie5_5-memory: the ranks' rows files differ from the memory file's rows", .{});
    check.pass("ernie5_5-memory: {d} rows of {d} DSA layer(s) written ({d} bytes), both ranks' rows the same bytes", .{ f.count, layers.len, bytes.len });

    // the same rows as a longer prompt's first rows, fed whole, in cuts across a page and by turns of the chunk, and on
    // shuffled pages
    const whole = try latentAfter(a, &m, ids[0..longer], &.{});
    const cut = try latentAfter(a, &m, ids[0..longer], &.{ 1, 127, 1, 511, 300 });
    const paged = try latentAfter(a, &mp, ids[0..longer], &.{ 3, 509, 260 });
    for ([_]struct { []const u8, []const u8 }{ .{ "whole", whole }, .{ "in cuts", cut }, .{ "on shuffled pages", paged } }) |c|
        try check.expect(prefixOf(f.rows, c[1], layers.len, count, longer, rb), "ernie5_5-memory: a {d}-row prompt fed {s}: its first {d} rows are not the memory's", .{ longer, c[0], count });
    const kept_paged = try latentAfter(a, &mp, ids[0..count], &.{});
    try check.expect(std.mem.eql(u8, kept_paged, f.rows), "ernie5_5-memory: the memory kept on shuffled pages differs", .{});
    check.pass("ernie5_5-memory: a {d}-row prompt's first {d} rows are the memory's, fed whole, in cuts and on shuffled pages", .{ longer, count });

    // loaded: on the device as the file holds them; another checkpoint is refused before any upload
    var ml = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer ml.deinit();
    var other = id;
    other.checkpoint = @splat(7);
    if (ernie.memory.load(a, &ml, bytes, other)) |_| {
        try check.expect(false, "ernie5_5-memory: a memory for another checkpoint loaded", .{});
    } else |e| try check.expect(e == error.MemoryCheckpoint and ml.mem == null, "ernie5_5-memory: another checkpoint: {s}", .{@errorName(e)});
    try ernie.memory.load(a, &ml, bytes, id);
    const x = ml.mem.?;
    const back = try a.alloc(u8, f.rows.len);
    try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = x.ptr, .len = back.len, .borrowed = true }).download(0, back);
    try check.expect(x.count == count and x.layers == layers.len and std.mem.eql(u8, back, f.rows), "ernie5_5-memory: the loaded rows differ from the file's", .{});
    check.pass("ernie5_5-memory: loaded {d} rows; a memory for another checkpoint refused", .{x.count});

    // planted: a kept state past the most rows a memory holds writes no file
    {
        var st = try m.open();
        defer m.close(&st);
        try m.feed(&st, ids[0..over]);
        const kept = try ernie.snap.save(a, &m, &st, over);
        defer ernie.snap.drop(a, kept);
        try ernie.memory.write(a, &m, &st, kept, m.dump.?, 2, 0, ids);
    }
    if (readFile(a, gpu.io, "s2.mem")) |_| {
        try check.expect(false, "ernie5_5-memory: a {d}-position state wrote a memory", .{over});
    } else |e| try check.expect(e == error.FileNotFound, "ernie5_5-memory: reading the {d}-position memory: {s}", .{ over, @errorName(e) });
    check.pass("ernie5_5-memory: a {d}-position state (past {d}) writes no memory", .{ over, ernie.memory.max_rows });
}
