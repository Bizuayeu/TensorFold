//! `ernie5_5-memory`: mERNIE's memory file (memory.zig) on the fixture. A kept prefix's DSA rows are written as rank 0
//! and rank 1 would, read back, loaded on the device, and they are a longer prompt's first rows however it is fed, on a
//! stream's own buffer and on shuffled pages. Its branch (forward.MemBranch): alpha 0 leaves every logit's bits, alpha 1
//! changes them the same way however the prompt is fed and on two virtual ranks.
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
/// The branch's prompt (after the memory's ids, not them) and the greedy steps read after it.
const asked = 300;
const drawn = 8;

/// The logits of `ids`' last row fed in `cuts` (the rest whole), then of `drawn` - 1 greedy steps, in turn.
fn logitsAfter(a: std.mem.Allocator, m: *ernie.model.Model, ids: []const u32, cuts: []const usize) ![]f32 {
    var st = try m.open();
    defer m.close(&st);
    var at: usize = 0;
    for (cuts) |n| {
        try m.feed(&st, ids[at..][0..n]);
        at += n;
    }
    if (at < ids.len) try m.feed(&st, ids[at..]);
    const v: usize = m.w.config.vocab;
    const got = try a.alloc(f32, drawn * v);
    for (0..drawn) |i| {
        const row = got[i * v ..][0..v];
        try m.readLogits(row);
        var best: u32 = 0;
        for (row, 0..) |x, j| if (x > row[best]) {
            best = @intCast(j);
        };
        if (i + 1 < drawn) try m.feed(&st, &.{best});
    }
    return got;
}

/// Every logit of two streams' windows, each stream at its own position: a call each, or one shared body (batch.zig).
fn windowsOf(a: std.mem.Allocator, m: *ernie.model.Model, ids: []const u32, shared: bool) ![]f32 {
    const at = [_]usize{ 41, 170 };
    const wide = [_]usize{ 3, 8 };
    const v: usize = m.w.config.vocab;
    var states: [2]ernie.model.Stream = undefined;
    var live: [2]*ernie.model.Stream = undefined;
    var open: usize = 0;
    defer for (live[0..open]) |st| m.close(st);
    var b: ernie.batch = .{};
    for (at, wide, 0..) |p, n, i| {
        states[i] = try m.open();
        live[i] = &states[i];
        open += 1;
        try m.feed(live[i], ids[i..][0..p]);
        try b.add(i + 1, p, ids[200 + 9 * i ..][0..n], false);
    }
    if (shared) {
        m.batch_ffn = true;
        try check.expect(m.accepts(&b, &live), "ernie5_5-memory: the shared body refused two windows", .{});
        try m.batchBody(&b, &live);
    }
    const got = try a.alloc(f32, b.rows * v);
    for (b.parts(), live) |p, st| {
        if (shared) try m.head(p.offset, p.n, false) else try m.feedWindow(st, b.tokens(p));
        try m.readLogits(got[p.offset * v ..][0 .. p.n * v]);
    }
    return got;
}

fn same(x: []const f32, y: []const f32) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
}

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
    if (ernie.memory.load(a, &ml, bytes, other, .{})) |_| {
        try check.expect(false, "ernie5_5-memory: a memory for another checkpoint loaded", .{});
    } else |e| try check.expect(e == error.MemoryCheckpoint and ml.mem == null, "ernie5_5-memory: another checkpoint: {s}", .{@errorName(e)});
    try ernie.memory.load(a, &ml, bytes, id, .{});
    const x = ml.mem.?;
    const back = try a.alloc(u8, f.rows.len);
    try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = x.ptr, .len = back.len, .borrowed = true }).download(0, back);
    try check.expect(x.count == count and x.layers == layers.len and std.mem.eql(u8, back, f.rows), "ernie5_5-memory: the loaded rows differ from the file's", .{});
    check.pass("ernie5_5-memory: loaded {d} rows; a memory for another checkpoint refused", .{x.count});

    // the branch: alpha 0 runs it and adds nothing; alpha 1 changes the logits, the same way however the prompt is fed
    // and on two virtual ranks; its q at the rows' own positions (offset 0) reads the memory otherwise
    const prompt = ids[count..][0..asked];
    const plain = try logitsAfter(a, &m, prompt, &.{});
    var m0 = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer m0.deinit();
    try ernie.memory.load(a, &m0, bytes, id, .{ .alpha = 0 });
    try check.expect(same(try logitsAfter(a, &m0, prompt, &.{}), plain), "ernie5_5-memory: the branch at alpha 0 changed a logit", .{});
    const one = try logitsAfter(a, &ml, prompt, &.{});
    try check.expect(!same(one, plain), "ernie5_5-memory: the branch at alpha 1 changed no logit", .{});
    const by_row = try a.alloc(usize, asked);
    @memset(by_row, 1);
    var mv = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, true);
    defer mv.deinit();
    try ernie.memory.load(a, &mv, bytes, id, .{});
    for ([_]struct { []const u8, []const f32 }{
        .{ "in cuts", try logitsAfter(a, &ml, prompt, &.{ 1, 127, 50 }) },
        .{ "a row at a time", try logitsAfter(a, &ml, prompt, by_row) },
        .{ "on two virtual ranks", try logitsAfter(a, &mv, prompt, &.{}) },
    }) |c| try check.expect(same(c[1], one), "ernie5_5-memory: with the branch, the prompt fed {s} differs from fed whole", .{c[0]});
    var mo = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer mo.deinit();
    try ernie.memory.load(a, &mo, bytes, id, .{ .offset = 0 });
    const own = try logitsAfter(a, &mo, prompt, &.{});
    try check.expect(!same(own, one) and !same(own, plain), "ernie5_5-memory: the branch's q at offset 0 reads as at offset {d} or as none", .{count});
    check.pass("ernie5_5-memory: the branch at alpha 0 leaves the logits' bits; at alpha 1 it changes them, the same fed whole, in cuts, a row at a time and on two virtual ranks; offset 0 otherwise", .{});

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
    try @import("ernie5_5_memory_share.zig").run(a, &m);
    try ernie.memory.load(a, &m0, bytes, id, .{ .merge = .share, .alpha = 0 });
    try check.expect(same(try logitsAfter(a, &m0, prompt, &.{}), plain), "share at alpha 0 changed a logit", .{});
    try ernie.memory.load(a, &ml, bytes, id, .{ .merge = .share, .alpha = 0.5 });
    try ernie.memory.load(a, &mv, bytes, id, .{ .merge = .share, .alpha = 0.5 });
    const shared = try logitsAfter(a, &ml, prompt, &.{});
    try check.expect(!same(shared, plain), "share changed no logit", .{});
    try check.expect(same(shared, try logitsAfter(a, &mv, prompt, &.{ 1, 127, 50 })), "share differs on two ranks", .{});
    check.pass("ernie5_5-memory: share preserves zero-alpha bits and agrees on two virtual ranks", .{});

    // two streams' windows in one shared body: each reads the memory at its own stream's positions
    const bare = try windowsOf(a, &m, prompt, false);
    for ([_]ernie.memory.Settings{ .{}, .{ .merge = .share } }) |set| {
        try ernie.memory.load(a, &mv, bytes, id, set);
        const lone = try windowsOf(a, &mv, prompt, false);
        try check.expect(!same(lone, bare), "ernie5_5-memory: the windows' logits do not show the memory ({s})", .{@tagName(set.merge)});
        try check.expect(same(try windowsOf(a, &mv, prompt, true), lone), "ernie5_5-memory: two windows verified together read the memory otherwise ({s})", .{@tagName(set.merge)});
        // the control: every window's memory positions one stream's distance off
        mv.mem.?.pos += (170 - 41) * @sizeOf(i32);
        try check.expect(!same(try windowsOf(a, &mv, prompt, true), lone), "ernie5_5-memory: windows at another stream's positions read the same ({s})", .{@tagName(set.merge)});
    }
    check.pass("ernie5_5-memory: two streams' windows verified together match a call each, add and share; other positions do not", .{});
}
