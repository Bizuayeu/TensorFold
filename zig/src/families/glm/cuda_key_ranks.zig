//! TF_GLM_KV_RANKS=1 with TF_GLM_KV4=1: index key p on rank p % world, the picks gathered and picked from again.
const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const dsa_block = @import("cuda_dsa_block.zig");
const index_mod = @import("cuda_index.zig");
const kv_ranks = @import("cuda_kv_ranks.zig");
const prof = @import("cuda_prof.zig");
const sparse = @import("cuda_sparse.zig");
const config = @import("config.zig");

const key_bytes = config.kv4_key_bytes;
const topk = kv_ranks.head;
/// Rows of a prompt chunk picked at once: each takes 32 KiB a rank beside its scores.
const most_rows = 128;

/// Whether the ranks share out the index keys. Bf16 keys are roped where they lie, so a rank's could not lie packed.
pub fn apart(c: *const config.Config) bool {
    return c.kv_ranks and c.kv4;
}

/// Of positions [0, n), how many are rank `rank`'s.
pub fn owned(n: usize, rank: usize, world: usize) usize {
    return (n + world - 1 - rank) / world;
}

/// Keys a rank's cache holds of up to `capacity`, two past them: whole score tiles, and index_topk at least.
pub fn rows(capacity: usize, world: usize) usize {
    return std.mem.alignForward(usize, @max(topk, owned(capacity, 0, world)), 64) + 2;
}

fn atOnce(most: usize, capacity: usize) usize {
    return @min(most, @min(most_rows, sparse.selectRows(capacity, 1)));
}

/// The bytes of a prompt buffer's scores: its rows at once over a rank's keys, or one over the MTP layer's, whole.
pub fn scoreBytes(most: usize, capacity: usize, world: usize) usize {
    return 4 * @max(capacity, atOnce(most, capacity) * rows(capacity, world));
}

/// A Buffers' part: the window's keys as stored, and the ranks' picks before and after they are joined.
pub const Room = struct {
    buf: cuda.DeviceBuffer,
    win: u64, // [rows][key_bytes] and 16 bytes to start them on
    sent: u64, // (position, score) [world][at_once][topk]
    scores: u64, // fp32 [at_once][world topk]
    names: u64, // i32 [at_once][world topk]
    at_once: usize,

    pub fn init(d: *const cuda.Driver, c: *const config.Config, most: usize, capacity: usize, world: usize) !?Room {
        if (!apart(c)) return null;
        const n = atOnce(most, capacity);
        const joined = n * world * topk * 4;
        const win = std.mem.alignForward(usize, most * key_bytes + 16, 256);
        const buf = try cuda.DeviceBuffer.alloc(d, win + 4 * joined);
        return .{ .buf = buf, .win = buf.ptr, .sent = buf.ptr + win, .scores = buf.ptr + win + 2 * joined, .names = buf.ptr + win + 3 * joined, .at_once = n };
    }
};

/// sparse.indexUpdate, the window's keys into every cache of `u.pk` as its rank's own.
pub fn write(u: *const kv_ranks.Use, k: dsa_block.Kernels, stream: cuda.Stream, l: dsa_block.Layer, c: dsa_block.Caches, s: dsa_block.Scratch, pos: u64, n: usize) !void {
    const ix = l.index;
    const room = u.room.keys orelse return error.KvRanksOneStream;
    if (n > u.room.rows) return error.BadWindow;
    const before = u.at * key_bytes;
    const win = room.win + before % 16; // so that position 0's would lie on 16 bytes, as writeKeys takes a cache
    try sparse.indexUpdate(k.set, stream, s.ikr, ix.d + ix.heads, s.igr, ix.ln_w, ix.ln_b, ix.ape, c.ik, c.ig, win -% before, .{ .kv4 = true }, pos, n, ix.geom);
    for (u.pk[0..u.world], 0..) |pk, rank| if (pk != 0)
        try kv_ranks.launch(u.k.store, stream, n, 64, .{ win, pk, pos, kv_ranks.cint(key_bytes / 4), kv_ranks.cint(rank), kv_ranks.cint(u.world), kv_ranks.cint(0) });
}

/// `pos` + `by` on the device at `to`.
pub fn shifted(k: dsa_block.Kernels, stream: cuda.Stream, pos: u64, by: i64, to: u64) !void {
    var a: cuda.Args = .{};
    inline for (.{ pos, @as(c_int, @intCast(by)), to }) |v| a.add(v);
    try cuda_pdl.launch(try k.ops.function("tf_glm_add_i32"), .{ .grid = .{}, .block = .{ .x = 32 } }, stream, &a);
}

/// sparse.selectTokensProfile over keys the ranks share out: the same lists.
pub fn select(u: *const kv_ranks.Use, k: dsa_block.Kernels, stream: cuda.Stream, l: dsa_block.Layer, c: dsa_block.Caches, v: dsa_block.Scratch, pos: u64, host_pos: usize, n_rows: usize) !void {
    const ix = l.index;
    const room = u.room.keys orelse return error.KvRanksOneStream;
    const kv4 = k.set.kv4 orelse return error.NoKv4Kernels;
    var g = ix.geom;
    if (g.pool != 1 or g.topk != topk or ix.d != 128 or ix.heads > 32) return error.IndexShape;
    var stamp = prof.span(k.prof, stream, .index_score);
    try kv4.turnQueries(stream, v.qi, pos, n_rows, ix.heads, g.rope, g.inv);
    stamp.end();
    g.rope = 0;
    g.inv = 0;
    const cap = c.pk_rows - 2;
    const all = u.world * topk;
    const cint = kv_ranks.cint;
    const at = v.select.at;
    var a: usize = 0;
    while (a < n_rows) : (a += room.at_once) {
        const n = @min(room.at_once, n_rows - a);
        const picks = v.select.pools + a * topk * 8;
        for (u.pk[0..u.world], 0..) |pk, rank| if (pk != 0) {
            // the kernels count a key more a row: what a row does not see of them is hidden after the scores
            const seen = owned(host_pos + a + 1, rank, u.world);
            const np = @min(cap, @max(topk, std.math.ceilPowerOfTwoAssert(usize, seen + n)));
            const nb = (@min(np, @max(topk, seen + n - 1)) + 63) / 64;
            const quick = if (k.set.index) |x| if (x.takes(n_rows, np, pk, 0)) x else null else null;
            try shifted(k, stream, pos, @as(i64, @intCast(seen)) - 1 - @as(i64, @intCast(host_pos)), at);
            const scale: f32 = @floatCast(std.math.pow(f64, @floatFromInt(ix.d), -0.5));
            const tiles = if (quick != null) index_mod.score_tiles else @max(index_mod.decodeLoop(n, nb), @min(4, nb / 48));
            stamp = prof.span(k.prof, stream, .index_score);
            try kv4.scores(stream, v.qi + a * ix.heads * ix.d * 2, v.ikr + (a * (ix.d + ix.heads) + ix.d) * 2, ix.d + ix.heads, pk, v.select.scores, at, n, np, nb, scale, sparse.headScale(ix.heads), ix.heads, 0, 0, tiles);
            try kv_ranks.launch(u.k.hide, stream, n, 32, .{ v.select.scores, pos, cint(a), @as(i64, @intCast(np)), cint(rank), cint(u.world) });
            stamp.end();
            stamp = prof.span(k.prof, stream, .index_select);
            try sparse.best(k.set, stream, quick, v.select.scores, picks, np, at, seen, n, v.select, g);
            try kv_ranks.launch(u.k.send, stream, n, 256, .{ v.select.scores, picks, room.sent + rank * n * topk * 8, @as(i64, @intCast(np)), cint(topk), cint(rank), cint(u.world) });
            stamp.end();
        };
        stamp = prof.span(k.prof, stream, .token_gather);
        switch (u.from) {
            .nccl => try u.exchange(stream, room.sent, n * topk * 8),
            .local => {},
        }
        stamp.end();
        stamp = prof.span(k.prof, stream, .index_select);
        try kv_ranks.launch(u.k.join, stream, 8 * n, 256, .{ room.sent, room.scores, room.names, cint(n), cint(topk), cint(u.world) });
        try shifted(k, stream, pos, @as(i64, @intCast(all)) - @as(i64, @intCast(host_pos)), at); // every row sees all of them
        const quick = if (k.set.index) |x| if (x.takes(n_rows, all, room.scores, 0)) x else null else null;
        try sparse.best(k.set, stream, quick, room.scores, picks, all, at, all, n, v.select, g);
        try kv_ranks.launch(u.k.name, stream, n, 256, .{ picks, room.names, cint(topk), cint(all) });
        stamp.end();
    }
    stamp = prof.span(k.prof, stream, .index_select);
    defer stamp.end();
    try sparse.tokenLists(k.ops, stream, v.select.pools, pos, .{}, n_rows, g, v.tokens, v.counts);
}

const t = std.testing;

/// sparse.best on the host: the `keep` highest of `scores`, ties to the lower place, ascending.
fn picksOf(a: std.mem.Allocator, scores: []const f32, keep: usize) ![]usize {
    const order = try a.alloc(usize, scores.len);
    for (order, 0..) |*o, i| o.* = i;
    std.mem.sortUnstable(usize, order, scores, struct {
        fn before(s: []const f32, x: usize, y: usize) bool {
            return s[x] > s[y] or (s[x] == s[y] and x < y);
        }
    }.before);
    std.mem.sortUnstable(usize, order[0..keep], {}, std.sort.asc(usize));
    return order[0..keep];
}

test "GLM KV thirds: picks from each rank's keys, picked from again in order of position, are the whole's, ties and all" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var rng = std.Random.DefaultPrng.init(54);
    const keep = 16;
    for ([_]usize{ 1, 2, 3 }) |world| for (0..200) |_| {
        const n = keep + 1 + rng.random().uintLessThan(usize, 100);
        const whole = try a.alloc(f32, n);
        for (whole) |*x| x.* = @floatFromInt(rng.random().uintLessThan(u8, 5)); // few scores: most picks turn on a tie
        const joined = try a.alloc(?f32, n + 3 * keep); // by position: a rank with fewer keys than it keeps sends hidden ones past the last
        @memset(joined, null);
        for (0..world) |rank| {
            const own = try a.alloc(f32, @max(keep, owned(n, rank, world)));
            for (own, 0..) |*x, i| x.* = if (i * world + rank < n) whole[i * world + rank] else -std.math.inf(f32);
            for (try picksOf(a, own, keep)) |i| if (i * world + rank < joined.len) {
                joined[i * world + rank] = own[i];
            };
        }
        var scores: std.ArrayList(f32) = .empty;
        var names: std.ArrayList(usize) = .empty;
        for (joined, 0..) |x, p| if (x) |s| {
            try scores.append(a, s);
            try names.append(a, p);
        };
        const got = try picksOf(a, scores.items, keep);
        for (got, try picksOf(a, whole, keep)) |i, p| try t.expectEqual(p, names.items[i]);
    };
}

test "GLM KV thirds: a rank's keys are whole score tiles, every third position's packed, and its scores a third of the whole's" {
    try t.expectEqual(@as(usize, 2050), rows(4096, 3)); // index_topk at least
    try t.expectEqual(@as(usize, 2754), rows(8256, 3));
    try t.expectEqual(@as(usize, 349568 + 2), rows(1 << 20, 3));
    for ([_]usize{ 0, 1, 2, 3, 4, 2049, 1 << 20 }) |n| {
        var sum: usize = 0;
        for (0..3) |rank| {
            sum += owned(n, rank, 3);
            if (n > rank) try t.expect(owned(n, rank, 3) == (n - 1 - rank) / 3 + 1 and owned(n, rank, 3) <= rows(n, 3) - 2);
        }
        try t.expectEqual(n, sum);
    }
    try t.expectEqual(@as(usize, 64 * 349570 * 4), scoreBytes(2048, 1 << 20, 3)); // 85 MiB, 256 whole
    try t.expectEqual(@as(usize, 1 << 22), scoreBytes(1, 1 << 20, 3)); // the MTP layer's one row
    var c: config.Config = .{ .kv_ranks = true };
    try t.expect(!apart(&c));
    c.kv4 = true;
    try t.expect(apart(&c));
}
