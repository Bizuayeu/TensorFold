//! TF_GLM_KV4=tfq4.5: latent rows as TFQ v6 ones over the ranks, the newest `reach` a row sees in bf16, all turned.
const std = @import("std");
const cuda = @import("cuda");
const dsa_block = @import("cuda_dsa_block.zig");
const fw = @import("cuda_forward.zig");
const key_ranks = @import("cuda_key_ranks.zig");
const kv_ranks = @import("cuda_kv_ranks.zig");
const latent = @import("cuda_latent.zig");
const prof = @import("cuda_prof.zig");
const Config = @import("config.zig").Config;

/// Keys a row reads in bf16, itself the last: by distance alone, so no window's cut or draft changes what it reads.
pub const reach = 64;
/// Positions a layer's ring of bf16 rows holds: those the next window reads, and a window.
const ring_rows = reach + fw.window_rows;
const row_bytes = latent.roped_row * 2;
const stored_bytes = @import("config.zig").kv4_row_bytes;
/// Rows one attention takes: its partials fit the room of the calls this one stands for (state.partialRows).
const prompt_rows = 512;
const window_part = 16;
const near_tiles_keys = 64; // tf_glm_kvt_near_r16's

const cint = kv_ranks.cint;
const launch = kv_ranks.launch;

/// A Buffers' part, in kv_ranks.Room.
pub const Room = struct {
    buf: cuda.DeviceBuffer,
    ring: cuda.DeviceBuffer, // bf16 [layers][ring_rows][row], position p at p % ring_rows: the prompt buffers' own, lent to a decode's
    far: u64, // i32 [rows]
    near: u64, // i32 [rows][reach]
    near_counts: u64, // i32 [rows]
    sent: u64 = 0, // a prompt's: the ranks' stored rows [world][a share][stored_bytes]
    stage: u64 = 0, // a prompt's: bf16 [1 + looped layers][reach + rows][row], the rows before the chunk and its own
    caches: ?cuda.HostBuffer = null, // a decode's: u64 [layers], where each layer's stored rows lie
    prefill: bool,

    pub fn init(d: *const cuda.Driver, c: *const Config, rows: usize, prefill: bool, world: usize) !?Room {
        if (!c.kvt) return null;
        const lists = std.mem.alignForward(usize, rows * (2 + reach) * 4, 256);
        const shares = if (prefill) std.mem.alignForward(usize, world * shareRows(rows, world) * stored_bytes, 256) else 0;
        const stage = if (prefill) (1 + @as(usize, c.loop.body)) * (reach + rows) * row_bytes else 0;
        var buf = try cuda.DeviceBuffer.alloc(d, lists + shares + stage);
        errdefer buf.free();
        var ring: cuda.DeviceBuffer = if (prefill) try .alloc(d, @as(usize, c.layers) * ring_rows * row_bytes) else .{ .d = d, .ptr = 0, .len = 0, .borrowed = true };
        errdefer ring.free();
        var caches: ?cuda.HostBuffer = null;
        if (!prefill) {
            caches = try cuda.HostBuffer.allocMapped(d, @as(usize, c.layers) * 8);
            @memset(caches.?.slice(u64), 0);
        }
        return .{ .buf = buf, .ring = ring, .far = buf.ptr, .near_counts = buf.ptr + rows * 4, .near = buf.ptr + rows * 8, .sent = buf.ptr + lists, .stage = buf.ptr + lists + shares, .caches = caches, .prefill = prefill };
    }

    pub fn lend(from: *const Room, to: *Room) void {
        to.ring = .{ .d = from.ring.d, .ptr = from.ring.ptr, .len = from.ring.len, .borrowed = true };
    }

    pub fn free(r: *Room) void {
        if (r.caches) |*x| x.free();
        r.ring.free();
        r.buf.free();
    }
};

/// Rows of a chunk of `rows` a rank has room for: the most any stores, whole 16 bytes of them.
fn shareRows(rows: usize, world: usize) usize {
    return std.mem.alignForward(usize, (rows + world - 1) / world, 2);
}

/// Positions [at, at + n) as the ring's runs: its rows from `row` on, `len` of them.
fn ringRuns(at: usize, n: usize) [2]struct { row: usize, len: usize } {
    const row = at % ring_rows;
    const len = @min(n, ring_rows - row);
    return .{ .{ .row = row, .len = len }, .{ .row = 0, .len = n - len } };
}

fn copy(stream: cuda.Stream, to: u64, from: u64, bytes: usize) !void {
    if (bytes > 0) try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(to, from, bytes, stream.handle), "cuMemcpyDtoDAsync");
}

fn ringOf(u: *const kv_ranks.Use, room: *const Room) u64 {
    return room.ring.ptr + u.layer * ring_rows * row_bytes;
}
fn stageOf(u: *const kv_ranks.Use, room: *const Room) u64 {
    return room.stage + u.slot * (reach + u.room.rows) * row_bytes;
}

/// The window's latent rows, turned already (s.lat): into the ring, and a prompt chunk's into the cache as stored.
pub fn write(u: *const kv_ranks.Use, set: @import("cuda_glue.zig").Set, stream: cuda.Stream, l: dsa_block.Layer, c: dsa_block.Caches, s: dsa_block.Scratch, pos: u64, rows: usize) !void {
    const room = if (u.room.turbo) |*x| x else return error.KvRanksOneStream;
    if (!l.turned or l.row() != latent.roped_row or room.ring.len == 0 or rows > u.room.rows) return error.BadWindow;
    try dsa_block.ropeKeys(set, stream, l, s, pos, rows);
    const ring = ringOf(u, room);
    var kept: usize = rows; // into the ring: the newest
    if (room.prefill) {
        const stage = stageOf(u, room);
        const back: usize = @min(reach, u.at); // its own type would be as narrow as reach
        var to = stage + (reach - back) * row_bytes;
        for (ringRuns(u.at - back, back)) |x| {
            try copy(stream, to, ring + x.row * row_bytes, x.len * row_bytes);
            to += x.len * row_bytes;
        }
        try copy(stream, to, s.lat, rows * row_bytes);
        const kvt = try kernels(set);
        const each = shareRows(rows, u.world);
        const src: cuda_kvt.Rows = .{ .src = stage, .ring = reach + rows, .first = 0, .step = u.world, .each = 0 };
        switch (u.from) {
            .nccl => {
                try storeShare(kvt, stream, src, room.sent, rows, each, u.rank, u.world);
                try u.exchange(stream, room.sent, each * stored_bytes);
            },
            .local => for (0..u.world) |r| try storeShare(kvt, stream, src, room.sent, rows, each, r, u.world),
        }
        try launch(kvt.weave_fn, stream, rows, 64, .{ room.sent, u.win, cint(each), cint(u.world) });
        try launch(u.k.store, stream, rows, 64, .{ u.win, c.lc, pos, cint(u.row / 4), cint(u.rank), cint(u.world), cint(kv_ranks.head) });
        kept = @min(rows, ring_rows);
    }
    var from = s.lat + (rows - kept) * row_bytes;
    for (ringRuns(u.at + rows - kept, kept)) |x| {
        try copy(stream, ring + x.row * row_bytes, from, x.len * row_bytes);
        from += x.len * row_bytes;
    }
}

const cuda_kvt = @import("cuda_kvt.zig");

fn kernels(set: @import("cuda_glue.zig").Set) !*const cuda_kvt.Kernels {
    const kv4 = set.kv4 orelse return error.NoKv4Kernels;
    return if (kv4.turbo) |*x| x else error.NoKv4Kernels;
}

/// Rank `r`'s rows of a chunk (r, r + world, ..) stored into its place in `sent`.
fn storeShare(kvt: *const cuda_kvt.Kernels, stream: cuda.Stream, stage: cuda_kvt.Rows, sent: u64, rows: usize, each: usize, r: usize, world: usize) !void {
    if (r >= rows) return;
    var x = stage;
    x.first = reach + r;
    x.each = (rows - r + world - 1) / world;
    try kvt.store(stream, x, 1, sent + r * each * stored_bytes, 0, 0);
}

/// A run of a window's rows this rank stores: from position `at`, `step` apart, `n`, in its cache from `row` on.
const Own = struct { at: usize, step: usize, n: usize, row: usize };
fn ownRuns(at: usize, rows: usize, rank: usize, world: usize) [2]Own {
    const end = at + rows;
    const first = @max(at, kv_ranks.head);
    const p = first + (rank + world - (first - kv_ranks.head) % world) % world;
    return .{
        .{ .at = at, .step = 1, .n = @min(end, kv_ranks.head) -| at, .row = at },
        .{ .at = p, .step = world, .n = if (p < end) (end - 1 - p) / world + 1 else 0, .row = kv_ranks.head + (p - kv_ranks.head) / world },
    };
}

/// A decode window's rows of every layer from the rings into this rank's caches, after its last layer.
pub fn finish(f: *const fw.Forward, r: fw.Rank, rows: usize) !void {
    const c = &r.w.config;
    if (!c.kvt or r.b.prefill) return;
    const room = if (r.b.kv_ranks) |*x| (if (x.turbo) |*y| y else return error.KvRanksOneStream) else return error.KvRanksOneStream;
    const layers = @min(c.layers, r.w.layers.len);
    const table = room.caches.?.slice(u64);
    for (table[0..layers], r.st.caches[0..layers]) |*at, x| if (at.* != x.lc) {
        try f.stream.synchronize(); // an earlier window's launches read it
        for (table[0..layers], r.st.caches[0..layers]) |*to, y| to.* = y.lc;
        break;
    };
    const kvt = try kernels(f.set());
    for (ownRuns(r.st.pos, rows, r.w.share.rank, r.w.share.world)) |x| if (x.n > 0)
        try kvt.store(f.stream, .{ .src = room.ring.ptr, .ring = ring_rows, .first = x.at, .step = x.step, .each = x.n }, layers, 0, try room.caches.?.device(), x.row);
}

/// GLM-5.4's second cycle's own newest keys: bf16 at `lc`, lists i32 [rows][w] with their counts.
pub const Own2 = struct { lc: u64, tokens: u64, counts: u64, w: usize };

/// dsa_block.attend's attention once the rows are written and the queries roped: `v` at the window's first row.
pub fn attend(u: *const kv_ranks.Use, k: dsa_block.Kernels, stream: cuda.Stream, l: dsa_block.Layer, c: dsa_block.Caches, v: dsa_block.Scratch, rows: usize, pos: u64, host_pos: usize) !void {
    const room = if (u.room.turbo) |*x| x else return error.KvRanksOneStream;
    const kv4 = k.set.kv4 orelse return error.NoKv4Kernels;
    const dense = dsa_block.denseRows(l, host_pos, rows);
    const stamp = prof.span(k.prof, stream, .mla);
    var r0: usize = 0;
    while (r0 < dense) : (r0 += part(room)) { // every key a row sees, none of them listed
        const n = @min(part(room), dense - r0);
        const nch = latent.chunksFor(host_pos + r0 + n);
        try key_ranks.shifted(k, stream, pos, @as(i64, @intCast(r0)) - reach, v.at);
        const p = partials(l, v, n);
        try kv4.turboChunks(stream, qaOf(l, v, r0), c.lc, v.at, .{}, p.tiles(0), n, l.heads, nch, l.scale());
        try key_ranks.shifted(k, stream, pos, @intCast(r0), v.at);
        try split(u, room, try kernels(k.set), stream, 0, 0, 0, v.at, n);
        try nearest(u, room, kv4, stream, qaOf(l, v, r0), p.tiles(nch), 0, n, l);
        try latent.merge(k.set, stream, p.at(0), olOf(l, v, r0), v.dummy, n, l.heads, l.row(), nch + 1, false);
    }
    stamp.end();
    if (!dsa_block.sparseRows(l, host_pos, rows)) return;
    if (l.index.own) try key_ranks.select(u, k, stream, l, c, v, pos, host_pos, rows);
    dsa_block.windowMark(k, stream, .pick);
    try listed(u, k, stream, l, c.lc, v, v.tokens, v.counts, l.index.geom.width(), rows, pos, l.index.own, null);
}

/// Attention over ascending lists of positions (i32 [rows][w]; an empty row is left alone), and over `own`.
pub fn listed(u: *const kv_ranks.Use, k: dsa_block.Kernels, stream: cuda.Stream, l: dsa_block.Layer, lc: u64, v: dsa_block.Scratch, tokens: u64, counts: u64, w: usize, rows: usize, pos: u64, fresh: bool, own: ?Own2) !void {
    const room = if (u.room.turbo) |*x| x else return error.KvRanksOneStream;
    const kv4 = k.set.kv4 orelse return error.NoKv4Kernels;
    var stamp = prof.span(k.prof, stream, .mla);
    try split(u, room, try kernels(k.set), stream, tokens, counts, w, pos, rows);
    stamp.end();
    stamp = prof.span(k.prof, stream, .all_gather);
    try u.gather(stream, lc, tokens, room.far, rows, w, fresh);
    stamp.end();
    dsa_block.windowMark(k, stream, .fetch);
    stamp = prof.span(k.prof, stream, .mla);
    defer stamp.end();
    const nch = latent.chunksFor(w);
    var r0: usize = 0;
    while (r0 < rows) : (r0 += part(room)) {
        const n = @min(part(room), rows - r0);
        const p = partials(l, v, n);
        const qa = qaOf(l, v, r0);
        try kv4.turboChunks(stream, qa, lc, 0, .{ .tokens = u.room.mapped + r0 * w * 4, .counts = room.far + r0 * 4, .w = w, .sparse = true }, p.tiles(0), n, l.heads, nch, l.scale());
        try nearest(u, room, kv4, stream, qa, p.tiles(nch), r0, n, l);
        if (own) |x| try latent.chunks(k.set, stream, qa, x.lc, 0, .{}, 0, x.tokens + r0 * x.w * 4, x.counts + r0 * 4, p.at(nch + 1), n, l.heads, l.row(), 1, x.w, l.scale(), latent.heads_tile, true);
        try latent.merge(k.set, stream, p.at(0), olOf(l, v, r0), counts + r0 * 4, n, l.heads, l.row(), nch + 1 + @intFromBool(own != null), true);
    }
}

fn part(room: *const Room) usize {
    return if (room.prefill) prompt_rows else window_part;
}
fn qaOf(l: dsa_block.Layer, v: dsa_block.Scratch, r0: usize) u64 {
    return v.qa + r0 * l.heads * l.row() * 2;
}
fn olOf(l: dsa_block.Layer, v: dsa_block.Scratch, r0: usize) u64 {
    return v.ol + r0 * l.heads * l.lw * 2;
}

/// A call's partials, by chunk; `tiles`, as cuda.mla's launches name them.
const Parts = struct {
    p: latent.Partials,
    each: usize, // a chunk's rows times heads
    lw: usize,

    fn at(x: Parts, chunk: usize) latent.Partials {
        const by = chunk * x.each * 4;
        return .{ .po = x.p.po + by * x.lw, .pm = x.p.pm + by, .pl = x.p.pl + by };
    }
    fn tiles(x: Parts, chunk: usize) cuda.mla.Partials {
        const p = x.at(chunk);
        return .{ .po = p.po, .pm = p.pm, .pl = p.pl };
    }
};
fn partials(l: dsa_block.Layer, v: dsa_block.Scratch, n: usize) Parts {
    return .{ .p = v.partials, .each = n * l.heads, .lw = l.lw };
}

/// The rows' keys apart at `reach` (tf_glm_kvt_split); without lists each row sees all before it.
fn split(u: *const kv_ranks.Use, room: *const Room, kvt: *const cuda_kvt.Kernels, stream: cuda.Stream, tokens: u64, counts: u64, w: usize, pos: u64, rows: usize) !void {
    const base = @as(i64, @intCast(u.at)) - reach; // the stage's first row
    try launch(kvt.split_fn, stream, rows, 64, .{ tokens, counts, pos, cint(w), @as(c_int, reach), @as(c_int, if (room.prefill) 0 else ring_rows), std.math.cast(c_int, base) orelse return error.BadWindow, room.far, room.near, room.near_counts });
}

/// The bf16 keys split() named for its rows from r0 on, as one chunk.
fn nearest(u: *const kv_ranks.Use, room: *const Room, kv4: *const @import("cuda_kv4.zig").Kernels, stream: cuda.Stream, qa: u64, p: cuda.mla.Partials, r0: usize, n: usize, l: dsa_block.Layer) !void {
    const keys = if (room.prefill) stageOf(u, room) else ringOf(u, room);
    try kv4.nearChunk(stream, qa, keys, .{ .tokens = room.near + r0 * reach * 4, .counts = room.near_counts + r0 * 4, .w = reach, .sparse = true }, p, n, l.heads, l.scale());
}

const t = std.testing;

test "GLM TFQ rows: a window lies within a row's bf16 reach and the ring, and one chunk's first tiles hold the reach" {
    try t.expect(fw.window_rows <= reach and reach <= near_tiles_keys and ring_rows == 96);
    for ([_]usize{ 0, 1, 63, 64, 95, 96, 100, 5000 }) |at| for ([_]usize{ 0, 1, 32, 64, 96 }) |n| {
        var seen: [ring_rows]bool = @splat(false);
        var p = at;
        for (ringRuns(at, n)) |x| for (x.row..x.row + x.len) |row| {
            try t.expect(row == p % ring_rows and !seen[row]);
            seen[row] = true;
            p += 1;
        };
        try t.expectEqual(at + n, p);
    };
}

test "GLM TFQ rows: the ranks' runs store a window's rows once each past the head, and every rank the head's" {
    for ([_]usize{ 1, 2, 3 }) |world| for ([_]usize{ 0, 5, 2040, 2046, 2048, 2049, 2050, 5003 }) |at| for ([_]usize{ 1, 2, 4, 9, 32 }) |rows| {
        var seen: [32]usize = @splat(0);
        for (0..world) |rank| for (ownRuns(at, rows, rank, world)) |x| for (0..x.n) |i| {
            const p = x.at + i * x.step;
            seen[p - at] += 1;
            try t.expectEqual(x.row + i, if (p < kv_ranks.head) p else kv_ranks.head + (p - kv_ranks.head) / world);
            try t.expect(p < kv_ranks.head or (p - kv_ranks.head) % world == rank);
        };
        for (seen[0..rows], at..) |n, p| try t.expectEqual(if (p < kv_ranks.head) world else 1, n);
    };
    try t.expectEqual(@as(usize, 684), shareRows(2048, 3));
}
