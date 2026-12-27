//! `glm-kv4-rows`' TFQ v6 part: stored rows, and attention over them against bf16 rows of what they read back.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm_cuda");
const check = @import("check.zig");
const mla = cuda.mla;

extern "c" fn tf_kvt_host_rope(x: [*]const f32, codes: [*]u8, scale: *f32, back: [*]u16) void; // kv_fp4_host.cpp

const W = glm.kv4.width;
const row_bytes = glm.kv4.row_bytes;
const keys = 1536;
const heads = 22;
const queries = 3;
const nch = keys / 512;
const reach = glm.kvt_ranks.reach;
const scale: f32 = 1.0 / 16.0;

fn bf(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
fn wide(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

const Rig = struct {
    gpu: check.Gpu,
    a: std.mem.Allocator,
    s: cuda.Stream,
    bufs: std.ArrayList(cuda.DeviceBuffer) = .empty,

    fn alloc(r: *Rig, bytes: usize) !u64 {
        try r.bufs.ensureUnusedCapacity(r.a, 1);
        const b = try cuda.DeviceBuffer.alloc(r.gpu.d, bytes);
        r.bufs.appendAssumeCapacity(b);
        return b.ptr;
    }
    fn up(r: *Rig, v: anytype) !u64 {
        const bytes = std.mem.sliceAsBytes(v);
        const p = try r.alloc(bytes.len);
        try r.bufs.items[r.bufs.items.len - 1].upload(0, bytes);
        return p;
    }
    fn down(r: *Rig, comptime T: type, p: u64, n: usize) ![]T {
        const out = try r.a.alloc(T, n);
        try r.s.synchronize();
        try cuda.memory.download(r.gpu.d, p, std.mem.sliceAsBytes(out));
        return out;
    }
};

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var k = try glm.kv4.Kernels.load(gpu.d);
    defer k.unload();
    k.turbo = try glm.kvt.Kernels.load(gpu.d, glm.kvt.stored_rate);
    const tq = &k.turbo.?;
    var m = try mla.Mla.load(gpu.d);
    defer m.unload();
    var r: Rig = .{ .gpu = gpu, .a = a, .s = s };
    defer for (r.bufs.items) |*b| b.free();
    defer s.synchronize() catch {};
    var prng = std.Random.DefaultPrng.init(0x4b5654);
    const rng = prng.random();

    const x = try a.alloc(u16, keys * W);
    for (0..keys) |i| {
        const size = std.math.pow(f32, 2, @floatFromInt(rng.intRangeAtMost(i8, -8, 0)));
        for (x[i * W ..][0..W]) |*h| h.* = if (i == 9) 0 else bf(rng.floatNorm(f32) * size); // a zero row
    }
    const lat = try r.up(x);

    // the rows whole; and as the ranks do, a third each from a ring, woven together
    const stored = try r.alloc(keys * row_bytes);
    try tq.store(s, .{ .src = lat, .ring = keys, .first = 0, .step = 1, .each = keys }, 1, stored, 0, 0);
    const world = 3;
    const each = keys / world;
    const sent = try r.alloc(keys * row_bytes);
    const woven = try r.alloc(keys * row_bytes);
    const turned = 500; // the ring starts here
    const ring = try a.alloc(u16, x.len);
    @memcpy(ring[turned * W ..], x[0 .. x.len - turned * W]);
    @memcpy(ring[0 .. turned * W], x[x.len - turned * W ..]);
    const caches = [_]u64{ try r.alloc((each + 7) * row_bytes), try r.alloc((each + 7) * row_bytes) }; // two sets of the third rank's, seven rows in
    const both = try r.up(try std.mem.concat(a, u16, &.{ ring, ring }));
    for (0..world) |q| try tq.store(s, .{ .src = both, .ring = keys, .first = turned + q, .step = world, .each = each }, 1, sent + q * each * row_bytes, 0, 0);
    try glm.kv_ranks.launch(tq.weave_fn, s, keys, 64, .{ sent, woven, glm.kv_ranks.cint(each), glm.kv_ranks.cint(world) });
    try tq.store(s, .{ .src = both, .ring = keys, .first = turned + 2, .step = world, .each = each }, 2, 0, try r.up(&caches), 7);
    const bytes = try r.down(u8, stored, keys * row_bytes);
    try check.sameBytes("glm-kv4-rows: TFQ v6 rows stored by three ranks versus by one", try r.down(u8, woven, keys * row_bytes), bytes);
    for (caches) |c| try check.sameBytes("glm-kv4-rows: a layer's TFQ v6 rows in its own cache", (try r.down(u8, c + 7 * row_bytes, each * row_bytes)), try r.down(u8, sent + 2 * each * row_bytes, each * row_bytes));

    // what they read back, as bf16 rows, the roped columns' codes, scales and values the host's
    const back = try r.up(x);
    try tq.readBack(s, back, W, keys);
    const read = try r.down(u16, back, x.len);
    for (0..keys) |i| {
        var key: [64]f32 = undefined;
        for (&key, x[i * W + 512 ..][0..64]) |*f, h| f.* = wide(h);
        var codes: [64]u8 = undefined;
        var own: f32 = undefined;
        var values: [64]u16 = undefined;
        tf_kvt_host_rope(&key, &codes, &own, &values);
        const row = bytes[i * row_bytes ..][0..row_bytes];
        try check.expect(std.mem.eql(u8, row[288..352], &codes) and std.mem.eql(u8, row[356..], std.mem.asBytes(&own)) and std.mem.eql(u16, read[i * W + 512 ..][0..64], &values), "glm-kv4-rows: row {d}'s roped key is not the host's int8 one", .{i});
    }
    var err: f64 = 0;
    var all: f64 = 0;
    for (0..keys) |i| for (x[i * W ..][0..mla.latent_width], read[i * W ..][0..mla.latent_width]) |u, v| {
        all += @as(f64, wide(u)) * wide(u);
        err += (@as(f64, wide(u)) - wide(v)) * (@as(f64, wide(u)) - wide(v));
    };
    const db = 10 * std.math.log10(all / err);
    try check.expect(db > 25.7 and db < 26.0, "glm-kv4-rows: stored TFQ v6 rows lie {d:.2} dB from theirs", .{db});

    // attention: every key to a row's own position, then lists; then the newest alone
    const q = try a.alloc(u16, queries * heads * W);
    for (q) |*h| h.* = bf(rng.floatNorm(f32));
    const qa = try r.up(q);
    const pos = try r.up(&[_]i32{keys - queries - 70});
    const picked = 1024;
    const list = try a.alloc(i32, queries * picked);
    for (0..queries) |i| {
        var order: [keys]i32 = undefined;
        for (&order, 0..) |*o, j| o.* = @intCast(j);
        rng.shuffle(i32, &order);
        std.mem.sortUnstable(i32, order[0..picked], {}, std.sort.asc(i32));
        @memcpy(list[i * picked ..][0..picked], order[0..picked]);
    }
    const tokens = try r.up(list);
    const counts = [_]i32{ picked, 700, 0 };
    const counted = try r.up(&counts);
    const n = nch * queries * heads;
    const at = try r.alloc(n * 514 * 4);
    const p: mla.Partials = .{ .po = at, .pm = at + n * 512 * 4, .pl = at + n * 513 * 4 };
    const near = try a.alloc(i32, queries * reach);
    for (near) |*o| o.* = rng.intRangeLessThan(i32, 0, keys);
    const near_on: mla.On = .{ .tokens = try r.up(near), .counts = try r.up(&[_]i32{ reach, 33, 1 }), .w = reach, .sparse = true };
    const lists: mla.On = .{ .tokens = tokens, .counts = counted, .w = picked, .sparse = true };
    var side: [3][2][]u8 = undefined;
    for (0..3) |what| for (0..2) |bf16| {
        try gpu.d.check(gpu.d.api.cuMemsetD8Async(at, 0xff, n * 514 * 4, s.handle), "cuMemsetD8Async");
        switch (what) {
            0, 1 => {
                const on: mla.On = if (what == 1) lists else .{};
                if (bf16 == 1) try m.chunksOn(s, qa, back, pos, on, p, queries, heads, nch, scale) else try k.turboChunks(s, qa, stored, pos, on, p, queries, heads, nch, scale);
            },
            else => if (bf16 == 1) try m.chunksOn(s, qa, back, 0, near_on, p, queries, heads, 1, scale) else try k.nearChunk(s, qa, back, near_on, p, queries, heads, scale),
        }
        side[what][bf16] = try r.down(u8, at, n * 514 * 4);
    };
    for (side, [_][]const u8{ "every key", "lists", "64 bf16 keys at most" }) |x2, what| {
        try check.expect(std.mem.eql(u8, x2[0], x2[1]), "glm-kv4-rows: attention over TFQ v6 rows ({s}) is not the bf16 one over what they read back", .{what});
    }
    for ([_]usize{ 11, 300 }) |byte| { // controls: one word, then one roped code, of every row
        const other = try a.dupe(u8, bytes);
        for (0..keys) |i| other[i * row_bytes + byte] ^= 4;
        try k.turboChunks(s, qa, try r.up(other), pos, lists, p, queries, heads, nch, scale);
        try check.expect(!std.mem.eql(u8, try r.down(u8, at, n * 514 * 4), side[1][1]), "glm-kv4-rows: a changed byte {d} passes unseen", .{byte});
    }

    // a list's keys apart at `reach`, and a dense row's
    const row0 = 900;
    const here = try r.up(&[_]i32{row0});
    const out = try r.alloc(queries * (2 + reach) * 4);
    for ([_]c_int{ 0, 96 }) |rows_in_ring| for ([_]u64{ counted, 0 }) |c| {
        const base = 800;
        try glm.kv_ranks.launch(tq.split_fn, s, queries, 64, .{ tokens, c, here, @as(c_int, picked), @as(c_int, reach), rows_in_ring, @as(c_int, base), out, out + queries * 8, out + queries * 4 });
        const got = try r.down(i32, out, queries * (2 + reach));
        for (0..queries) |i| {
            const own: i32 = row0 + @as(i32, @intCast(i));
            var far: usize = 0;
            var some: usize = 0;
            const seen: usize = if (c == 0) row0 + i + 1 else @intCast(counts[i]);
            for (0..seen) |j| {
                const key: i32 = if (c == 0) @intCast(j) else list[i * picked + j];
                if (key <= own - reach) {
                    far += 1;
                } else if (some < reach) {
                    try check.expect(got[queries * 2 + i * reach + some] == if (rows_in_ring > 0) @mod(key, rows_in_ring) else key - base, "glm-kv4-rows: key {d} of row {d} is not where its bf16 row lies", .{ key, i });
                    some += 1;
                }
            }
            try check.expect(got[queries + i] == some and (c == 0 or got[i] == far), "glm-kv4-rows: row {d} splits {d} and {d}, not {d} and {d}", .{ i, got[i], got[queries + i], far, some });
        }
    };
    check.pass("glm-kv4-rows: TFQ v6 rows of 4.5 bits, {d} of them {d:.2} dB away, stored by three ranks as by one; their roped keys the host's int8 ones; attention over them equals bf16's over what they read back; a changed word and a changed key are seen", .{ keys, db });
}
