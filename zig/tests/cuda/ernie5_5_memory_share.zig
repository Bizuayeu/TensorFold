//! Synthetic DSA rows for the shared memory path in tf-cuda-test ernie5_5-memory.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const check = @import("check.zig");

const Model = ernie.model.Model;
const lw = cuda.mla.latent_width;
const width = lw + cuda.mla.rope_width;
const n = 2;
const body = 512;
const extra = 513;
const total = body + extra;

fn bf(x: f32) u16 {
    return @intCast(@as(u32, @bitCast(x)) >> 16);
}

const Input = struct {
    b: ernie.forward.DsaBufs,
    wv: u64,
    sinks: u64,
    tok: u64,
    cnt: u64,
    body_cnt: u64,
    all_cnt: u64,
    keys: u64,
    shifted: u64,
    low: u64,
    parts: cuda.mla.Partials,
};

/// The score comes only from a rope column. Changing it leaves every value column unchanged.
fn keys(a: std.mem.Allocator, m: *Model, bias: f32) !u64 {
    const rows = try a.alloc(u16, total * width);
    for (0..total) |i| {
        const row = rows[i * width ..][0..width];
        @memset(row[0..lw], bf(if (i < body) 1 else 3));
        @memset(row[lw..], 0);
        if (i >= body) row[lw] = bf(bias);
    }
    return m.put(std.mem.sliceAsBytes(rows));
}

fn inputs(a: std.mem.Allocator, m: *Model) !Input {
    const c = m.w.config.mla;
    const heads: usize = c.heads;
    const dv: usize = c.value;
    var b = m.db;
    const query = try a.alloc(u16, n * heads * width);
    @memset(query, 0);
    const unit = @sqrt(@as(f32, @floatFromInt(c.nope + c.rope)));
    for (0..n * heads) |h| query[h * width + lw] = bf(unit);
    b.qa = try m.put(std.mem.sliceAsBytes(query));
    b.pos = m.posv;
    const w = try a.alloc(u16, heads * dv * lw);
    @memset(w, 0);
    for (0..heads * dv) |j| w[j * lw + j % dv] = bf(1);
    const sink = try a.alloc(f32, heads);
    for (sink, 0..) |*v, h| v.* = if (h % 2 == 0) 6 else 7;
    const list = ernie.forward.memory_attention.list;
    const ids = try a.alloc(i32, n * list);
    for (ids, 0..) |*v, i| v.* = @intCast(i % list);
    b.tok = try m.put(std.mem.sliceAsBytes(ids));
    const entries = ernie.memory.partialCount(n, heads, list, extra);
    return .{
        .b = b,
        .wv = try m.put(std.mem.sliceAsBytes(w)),
        .sinks = try m.put(std.mem.sliceAsBytes(sink)),
        .tok = b.tok,
        .cnt = try m.put(std.mem.sliceAsBytes(&[_]i32{ extra, extra })),
        .body_cnt = try m.put(std.mem.sliceAsBytes(&[_]i32{ body, body })),
        .all_cnt = try m.put(std.mem.sliceAsBytes(&[_]i32{ total, total })),
        .keys = try keys(a, m, 0),
        .shifted = try keys(a, m, 1),
        .low = try keys(a, m, -64),
        .parts = .{ .po = try m.buf(entries * lw * 4), .pm = try m.buf(entries * 4), .pl = try m.buf(entries * 4) },
    };
}

fn output(a: std.mem.Allocator, m: *Model, x: Input, cache: u64, all: bool, alpha: ?f32) ![]u16 {
    const c = &m.w.config;
    const heads: usize = c.mla.heads;
    var b = x.b;
    b.cache = cache;
    b.cnt = if (all) x.all_cnt else x.body_cnt;
    if (alpha) |weight| b.mem = .{
        .rows = cache + body * width * 2,
        .count = extra,
        .tok = x.tok,
        .cnt = x.cnt,
        .pos = 0,
        .qm = 0,
        .om = 0,
        .alpha = weight,
        .shared = x.parts,
    };
    try ernie.forward.memory_attention.attend(m.kernels(), m.s, c, b, b.q, b.qa, b.parts, b.ol, b.o, x.wv, x.sinks, n, heads);
    try m.s.synchronize();
    const values = try a.alloc(u16, n * heads * c.mla.value);
    const bytes = std.mem.sliceAsBytes(values);
    try (cuda.DeviceBuffer{ .d = m.d, .ptr = b.o, .len = bytes.len, .borrowed = true }).download(0, bytes);
    return values;
}

/// Positive finite bf16 values are ordered by their unsigned representation.
fn close(label: []const u8, got: []const u16, reference: []const u16, ulps: u16) !void {
    for (got, reference, 0..) |g, r, i| {
        if (g == 0 or r == 0 or @max(g, r) >= 0x7f80 or @max(g, r) - @min(g, r) > ulps)
            return check.expect(false, "ernie5_5-memory: {s} column {d}: {x} vs {x}", .{ label, i, g, r });
    }
}

pub fn run(a: std.mem.Allocator, m: *Model) !void {
    const x = try inputs(a, m);
    const plain = try output(a, m, x, x.keys, false, null);
    const joint = try output(a, m, x, x.keys, true, null);
    const biased = try output(a, m, x, x.shifted, true, null);
    try check.expect(plain[0] < joint[0] and joint[0] < biased[0], "ernie5_5-memory: insensitive control", .{});
    try close("share vs joint", try output(a, m, x, x.keys, false, 1), joint, 1);
    try close("below sink", try output(a, m, x, x.low, false, 1), plain, 1);
    // alpha = exp(1) gives a unit score shift exactly representable in the bf16 key.
    try close("log alpha", try output(a, m, x, x.keys, false, @exp(@as(f32, 1))), biased, 1);
    try close("zero alpha", try output(a, m, x, x.keys, false, 0), plain, 0);
    check.pass("ernie5_5-memory: share matches joint keys, low scores, log alpha and zero alpha", .{});
}
