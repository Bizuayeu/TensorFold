//! Whole stored mul1 matrices for GLM's non-expert CUDA projections; no trellis concatenation or K slicing.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const projection = @import("cuda_proj.zig");

const Span = @import("cuda_shard.zig").Span;

/// Outputs are stored in whole 128-column blocks: 576 as 640, the last 64 never read.
pub fn stored(n: usize) usize {
    return std.mem.alignForward(usize, n, 128);
}

fn full(n: usize) Span {
    return .{ .lo = 0, .hi = n };
}

/// Upload a complete projection, retaining its stored K-major tile order and its own Hadamard scales.
pub fn single(L: anytype, comptime name: []const u8, args: anytype, k: usize, n: usize) !cuda.exl3.Weight {
    return cut(L, name, args, k, n, full(k), full(n));
}

/// A rank's inputs `ks` and outputs `ns` of a stored K x N projection: whole 128-blocks, so each keeps its rotation.
pub fn cut(L: anytype, comptime name: []const u8, args: anytype, k: usize, n: usize, ks: Span, ns: Span) !cuda.exl3.Weight {
    if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0) return error.Exl3Shape;
    for ([_]Span{ ks, ns }, [_]usize{ k, n }) |s, all| {
        if (s.lo % 128 != 0 or s.hi % 128 != 0 or s.lo >= s.hi or s.hi > all) return error.Exl3Shape;
    }
    const t = try L.get(name ++ ".trellis", args);
    if (t.rank != 3 or t.dtype != .i16 or t.dim(0) != k / 16 or t.dim(1) != n / 16)
        return error.BadTrellis;
    const last = t.dim(2);
    const halves = last / 8;
    if (last % 8 != 0 or halves < 2 or halves > 16 or
        cuda.exl3.variantIndex(@intCast(halves), .mul1, 4) == null) return error.UnsupportedExl3Width;
    const bytes = try std.math.mul(usize, try std.math.mul(usize, k / 16, n / 16), last * 2);
    if (t.bytes.len != bytes) return error.BadTrellis;
    const mark = try L.get(name ++ ".mul1", args);
    if (mark.dtype != .i32 or mark.numel() != 1 or mark.bytes.len != 4 or
        std.mem.readInt(u32, mark.bytes[0..4], .little) != core.exl3_load.markers[1].value)
        return error.BadCodebook;
    inline for (.{ ".mcg", ".3inst" }) |suffix| {
        if (try L.has(name ++ suffix, args)) return error.BadCodebook;
    }
    if (try L.has(name ++ ".bias", args)) return error.BadBias;
    const su = try L.get(name ++ ".suh", args);
    const sv = try L.get(name ++ ".svh", args);
    if (!su.is(.f16, &.{k}) or !sv.is(.f16, &.{n}) or su.bytes.len != k * 2 or sv.bytes.len != n * 2)
        return error.BadScales;
    const tile = last * 2;
    const row = n / 16 * tile;
    if (ns.len() == n) try L.host.appendSlice(L.gpa, t.bytes[ks.lo / 16 * row .. ks.hi / 16 * row]) else for (ks.lo / 16..ks.hi / 16) |kt| {
        try L.host.appendSlice(L.gpa, t.bytes[kt * row + ns.lo / 16 * tile .. kt * row + ns.hi / 16 * tile]);
    }
    const trellis = try L.put(name ++ ".trellis", args);
    try L.host.appendSlice(L.gpa, su.bytes[ks.lo * 2 .. ks.hi * 2]);
    const suh = try L.put(name ++ ".suh", args);
    try L.host.appendSlice(L.gpa, sv.bytes[ns.lo * 2 .. ns.hi * 2]);
    const svh = try L.put(name ++ ".svh", args);
    const strides = cuda.exl3.strides(ks.len(), ns.len(), halves, false);
    const w: cuda.exl3.Weight = .{ .trellis = trellis, .suh = suh, .svh = svh, .k = @intCast(ks.len()), .n = @intCast(ns.len()), .halves = @intCast(halves), .codebook = .mul1, .stride_k = strides.k, .stride_nb = strides.nb };
    if (@hasField(@TypeOf(L.*), "tools")) {
        const r = L.tools.mul1 orelse return error.FormatNotLoaded;
        try r.reserve(L.stream, w);
    }
    return w;
}

/// Two projections with independent rotations; their rounded outputs occupy consecutive columns of each row.
pub fn pair(L: anytype, comptime first: []const u8, comptime second: []const u8, args: anytype, k: usize, n0: usize, n1: usize) !projection.Proj {
    return grouped(L, .{ try single(L, first, args, k, n0), try single(L, second, args, k, stored(n1)) });
}

/// `pair` by one rank's outputs `ns` of each (gate and up).
pub fn pairCut(L: anytype, comptime first: []const u8, comptime second: []const u8, args: anytype, k: usize, n: usize, ns: Span) !projection.Proj {
    return grouped(L, .{ try cut(L, first, args, k, n, full(k), ns), try cut(L, second, args, k, n, full(k), ns) });
}

/// The pair with the scratch its one launch takes.
fn grouped(L: anytype, ws: [2]cuda.exl3.Weight) !projection.Proj {
    if (@hasField(@TypeOf(L.*), "tools")) if (L.tools.mul1) |r| try r.reservePair(L.stream, ws);
    return .{ .exl3_pair = ws };
}

test {
    _ = @import("cuda_mul1_load_test.zig");
}
