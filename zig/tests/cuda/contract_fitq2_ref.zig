//! FITQ 2.0 matrices for the contract: random stored tiles, decoded by core's own reader, as the kernels read them.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

const codes = core.fitq.v2.codes;
const exl3 = cuda.exl3;
pub const fitq = exl3.fitq;
pub const rotate = core.exl3_format.rotate;
pub const root = @sqrt(128.0);

fn codeOf(halves: u32) codes.Code {
    return switch (halves - fitq) {
        4 => .fq2,
        5 => .fq2p5,
        8 => .fq4,
        12 => .fq6,
        else => unreachable,
    };
}

/// A K x N matrix: its words as the kernels read them (`paired`: false plants the stored order), and its values.
pub const Matrix = struct {
    words: []u32 = &.{},
    w: []f64 = &.{}, // [k][n], less the code's centre and before any scale

    pub fn random(a: std.mem.Allocator, rng: std.Random, halves: u32, k: usize, n: usize, paired: bool) !Matrix {
        const per = exl3.tileWords(halves);
        const words = try a.alloc(u32, k / 16 * (n / 16) * per);
        errdefer a.free(words);
        const w = try a.alloc(f64, k * n);
        errdefer a.free(w);
        rng.bytes(std.mem.sliceAsBytes(words));
        if (halves == fitq + 16) { // plain8: output by output, its 16 inputs in order
            const b = std.mem.sliceAsBytes(words);
            for (0..k / 16) |kt| for (0..n) |j| for (0..16) |i| {
                w[(16 * kt + i) * n + j] = @as(f64, @floatFromInt(b[(kt * n + j) * 16 + i])) - 128;
            };
            return .{ .words = words, .w = w };
        }
        const code = codeOf(halves);
        var q: [256]u8 = undefined;
        var stored: [64]u32 = undefined;
        for (0..k / 16) |kt| for (0..n / 16) |nt| {
            const tile = words[(kt * (n / 16) + nt) * per ..][0..per];
            codes.decodeTile(code, std.mem.sliceAsBytes(tile), &q);
            for (0..16) |j| for (0..16) |i| {
                w[(16 * kt + i) * n + 16 * nt + j] = @as(f64, @floatFromInt(q[16 * j + i])) - code.spec().centre32();
            };
            if (!paired) continue;
            @memcpy(stored[0..per], tile);
            exl3.fitq2_tiles.pairWords(halves, tile, stored[0..per]);
        };
        return .{ .words = words, .w = w };
    }

    pub fn deinit(m: *Matrix, a: std.mem.Allocator) void {
        a.free(m.words);
        a.free(m.w);
        m.* = .{};
    }
};

pub fn f16Of(bits: u16) f64 {
    return @as(f16, @bitCast(bits));
}

pub fn bitsOf(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

/// Output scales [n]: 0.5 to 1 in size, each with its output's sign.
pub fn scales(rng: std.Random, out: []f32) void {
    for (out) |*v| v.* = (0.5 + rng.float(f32) / 2) * @as(f32, if (rng.boolean()) -1 else 1);
}

/// Input signs as the fp16 factors a rotation takes.
pub fn signs(rng: std.Random, out: []u16) void {
    for (out) |*v| v.* = if (rng.boolean()) 0xbc00 else 0x3c00;
}

/// FITQ's output step in float64: the scales' sizes, the rotation, then the outputs' signs; `mag` follows the terms.
pub fn finish(row: []f64, mag: ?[]f64, s: []const f32) void {
    for (row, s, 0..) |*o, v, j| {
        o.* *= @abs(v);
        if (mag) |m| m[j] *= @abs(v);
    }
    rotate(row, 1, row.len, 1);
    if (mag) |m| spread(m);
    for (row, s) |*o, v| o.* = if (v < 0) -o.* else o.*;
}

/// Each output of `mag` as the size of the terms its rotation sums: its block's, over sqrt(128).
pub fn spread(mag: []f64) void {
    var at: usize = 0;
    while (at < mag.len) : (at += 128) {
        var sum: f64 = 0;
        for (mag[at..][0..128]) |v| sum += v;
        @memset(mag[at..][0..128], sum / root);
    }
}
