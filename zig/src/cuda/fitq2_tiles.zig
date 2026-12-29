//! FITQ 2.0 tiles and expert width tables as the EXL3 kernels read them (fitq2_lane.cuh), from the stored bytes.
const std = @import("std");
const exl3 = @import("exl3.zig");

const block = 128; // the rotation the kernels undo, and the unit of an expert's share

/// A stored tile's words where `paired` finds them: the ring's two halves word by word, then the fine bits' two halves.
pub fn pairWords(halves: u32, out: []align(1) u32, in: []align(1) const u32) void {
    const ring: usize = if (halves == exl3.fitq + 5) 20 else 16; // 2.5 bits; 2, 4 and 6
    for ([_][2]usize{ .{ 0, ring }, .{ ring, in.len } }) |p| {
        const half = (p[1] - p[0]) / 2;
        for (in[p[0]..][0..half], in[p[0] + half ..][0..half], 0..) |a, b, i| {
            out[p[0] + 2 * i] = a;
            out[p[0] + 2 * i + 1] = b;
        }
    }
}

/// A width's unit (exl3_decode.cuh's fitq_unit): the FP32 its format fixes, and 1 for plain8. Null: no kernel has it.
pub fn unit(halves: u32) ?f32 {
    return switch (halves -% exl3.fitq) {
        4 => 0x1.00806p-3,
        5 => 0x1.0ac2f4p-3,
        8 => 0x1.ec559ep-4,
        12 => 0x1.22cc3p-5,
        16 => 1,
        else => null,
    };
}

/// The kernels' width of a record core reads; refused unless it has that width's unit and the rotations they undo.
pub fn admit(r: anytype) !u32 {
    const plain = r.kind == .plain8;
    if (!plain and r.kind != .@"packed") return error.UnsupportedExl3Width;
    const halves: u32 = exl3.fitq + @as(u32, if (plain) 16 else switch (r.code2 orelse return error.UnsupportedExl3Width) {
        .fq2 => 4,
        .fq2p5 => 5,
        .fq4 => 8,
        .fq6 => 12,
        else => return error.UnsupportedExl3Width,
    });
    if (r.rank != 2 or r.shape[0] % block != 0 or r.shape[1] % block != 0) return error.Exl3Shape;
    if (r.rot_in != block or r.rot_out != @as(usize, if (plain) 1 else block)) return error.UnsupportedFitqRotation;
    if (!plain and r.unit != unit(halves).?) return error.UnsupportedFitqUnit;
    return halves;
}

/// One side of a layer's experts (gate, up or down), as its kernel launches it for all of them.
pub const Side = struct {
    halves: u32,
    blocks: usize, // 128-blocks of the split axis at the layer's width: the stride of its inputs or sums
    across: usize, // 128-blocks of the other axis, which every expert holds whole

    /// An expert's width table entry (blocks_held); refused where its `held` blocks run past its tiles or its inputs.
    pub fn entry(s: Side, ptr: u64, bytes: u64, held: usize) !i32 {
        switch (s.halves -% exl3.fitq) {
            4, 5, 8 => {},
            else => return error.UnsupportedExl3Width, // the grouped kernels' widths (exl3_experts.fitq_halves)
        }
        if (held == 0 or held > s.blocks or s.blocks > std.math.maxInt(i32) >> 8) return error.BadExperts;
        if (ptr == 0 or ptr % 16 != 0) return error.BadExperts; // tiles are read 16 bytes at a time
        const block_bytes = try std.math.mul(u64, s.across, 8 * 8 * 4 * exl3.tileWords(s.halves));
        if (try std.math.mul(u64, held, block_bytes) > bytes) return error.BadExperts;
        return @intCast(s.halves | held << 8);
    }
};

test "FITQ 2.0 experts: the largest share an expert's tiles hold is taken, and one block more is refused" {
    for ([_]u32{ 4, 5, 8 }) |h| {
        const s: Side = .{ .halves = exl3.fitq + h, .blocks = 12, .across = 48 };
        const one: u64 = 128 * 48 * 128 * h / 16; // a 128-block's tiles: its weights at h / 2 bits
        for ([_]usize{ 1, 5, 12 }) |held| {
            try std.testing.expectEqual(@as(i32, @intCast(exl3.fitq + h + held * 256)), try s.entry(4096, held * one, held));
            try std.testing.expectError(error.BadExperts, s.entry(4096, held * one, held + 1));
            try std.testing.expectError(error.BadExperts, s.entry(4096, held * one - 1, held));
        }
        try std.testing.expectError(error.BadExperts, s.entry(4096, 64 * one, 13)); // tiles enough, but past a row of inputs
        try std.testing.expectError(error.BadExperts, s.entry(4096, one, 0));
        try std.testing.expectError(error.BadExperts, s.entry(0, one, 1));
        try std.testing.expectError(error.BadExperts, s.entry(4100, one, 1));
    }
    for ([_]u32{ 0, 4, exl3.fitq, exl3.fitq + 6, exl3.fitq + 12, exl3.fitq + 16 }) |h|
        try std.testing.expectError(error.UnsupportedExl3Width, (Side{ .halves = h, .blocks = 12, .across = 48 }).entry(4096, 1 << 40, 1));
}

test "FITQ 2.0 tiles: a ring's halves and the fine bits' halves lie word by word side by side" {
    var in: [48]u32 = undefined;
    for (&in, 0..) |*v, i| v.* = @intCast(i);
    var out: [48]u32 = undefined;
    for ([_]struct { h: u32, ring: u32 }{ .{ .h = 4, .ring = 16 }, .{ .h = 5, .ring = 20 }, .{ .h = 8, .ring = 16 }, .{ .h = 12, .ring = 16 } }) |t| {
        const words = exl3.tileWords(exl3.fitq + t.h);
        pairWords(exl3.fitq + t.h, out[0..words], in[0..words]);
        try std.testing.expectEqualSlices(u32, &.{ 0, t.ring / 2, 1, t.ring / 2 + 1 }, out[0..4]);
        if (words > t.ring) try std.testing.expectEqualSlices(u32, &.{ t.ring, (t.ring + @as(u32, @intCast(words))) / 2 }, out[t.ring..][0..2]);
        var seen: u64 = 0;
        for (out[0..words]) |v| seen |= @as(u64, 1) << @intCast(v);
        try std.testing.expectEqual(@as(u64, std.math.maxInt(u64)) >> @intCast(64 - words), seen);
    }
}
