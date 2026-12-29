//! FITQ 2.0 tiles and expert width tables as the EXL3 kernels read them (fitq2_lane.cuh), from the stored bytes.
const std = @import("std");
const exl3 = @import("exl3.zig");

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

/// An expert's entry in its width table: the width, and the 128-blocks of the split axis held of it (blocks_held).
pub fn entry(halves: u32, blocks: usize) i32 {
    return @intCast(halves | blocks << 8);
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
    try std.testing.expectEqual(@as(i32, 3 * 256 + 68), entry(exl3.fitq + 4, 3));
}
