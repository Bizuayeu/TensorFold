//! FITQ 2.0 weights against the way a kernel may take them: exact values times one folded scale.
const std = @import("std");
const codes = @import("fitq2_codes.zig");
const t = std.testing;

test "FITQ 2.0: a value times the folded scale is weight() within three FP32 roundings, not always its bits" {
    var prng = std.Random.DefaultPrng.init(12465);
    const rng = prng.random();
    for (std.enums.values(codes.Code)) |code| {
        const s = code.spec();
        var differ: usize = 0;
        for (0..200) |_| {
            const s_row = 0.001 + 4 * rng.float(f32);
            const folded = s.unit32() * s_row;
            for (0..256) |q| {
                const want: f64 = codes.weight(s, @intCast(q), s.unit32(), s_row);
                const got = (@as(f64, @floatFromInt(q)) - s.centre32()) * folded;
                try t.expect(@abs(got - want) <= 3.01 * 0x1p-24 * @abs(want));
                differ += @intFromBool(@as(f32, @floatCast(got)) != @as(f32, @floatCast(want)));
            }
        }
        try t.expect(differ > 0);
    }
    for (0..256) |u| { // plain8 has no unit: the two are one product
        const s_row = 0.001 + 4 * rng.float(f32);
        try t.expectEqual(codes.plain8Weight(@intCast(u), s_row), (@as(f32, @floatFromInt(u)) - 128) * s_row);
    }
}
