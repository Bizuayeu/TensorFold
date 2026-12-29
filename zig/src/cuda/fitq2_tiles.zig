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

/// A dense weight's parts on the device: `r`'s own, or a rank's whole blocks of them, K-major tiles in paired words.
pub const Parts = struct { trellis: u64, bytes: u64, suh: u64, svh: u64, bias: u64 = 0, k: usize, n: usize };

/// The dense weight of record `r`; Linear launches no FITQ width but from here (Weight.admitted).
pub fn weight(r: anytype, p: Parts) !exl3.Weight {
    const halves = try admit(r);
    if (exl3.variantIndex(halves, .mul1, 4) == null) return error.UnsupportedExl3Width;
    if (p.k == 0 or p.n == 0 or p.k % block != 0 or p.n % block != 0 or p.k > r.shape[1] or p.n > r.shape[0]) return error.Exl3Shape;
    if (p.trellis == 0 or p.k / 16 * (p.n / 16) * exl3.tileWords(halves) * 4 > p.bytes) return error.BadTrellis;
    const st = exl3.strides(p.k, p.n, halves, false);
    return .{ .trellis = p.trellis, .suh = p.suh, .svh = p.svh, .bias = p.bias, .k = @intCast(p.k), .n = @intCast(p.n), .halves = halves, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb, .admitted = true };
}

/// One expert's own tiles on the device, and the 128-blocks it holds of the split axis.
pub const Share = struct { ptr: u64, bytes: u64, held: usize };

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

    /// Every expert's entry into `out`, each expert's record admitted at this side's width.
    pub fn table(s: Side, records: anytype, shares: []const Share, out: []i32) !Table {
        if (shares.len == 0 or records.len != shares.len or out.len != shares.len) return error.BadExperts;
        for (records, shares, out) |r, x, *v| {
            if (try admit(r) != s.halves) return error.UnsupportedExl3Width;
            v.* = try s.entry(x.ptr, x.bytes, x.held);
        }
        return .{ .side = s, .experts = shares.len };
    }
};

/// A side's checked tables, and where the loader put them on the device.
pub const Table = struct {
    side: Side,
    experts: usize,
    ptrs: u64 = 0, // u64 [experts], the shares' addresses
    entries: u64 = 0, // i32 [experts], the width table

    pub fn at(t: Table, ptrs: u64, entries: u64) Table {
        return .{ .side = t.side, .experts = t.experts, .ptrs = ptrs, .entries = entries };
    }

    fn fits(t: Table, l: anytype, halves: u32, ptrs: u64, entries: u64) bool {
        return t.side.halves == halves and t.side.blocks * block == l.width and t.side.across * block == l.dims and
            t.experts == l.experts and ptrs != 0 and t.ptrs == ptrs and entries != 0 and t.entries == entries;
    }
};

/// A layer's checked tables; the experts launch no FITQ layer whose own shapes, widths and addresses are not these.
pub const Tables = struct {
    gate: Table,
    up: Table,
    down: Table,

    pub fn fits(t: Tables, l: anytype, gu: u32, d: u32) bool {
        return t.gate.fits(l, gu, l.gate, l.gate_k2) and t.up.fits(l, gu, l.up, l.up_k2) and t.down.fits(l, d, l.down, l.down_k2);
    }
};

/// A record as core's reader gives it, for the cuda module's own tests.
pub fn testRecord(halves: u32, k: usize, n: usize) struct { kind: enum { @"packed", plain8 }, code2: ?enum { fq2, fq2p5, fq3, fq4, fq6 }, rank: u8, shape: [2]usize, unit: f64, rot_in: usize, rot_out: usize } {
    const plain = halves == exl3.fitq + 16;
    return .{
        .kind = if (plain) .plain8 else .@"packed",
        .code2 = switch (halves -% exl3.fitq) {
            4 => .fq2,
            5 => .fq2p5,
            8 => .fq4,
            12 => .fq6,
            else => null,
        },
        .rank = 2,
        .shape = .{ n, k },
        .unit = if (plain) 0 else unit(halves) orelse 0,
        .rot_in = block,
        .rot_out = if (plain) 1 else block,
    };
}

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

test "FITQ 2.0 dense weights: from an admitted record alone, and no other FITQ weight is launched" {
    const h = exl3.fitq + 8;
    var r = testRecord(h, 512, 256);
    var p: Parts = .{ .trellis = 4096, .bytes = 512 * 256 / 2, .suh = 0, .svh = 0, .k = 512, .n = 256 };
    var w = try weight(&r, p);
    try std.testing.expect(exl3.pick(w, 1, true, true, 17) != null);
    try std.testing.expect(exl3.pick(try w.columns(128, 128), 1, true, true, 17) != null);
    try std.testing.expect(exl3.groupable(&.{ w, w }, 1));
    w.admitted = false; // a descriptor put together by hand
    try std.testing.expectEqual(null, exl3.pick(w, 1, true, true, 17));
    try std.testing.expect(!exl3.groupable(&.{ w, w }, 1));
    const lin: exl3.Linear = undefined;
    try std.testing.expectError(error.UnsupportedExl3Width, lin.matmul(undefined, w, 0, .bf16, 1, 0, .bf16, 0, 0, 0));
    p.bytes -= 1;
    try std.testing.expectError(error.BadTrellis, weight(&r, p));
    p.bytes += 1;
    p.n = 384;
    try std.testing.expectError(error.Exl3Shape, weight(&r, p));
    p.n = 256;
    r.unit = 0.125;
    try std.testing.expectError(error.UnsupportedFitqUnit, weight(&r, p));
    r = testRecord(h, 512, 256);
    r.rot_out = 64;
    try std.testing.expectError(error.UnsupportedFitqRotation, weight(&r, p));
    const narrow = testRecord(exl3.fitq + 4, 512, 256); // the experts' width, which has no dense kernel
    try std.testing.expectError(error.UnsupportedExl3Width, weight(&narrow, p));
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
