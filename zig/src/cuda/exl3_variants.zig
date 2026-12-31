//! The EXL3 linear's compiled kernels (exl3_linear.cu): their widths and codebooks, their names, and each one's index.
const std = @import("std");

/// The three codebooks (exl3_format.zig's, numbered as the kernel's).
pub const Codebook = enum(u3) { inst3 = 0, mcg = 1, mul1 = 2 };

/// Added to 2 * bits in `halves`: a FITQ 2.0 width (FITQ in exl3_decode.cuh); svh is fp32 s_row, signed.
pub const fitq = 64;

/// 32-bit words of a 16 x 16 tile.
pub fn tileWords(halves: usize) usize {
    return 4 * (if (halves > fitq) halves - fitq else halves);
}

/// One compiled kernel: 2 * bits halves, a codebook, and the warps one block runs.
pub const Variant = struct { halves: u32, codebook: Codebook, warps: u32 };

/// Every instantiation of exl3_linear.cu: whole bits, mul1 half steps, 2.5-bit mcg, and FITQ's three (2, 4, 8 warps).
pub const variants = blk: {
    var vs: [102]Variant = undefined;
    var i: usize = 0;
    const counts = [_]u32{ 4, 8, 2 }; // 2 last: the 4- and 8-warp indices stay as they were
    for (counts) |warps| {
        for ([_]u32{ 2, 1, 0 }) |cbi| {
            const cb: Codebook = @fromBackingInt(@intCast(cbi));
            var halves: u32 = 2;
            while (halves <= 16) : (halves += 2) {
                vs[i] = .{ .halves = halves, .codebook = cb, .warps = warps };
                i += 1;
            }
            if (cb != .mul1) continue; // CUDA kernels carry the remaining half steps for mul1 only
            halves = 3;
            while (halves <= 13) : (halves += 2) { // the mul1 half steps, 1.5 to 6.5 bits (format.py's BITS)
                vs[i] = .{ .halves = halves, .codebook = cb, .warps = warps };
                i += 1;
            }
        }
    }
    for (counts) |warps| {
        vs[i] = .{ .halves = 5, .codebook = .mcg, .warps = warps };
        i += 1;
    }
    for (counts) |warps| for ([_]u32{ 8, 12, 16 }) |halves| { // FITQ: 4 bits, 6 bits and plain8
        vs[i] = .{ .halves = fitq + halves, .codebook = .mul1, .warps = warps };
        i += 1;
    };
    break :blk vs;
};

/// The kernel's extern "C" name for an instantiation (linear.cu's TF_EXL3_LINEAR macro).
pub fn symbol(comptime halves: u32, comptime codebook: Codebook, comptime warps: u32) [:0]const u8 {
    return std.fmt.comptimePrint("tf_exl3_linear_{d}_{d}_{d}", .{ halves, @backingInt(codebook), warps });
}

pub fn variantIndex(halves: u32, codebook: Codebook, warps: u32) ?usize {
    for (variants, 0..) |v, i| {
        if (v.halves == halves and v.codebook == codebook and v.warps == warps) return i;
    }
    return null;
}
