//! `glm-kv4-engine CKPT`: full GLM on 4-bit rows, with its token table in the file, and over ranks, bit for bit.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const twin = @import("glm_twin_tests.zig");

pub fn run(gpu: check.Gpu, checkpoint: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var lib = try cuda.nccl.Library.open();
    defer lib.close();
    const four = try twin.one(gpu, a, &lib, checkpoint, .{ .kv4 = true });
    const rounded = try twin.one(gpu, a, &lib, checkpoint, .{ .kv4_round = true, .loop_apart = true });
    const plain = try twin.one(gpu, a, &lib, checkpoint, .{ .loop_apart = true });
    const filed = try twin.one(gpu, a, &lib, checkpoint, .{ .embed_file = true, .loop_apart = true });
    try check.expect(std.meta.eql(filed.heads, plain.heads), "first tokens and drafts differ: the table in its file {any}, loaded {any}", .{ filed.heads, plain.heads });
    try check.sameBytes("glm-kv4-engine: the token table read from its file versus loaded, every verify logit", std.mem.sliceAsBytes(filed.logits), std.mem.sliceAsBytes(plain.logits));
    for ([_]struct { twin.Run, twin.Run, []const u8 }{
        .{ try twin.one(gpu, a, &lib, checkpoint, .{ .kv_ranks = true, .kv4 = true }), four, "4-bit" },
        .{ try twin.one(gpu, a, &lib, checkpoint, .{ .kv_ranks = true }), plain, "bf16" },
    }) |x| {
        try check.expect(std.meta.eql(x[0].heads, x[1].heads), "first tokens and drafts differ: {s} rows over the ranks {any}, on every rank {any}", .{ x[2], x[0].heads, x[1].heads });
        try check.sameBytes("glm-kv4-engine: latent rows over the ranks versus on every rank, every verify logit", std.mem.sliceAsBytes(x[0].logits), std.mem.sliceAsBytes(x[1].logits));
        check.pass("glm-kv4-engine: {s} rows{s} over the ranks give the logits of rows on every rank bit for bit", .{ x[2], if (x[1].logits.ptr == four.logits.ptr) " and index keys" else "" });
    }
    try check.expect(std.meta.eql(four.heads, rounded.heads), "first tokens and drafts differ: 4-bit {any}, rounded {any}", .{ four.heads, rounded.heads });
    try check.sameBytes("glm-kv4-engine: 4-bit rows versus bf16 rows holding their values, every verify logit", std.mem.sliceAsBytes(four.logits), std.mem.sliceAsBytes(rounded.logits));
    try check.expect(!std.mem.eql(u16, four.logits, plain.logits), "4-bit rows gave the plain bf16 logits: nothing was rounded", .{});
    const four_apart = try twin.compare("glm-kv4-engine: 4-bit against plain bf16", four, plain);
    const turbo = try twin.one(gpu, a, &lib, checkpoint, .{ .kv_ranks = true, .kv4 = true, .kvt = true });
    const turbo_apart = try twin.compare("glm-kv4-engine: TFQ v6 rows against plain bf16", turbo, plain);
    try check.expect(turbo_apart < four_apart, "TFQ v6 rows stand {e:.3} from bf16, 4-bit ones {e:.3}", .{ turbo_apart, four_apart });
    // a row reads the same whatever window it came in: as far as it does over 4-bit rows
    const alone = try twin.one(gpu, a, &lib, checkpoint, .{ .kv_ranks = true, .kv4 = true, .step = 1 });
    const turbo_alone = try twin.one(gpu, a, &lib, checkpoint, .{ .kv_ranks = true, .kv4 = true, .kvt = true, .step = 1 });
    const four_cut = try twin.compare("glm-kv4-engine: 4-bit, windows of one row against four", alone, four);
    const turbo_cut = try twin.compare("glm-kv4-engine: TFQ v6, windows of one row against four", turbo_alone, turbo);
    try check.expect(if (four_cut == 0) turbo_cut == 0 else turbo_cut < 2 * four_cut, "a window's cut moves TFQ v6 rows' logits by {e:.3}, 4-bit ones' by {e:.3}", .{ turbo_cut, four_cut });
    check.pass("glm-kv4-engine: TFQ v6 rows over the ranks stand {e:.3} from bf16's logits, 4-bit ones {e:.3}; a window's cut moves them {e:.3} and {e:.3}", .{ turbo_apart, four_apart, turbo_cut, four_cut });
    check.pass("glm-kv4-engine: 4-bit rows give the rounded bf16 rows' logits bit for bit, and not the plain ones'", .{});
}
