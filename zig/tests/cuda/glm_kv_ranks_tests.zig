//! `glm-kv-ranks CKPT`: full GLM's latent rows over its three ranks give the logits of rows on every rank, bit for bit.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const glm = @import("glm_cuda");

/// Prompts: dense, past the indexer's 2,048 keys, past a chunk, long; an odd one's windows gather their picks alone.
const lengths = [_]usize{ 500, 2020, 2331, 5000, 7001 };
const windows = 16;
const rows = 4;

const Run = struct { firsts: [lengths.len]u32, logits: []u16, exchanges: usize };

/// Every verify row's bf16 logits, the three shares in this process, the rows over them or on each.
fn one(gpu: check.Gpu, a: std.mem.Allocator, lib: *const cuda.nccl.Library, checkpoint: []const u8, over: bool) !Run {
    const comm = try @import("glm_lanes_tests.zig").openComm(gpu, lib, 0, 1, "");
    defer _ = lib.api.ncclCommDestroy(comm);
    var problem: []const u8 = "";
    var set = glm.ranks.Settings.read(&glm.ranks.environment, &problem) catch |err| {
        std.debug.print("REFUSE {s}\n", .{problem});
        return err;
    };
    set.pair = false;
    set.kv_ranks = over;
    set.kv_ranks_poison = over; // NaN under every gather: a row no rank sent would show
    const e = try glm.engine.Engine.init(gpu.gpa, gpu.io, gpu.d, gpu.ctx, checkpoint, lib, comm, 0, 1, .{ .capacity = 8256, .mtp = false, .settings = set });
    defer e.deinit();
    const V = e.share.vocab.len();
    var out: Run = .{ .firsts = undefined, .logits = try a.alloc(u16, lengths.len * windows * rows * V), .exchanges = 0 };
    for (lengths, 0..) |len, i| {
        const ids = try a.alloc(u32, len);
        for (ids, 0..) |*u, n| u.* = @intCast(100 + (n * 7919 + i * 31) % 5000);
        try e.bind(@intCast(i));
        try e.begin(null);
        out.firsts[i] = try e.prefill(ids, null, null, null);
        for (0..windows) |w| {
            var win: [rows]u32 = undefined;
            for (&win, 0..) |*u, r| u.* = @intCast(100 + (w * 1009 + r * 13 + i * 7) % 5000);
            var picks: [rows]u32 = undefined;
            try e.verify(&win, &picks, 0);
            try cuda.memory.download(gpu.d, e.bd.logits, std.mem.sliceAsBytes(out.logits[(i * windows + w) * rows * V ..][0 .. rows * V]));
            try e.keep(rows);
        }
    }
    if (e.bd.kv_ranks) |*room| out.exchanges = room.picks.?.runs;
    return out;
}

pub fn run(gpu: check.Gpu, checkpoint: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var lib = try cuda.nccl.Library.open();
    defer lib.close();
    const each = try one(gpu, a, &lib, checkpoint, false);
    const over = try one(gpu, a, &lib, checkpoint, true);
    try check.expect(std.meta.eql(over.firsts, each.firsts), "first tokens differ: rows over the ranks {any}, on every rank {any}", .{ over.firsts, each.firsts });
    try check.sameBytes("glm-kv-ranks: every verify logit", std.mem.sliceAsBytes(over.logits), std.mem.sliceAsBytes(each.logits));
    try check.expect(over.exchanges > 0 and each.exchanges == 0, "{d} exchanges brought a list's rows", .{over.exchanges});
    check.pass("glm-kv-ranks: latent rows over three ranks give the logits of rows on every rank bit for bit, {d} windows after prompts of 500 to 7,001 tokens", .{lengths.len * windows});
}
