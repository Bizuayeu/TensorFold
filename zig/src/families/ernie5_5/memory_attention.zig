//! Sparse attention over the stream with an optional separate or shared memory read.
const cuda = @import("cuda");
const forward = @import("forward.zig");
const Config = @import("config.zig").Config;
const window = @import("window.zig");

pub const list = window.topk + window.window;
const chunk = 512;

pub fn chunks(keys: usize) usize {
    return (keys + chunk - 1) / chunk;
}

pub const MemBranch = struct {
    rows: u64, // bf16 [count][kv_lora + rope]: this layer's memory rows, rope dims turned at positions 0 .. count - 1
    count: usize,
    tok: u64, // i32 [count]: 0 .. count - 1, every row's key list (chunksOn's w 0: one list for all rows)
    cnt: u64, // i32 [rows]: count, for every row
    pos: u64, // i32 [n]: the branch's q positions (each row's plus the offset); 0: the attention's q as it is
    qm: u64, // bf16 [rows][heads][kv_lora + rope]: q with its rope dims turned at `pos`
    om: u64, // bf16 [rows][heads][value]: the branch's output
    alpha: f32,
    shared: ?cuda.mla.Partials = null, // present only for a joint softmax

    /// The branch for a call's rows from `first` on (dsa_local.finish): the q positions go by row, the rest do not.
    pub fn from(x: MemBranch, first: usize) MemBranch {
        var y = x;
        if (y.pos != 0) y.pos += first * @sizeOf(i32);
        return y;
    }
};

test "a rank's own rows read the memory at their own positions" {
    const t = @import("std").testing;
    const x: MemBranch = .{ .rows = 8, .count = 700, .tok = 16, .cnt = 24, .pos = 4096, .qm = 32, .om = 40, .alpha = 1 };
    var want = x;
    want.pos = 4096 + 1024 * 4;
    try t.expectEqual(want, x.from(1024));
    want.pos = 0;
    var own = x;
    own.pos = 0;
    try t.expectEqual(want, own.from(1024));
}

/// Place the memory chunks after the stream chunks at this call's actual row and head counts.
fn after(p: cuda.mla.Partials, entries: usize) cuda.mla.Partials {
    const bytes = entries * @sizeOf(f32);
    return .{ .po = p.po + bytes * cuda.mla.latent_width, .pm = p.pm + bytes, .pl = p.pl + bytes };
}

test "shared memory offsets use the active plane and fp32 latent stride" {
    const t = @import("std").testing;
    const p: cuda.mla.Partials = .{ .po = 512, .pm = 128, .pl = 256 };
    const tail = after(p, chunks(list) * 3 * 32);
    try t.expectEqual(p.pm + 5 * 3 * 32 * 4, tail.pm);
    try t.expectEqual(p.pl + 5 * 3 * 32 * 4, tail.pl);
    try t.expectEqual(p.po + 5 * 3 * 32 * 4 * 512, tail.po);
}

fn memoryChunks(k: forward.Kernels, s: cuda.Stream, c: *const Config, x: MemBranch, inv: u64, q: u64, qa: u64, parts: cuda.mla.Partials, n: usize, hn: usize, scale: f32) !usize {
    const m = c.mla;
    const kl: usize = m.kv_lora;
    const row: usize = kl + m.rope;
    const nope: usize = m.nope;
    const qh: usize = nope + m.rope;
    const nch = chunks(x.count);
    if (x.count == 0 or nch > chunks(list)) return error.DsaShape;
    var qm = qa;
    if (x.pos != 0) {
        // the latent columns as they are, the rope columns turned again at the branch's positions
        qm = x.qm;
        try k.copy2d(s, qa, row * 2, qm, row * 2, kl * 2, n * hn);
        try k.mla.rope(s, .{ .x = q + nope * 2, .x_row = hn * qh, .x_head = qh, .out = qm + kl * 2, .o_row = hn * row, .o_head = row }, n, hn, x.pos, inv, 1);
    }
    try k.mla.chunksOn(s, qm, x.rows, x.tok, .{ .tokens = x.tok, .counts = x.cnt, .w = 0, .sparse = true }, parts, n, hn, nch, scale);
    return nch;
}

/// Both single-rank and TP calls use this rank's q, projection weights and sinks.
pub fn attend(k: forward.Kernels, s: cuda.Stream, c: *const Config, b: forward.DsaBufs, q: u64, qa: u64, parts: cuda.mla.Partials, ol: u64, o: u64, wv: u64, sinks: u64, n: usize, hn: usize) !void {
    const m = c.mla;
    const kl: usize = m.kv_lora;
    const vd: usize = m.value;
    const qh: usize = @as(usize, m.nope) + m.rope;
    const scale: f32 = @floatCast(1 / @sqrt(@as(f64, @floatFromInt(qh))));
    const nch = chunks(list);
    const shared = if (b.mem) |x| x.shared else null;
    const joint = shared != null and b.mem.?.alpha != 0;
    const p = if (joint) shared.? else parts;
    try k.mla.chunksOn(s, qa, b.cache, b.pos, .{ .tokens = b.tok, .counts = b.cnt, .w = list, .sparse = true }, p, n, hn, nch, scale);
    var total = nch;
    if (joint) {
        const x = b.mem.?;
        const tail = after(p, nch * n * hn);
        const extra = try memoryChunks(k, s, c, x, b.inv, q, qa, tail, n, hn, scale);
        if (x.alpha != 1) try k.hca.memoryScale(s, tail, x.alpha, extra * n * hn);
        total += extra;
    }
    try k.mla.mergeSink(s, p, sinks, ol, n, hn, total);
    try k.mla.expandV(s, ol, wv, o, n, hn, vd, kl);

    // The separate softmax reuses the stream scratch only after the stream's expand.
    if (b.mem) |x| {
        if (shared != null) return;
        const extra = try memoryChunks(k, s, c, x, b.inv, q, qa, parts, n, hn, scale);
        try k.mla.mergeSink(s, parts, sinks, ol, n, hn, extra);
        try k.mla.expandV(s, ol, wv, x.om, n, hn, vd, kl);
        try k.hca.memoryAdd(s, o, x.om, x.alpha, n * hn * vd);
    }
}
