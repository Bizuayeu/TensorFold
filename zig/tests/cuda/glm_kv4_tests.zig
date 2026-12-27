//! tf-cuda-test glm-kv4-rows: 4-bit cache rows against the host's bytes, attention over them against rounded bf16 rows.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm_cuda");
const check = @import("check.zig");
const kv4 = glm.kv4;
const mla = cuda.mla;

/// kv_fp4_host.cpp: the kernels' own header on the host.
extern "c" fn tf_kv4_host_row(x: [*]const f32, row: [*]u8, back: [*]u16) void;
extern "c" fn tf_kv4_host_key(x: [*]const f32, row: [*]u8, back: [*]u16, int8: bool) void;

const W = kv4.width;
const keys = 1536; // three pages
const table = [_]i32{ 2, 0, 1 }; // out of order
const step_rows = 1024; // rows from one page to the next: a page's second half is another cache's
const heads = 22;
const queries = 3;
const nch = keys / 512;
const picked = 1024;

const Bufs = struct {
    list: [24]cuda.DeviceBuffer = undefined,
    n: usize = 0,

    fn keep(b: *Bufs, buf: cuda.DeviceBuffer) !u64 {
        b.list[b.n] = buf;
        b.n += 1;
        return buf.ptr;
    }
    fn deinit(b: *Bufs) void {
        for (b.list[0..b.n]) |*x| x.free();
    }
};

fn bf(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

/// The row of a page buffer (step_rows rows a page) that key `i` lies in.
fn slotOf(i: usize) usize {
    return @as(usize, @intCast(table[i >> 9])) * step_rows + (i & 511);
}

const Side = struct { po: []u8, pm: []u8, pl: []u8 };

const Rig = struct {
    gpu: check.Gpu,
    a: std.mem.Allocator,
    s: cuda.Stream,
    b: *Bufs,
    p: mla.Partials,

    /// The partials of one attention call, every byte set before it.
    fn partials(r: Rig, call: anytype) !Side {
        const n = nch * queries * heads;
        for ([_]u64{ r.p.po, r.p.pm, r.p.pl }, [_]usize{ n * 512 * 4, n * 4, n * 4 }) |at, bytes| try r.gpu.d.check(r.gpu.d.api.cuMemsetD8Async(at, 0xff, bytes, r.s.handle), "cuMemsetD8Async");
        try call.run(r);
        try r.s.synchronize();
        const out: Side = .{ .po = try r.a.alloc(u8, n * 512 * 4), .pm = try r.a.alloc(u8, n * 4), .pl = try r.a.alloc(u8, n * 4) };
        try cuda.memory.download(r.gpu.d, r.p.po, out.po);
        try cuda.memory.download(r.gpu.d, r.p.pm, out.pm);
        try cuda.memory.download(r.gpu.d, r.p.pl, out.pl);
        return out;
    }
};

const Call = struct {
    m: *const mla.Mla,
    k: *const kv4.Kernels,
    four: bool,
    qa: u64,
    cache: u64,
    pos: u64,
    on: mla.On,

    fn run(c: Call, r: Rig) !void {
        const scale: f32 = 1.0 / 16.0;
        if (c.four) return c.k.chunksOn(r.s, c.qa, c.cache, c.pos, c.on, r.p, queries, heads, nch, scale);
        try c.m.chunksOn(r.s, c.qa, c.cache, c.pos, c.on, r.p, queries, heads, nch, scale);
    }
};

fn same(what: []const u8, x: Side, y: Side) !void {
    try check.sameBytes(what, x.pm, y.pm);
    try check.sameBytes(what, x.pl, y.pl);
    try check.sameBytes(what, x.po, y.po);
}

pub fn run(gpu: check.Gpu) !void {
    try @import("glm_kvt_tests.zig").run(gpu);
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var k = try kv4.Kernels.load(gpu.d);
    defer k.unload();
    var m = try mla.Mla.load(gpu.d);
    defer m.unload();
    var bufs: Bufs = .{};
    defer bufs.deinit();
    defer s.synchronize() catch {};

    var prng = std.Random.DefaultPrng.init(0x4b5634);
    const rng = prng.random();
    const x = try a.alloc(u16, keys * W);
    const rows4 = try a.alloc(u8, keys * kv4.row_bytes);
    const back = try a.alloc(u16, keys * W);
    var wide: [W]f32 = undefined;
    for (0..keys) |r| {
        const size = std.math.pow(f32, 2, if (r % 97 == 5) -124 else @floatFromInt(@as(i32, rng.intRangeAtMost(i8, -8, 0)))); // some at the row scale's floor
        for (&wide, x[r * W ..][0..W], 0..) |*f, *h, j| {
            h.* = if (r == 9 or (r % 7 == 3 and j / 16 % 5 == 2)) 0 else bf(rng.floatNorm(f32) * size); // a zero row, zero blocks
            f.* = @bitCast(@as(u32, h.*) << 16);
        }
        tf_kv4_host_row(&wide, rows4[r * kv4.row_bytes ..].ptr, back[r * W ..].ptr);
    }
    const lat = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x)));
    const zero = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&@as(i32, 0))));
    const pt = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(&table)));

    // the write, in order and on shuffled pages; the bytes between the pages' rows stay as they were
    const line_buf = try cuda.DeviceBuffer.alloc(gpu.d, rows4.len);
    const line = try bufs.keep(line_buf);
    try k.write(s, lat, W, line, zero, 0, 0, keys);
    const page4 = table.len * step_rows * kv4.row_bytes;
    const paged = try bufs.keep(try cuda.DeviceBuffer.alloc(gpu.d, page4));
    try gpu.d.check(gpu.d.api.cuMemsetD8Async(paged, 0x5a, page4, s.handle), "cuMemsetD8Async");
    try k.write(s, lat, W, paged, zero, pt, step_rows * kv4.row_bytes, keys);
    try s.synchronize();
    const got = try a.alloc(u8, rows4.len);
    try cuda.memory.download(gpu.d, line, got);
    try check.sameBytes("glm-kv4-rows: written rows versus the host's", got, rows4);
    const want_paged = try a.alloc(u8, page4);
    @memset(want_paged, 0x5a);
    for (0..keys) |i| @memcpy(want_paged[slotOf(i) * kv4.row_bytes ..][0..kv4.row_bytes], rows4[i * kv4.row_bytes ..][0..kv4.row_bytes]);
    const got_paged = try a.alloc(u8, page4);
    try cuda.memory.download(gpu.d, paged, got_paged);
    try check.sameBytes("glm-kv4-rows: rows written on pages versus the host's", got_paged, want_paged);

    // rounded in place: what the rows read back
    const rounded = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x)));
    try k.round(s, rounded, W, keys);
    try s.synchronize();
    const got_back = try a.alloc(u16, back.len);
    try cuda.memory.download(gpu.d, rounded, std.mem.sliceAsBytes(got_back));
    try check.sameBytes("glm-kv4-rows: rows rounded in place versus the host's", std.mem.sliceAsBytes(got_back), std.mem.sliceAsBytes(back));

    // attention: 4-bit rows against the bf16 kernel over the rounded rows, bit for bit
    const flat = try a.alloc(u16, table.len * step_rows * W);
    @memset(flat, 0);
    for (0..keys) |i| @memcpy(flat[slotOf(i) * W ..][0..W], back[i * W ..][0..W]);
    const paged16 = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(flat)));
    const q = try a.alloc(u16, queries * heads * W);
    for (q) |*v| v.* = bf(rng.floatNorm(f32));
    const qa = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(q)));
    const at = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&@as(i32, keys - queries - 40))));
    const picks = try a.alloc(i32, 2 * queries * picked); // positions, then their rows on pages
    for (0..queries) |r| for (0..picked) |j| {
        const key = (j * 3 + r) % keys;
        picks[r * picked + j] = @intCast(key);
        picks[(queries + r) * picked + j] = @intCast(slotOf(key));
    };
    const toks = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(picks)));
    const cnt = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(&[queries]i32{ picked, 700, 0 })));
    const pn = nch * queries * heads;
    const r: Rig = .{ .gpu = gpu, .a = a, .s = s, .b = &bufs, .p = .{ .po = try bufs.keep(try cuda.DeviceBuffer.alloc(gpu.d, pn * 512 * 4)), .pm = try bufs.keep(try cuda.DeviceBuffer.alloc(gpu.d, pn * 4)), .pl = try bufs.keep(try cuda.DeviceBuffer.alloc(gpu.d, pn * 4)) } };
    const base: Call = .{ .m = &m, .k = &k, .four = false, .qa = qa, .cache = rounded, .pos = at, .on = .{} };
    for ([_]bool{ false, true }) |sparse| {
        var line16 = base;
        if (sparse) line16.on = .{ .tokens = toks, .counts = cnt, .w = picked, .sparse = true };
        var line4 = line16;
        line4.four = true;
        line4.cache = line;
        const want = try r.partials(line16);
        try same("glm-kv4-rows: attention in order", try r.partials(line4), want);
        var on16 = line16;
        on16.cache = paged16;
        on16.on.pt = pt;
        on16.on.ps = step_rows * W * 2;
        if (sparse) on16.on.tokens = toks + queries * picked * 4;
        var on4 = on16;
        on4.four = true;
        on4.cache = paged;
        on4.on.ps = step_rows * kv4.row_bytes;
        try same("glm-kv4-rows: bf16 attention on pages", try r.partials(on16), want);
        try same("glm-kv4-rows: attention on pages", try r.partials(on4), want);
        // a control: one code byte of every key
        const hurt = try a.dupe(u8, rows4);
        for (0..keys) |i| hurt[i * kv4.row_bytes + 11] ^= 0x07;
        try line_buf.upload(0, hurt);
        const wrong = try r.partials(line4);
        try check.expect(!std.mem.eql(u8, wrong.po, want.po), "glm-kv4-rows: changed code bytes pass unseen", .{});
        try line_buf.upload(0, rows4);
    }
    for ([_]bool{ false, true, false, true }) |four| { // a decode row's 1,024 picked keys, in turn
        var c = base;
        c.on = .{ .tokens = toks, .counts = cnt, .w = picked, .sparse = true };
        c.four = four;
        c.cache = if (four) line else rounded;
        const t0 = check.now(gpu.io);
        for (0..200) |_| try c.run(r);
        try s.synchronize();
        const us = @as(f64, @floatFromInt(check.now(gpu.io) - t0)) / 200e3;
        std.debug.print("glm-kv4-rows: {s} rows, {d} queries over {d} picked keys: {d:.1} us a launch\n", .{ if (four) "4-bit" else "bf16", queries, picked, us });
    }
    check.pass("glm-kv4-rows: {d} rows equal the host's bytes in order and on pages; dense and sparse attention equal bf16's over the rounded rows; a changed code is seen", .{keys});
    try indexKeys(gpu, a, s, &k);
    var beside = k;
    beside.turbo = try glm.kvt.Kernels.load(gpu.d, glm.kvt.stored_rate);
    defer beside.turbo.?.unload();
    try indexKeys(gpu, a, s, &beside);
    try secondCycle(gpu, a, s, &k, &m);
    try turbo(gpu, a, s, &k);
}

/// TF_GLM_KV4_ROUND=tfq..: normal rows read back as far off as TFQ's converter leaves them, the roped values int8's.
fn turbo(gpu: check.Gpu, a: std.mem.Allocator, s: cuda.Stream, k: *const kv4.Kernels) !void {
    const n = 2048;
    var prng = std.Random.DefaultPrng.init(0x74667136);
    const x = try a.alloc(u16, n * W);
    for (0..n) |r| for (x[r * W ..][0..W]) |*v| {
        v.* = if (r == 700) 0 else bf(prng.random().floatNorm(f32) * std.math.pow(f32, 2, @as(f32, @floatFromInt(r % 13)) - 9));
    };
    const four = try a.alloc(u16, x.len);
    const got = try a.alloc(u16, x.len);
    for ([_]struct { u8, f64, f64 }{ .{ 0, 20, 21.5 }, .{ 9, 25.7, 26 }, .{ 10, 28.8, 29.2 }, .{ 11, 31.1, 31.5 } }) |rate| {
        var with = k.*;
        if (rate[0] != 0) with.turbo = try glm.kvt.Kernels.load(gpu.d, rate[0]);
        defer if (with.turbo) |*t| t.unload();
        var buf = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x));
        defer buf.free();
        const t0 = check.now(gpu.io);
        try with.round(s, buf.ptr, W, n);
        try s.synchronize();
        const ms = @as(f64, @floatFromInt(check.now(gpu.io) - t0)) / 1e6;
        try cuda.memory.download(gpu.d, buf.ptr, std.mem.sliceAsBytes(got));
        if (rate[0] == 9) @memcpy(four, got);
        var keyed: [2]f64 = @splat(0); // the roped values' own size, and their error
        var worst: f64 = 1e9;
        var sum: f64 = 0; // over rows, each its own size
        for (0..n) |r| {
            const u = x[r * W ..][0..W];
            const v = got[r * W ..][0..W];
            if (rate[0] > 9) try check.expect(std.mem.eql(u16, v[512..], four[r * W ..][512..W]), "glm-kv4-rows: row {d}'s roped values are not the 4.5-bit row's", .{r});
            for (u[512..], v[512..]) |i, j| {
                const w: f64 = @as(f32, @bitCast(@as(u32, i) << 16));
                keyed[0] += w * w;
                keyed[1] += std.math.pow(f64, w - @as(f32, @bitCast(@as(u32, j) << 16)), 2);
            }
            var p: f64 = 0;
            var e: f64 = 0;
            for (u[0..512], v[0..512]) |i, j| {
                const w: f64 = @as(f32, @bitCast(@as(u32, i) << 16));
                const d = w - @as(f64, @as(f32, @bitCast(@as(u32, j) << 16)));
                p += w * w;
                e += d * d;
            }
            if (r == 700) try check.expect(e == 0, "glm-kv4-rows: a zero row reads back {d}", .{e}) else {
                sum += e / p;
                worst = @min(worst, -10 * @log10(e / p));
            }
        }
        const db = -10 * @log10(sum / (n - 1));
        const key_db = 10 * @log10(keyed[0] / keyed[1]);
        try check.expect(if (rate[0] == 0) key_db < 33 else key_db > 37, "glm-kv4-rows: roped values {d:.2} dB from theirs", .{key_db});
        std.debug.print("glm-kv4-rows: {s}, {d} rows in {d:.1} ms: {d:.2} dB, the worst row {d:.2}, roped values {d:.2}\n", .{ switch (rate[0]) {
            0 => "4-bit rows",
            9 => "TFQ v6 at 4.5 bits",
            10 => "TFQ v6 at 5 bits",
            else => "TFQ v6 at 5.5 bits",
        }, n, ms, db, worst, key_db });
        try check.expect(db > rate[1] and db < rate[2], "glm-kv4-rows: {d:.2} dB, not {d} to {d}", .{ db, rate[1], rate[2] });
    }
    check.pass("glm-kv4-rows: rows rounded by TFQ v6 at 4.5, 5 and 5.5 bits lie at each rate's distance, their roped values the 4.5-bit rows' int8 ones", .{});
}

/// GLM-5.4's second cycle over 4-bit rows against the bf16 lists': the same bytes past index_topk keys, near before.
fn secondCycle(gpu: check.Gpu, a: std.mem.Allocator, s: cuda.Stream, k: *const kv4.Kernels, m: *const mla.Mla) !void {
    const bank = 6000;
    const ring = 2560; // the second cycle's rows, whose first is `base`
    const topk = 2048;
    const window = 128;
    var bufs: Bufs = .{};
    defer bufs.deinit();
    defer s.synchronize() catch {};
    var glue_mod = try cuda.Module.load(gpu.d, cuda.kernels.glm_glue);
    defer glue_mod.unload();
    var ops = try cuda.Module.load(gpu.d, cuda.kernels.glm_ops);
    defer ops.unload();
    const ks = try glm.glue.Kernels.load(glue_mod);
    var prng = std.Random.DefaultPrng.init(0x4c4f4f50);
    const rng = prng.random();
    const x = try a.alloc(u16, (bank + ring) * W); // the first cycle's rows, then the second's
    for (x) |*v| v.* = bf(rng.floatNorm(f32));
    const q = try a.alloc(u16, queries * heads * W);
    for (q) |*v| v.* = bf(rng.floatNorm(f32) * 0.7);
    const picks = try a.alloc(i32, queries * topk);
    const plain = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x)));
    const zero = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&@as(i32, 0))));
    const stored = try bufs.keep(try cuda.DeviceBuffer.alloc(gpu.d, bank * kv4.row_bytes));
    try k.write(s, plain, W, stored, zero, 0, 0, bank);
    try k.round(s, plain, W, bank);
    const full = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(&[queries]i32{ topk, topk, topk })));
    const parts = 5 * queries * heads * 4;
    const out_buf = try cuda.DeviceBuffer.alloc(gpu.d, queries * heads * 512 * 2);
    var v = std.mem.zeroes(glm.dsa_block.Scratch);
    v.qa = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(q)));
    v.ol = try bufs.keep(out_buf);
    v.tokens = try bufs.keep(try cuda.DeviceBuffer.alloc(gpu.d, queries * (topk + window) * 4));
    v.counts = try bufs.keep(try cuda.DeviceBuffer.alloc(gpu.d, queries * 4));
    v.partials = .{ .po = try bufs.keep(try cuda.DeviceBuffer.alloc(gpu.d, parts * 512)), .pm = try bufs.keep(try cuda.DeviceBuffer.alloc(gpu.d, parts)), .pl = try bufs.keep(try cuda.DeviceBuffer.alloc(gpu.d, parts)) };
    const own_counts = try bufs.keep(try cuda.DeviceBuffer.alloc(gpu.d, queries * 4));
    var l: glm.dsa_block.Layer = undefined;
    l.heads = heads;
    l.qk = 192;
    l.lw = 512;
    l.rope = 64;
    const kn: glm.dsa_block.Kernels = .{ .set = .{ .glue = &ks, .mla = m, .kv4 = k }, .ops = ops };
    const want = try a.alloc(u16, queries * heads * 512);
    const got = try a.alloc(u16, want.len);
    var far: f64 = 0;
    for ([_]usize{ 5000, topk, 1500, 60 }) |pos| {
        const base: usize = if (pos > ring - 8) pos - 1000 else 0;
        for (0..queries) |r| for (0..topk) |j| {
            picks[r * topk + j] = @intCast((j * (pos + r + 1) / topk));
        };
        const chosen = pos >= topk;
        const at = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&@as(i32, @intCast(pos))));
        const pk = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(picks));
        defer for ([_]cuda.DeviceBuffer{ at, pk }) |b| {
            var y = b;
            s.synchronize() catch {};
            y.free();
        };
        const lists: glm.loop.Lists = .{ .picks = if (chosen) pk.ptr else 0, .picked = if (chosen) full else 0, .w = topk, .pos = at.ptr, .shift = @as(i64, bank) - @as(i64, @intCast(base)), .window = window, .tokens = v.tokens, .counts = v.counts };
        try lists.write(ops, s, queries);
        try glm.latent.sparseAttentionFormat(kn.set, s, v.qa, plain, 0, .{}, v.tokens, v.counts, topk + window, v.partials, v.ol, queries, heads, W, l.scale());
        try s.synchronize();
        try out_buf.download(0, std.mem.sliceAsBytes(want));
        const own = plain +% (bank -% base) *% W * 2;
        for ([_]u64{ 0, W * 2 }) |late| {
            try gpu.d.check(gpu.d.api.cuMemsetD8Async(v.ol, 0xff, want.len * 2, s.handle), "cuMemsetD8Async");
            try glm.loop.attendApart(kn, s, l, .{ .lc = stored, .ik = 0, .ig = 0, .pk = 0, .pk_rows = 0, .kv4 = true }, own + late, lists, own_counts, v, queries);
            try s.synchronize();
            try out_buf.download(0, std.mem.sliceAsBytes(got));
            var err: f64 = 0;
            var all: f64 = 0;
            for (got, want) |g, w| {
                const gv: f64 = @as(f32, @bitCast(@as(u32, g) << 16));
                const wv: f64 = @as(f32, @bitCast(@as(u32, w) << 16));
                err += (gv - wv) * (gv - wv);
                all += wv * wv;
            }
            const e = @sqrt(err / all);
            if (late != 0) {
                try check.expect(e > 0.01, "glm-kv4-rows: at {d} the second cycle's rows read one late pass unseen: {e:.2}", .{ pos, e });
            } else if (chosen) {
                try check.sameBytes("glm-kv4-rows: a second cycle past index_topk keys", std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(want));
            } else {
                try check.expect(e < 5e-3, "glm-kv4-rows: at {d} a second cycle stands {e:.2} from the bf16 lists'", .{ pos, e });
                far = @max(far, e);
            }
        }
    }
    check.pass("glm-kv4-rows: a looped layer's second cycle over 4-bit rows equals the bf16 lists' over the rounded ones past {d} keys, {e:.1} from them before; its own rows read one late are seen", .{ topk, far });
}

/// 8-bit index keys: the stored bytes against the host's, then their scores against bf16 keys of the same values.
fn indexKeys(gpu: check.Gpu, a: std.mem.Allocator, s: cuda.Stream, k: *const kv4.Kernels) !void {
    const d = 128;
    const rows = 9; // two blocks of 8, the second short
    const row8 = glm.config.kv4_key_bytes;
    var bufs: Bufs = .{};
    defer bufs.deinit();
    defer s.synchronize() catch {};
    var ix = try glm.index.Kernels.load(gpu.d, cuda.kernels.glm_index, .both);
    defer ix.unload();
    var prng = std.Random.DefaultPrng.init(0x4b4559);
    const rng = prng.random();
    const x = try a.alloc(u16, keys * d);
    const want = try a.alloc(u8, table.len * step_rows * row8);
    const back = try a.alloc(u16, table.len * step_rows * d);
    @memset(want, 0x5a);
    @memset(back, 0x5a5a);
    for (0..keys) |r| {
        const size: f32 = if (r % 97 == 5) 0x1p-120 else 1;
        var wide: [d]f32 = undefined;
        for (&wide, x[r * d ..][0..d], 0..) |*f, *h, j| {
            h.* = if (r == 9) 0 else bf(rng.floatNorm(f32) * size * @as(f32, if (j == 3) 20 else 1)); // a zero key, a loud column
            f.* = @bitCast(@as(u32, h.*) << 16);
        }
        tf_kv4_host_key(&wide, want[slotOf(r) * row8 ..].ptr, back[slotOf(r) * d ..].ptr, k.turbo != null);
    }
    const ik = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x)));
    const zero = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&@as(i32, 0))));
    const at = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&@as(i32, keys - rows - 30))));
    const pt = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(&table)));
    const pk8_buf = try cuda.DeviceBuffer.alloc(gpu.d, want.len);
    const pk8 = try bufs.keep(pk8_buf);
    const pk16 = try bufs.keep(try cuda.DeviceBuffer.alloc(gpu.d, back.len * 2));
    for ([_]u64{ pk8, pk16 }, [_]usize{ want.len, back.len * 2 }) |b, n| try gpu.d.check(gpu.d.api.cuMemsetD8Async(b, 0x5a, n, s.handle), "cuMemsetD8Async");
    try k.writeKeys(s, ik, pk8, zero, pt, step_rows * row8, keys, false);
    try k.writeKeys(s, ik, pk16, zero, pt, step_rows * d * 2, keys, true);
    try s.synchronize();
    const got8 = try a.alloc(u8, want.len);
    try cuda.memory.download(gpu.d, pk8, got8);
    try check.sameBytes("glm-kv4-rows: index keys on pages versus the host's", got8, want);
    const got16 = try a.alloc(u16, back.len);
    try cuda.memory.download(gpu.d, pk16, std.mem.sliceAsBytes(got16));
    try check.sameBytes("glm-kv4-rows: index keys' values in bf16 versus the host's", std.mem.sliceAsBytes(got16), std.mem.sliceAsBytes(back));

    const inv = try a.alloc(f32, 32);
    for (inv, 0..) |*v, i| v.* = std.math.pow(f32, 10000, -@as(f32, @floatFromInt(i)) / 32);
    const q = try a.alloc(u16, rows * 32 * d);
    for (q) |*v| v.* = bf(rng.floatNorm(f32));
    const wts = try a.alloc(u16, rows * 160);
    for (wts) |*v| v.* = bf(rng.floatNorm(f32));
    const qi = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(q)));
    const w = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(wts)));
    const freq = try bufs.keep(try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(inv)));
    try k.turnQueries(s, qi, at, rows, 32, 64, freq);
    const n = rows * keys * 4;
    const out = try bufs.keep(try cuda.DeviceBuffer.alloc(gpu.d, n));
    const plain = try a.alloc(u8, n);
    const eight = try a.alloc(u8, n);
    const scale: f32 = 0.0883883461;
    const head: f32 = 0.176776692;
    try ix.scoresTiles(s, qi, w, 160, pk16, out, at, rows, keys, keys / 64, scale, head, 32, pt, step_rows * d * 2, 2, .{ .pool = 1, .topk = 2048 });
    try s.synchronize();
    try cuda.memory.download(gpu.d, out, plain);
    for ([_]usize{ 1, 4, 16 }) |loop| {
        try gpu.d.check(gpu.d.api.cuMemsetD8Async(out, 0xff, n, s.handle), "cuMemsetD8Async");
        try k.scores(s, qi, w, 160, pk8, out, at, rows, keys, keys / 64, scale, head, 32, pt, step_rows * row8, loop);
        try s.synchronize();
        try cuda.memory.download(gpu.d, out, eight);
        try check.sameBytes("glm-kv4-rows: scores over 8-bit keys versus bf16 keys of their values", eight, plain);
    }
    for (0..keys) |i| got8[slotOf(i) * row8 + 7] ^= 0x10; // a control: one code of every key
    try pk8_buf.upload(0, got8);
    try k.scores(s, qi, w, 160, pk8, out, at, rows, keys, keys / 64, scale, head, 32, pt, step_rows * row8, 4);
    try s.synchronize();
    try cuda.memory.download(gpu.d, out, eight);
    try check.expect(!std.mem.eql(u8, eight, plain), "glm-kv4-rows: changed key codes pass unseen", .{});
    check.pass("glm-kv4-rows: {d} {s} index keys equal the host's bytes on pages, and their scores for {d} rows equal bf16 keys' of the same values; a changed code is seen", .{ keys, if (k.turbo != null) "int8" else "e4m3", rows });
}
