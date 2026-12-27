//! `glm-synth DIR full|loop`: full GLM at its real widths, 10 layers taken once, or GLM-5.4's 7 with 3 of them twice.
const std = @import("std");
const core = @import("core");
const glm = @import("glm_cuda");
const check = @import("check.zig");
const Out = @import("glm_synth.zig").Out;

const experts = 16;
const vocab = 8192;
const D = 6144;

/// The loop: layers 2 to 4, whose second attends the first's token lists, so its passes keep two apart.
const looped: glm.config_loop.Loop = .{ .prelude = 2, .body = 3, .coda = 2 };
const loop_full = [_]bool{ true, false, true, false, true, true, false };

/// Both take ten layer runs: what one gives against a reference is the other's measure.
fn layersOf(loop: bool) usize {
    return if (loop) loop_full.len else looped.runs();
}

fn indexed(loop: bool, i: usize) bool {
    if (loop) return i >= loop_full.len or loop_full[i];
    return i < 3 or i >= 6 and (i - 6) % 4 == 0 or i == layersOf(false); // the MTP layer has its own
}

fn name(o: *Out, i: usize, module: []const u8) ![]u8 {
    return std.fmt.allocPrint(o.a, "{s}layers.{d}.{s}", .{ o.prefix, i, module });
}

fn ones(o: *Out, i: usize, module: []const u8, n: usize) !void {
    try o.bf16Const(try name(o, i, module), &.{n}, 1.0);
}

fn layer(o: *Out, i: usize, index: bool, dense: bool) !void {
    const linears = [_]struct { []const u8, usize, usize }{ .{ "q_a_proj", 2048, D }, .{ "kv_a_proj_with_mqa", 576, D }, .{ "q_b_proj", 64 * 256, 2048 }, .{ "kv_b_proj", 64 * 448, 512 }, .{ "o_proj", D, 64 * 256 } };
    for (linears) |x| try o.linear(try std.fmt.allocPrint(o.a, "{s}layers.{d}.self_attn.{s}.weight", .{ o.prefix, i, x[0] }), x[1], x[2]);
    try ones(o, i, "self_attn.q_a_layernorm.weight", 2048);
    try ones(o, i, "self_attn.kv_a_layernorm.weight", 512);
    if (index) {
        try o.linear(try name(o, i, "self_attn.indexer.wk.weight"), 128, D);
        try o.linear(try name(o, i, "self_attn.indexer.weights_proj.weight"), 32, D);
        try o.linear(try name(o, i, "self_attn.indexer.wq_b.weight"), 4096, 2048);
        try ones(o, i, "self_attn.indexer.k_norm.weight", 128);
        try o.bf16Const(try name(o, i, "self_attn.indexer.k_norm.bias"), &.{128}, 0.0);
    }
    try ones(o, i, "input_layernorm.weight", D);
    try ones(o, i, "post_attention_layernorm.weight", D);
    if (dense) {
        for ([_]struct { []const u8, usize, usize }{ .{ "mlp.gate_proj", 12288, D }, .{ "mlp.up_proj", 12288, D }, .{ "mlp.down_proj", D, 12288 } }) |x| try o.nvfp4(try name(o, i, x[0]), x[1], x[2]);
        return;
    }
    try o.linear(try name(o, i, "mlp.gate.weight"), experts, D);
    try o.f32s(try name(o, i, "mlp.gate.e_score_correction_bias"), &.{experts}, 0.0, 0.0);
    const mlp = [_]struct { []const u8, usize, usize }{ .{ "gate_proj", 2048, D }, .{ "up_proj", 2048, D }, .{ "down_proj", D, 2048 } };
    for (mlp) |x| try o.linear(try std.fmt.allocPrint(o.a, "{s}layers.{d}.mlp.shared_experts.{s}.weight", .{ o.prefix, i, x[0] }), x[1], x[2]);
    for (0..experts) |e| for (mlp) |x| try o.nvfp4(try std.fmt.allocPrint(o.a, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ o.prefix, i, e, x[0] }), x[1], x[2]);
}

/// GLM-5.4's config.json with this file's counts, its other fields as released.
fn loopConfig(a: std.mem.Allocator, modelopt_block: []const u8) ![]u8 {
    var types: [3]std.ArrayList(u8) = @splat(.empty);
    for (loop_full, 0..) |full, i| {
        const sep = if (i > 0) ", " else "";
        try types[0].print(a, "{s}\"indexed_attention\"", .{sep});
        try types[1].print(a, "{s}\"{s}\"", .{ sep, if (i == 0) "dense" else "sparse" });
        try types[2].print(a, "{s}\"{s}\"", .{ sep, if (full) "full" else "shared" });
    }
    return std.fmt.allocPrint(a,
        \\{{"model_type": "glm_loop", "tie_word_embeddings": false, "text_config": {{"model_type": "glm_loop_text",
        \\"dtype": "bfloat16", "hidden_act": "silu", "scoring_func": "sigmoid", "topk_method": "noaux_tc", "moe_router_dtype": "float32",
        \\"hidden_size": 6144, "intermediate_size": 12288, "moe_intermediate_size": 2048, "num_attention_heads": 64,
        \\"num_key_value_heads": 64, "qk_head_dim": 256, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        \\"q_lora_rank": 2048, "kv_lora_rank": 512, "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048,
        \\"num_experts_per_tok": 8, "n_shared_experts": 1, "n_group": 1, "topk_group": 1, "loop_cycles": 2, "loop_swa_window": 128,
        \\"rope_interleave": true, "indexer_rope_interleave": true, "norm_topk_prob": true, "index_share_for_mtp_iteration": true,
        \\"attention_bias": false, "tie_word_embeddings": false, "rms_norm_eps": 1e-05, "routed_scaling_factor": 2.5,
        \\"rope_parameters": {{"rope_type": "default", "rope_theta": 8000000, "partial_rotary_factor": 1.0, "mrope_section": [8, 12, 12]}},
        \\"num_hidden_layers": {d}, "first_k_dense_replace": 1, "n_routed_experts": {d}, "num_nextn_predict_layers": 1,
        \\"max_position_embeddings": 1048576, "vocab_size": {d}, "eos_token_id": [{d}],
        \\"loop_prelude_layers": {d}, "loop_layers": {d}, "loop_coda_layers": {d},
        \\"layer_types": [{s}], "mlp_layer_types": [{s}], "indexer_types": [{s}]}},
        \\"vision_config": {{"model_type": "glm_loop_vision", "hidden_act": "silu", "attention_bias": true, "depth": 24,
        \\"hidden_size": 1024, "intermediate_size": 4096, "num_heads": 16, "patch_size": 14, "spatial_merge_size": 2,
        \\"temporal_patch_size": 2, "in_channels": 3, "image_size": 448, "out_hidden_size": 6144, "projection_intermediate_size": 10240}}{s}}}
    , .{ loop_full.len, experts, vocab, vocab - 2, looped.prelude, looped.body, looped.coda, types[0].items, types[1].items, types[2].items, modelopt_block });
}

pub fn run(gpu: check.Gpu, out_dir: []const u8, modelopt_block: []const u8, loop: bool) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(54);
    var o: Out = .{ .a = a, .rng = prng.random(), .prefix = if (loop) "model.language_model." else "model." };
    const layers = layersOf(loop);
    try o.bf16(try std.mem.concat(a, u8, &.{ o.prefix, "embed_tokens.weight" }), &.{ vocab, D }, 1.0);
    try o.bf16Const(try std.mem.concat(a, u8, &.{ o.prefix, "norm.weight" }), &.{D}, 1.0);
    try o.linear("lm_head.weight", vocab, D);
    if (loop) for (0..looped.cycles) |r| { // damps spread over (0, 1): a pass left out or taken whole then shows
        try o.bf16(try std.fmt.allocPrint(a, "loop_region_gate_1_{d}.weight", .{r}), &.{ 1, D }, 4.0 / @sqrt(@as(f32, D)));
        try o.bf16(try std.fmt.allocPrint(a, "loop_region_gate_1_{d}.bias", .{r}), &.{1}, 1.0);
    };
    for (0..layers) |i| try layer(&o, i, indexed(loop, i), i == 0);
    try layer(&o, layers, true, false);
    for ([_][]const u8{ "enorm.weight", "hnorm.weight", "shared_head.norm.weight" }) |m| try ones(&o, layers, m, D);
    try o.linear(try name(&o, layers, "eh_proj.weight"), D, 2 * D);

    const cfg = if (loop) try loopConfig(a, modelopt_block) else full: {
        const text = try glm.config_dsa.dsaConfig(a, @intCast(layers), 1, experts, vocab);
        const at = std.mem.indexOf(u8, text, ", \"quantization_config\"") orelse return error.BadConfig; // its EXL3 block, the last key
        break :full try std.mem.concat(a, u8, &.{ text[0..at], modelopt_block, "}" });
    };
    const c = try glm.config_dsa.of(a, cfg);
    try check.expect(c.dsa and c.latentRow() == 576 and !c.exl3 and (c.loop.body > 0) == loop and c.layers == layers, "the config parses as another shape", .{});
    for (0..layers) |i| try check.expect(c.shared.isSet(i) != indexed(loop, i), "layer {d}'s indexer does not match its config", .{i});
    try std.Io.Dir.cwd().createDirPath(gpu.io, out_dir);
    try std.Io.Dir.cwd().writeFile(gpu.io, .{ .sub_path = try std.fs.path.join(a, &.{ out_dir, "config.json" }), .data = cfg });
    try core.shard_edit.create(gpu.gpa, try std.fs.path.join(a, &.{ out_dir, "model.safetensors" }), &.{.{ "format", "pt" }}, o.list.items);
    var bytes: usize = 0;
    for (o.list.items) |t| bytes += t.bytes.len;
    check.pass("glm-synth: {d} tensors, {d} MiB, {s} at 6144 with {d} layers in {d} runs and MTP, {d} experts, vocabulary {d}, in {s}", .{ o.list.items.len, bytes >> 20, if (loop) "GLM-5.4" else "full GLM", layers, looped.runs(), experts, vocab, out_dir });
}
