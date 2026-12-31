//! GLM's CUDA admission from config.json: TFQ by its files, EXL3 by its block, the rest ModelOpt.
const std = @import("std");
const core = @import("core");
const exl3 = @import("cuda_exl3.zig");
const formats = @import("cuda_formats.zig");

/// Whether the engine reads this checkpoint; `is_tfq` from cuda_tfq3.isTfq3 (its tables, not config.json).
pub fn admit(gpa: std.mem.Allocator, config_json: []const u8, is_tfq: bool, why: *core.modelopt.Why) !void {
    if (is_tfq or plain(gpa, config_json) or loopFitq(gpa, config_json)) return;
    return if (exl3.isExl3(gpa, config_json)) exl3.admit(gpa, config_json, why) else formats.admit(gpa, config_json, why);
}

/// Which of GLM-5.4's own releases a glm_loop config is: bf16, no quantization named anywhere, or MXFP8 as released.
fn release(gpa: std.mem.Allocator, config_json: []const u8) ?enum { bf16, mxfp8 } {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, config_json, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const root = parsed.value.object;
    const t = root.get("model_type") orelse return null;
    if (t != .string or !std.mem.eql(u8, t.string, @import("config_loop.zig").model_type)) return null;
    const text = root.get("text_config") orelse return null;
    if (text != .object or text.object.contains("quantization_config")) return null;
    return if (releasedMxfp8(root.get("quantization_config") orelse return .bf16)) .mxfp8 else null;
}

/// Whether a config is one of those releases.
pub fn plain(gpa: std.mem.Allocator, config_json: []const u8) bool {
    return release(gpa, config_json) != null;
}

/// `quantization_config` as zai-org writes it: e4m3 codes, a ue8m0 scale to every 1x32 block, the rest bf16.
fn releasedMxfp8(q: std.json.Value) bool {
    if (q != .object) return false;
    inline for (.{ .{ "quant_method", "mxfp8" }, .{ "fmt", "e4m3" }, .{ "scale_fmt", "ue8m0" } }) |w| {
        const v = q.object.get(w[0]) orelse return false;
        if (v != .string or !std.mem.eql(u8, v.string, w[1])) return false;
    }
    const b = q.object.get("weight_block_size") orelse return false;
    if (b != .array or b.array.items.len != 2) return false;
    for (b.array.items, [_]i64{ 1, 32 }) |v, want| if (v != .integer or v.integer != want) return false;
    return true;
}

/// Whether the server takes `dir`: not GLM-5.4's bf16 release (the checks' own), nor MXFP8 without TFQ v6 experts.
pub fn served(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(gpa, &.{ dir, "config.json" }) catch return true;
    defer gpa.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch return true; // the open names it
    defer gpa.free(text);
    if ((release(gpa, text) orelse return true) == .bf16) return false;
    const c = @import("config_dsa.zig").of(gpa, text) catch return true;
    return @import("cuda_tfq6.zig").has(gpa, io, dir, &c);
}

/// GLM-5.4 in FITQ 2.0: the loader refuses the codes and rotations its kernels do not take.
fn loopFitq(gpa: std.mem.Allocator, config_json: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, config_json, .{}) catch return false;
    defer parsed.deinit();
    if (!@import("config.zig").isFitq(exl3.block(parsed.value))) return false;
    const t = parsed.value.object.get("model_type") orelse return false;
    return t == .string and std.mem.eql(u8, t.string, @import("config_loop.zig").model_type);
}

const testing = std.testing;

/// The block of zai-org/GLM-5.4 at e123c583d8, its module list cut.
const released = "\"quantization_config\": {\"activation_scheme\": \"dynamic\", \"fmt\": \"e4m3\", \"modules_to_not_convert\": [\"lm_head\"], \"quant_method\": \"mxfp8\", \"scale_fmt\": \"ue8m0\", \"weight_block_size\": [1, 32]}";

test "GLM-5.4 config: the bf16 and MXFP8 releases are admitted; another type's, or any other block, is not plain" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    try admit(gpa, @embedFile("glm54_config_fixture.json"), false, &why);
    try admit(gpa, "{\"model_type\": \"glm_loop\", \"text_config\": {}, " ++ released ++ "}", false, &why);
    for ([_][]const u8{
        "{\"model_type\": \"glm5_next\", \"text_config\": {}}",
        "{\"model_type\": \"glm_loop\", \"text_config\": {}, \"quantization_config\": {\"quant_method\": \"mxfp8\"}}",
        "{\"model_type\": \"glm_loop\", \"text_config\": {\"quantization_config\": {\"quant_method\": \"awq\"}}}",
        "{\"model_type\": \"glm_loop\"}",
        "{\"model_type\": \"glm5_next\", \"text_config\": {}, " ++ released ++ "}",
        "{\"model_type\": \"glm_loop\", \"text_config\": {}, \"quantization_config\": {\"quant_method\": \"mxfp8\", \"fmt\": \"e4m3\", \"scale_fmt\": \"ue8m0\", \"weight_block_size\": [1, 16]}}",
        "{\"model_type\": \"glm_loop\", \"text_config\": {}, \"quantization_config\": {\"quant_method\": \"mxfp8\", \"fmt\": \"e5m2\", \"scale_fmt\": \"ue8m0\", \"weight_block_size\": [1, 32]}}",
        "{\"model_type\": \"glm_loop\", \"text_config\": {}, \"quantization_config\": {\"quant_method\": \"mxfp8\", \"fmt\": \"e4m3\", \"scale_fmt\": \"bf16\", \"weight_block_size\": [1, 32]}}",
        "[]",
    }) |text| try testing.expect(!plain(gpa, text));
}

/// The quantization block of 0xSero/GLM-5.3-Flash-EXL3-Spark at 2642851741 (its other fields left out).
pub const spark_mul1 =
    \\{"model_type": "glm5_next", "quantization_config": {"quant_method": "exl3", "version": "1.4.4", "bits": 2.05,
    \\ "head_bits": 5, "out_scales": "always", "codebook": "mul1"}}
;

test "GLM EXL3: the CUDA checkpoints served on 2866350d5c are still admitted" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    const kept = [_][]const u8{
        // the Mia-AiLab pack: mcg routed experts, the rest bf16
        \\{"quantization_config": {"quant_method": "exl3", "bits": 4, "codebook": "mcg", "head_bits": 16}}
        ,
        // the 3.5 bpw routed-experts-only pack: an average, no "bits"
        \\{"quantization_config": {"quant_method": "exl3", "avg_bits": 3.5039, "codebook": "mcg", "head_bits": 16, "scope": "glm53_routed_experts_only"}}
        ,
        // GLM-5.3-Flash NVFP4 (ModelOpt), one GB10 and two
        \\{"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "config_groups":
        \\ {"g": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}}}}
        ,
        // ModelOpt MIXED_PRECISION
        \\{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {
        \\ "model.language_model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4", "group_size": 16}}}}
    };
    for (kept) |text| try admit(gpa, text, false, &why);
    // TFQ-4.5bit: its tables decide, whatever config.json declares
    for (kept ++ [_][]const u8{ spark_mul1, "{}" }) |text| try admit(gpa, text, true, &why);
}

test "GLM EXL3: an all-EXL3 mul1 checkpoint is refused by name, before any weight is read" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    try testing.expectError(error.UnsupportedQuant, admit(gpa, spark_mul1, false, &why));
    try testing.expectEqualStrings(exl3.mul1_refusal, why.text());
    // a mul1 block under text_config is the same kind
    try testing.expectError(error.UnsupportedQuant, admit(gpa, "{\"text_config\": {\"quantization_config\": {\"quant_method\": \"exl3\", \"bits\": 4, \"codebook\": \"mul1\"}}}", false, &why));
    try testing.expectEqualStrings(exl3.mul1_refusal, why.text());
}

test "GLM-5.4 config: the server takes a FITQ folder, and the MXFP8 release with its first TFQ v6 expert file, not bf16" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(dir);
    try testing.expect(served(gpa, io, dir)); // no config.json
    const bf16 = @embedFile("glm54_config_fixture.json");
    const mxfp8 = try std.mem.concat(gpa, u8, &.{ "{", released, ",", bf16[1..] });
    defer gpa.free(mxfp8);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = mxfp8 });
    try testing.expect(!served(gpa, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L04.tffp6", .data = "" });
    try testing.expect(!served(gpa, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L03.tffp6", .data = "" });
    try testing.expect(served(gpa, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = bf16 });
    try testing.expect(!served(gpa, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"glm_loop\", \"text_config\": {}, \"quantization_config\": {\"quant_method\": \"fitq\"}}" });
    try testing.expect(served(gpa, io, dir));
}

test "GLM FITQ: GLM-5.4's folder is admitted, another GLM's is refused" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    const block = "\"quantization_config\": {\"quant_method\": \"fitq\", \"manifest\": \"fitq_manifest.json\"}}";
    try admit(gpa, "{\"model_type\": \"glm_loop\", " ++ block, false, &why);
    try testing.expectError(error.NotModelOpt, admit(gpa, "{\"model_type\": \"glm5_next\", " ++ block, false, &why));
}
