//! GLM's MTP draft KV capacity, from the CUDA latent cache's loaded dimensions.

pub fn mtpKv(capacity: usize, c: *const @import("config.zig").Config, kv8: bool) @import("lanes").config.DraftKv {
    return .{
        .bytes = if (c.kv4) capacity * c.latentRowBytes(false) else @import("cuda_latent.zig").cacheBytes(capacity, c.latentRow(), kv8) catch unreachable,
        .dtype = if (c.kv4) .fp4_fp8 else if (kv8) .fp8 else .bf16,
        .scope = .stream_limit,
    };
}
