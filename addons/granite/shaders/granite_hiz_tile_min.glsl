#[compute]
#version 460

// Granite v1.2 Hardware Hi-Z Coalesced Warp-Per-Tile MIN Reduction Shader
// Downsamples Godot's full-res resolved Reverse-Z depth buffer into a compact 256x128 conservative
// MIN-depth buffer (128 KB) in ONE compute pass (~0.02-0.04 ms on RTX 5060 Ti).
// Each 8x4 (32-thread) workgroup cooperatively reduces ONE output tile with 100% stride-1 coalesced
// texture fetches and exact ceiling pixel bounds so even a 1-pixel foliage/fence gap yields min_z = 0.0 (far).

layout(local_size_x = 8, local_size_y = 4, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D u_scene_depth;

layout(set = 0, binding = 1, std430) writeonly buffer TileMinBuf {
    float tile_min[];
};

layout(push_constant, std430) uniform PushParams {
    ivec2 src_size;
    ivec2 dst_size;
} pc;

shared float s_min[32];

void main() {
    ivec2 tile = ivec2(gl_WorkGroupID.xy);
    if (tile.x >= pc.dst_size.x || tile.y >= pc.dst_size.y) {
        return;
    }

    int max_x = max(pc.src_size.x - 1, 0);
    int max_y = max(pc.src_size.y - 1, 0);

    int x0 = (tile.x * pc.src_size.x) / pc.dst_size.x;
    int x1 = ((tile.x + 1) * pc.src_size.x + pc.dst_size.x - 1) / pc.dst_size.x;
    int y0 = (tile.y * pc.src_size.y) / pc.dst_size.y;
    int y1 = ((tile.y + 1) * pc.src_size.y + pc.dst_size.y - 1) / pc.dst_size.y;

    x0 = clamp(x0, 0, max_x);
    x1 = clamp(max(x1, x0 + 1), 1, max(pc.src_size.x, 1));
    y0 = clamp(y0, 0, max_y);
    y1 = clamp(max(y1, y0 + 1), 1, max(pc.src_size.y, 1));

    float local_min = 1.0; // Reverse-Z: 1.0 = near, 0.0 = far
    for (int y = y0 + int(gl_LocalInvocationID.y); y < y1; y += 4) {
        for (int x = x0 + int(gl_LocalInvocationID.x); x < x1; x += 8) {
            local_min = min(local_min, texelFetch(u_scene_depth, ivec2(x, y), 0).r);
        }
    }

    uint lid = gl_LocalInvocationIndex;
    s_min[lid] = local_min;
    barrier();
    if (lid < 16u) s_min[lid] = min(s_min[lid], s_min[lid + 16u]);
    barrier();
    if (lid < 8u)  s_min[lid] = min(s_min[lid], s_min[lid + 8u]);
    barrier();
    if (lid < 4u)  s_min[lid] = min(s_min[lid], s_min[lid + 4u]);
    barrier();
    if (lid < 2u)  s_min[lid] = min(s_min[lid], s_min[lid + 2u]);
    barrier();

    if (lid == 0u) {
        tile_min[tile.y * pc.dst_size.x + tile.x] = min(s_min[0], s_min[1]);
    }
}
