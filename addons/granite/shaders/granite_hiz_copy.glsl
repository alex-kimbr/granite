#[compute]
#version 460

// Granite v1.0 Hi-Z Pyramid Pass 0:
// Safely samples Godot's resolved reverse-Z scene depth buffer via texelFetch (mip 0, no hardware depth mipmapping!)
// and writes a conservative 2x2 min-reduction into a Power-of-Two Hi-Z Mip 0 (R32_SFLOAT).
// Texels outside the valid half-res coverage region [0..ceil(src/2)) are padded with 0.0 (reverse-Z far plane)
// so every subsequent power-of-two downsample and integer texelFetch query is 100% mathematically conservative!

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D u_scene_depth;
layout(set = 0, binding = 1, r32f) writeonly uniform image2D u_hiz_mip0;

layout(push_constant, std430) uniform PushParams {
    ivec2 src_size;
    ivec2 dst_size;
} pc;

void main() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    if (gid.x >= pc.dst_size.x || gid.y >= pc.dst_size.y) {
        return;
    }

    // Valid half-res footprint with exact 2:1 uniform stride (covers odd last row/column without dropping it!)
    ivec2 valid_size = (pc.src_size + ivec2(1)) >> 1;
    if (gid.x >= valid_size.x || gid.y >= valid_size.y) {
        // Reverse-Z far plane (0.0) is strictly conservative: can never falsely occlude any cluster
        imageStore(u_hiz_mip0, gid, vec4(0.0, 0.0, 0.0, 0.0));
        return;
    }

    ivec2 max_src = max(pc.src_size - ivec2(1), ivec2(0));
    ivec2 base = gid * 2;
    float d00 = texelFetch(u_scene_depth, clamp(base + ivec2(0, 0), ivec2(0), max_src), 0).r;
    float d10 = texelFetch(u_scene_depth, clamp(base + ivec2(1, 0), ivec2(0), max_src), 0).r;
    float d01 = texelFetch(u_scene_depth, clamp(base + ivec2(0, 1), ivec2(0), max_src), 0).r;
    float d11 = texelFetch(u_scene_depth, clamp(base + ivec2(1, 1), ivec2(0), max_src), 0).r;

    float min_z = min(min(d00, d10), min(d01, d11));
    imageStore(u_hiz_mip0, gid, vec4(min_z, 0.0, 0.0, 0.0));
}
