#[compute]
#version 460

// Granite v1.0 Hi-Z Pyramid Downsample Pass:
// Conservative 2x2 min-reduction from Hi-Z mip[m-1] -> mip[m] (reverse-Z: min = farthest occluder).
// Handles odd source dimensions conservatively including the (2, 2) corner tap.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, r32f) readonly uniform image2D u_src_mip;
layout(set = 0, binding = 1, r32f) writeonly uniform image2D u_dst_mip;

layout(push_constant, std430) uniform PushParams {
    ivec2 src_size;
    ivec2 dst_size;
} pc;

void main() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    if (gid.x >= pc.dst_size.x || gid.y >= pc.dst_size.y) {
        return;
    }

    ivec2 max_src = max(pc.src_size - ivec2(1), ivec2(0));
    ivec2 base = gid * 2;
    float d00 = imageLoad(u_src_mip, clamp(base + ivec2(0, 0), ivec2(0), max_src)).r;
    float d10 = imageLoad(u_src_mip, clamp(base + ivec2(1, 0), ivec2(0), max_src)).r;
    float d01 = imageLoad(u_src_mip, clamp(base + ivec2(0, 1), ivec2(0), max_src)).r;
    float d11 = imageLoad(u_src_mip, clamp(base + ivec2(1, 1), ivec2(0), max_src)).r;

    float min_z = min(min(d00, d10), min(d01, d11));

    bool extra_x = ((pc.src_size.x & 1) != 0) && (gid.x == pc.dst_size.x - 1) && (pc.src_size.x > 1);
    bool extra_y = ((pc.src_size.y & 1) != 0) && (gid.y == pc.dst_size.y - 1) && (pc.src_size.y > 1);

    if (extra_x) {
        float e0 = imageLoad(u_src_mip, clamp(base + ivec2(2, 0), ivec2(0), max_src)).r;
        float e1 = imageLoad(u_src_mip, clamp(base + ivec2(2, 1), ivec2(0), max_src)).r;
        min_z = min(min_z, min(e0, e1));
    }
    if (extra_y) {
        float e0 = imageLoad(u_src_mip, clamp(base + ivec2(0, 2), ivec2(0), max_src)).r;
        float e1 = imageLoad(u_src_mip, clamp(base + ivec2(1, 2), ivec2(0), max_src)).r;
        min_z = min(min_z, min(e0, e1));
    }
    if (extra_x && extra_y) {
        float ec = imageLoad(u_src_mip, clamp(base + ivec2(2, 2), ivec2(0), max_src)).r;
        min_z = min(min_z, ec);
    }

    imageStore(u_dst_mip, gid, vec4(min_z, 0.0, 0.0, 0.0));
}
