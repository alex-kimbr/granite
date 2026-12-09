#[compute]
#version 460

// Granite v1.0 GPU-Driven Cluster-DAG Culler + Conservative Power-of-Two Hi-Z + Indirect Stream Compactor
// Uses 2D compute dispatch (X = clusters, Y = instances) with push-constant offsets so D3D12's 65535
// max groups per dimension is NEVER exceeded and uint32 job counts NEVER overflow.

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct GroupGpu {
    vec4 sphere;          // xyz = center (mesh-local), w = radius
    float error;          // FLT_MAX for terminal roots
    int depth;
    uint cluster_offset;
    uint cluster_count;
};

struct ClusterGpu {
    vec4 sphere;          // xyz = center (mesh-local), w = radius
    vec4 cone_apex_cut;   // xyz = apex, w = cutoff (> 1.0 = disabled)
    vec4 cone_axis_ref;   // xyz = axis, w = bitcast int refined_group
    uint group_id;
    uint index_offset;
    uint index_count;
    uint vertex_count;
};

struct InstanceGpu {
    vec4 row0;            // [m00, m01, m02, tx]
    vec4 row1;            // [m10, m11, m12, ty]
    vec4 row2;            // [m20, m21, m22, tz]
    vec4 scale_meta;      // x = max_scale, y = det_sign (+1 or -1), zw = reserved
};

// Matches VkDrawIndirectCommand / D3D12_DRAW_ARGUMENTS (16 bytes)
struct DrawIndirectCmd {
    uint vertex_count;
    uint instance_count;
    uint first_vertex;
    uint first_instance;
};

layout(set = 0, binding = 0, std430) readonly buffer GroupsBuf {
    GroupGpu groups[];
};

layout(set = 0, binding = 1, std430) readonly buffer ClustersBuf {
    ClusterGpu clusters[];
};

layout(set = 0, binding = 2, std430) readonly buffer InstancesBuf {
    InstanceGpu instances[];
};

layout(set = 0, binding = 3, std430) readonly buffer ClusterIndicesBuf {
    uint cluster_indices[];
};

// Full 32-bit compacted visible vertex stream: uvec4(vertex_id, inst_id, cluster_id, 0u)
layout(set = 0, binding = 4, std430) writeonly buffer VisibleStreamBuf {
    uvec4 visible_stream[];
};

layout(set = 0, binding = 5, std430) buffer IndirectCmdBuf {
    DrawIndirectCmd indirect_cmd;
};

layout(set = 0, binding = 6, std430) buffer CountersBuf {
    uint active_clusters;
    uint active_triangles;
    uint frustum_culled;
    uint cone_culled;
    uint hiz_culled;
    uint overflow_dropped;
    uint stream_cursor;   // Monotonic allocator cursor (never wrapped, never decremented!)
    uint _pad0;
};

layout(set = 0, binding = 7, std140) uniform IndirectCullUniforms {
    mat4 view_proj;
    vec4 cam_pos_proj;        // xyz = cam_world, w = proj_y * 0.5
    vec4 thresh_near_ortho;   // x = error_threshold, y = znear_world, z = ortho_half_height, w = is_ortho (>0.5)
    uvec4 counts_flags;       // x = cluster_count, y = instance_count, z = flags (1=frustum, 2=cone, 4=hiz), w = max_stream_verts
    uvec4 hiz_meta;           // x = scene_w, y = scene_h, z = hiz_mip_count, w = reserved
    vec4 frustum_planes[6];   // inward world-space planes
};

layout(set = 0, binding = 8) uniform sampler2D u_hiz_pyramid;

layout(push_constant, std430) uniform DispatchOffsets {
    uvec4 base; // x = cluster_base, y = instance_base, zw = reserved
} pc;

vec3 xform_point(InstanceGpu inst, vec3 p) {
    return vec3(
        dot(inst.row0.xyz, p) + inst.row0.w,
        dot(inst.row1.xyz, p) + inst.row1.w,
        dot(inst.row2.xyz, p) + inst.row2.w
    );
}

mat3 inst_basis(InstanceGpu inst) {
    return mat3(
        vec3(inst.row0.x, inst.row1.x, inst.row2.x),
        vec3(inst.row0.y, inst.row1.y, inst.row2.y),
        vec3(inst.row0.z, inst.row1.z, inst.row2.z)
    );
}

float project_error_world(InstanceGpu inst, vec4 local_sphere, float local_err) {
    if (local_err >= 1.0e30) return 1.0e38;
    if (local_err <= 0.0) return 0.0;
    float s = inst.scale_meta.x;
    if (thresh_near_ortho.w > 0.5) {
        return (local_err * s) / max(thresh_near_ortho.z, 1.0e-5);
    }
    vec3 world_c = xform_point(inst, local_sphere.xyz);
    float world_r = local_sphere.w * s;
    float dist = length(world_c - cam_pos_proj.xyz);
    float denom = max(dist - world_r, thresh_near_ortho.y);
    return ((local_err * s) / denom) * cam_pos_proj.w;
}

bool outside_frustum_world(vec3 world_c, float world_r) {
    for (int i = 0; i < 6; ++i) {
        if (dot(frustum_planes[i].xyz, world_c) + frustum_planes[i].w < -world_r) {
            return true;
        }
    }
    return false;
}

// Affine-invariant instance-local normal cone culling (exact under arbitrary non-uniform scale & shear!)
bool backface_culled_local(InstanceGpu inst, ClusterGpu c) {
    if (thresh_near_ortho.w > 0.5) return false; // Cone test uses perspective eye ray; disabled for ortho
    float cutoff = c.cone_apex_cut.w;
    if (cutoff > 1.0) return false;
    if (inst.scale_meta.y < 0.0) return false; // Mirrored transform: skip cone cull safely
    mat3 M = inst_basis(inst);
    float det = determinant(M);
    if (abs(det) < 1.0e-8) return false;
    vec3 t = vec3(inst.row0.w, inst.row1.w, inst.row2.w);
    vec3 cam_local = inverse(M) * (cam_pos_proj.xyz - t);
    vec3 v = c.cone_apex_cut.xyz - cam_local;
    float len2 = dot(v, v);
    if (len2 < 1.0e-10) return false;
    return dot(v, c.cone_axis_ref.xyz) >= cutoff * sqrt(len2);
}

// Exact integer texelFetch conservative reverse-Z Hi-Z occlusion test on Power-of-Two pyramid!
bool hiz_occluded_world(vec3 world_c, float world_r) {
    vec3 to_c = world_c - cam_pos_proj.xyz;
    float dist = length(to_c);
    if (dist <= world_r + thresh_near_ortho.y * 2.0) {
        return false; // Camera is inside or touching sphere
    }

    vec2 uv_min = vec2(1.0);
    vec2 uv_max = vec2(0.0);
    float max_z = 0.0; // Reverse-Z: largest Z = closest point to camera

    for (int i = 0; i < 8; ++i) {
        vec3 off = vec3(
            ((i & 1) != 0) ? world_r : -world_r,
            ((i & 2) != 0) ? world_r : -world_r,
            ((i & 4) != 0) ? world_r : -world_r
        );
        vec4 clip = view_proj * vec4(world_c + off, 1.0);
        if (clip.w <= 1.0e-4) {
            return false; // Crosses near plane -> never cull
        }
        vec3 ndc = clip.xyz / clip.w;
        vec2 uv = ndc.xy * 0.5 + 0.5;
        uv_min = min(uv_min, uv);
        uv_max = max(uv_max, uv);
        max_z = max(max_z, ndc.z);
    }

    uv_min = clamp(uv_min, vec2(0.0), vec2(1.0));
    uv_max = clamp(uv_max, vec2(0.0), vec2(1.0));

    ivec2 src_sz = ivec2(hiz_meta.xy);
    ivec2 px_min = clamp(ivec2(floor(uv_min * vec2(src_sz))), ivec2(0), max(src_sz - ivec2(1), ivec2(0)));
    ivec2 px_max = clamp(ivec2(floor(uv_max * vec2(src_sz))), ivec2(0), max(src_sz - ivec2(1), ivec2(0)));

    // Map source pixels to Power-of-Two Hi-Z Mip 0 (exact 2:1 uniform stride!)
    ivec2 h0_min = px_min >> 1;
    ivec2 h0_max = px_max >> 1;
    ivec2 span = h0_max - h0_min;
    int max_span = max(span.x, span.y);
    int max_mip = max(int(hiz_meta.z) - 1, 0);
    int mip = (max_span <= 1) ? 0 : int(ceil(log2(float(max_span))));
    mip = clamp(mip, 0, max_mip);

    ivec2 hm_min = h0_min >> mip;
    ivec2 hm_max = h0_max >> mip;
    if ((hm_max.x - hm_min.x) > 1 || (hm_max.y - hm_min.y) > 1) {
        mip = min(mip + 1, max_mip);
        hm_min = h0_min >> mip;
        hm_max = h0_max >> mip;
    }

    ivec2 mip_limit = max(textureSize(u_hiz_pyramid, mip) - ivec2(1), ivec2(0));
    hm_min = clamp(hm_min, ivec2(0), mip_limit);
    hm_max = clamp(hm_max, ivec2(0), mip_limit);

    float d00 = texelFetch(u_hiz_pyramid, ivec2(hm_min.x, hm_min.y), mip).r;
    float d10 = texelFetch(u_hiz_pyramid, ivec2(hm_max.x, hm_min.y), mip).r;
    float d01 = texelFetch(u_hiz_pyramid, ivec2(hm_min.x, hm_max.y), mip).r;
    float d11 = texelFetch(u_hiz_pyramid, ivec2(hm_max.x, hm_max.y), mip).r;

    float occluder_z = min(min(d00, d10), min(d01, d11));
    // Relative reverse-Z epsilon works accurately at both 1 m and 5,000 m!
    float eps = max(max_z * 1.0e-3, 1.0e-6);
    return (max_z < occluder_z - eps);
}

void main() {
    uint cluster_count = counts_flags.x;
    uint instance_count = counts_flags.y;
    uint ci = pc.base.x + gl_GlobalInvocationID.x;
    uint inst_id = pc.base.y + gl_GlobalInvocationID.y;
    if (ci >= cluster_count || inst_id >= instance_count) {
        return;
    }

    InstanceGpu inst = instances[inst_id];
    ClusterGpu c = clusters[ci];
    GroupGpu parent_g = groups[c.group_id];
    float thresh = thresh_near_ortho.x;

    if (project_error_world(inst, parent_g.sphere, parent_g.error) <= thresh) {
        return;
    }

    int refined = floatBitsToInt(c.cone_axis_ref.w);
    if (refined >= 0) {
        GroupGpu child_g = groups[uint(refined)];
        if (project_error_world(inst, child_g.sphere, child_g.error) > thresh) {
            return;
        }
    }

    uint flags = counts_flags.z;
    vec3 wc = xform_point(inst, c.sphere.xyz);
    float wr = c.sphere.w * inst.scale_meta.x;

    if ((flags & 1u) != 0u && outside_frustum_world(wc, wr)) {
        atomicAdd(frustum_culled, 1u);
        return;
    }

    if ((flags & 2u) != 0u && backface_culled_local(inst, c)) {
        atomicAdd(cone_culled, 1u);
        return;
    }

    if ((flags & 4u) != 0u && hiz_meta.z > 0u && hiz_occluded_world(wc, wr)) {
        atomicAdd(hiz_culled, 1u);
        return;
    }

    // Race-free, wrap-free monotonic stream reservation!
    uint max_verts = counts_flags.w;
    if (stream_cursor >= max_verts) {
        atomicAdd(overflow_dropped, 1u);
        return;
    }
    uint base = atomicAdd(stream_cursor, c.index_count);
    if (base >= max_verts || c.index_count > max_verts - base) {
        atomicAdd(overflow_dropped, 1u);
        return;
    }

    // Mirrored instances (det < 0) reverse triangle winding right here so ONE pipeline renders everything cleanly!
    bool flip_winding = (inst.scale_meta.y < 0.0);
    for (uint k = 0u; k + 2u < c.index_count; k += 3u) {
        uint v0 = cluster_indices[c.index_offset + k + 0u];
        uint v1 = cluster_indices[c.index_offset + k + (flip_winding ? 2u : 1u)];
        uint v2 = cluster_indices[c.index_offset + k + (flip_winding ? 1u : 2u)];
        visible_stream[base + k + 0u] = uvec4(v0, inst_id, ci, 0u);
        visible_stream[base + k + 1u] = uvec4(v1, inst_id, ci, 0u);
        visible_stream[base + k + 2u] = uvec4(v2, inst_id, ci, 0u);
    }

    atomicMax(indirect_cmd.vertex_count, base + c.index_count);
    atomicAdd(active_clusters, 1u);
    atomicAdd(active_triangles, c.index_count / 3u);
}
