#[compute]
#version 460

// Granite v1.0 Multi-Instance GPU Cluster-DAG Culler & Indirect Draw Benchmark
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

struct DrawIndexedIndirectCmd {
    uint index_count;
    uint instance_count;
    uint first_index;
    int vertex_offset;
    uint first_instance;  // Full 32-bit instance_id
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

layout(set = 0, binding = 3, std430) writeonly buffer IndirectCmdsBuf {
    DrawIndexedIndirectCmd cmds[];
};

layout(set = 0, binding = 4, std430) buffer CountersBuf {
    uint draw_count;
    uint active_triangles;
    uint frustum_culled;
    uint cone_culled;
};

layout(set = 0, binding = 5, std140) uniform CullUniforms {
    vec4 cam_pos_proj;        // xyz = cam_world, w = proj_y * 0.5
    vec4 thresh_near_ortho;   // x = error_threshold, y = znear_world, z = ortho_half_height, w = is_ortho (>0.5)
    uvec4 counts_flags;       // x = cluster_count, y = instance_count, z = flags (1=frustum, 2=cone), w = max_cmds
    vec4 frustum_planes[6];   // inward world-space planes: dot(p, n) + d >= 0
};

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
        float d = dot(frustum_planes[i].xyz, world_c) + frustum_planes[i].w;
        if (d < -world_r) {
            return true;
        }
    }
    return false;
}

// Affine-invariant instance-local normal cone test (exact under non-uniform scale!)
bool backface_culled_local(InstanceGpu inst, ClusterGpu c) {
    if (thresh_near_ortho.w > 0.5) return false; // Cone test uses perspective eye ray; disabled for ortho
    float cutoff = c.cone_apex_cut.w;
    if (cutoff > 1.0) return false;
    if (inst.scale_meta.y < 0.0) return false;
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
    if ((flags & 1u) != 0u) {
        vec3 wc = xform_point(inst, c.sphere.xyz);
        float wr = c.sphere.w * inst.scale_meta.x;
        if (outside_frustum_world(wc, wr)) {
            atomicAdd(frustum_culled, 1u);
            return;
        }
    }

    if ((flags & 2u) != 0u && backface_culled_local(inst, c)) {
        atomicAdd(cone_culled, 1u);
        return;
    }

    uint slot = atomicAdd(draw_count, 1u);
    atomicAdd(active_triangles, c.index_count / 3u);

    if (slot < counts_flags.w) {
        cmds[slot].index_count = c.index_count;
        cmds[slot].instance_count = 1u;
        cmds[slot].first_index = c.index_offset;
        cmds[slot].vertex_offset = 0;
        cmds[slot].first_instance = inst_id;
    }
}
