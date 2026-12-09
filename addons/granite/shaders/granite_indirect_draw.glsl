#[vertex]
#version 460

// Granite v1.0 Zero-CPU GPU-Driven Indirect Vertex Shader
// Pulls compacted visible cluster vertices directly via gl_VertexIndex (100% D3D12 + Vulkan portable!).
// Transforms normals via exact cofactor matrix so non-uniform and mirrored scales shade accurately.

struct VertexGpu {
    vec4 pos_u;     // xyz = position, w = uv.x
    vec4 norm_v;    // xyz = normal,   w = uv.y
};

struct InstanceGpu {
    vec4 row0;      // [m00, m01, m02, tx]
    vec4 row1;      // [m10, m11, m12, ty]
    vec4 row2;      // [m20, m21, m22, tz]
    vec4 scale_meta;// x = max_scale, y = det_sign (+1 or -1)
};

layout(set = 0, binding = 0, std430) readonly buffer VerticesBuf {
    VertexGpu vertices[];
};

layout(set = 0, binding = 1, std430) readonly buffer InstancesBuf {
    InstanceGpu instances[];
};

layout(set = 0, binding = 2, std430) readonly buffer VisibleStreamBuf {
    uvec4 visible_stream[];
};

layout(set = 0, binding = 3, std140) uniform DrawUniforms {
    mat4 view_proj;
    vec4 sun_dir_energy;    // xyz = normalized to-sun dir, w = energy
    vec4 base_albedo_debug; // rgb = base albedo tint, w = debug_mode (0=shaded, 1=cluster colors)
};

layout(location = 0) out vec3 v_world_normal;
layout(location = 1) out vec2 v_uv;
layout(location = 2) flat out uint v_cluster_id;

vec3 xform_point(InstanceGpu inst, vec3 p) {
    return vec3(
        dot(inst.row0.xyz, p) + inst.row0.w,
        dot(inst.row1.xyz, p) + inst.row1.w,
        dot(inst.row2.xyz, p) + inst.row2.w
    );
}

vec3 xform_normal(InstanceGpu inst, vec3 n) {
    vec3 c0 = vec3(inst.row0.x, inst.row1.x, inst.row2.x);
    vec3 c1 = vec3(inst.row0.y, inst.row1.y, inst.row2.y);
    vec3 c2 = vec3(inst.row0.z, inst.row1.z, inst.row2.z);
    // Cofactor matrix = det(M) * M^{-T}; multiply by sign(det) to preserve outward normal orientation!
    mat3 cof = mat3(cross(c1, c2), cross(c2, c0), cross(c0, c1));
    float sgn = (inst.scale_meta.y < 0.0) ? -1.0 : 1.0;
    return (cof * n) * sgn;
}

void main() {
    uvec4 entry = visible_stream[gl_VertexIndex];
    uint vid = entry.x;
    uint inst_id = entry.y;
    uint cluster_id = entry.z;

    VertexGpu v = vertices[vid];
    InstanceGpu inst = instances[inst_id];

    vec3 wp = xform_point(inst, v.pos_u.xyz);
    vec3 wn = xform_normal(inst, v.norm_v.xyz);
    float nlen = length(wn);
    v_world_normal = (nlen > 1.0e-5) ? (wn / nlen) : vec3(0.0, 1.0, 0.0);
    v_uv = vec2(v.pos_u.w, v.norm_v.w);
    v_cluster_id = cluster_id;

    gl_Position = view_proj * vec4(wp, 1.0);
}

#[fragment]
#version 460

layout(location = 0) in vec3 v_world_normal;
layout(location = 1) in vec2 v_uv;
layout(location = 2) flat in uint v_cluster_id;

layout(set = 0, binding = 3, std140) uniform DrawUniforms {
    mat4 view_proj;
    vec4 sun_dir_energy;
    vec4 base_albedo_debug;
};

layout(location = 0) out vec4 frag_color;

vec3 hash_cluster_color(uint cid) {
    uint h = (cid + 1u) * 0x9E3779B1u;
    h ^= h >> 16u;
    h *= 0x7FEB352Du;
    h ^= h >> 15u;
    h *= 0x846CA68Bu;
    h ^= h >> 16u;
    float hue = float(h & 0xFFFFu) / 65535.0 * 6.0;
    float sat = 0.62 + 0.28 * (float((h >> 16u) & 0xFFu) / 255.0);
    float val = 0.68 + 0.28 * (float((h >> 24u) & 0xFFu) / 255.0);
    float c = val * sat;
    float x = c * (1.0 - abs(mod(hue, 2.0) - 1.0));
    float m = val - c;
    vec3 rgb;
    if (hue < 1.0)      rgb = vec3(c, x, 0.0);
    else if (hue < 2.0) rgb = vec3(x, c, 0.0);
    else if (hue < 3.0) rgb = vec3(0.0, c, x);
    else if (hue < 4.0) rgb = vec3(0.0, x, c);
    else if (hue < 5.0) rgb = vec3(x, 0.0, c);
    else                rgb = vec3(c, 0.0, x);
    return rgb + vec3(m);
}

void main() {
    float nlen = length(v_world_normal);
    vec3 n = (nlen > 1.0e-5) ? (v_world_normal / nlen) : vec3(0.0, 1.0, 0.0);
    vec3 l = sun_dir_energy.xyz;
    float llen = length(l);
    l = (llen > 1.0e-5) ? (l / llen) : normalize(vec3(0.5, 0.8, 0.3));

    float ndl = max(dot(n, l), 0.0);
    float hemi = n.y * 0.5 + 0.5;
    vec3 sky_ambient = mix(vec3(0.18, 0.16, 0.14), vec3(0.38, 0.48, 0.62), hemi);

    vec3 albedo = (base_albedo_debug.w > 0.5) ? hash_cluster_color(v_cluster_id) : base_albedo_debug.rgb;
    vec3 lit = albedo * (sky_ambient + vec3(1.0, 0.94, 0.84) * ndl * sun_dir_energy.w);
    frag_color = vec4(clamp(lit, vec3(0.0), vec3(4.0)), 1.0);
}
