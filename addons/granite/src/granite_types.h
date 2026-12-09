#pragma once

#include <cstdint>

namespace granite {

// Binary file header magic: "GRNT" (little-endian)
inline constexpr uint32_t kGraniteMagic = 0x544E5247u;
inline constexpr uint32_t kGraniteVersionV1 = 1u;
inline constexpr uint32_t kGraniteVersionV2 = 2u;
inline constexpr uint32_t kGraniteVersion = 3u;

// Format v2/v3 feature flags
inline constexpr uint32_t kGraniteFlagMeshoptCompressed = 1u << 0;
inline constexpr uint32_t kGraniteFlagPagedStreaming = 1u << 1;

// Out-of-core streaming page descriptor (stored in v3 page table)
struct PageDesc {
    uint32_t surface_index = 0;
    uint32_t page_index = 0;         // 0 = always-resident root page; 1..N-1 = streamable detail pages
    uint64_t file_offset = 0;        // Byte offset of compressed page blob in .granite file
    uint32_t compressed_size = 0;    // Bytes on disk
    uint32_t uncompressed_size = 0;  // Estimated decoded RAM bytes
    uint32_t group_start = 0;        // First GroupGpu index belonging to this page
    uint32_t group_count = 0;        // Number of GroupGpu entries in this page
    uint32_t cluster_start = 0;      // First ClusterGpu index belonging to this page
    uint32_t cluster_count = 0;      // Number of ClusterGpu entries in this page
    uint32_t index_offset = 0;       // Offset in surface cluster_indices where this page's indices live
    uint32_t index_count = 0;        // Number of uint32 indices in this page
    int32_t min_depth = 0;
    int32_t max_depth = 0;
};

// GPU-aligned (std430) bounding sphere + simplification error (32 bytes = 2x vec4)
struct alignas(16) BoundsGpu {
    float center_x;
    float center_y;
    float center_z;
    float radius;

    float error;
    float _pad0;
    float _pad1;
    float _pad2;
};
static_assert(sizeof(BoundsGpu) == 32, "BoundsGpu must match GLSL std430 layout");

// GPU-aligned DAG group descriptor (32 bytes)
// A cluster in group `g` is selected iff:
//   projected_error(groups[g].simplified) > threshold
//   AND (cluster.refined == -1 || projected_error(groups[cluster.refined].simplified) <= threshold)
struct alignas(16) GroupGpu {
    float center_x;
    float center_y;
    float center_z;
    float radius;

    float error;          // FLT_MAX for terminal root groups
    int32_t depth;        // DAG level (0 = finest, max = coarsest)
    uint32_t cluster_offset;
    uint32_t cluster_count;
};
static_assert(sizeof(GroupGpu) == 32, "GroupGpu must match GLSL std430 layout");

// GPU-aligned cluster (meshlet) descriptor (64 bytes = 4x vec4)
struct alignas(16) ClusterGpu {
    float center_x;       // Cluster bounding sphere for frustum culling (group-merged on non-leaf clusters)
    float center_y;
    float center_z;
    float radius;

    float cone_apex_x;    // Backface normal cone for cluster-level cone culling
    float cone_apex_y;
    float cone_apex_z;
    float cone_cutoff;    // > 1.0 means disabled (open/double-sided cluster)

    float cone_axis_x;
    float cone_axis_y;
    float cone_axis_z;
    int32_t refined_group; // Index into GroupGpu[], or -1 for original leaf geometry

    uint32_t group_id;     // Owning GroupGpu index
    uint32_t index_offset; // Offset into surface cluster index pool (uint32 indices into vertex array)
    uint32_t index_count;  // Always multiple of 3 (triangle_count * 3)
    uint32_t vertex_count; // Unique vertices referenced by this cluster
};
static_assert(sizeof(ClusterGpu) == 64, "ClusterGpu must match GLSL std430 layout");

// GPU-aligned BVH node for accelerating DAG traversal (32 bytes = 2x vec4)
struct alignas(16) NodeGpu {
    float center_x;
    float center_y;
    float center_z;
    float radius;

    float error;
    int32_t group_id;      // >= 0 for leaf node, -1 for internal node
    uint32_t child_offset;
    uint32_t child_count;
};
static_assert(sizeof(NodeGpu) == 32, "NodeGpu must match GLSL std430 layout");

// Indirect draw command matching Vulkan VkDrawIndexedIndirectCommand / D3D12 DrawIndexedInstanced (20 bytes)
struct DrawIndexedIndirectCmd {
    uint32_t index_count;
    uint32_t instance_count;
    uint32_t first_index;
    int32_t vertex_offset;
    uint32_t first_instance;
};
static_assert(sizeof(DrawIndexedIndirectCmd) == 20, "DrawIndexedIndirectCmd must be 20 bytes");

// Non-indexed indirect draw command matching Vulkan VkDrawIndirectCommand / D3D12 DrawInstanced (16 bytes)
struct DrawIndirectCmd {
    uint32_t vertex_count;
    uint32_t instance_count;
    uint32_t first_vertex;
    uint32_t first_instance;
};
static_assert(sizeof(DrawIndirectCmd) == 16, "DrawIndirectCmd must be 16 bytes");

// Frustum plane: ax + by + cz + d >= 0 is inside
struct Plane {
    float a, b, c, d;
};

struct CameraCutParams {
    // Camera position in mesh-local space
    float cam_x = 0.0f;
    float cam_y = 0.0f;
    float cam_z = 0.0f;

    // projection[1][1] = cot(fovy / 2) for perspective
    float proj_y = 1.0f;

    // Orthographic camera support: when true, projected_error = error / ortho_half_height
    bool is_orthogonal = false;
    float ortho_half_height = 1.0f;

    // Positive near plane distance in mesh-local space (znear / max_scale)
    float znear_local = 0.05f;

    // Maximum tolerated screen-space error in normalized screen height (pixels / viewport_height)
    // E.g. 1.5 pixels on a 1080p viewport = 1.5f / 1080.0f
    float error_threshold = 1.5f / 1080.0f;

    // Optional 6 frustum planes in mesh-local space (pointing inward)
    bool enable_frustum_cull = false;
    Plane frustum_planes[6] = {};

    // Optional backface normal cone culling
    bool enable_cone_cull = false;
};

} // namespace granite
