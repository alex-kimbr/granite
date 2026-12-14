#pragma once

#include "granite_types.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace granite {

struct BakeConfig {
    uint32_t max_triangles = 128;
    uint32_t max_vertices = 64; // Will be raised automatically if clodDefaultConfig requires more
    float uv_weight = 0.5f;
    float normal_weight = 0.5f;
    float color_weight = 0.25f;
    bool protect_uv_seams = true;
    bool optimize_clusters = true;
    uint32_t bvh_node_width = 8;
};

// Source surface geometry (positions required; normals, tangents, uvs, uv2s, colors, custom0..3 optional)
struct SurfaceInput {
    std::vector<float> positions; // 3 floats per vertex
    std::vector<float> normals;   // 3 floats per vertex (optional, empty if absent)
    std::vector<float> tangents;  // 4 floats per vertex (optional, empty if absent)
    std::vector<float> uvs;       // 2 floats per vertex (optional, empty if absent)
    std::vector<float> uv2s;      // 2 floats per vertex (optional lightmap UV2, empty if absent)
    std::vector<float> colors;    // 4 floats RGBA per vertex (optional, empty if absent)
    std::vector<float> custom[4]; // 4 floats per vertex per CUSTOM0..3 channel (optional, empty if absent)
    std::vector<uint32_t> indices; // 3 uint32 per triangle
    std::string material_name;
};

// Baked Granite surface: static vertex pool + multi-LOD cluster DAG + BVH + streaming pages
struct SurfaceDag {
    // Original vertex buffers (indexed directly by cluster_indices — zero vertex re-upload per frame!)
    uint32_t vertex_count = 0;
    uint32_t original_triangle_count = 0;
    uint32_t level_count = 0;
    uint32_t max_cut_indices = 0;       // Safe upper bound on emitted indices for one cut
    uint32_t total_cluster_indices = 0; // Total uint32 indices across all pages (including non-resident pages)
    bool pages_compressed = true;       // Whether on-disk v3 page payloads are meshopt-compressed
    uint64_t residency_generation = 1;  // Incremented on install_surface_page / evict_surface_page

    // Bounds of the whole surface in local space
    float aabb_min[3] = {0, 0, 0};
    float aabb_max[3] = {0, 0, 0};

    std::vector<float> positions; // 3 * vertex_count
    std::vector<float> normals;   // 3 * vertex_count (or empty)
    std::vector<float> tangents;  // 4 * vertex_count (or empty)
    std::vector<float> uvs;       // 2 * vertex_count (or empty)
    std::vector<float> uv2s;      // 2 * vertex_count (or empty)
    std::vector<float> colors;    // 4 * vertex_count (or empty)
    std::vector<float> custom[4]; // 4 * vertex_count per CUSTOM0..3 channel (or empty)

    // Cluster DAG + BVH acceleration structure (std430 GPU-ready!)
    std::vector<GroupGpu> groups;
    std::vector<ClusterGpu> clusters;
    std::vector<NodeGpu> bvh_nodes;

    // Out-of-core per-page triangle index storage (real memory management!):
    // page_indices[pi] holds pages[pi].index_count uint32 indices when page_resident[pi] == 1,
    // and is EMPTY (0 heap bytes allocated!) when evicted or still on disk.
    // Within page pi, cluster c's indices live at local offset (c.index_offset - pages[pi].index_offset).
    std::vector<std::vector<uint32_t>> page_indices;

    // Out-of-core streaming page metadata (populated by build_surface_pages / v3 loader)
    std::vector<PageDesc> pages;
    std::vector<uint32_t> group_to_page; // Parallel to groups[] -> owning page index
    std::vector<uint8_t> page_resident;  // Parallel to pages[] -> 1 if resident in RAM, 0 if on disk

    std::string material_name;
};

// Safely look up a cluster's resident triangle index pointer (returns nullptr if page is non-resident or invalid)
inline const uint32_t* get_cluster_indices(const SurfaceDag& dag, const ClusterGpu& c) {
    if (c.index_count == 0) return nullptr;
    if (c.group_id >= dag.group_to_page.size()) return nullptr;
    const uint32_t pi = dag.group_to_page[c.group_id];
    if (pi >= dag.pages.size() || pi >= dag.page_indices.size() || pi >= dag.page_resident.size()) return nullptr;
    if (dag.page_resident[pi] == 0u) return nullptr;
    const PageDesc& pd = dag.pages[pi];
    if (c.index_offset < pd.index_offset) return nullptr;
    const uint32_t local_off = c.index_offset - pd.index_offset;
    const auto& buf = dag.page_indices[pi];
    if (static_cast<size_t>(local_off) + c.index_count > buf.size()) return nullptr;
    return buf.data() + local_off;
}

inline bool is_surface_fully_resident(const SurfaceDag& dag) {
    if (dag.pages.empty()) return dag.clusters.empty();
    if (dag.page_resident.size() != dag.pages.size() || dag.page_indices.size() != dag.pages.size()) return false;
    for (size_t pi = 0; pi < dag.pages.size(); ++pi) {
        if (dag.page_resident[pi] == 0u) return false;
        if (dag.page_indices[pi].size() != dag.pages[pi].index_count) return false;
    }
    return true;
}

inline uint64_t surface_resident_index_bytes(const SurfaceDag& dag) {
    uint64_t bytes = 0;
    for (const auto& pv : dag.page_indices) {
        bytes += static_cast<uint64_t>(pv.capacity()) * sizeof(uint32_t);
    }
    return bytes;
}

struct PageRequest {
    uint32_t page_index = 0;
    float priority = 0.0f; // Higher screen-space error = stream first!
};

struct CutResult {
    std::vector<uint32_t> active_clusters;
    uint32_t active_triangles = 0;
    uint32_t visited_nodes = 0;
    uint32_t frustum_culled_clusters = 0;
    uint32_t cone_culled_clusters = 0;
    // Camera-movement slack floor (mesh-local units): guaranteed minimum camera translation
    // before any tested DAG group/node can cross the error threshold.
    float decision_slack = 0.0f;
    // Streaming pages needed to refine clamped clusters (empty when all pages are resident)
    std::vector<PageRequest> requested_pages;
    uint32_t streaming_clamped_clusters = 0;
    // Highest page index actually referenced by an active cluster in this cut (for LRU touch)
    uint32_t max_used_page = 0;

    // Reusable scratch buffers to avoid per-frame heap allocations during evaluate_cut
    std::vector<uint32_t> scratch_bvh_stack;
    std::vector<float> scratch_page_prio;
};

struct DagValidationReport {
    bool valid = false;
    uint32_t surface_count = 0;
    uint32_t total_groups = 0;
    uint32_t total_clusters = 0;
    uint32_t root_groups = 0;
    uint32_t leaf_clusters = 0;
    uint32_t max_levels = 0;
    bool monotonic_error_ok = true;
    bool hierarchy_depth_ok = true;
    bool indices_in_range_ok = true;
    bool finite_bounds_ok = true;
    bool cut_invariance_ok = true;
    std::vector<std::string> errors;
};

// Bake one surface into a crack-free Nanite-style Cluster LOD DAG using meshoptimizer + clusterlod.h
bool bake_surface(const SurfaceInput& input, const BakeConfig& cfg, SurfaceDag& out_dag, std::string* out_error = nullptr);

// Project a bounding sphere's error metric into normalized screen height [0..inf)
float project_error(float cx, float cy, float cz, float radius, float error, const CameraCutParams& cam);

// Evaluate the crack-free view-dependent cluster DAG cut using the per-level BVH
void evaluate_cut(const SurfaceDag& dag, const CameraCutParams& cam, CutResult& out_cut);

// Evaluate a uniform (camera-independent) crack-free DAG cut at a fixed mesh-space error threshold.
// Used to extract seamless instanced MultiMesh LOD tiers straight from the Cluster DAG.
void evaluate_uniform_lod_cut(const SurfaceDag& dag, float mesh_error_threshold, CutResult& out_cut);

// Deterministic Nanite-style visualization colors:
// 1. Per-cluster high-contrast Murmur3 HSV color
void cluster_debug_color(uint32_t cluster_id, int32_t depth, float out_rgb[3]);
// 2. LOD Level heatmap (depth 0 finest = deep blue/cyan -> green -> yellow -> coarsest root = crimson)
void lod_level_heatmap_color(int32_t depth, uint32_t level_count, float out_rgb[3]);
// 3. Screen-space error heatmap (ratio = projected_error / threshold: 0 = cool blue -> 0.5 = green -> 1.0+ = hot red)
void error_heatmap_color(float error_ratio, float out_rgb[3]);

// Fill a flat triangle index buffer from an evaluated CutResult (zero allocations if capacity reserved)
// Returns number of indices written (always active_triangles * 3).
uint32_t pack_cut_indices(const SurfaceDag& dag, const CutResult& cut, std::vector<uint32_t>& out_indices);

// Pack cut indices directly into raw uint32 byte buffer for RenderingServer::mesh_surface_update_index_region
uint32_t pack_cut_indices_raw(const SurfaceDag& dag, const CutResult& cut, uint32_t* dst, uint32_t dst_capacity);

// Verify mathematical DAG cut invariance (no cluster rendered alongside its ancestor/descendant)
bool verify_cut_invariance(const SurfaceDag& dag, const CutResult& cut, std::string* out_error = nullptr);

// Full structural + mathematical DAG integrity validation (for Editor tools & CI)
DagValidationReport validate_dag(const std::vector<SurfaceDag>& surfaces);

// Build streaming page table for a baked SurfaceDag (Page 0 = coarsest roots, Pages 1..P-1 = finer detail pages)
void build_surface_pages(SurfaceDag& dag, uint32_t target_clusters_per_page = 32);

// Serialize/deserialize a list of SurfaceDag to/from a compact binary .granite byte stream.
// Format v3 uses paged meshopt-compressed layout (reads v1, v2, and v3 transparently).
bool serialize_granite(const std::vector<SurfaceDag>& surfaces, std::vector<uint8_t>& out_bytes, bool compress = true);
bool deserialize_granite(const uint8_t* data, size_t size, std::vector<SurfaceDag>& out_surfaces, std::string* out_error = nullptr);

// Out-of-core seek-based reader abstraction (zero Godot dependency in granite_core)
struct SeekReader {
    uint64_t file_size = 0;
    bool (*read_at)(void* ctx, uint64_t offset, void* dst, size_t len) = nullptr;
    void* ctx = nullptr;
};

// Out-of-core streaming API (Format v3):
// 1a. Load header + DAG metadata + Page 0 (Root Page) only from an in-memory buffer
bool deserialize_granite_streaming_header(const uint8_t* data, size_t size, std::vector<SurfaceDag>& out_surfaces, std::string* out_error = nullptr);
// 1b. True seek-based out-of-core loader: reads ONLY header + metadata + page table + Page 0 from disk/PCK!
bool deserialize_granite_streaming_seek(const SeekReader& sr, std::vector<SurfaceDag>& out_surfaces, std::string* out_error = nullptr);
// 2. Decode a single page payload read at [page.file_offset, page.file_offset + page.compressed_size)
//    Explicitly takes `compressed` (from file flags) and `vertex_count` (validates every decoded index < vertex_count).
bool decode_granite_page(const uint8_t* page_bytes, size_t page_size, uint32_t expected_index_count, uint32_t vertex_count, bool compressed, std::vector<uint32_t>& out_indices, std::string* out_error = nullptr);
// 3. Install or evict a decoded page's cluster indices into a SurfaceDag (frees heap RAM on eviction!)
bool install_surface_page(SurfaceDag& dag, uint32_t page_index, const std::vector<uint32_t>& page_indices);
bool evict_surface_page(SurfaceDag& dag, uint32_t page_index);

// Fast structural safety validator run automatically on load and before GPU use
bool validate_loaded_surface(const SurfaceDag& s, std::string* out_error = nullptr);

// Exact EPOS-14 + iterative containment minimal bounding sphere (guaranteed to enclose every vertex
// with radius <= AABB circumsphere radius, tightening frustum/shadow culling & LOD distances losslessly).
struct BoundingSphere {
    float center[3] = {0.0f, 0.0f, 0.0f};
    float radius = 0.0f;
};
BoundingSphere compute_minimal_bounding_sphere(const float* positions, uint32_t vertex_count);
BoundingSphere compute_minimal_bounding_sphere(const std::vector<SurfaceDag>& surfaces);

// Exact Swept Directional-Light Shadow Frustum Hull:
// Given 8 convex receiver-frustum corners, 6 inward unit camera frustum planes, and unit vector
// `toward_sun` pointing from receiver toward the directional light (all in the same space), builds
// up to 11 inward unit planes (5 light-space slab planes + all camera planes with dot(n, L) >= 0).
// Any sphere strictly outside ANY output plane mathematically CANNOT cast a shadow intersecting the frustum.
uint32_t build_swept_shadow_hull_planes(
    const float frustum_corners[8][3],
    const Plane cam_planes[6],
    const float toward_sun[3],
    Plane out_planes[11]
);

// Mara & McGuire (2013) exact analytical perspective sphere-to-NDC AABB projection (reverse-Z).
// Returns false if the sphere touches/crosses the near plane (must not be occluded); otherwise writes
// conservative [ndc_min_x, ndc_max_x], [ndc_min_y, ndc_max_y], and closest reverse-Z `out_max_z`.
bool project_sphere_ndc_bounds_perspective(
    const float view_center[3],
    float radius,
    float znear,
    float p00, float p11, float p20, float p21, float p22, float p32,
    float out_ndc_min[2],
    float out_ndc_max[2],
    float& out_max_z
);

// Compact L2-cache-resident 256x128 Reverse-Z Conservative MIN-Depth Pyramid (174.8 KB, 9 mips).
// Populated asynchronously from Godot's hardware depth buffer by GraniteHiZProvider (zero GPU sync stall!)
// and queried losslessly by GraniteClusterBatch3D & GraniteMeshInstance3D using an O(1) center-texel
// fast-reject + Mara & McGuire bounds + exact close-occluder parallax safety guards.
struct HiZPyramid {
    static constexpr int kWidth = 256;
    static constexpr int kHeight = 128;
    static constexpr int kMipCount = 9;
    static constexpr int kTotalFloats = 43691; // 32768 + 8192 + 2048 + 512 + 128 + 32 + 8 + 2 + 1
    static constexpr int kMipOffsets[kMipCount] = {0, 32768, 40960, 43008, 43520, 43648, 43680, 43688, 43690};

    float data[kTotalFloats] = {};
    float view_mat[16] = {};   // Column-major world -> Hi-Z view transform
    float cam_pos[3] = {0.0f, 0.0f, 0.0f};
    float cam_fwd[3] = {0.0f, 0.0f, -1.0f};
    float p00 = 1.0f, p11 = 1.0f, p20 = 0.0f, p21 = 0.0f, p22 = 0.0f, p32 = 0.05f;
    float znear = 0.05f;
    float aspect = 16.0f / 9.0f;
    bool is_ortho = false;
    bool valid = false;
    uint64_t frame_id = 0;
    uint64_t generation = 0;

    // Populate Mip 0 (128x64) and build conservative MIN Mips 1..7 (~2 us total).
    void build_from_mip0(const float* mip0_128x64);

    // Conservative MIN depth across inclusive Mip-0 texel rect [tx0..tx1] x [ty0..ty1] (<= 4 L1 reads).
    float sample_rect_min(int tx0, int ty0, int tx1, int ty1) const;

    // Returns true ONLY if the sphere (center ALREADY in Hi-Z view space `cv`, world radius `radius`)
    // is mathematically guaranteed 100% occluded behind opaque geometry even after camera translation `cam_delta`.
    bool is_view_sphere_occluded(const float cv[3], float radius, float cam_delta) const;
};

} // namespace granite
