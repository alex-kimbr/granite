#include "granite_core.h"

#include "meshoptimizer.h"

#define CLUSTERLOD_IMPLEMENTATION
#include "clusterlod.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace granite {

namespace {

// Hard sanity bounds against hostile/corrupted .granite payloads (prevents OOM aborts when exceptions are disabled)
inline constexpr uint32_t kMaxSurfaces = 4096u;
inline constexpr uint32_t kMaxLevels = 64u;
inline constexpr uint32_t kMaxVerticesPerSurface = 64u * 1024u * 1024u;
inline constexpr uint32_t kMaxGroupsPerSurface = 16u * 1024u * 1024u;
inline constexpr uint32_t kMaxClustersPerSurface = 32u * 1024u * 1024u;
inline constexpr uint32_t kMaxBvhNodesPerSurface = 32u * 1024u * 1024u;
inline constexpr uint32_t kMaxIndicesPerSurface = 256u * 1024u * 1024u;
inline constexpr uint32_t kMaxPagesPerSurface = 1024u * 1024u;
inline constexpr uint32_t kMaxMaterialNameLen = 65536u;

inline bool finite3(float a, float b, float c) {
    return std::isfinite(a) && std::isfinite(b) && std::isfinite(c);
}

// Tests sphere against 6 inward-pointing unit-normal frustum planes.
// Returns true if sphere is strictly outside at least one plane.
// Also outputs `out_margin`: guaranteed lower bound on camera translation distance (in local units)
// before the sphere can cross any frustum plane boundary (entering if outside, exiting if inside).
inline bool sphere_frustum_test(float cx, float cy, float cz, float r, const Plane planes[6], float& out_margin) {
    float min_inside = FLT_MAX;
    float max_outside = 0.0f;
    bool outside = false;
    for (int i = 0; i < 6; ++i) {
        const float dist = planes[i].a * cx + planes[i].b * cy + planes[i].c * cz + planes[i].d;
        const float gap = dist + r;
        if (gap < 0.0f) {
            outside = true;
            max_outside = std::max(max_outside, -gap);
        } else {
            min_inside = std::min(min_inside, gap);
        }
    }
    out_margin = outside ? max_outside : min_inside;
    return outside;
}

inline bool cluster_backface_culled(const ClusterGpu& c, const CameraCutParams& cam) {
    if (c.cone_cutoff > 1.0f) {
        return false;
    }
    const float vx = c.cone_apex_x - cam.cam_x;
    const float vy = c.cone_apex_y - cam.cam_y;
    const float vz = c.cone_apex_z - cam.cam_z;
    const float len2 = vx * vx + vy * vy + vz * vz;
    if (len2 < 1e-10f) {
        return false;
    }
    const float dot = vx * c.cone_axis_x + vy * c.cone_axis_y + vz * c.cone_axis_z;
    // Normal cone test from meshoptimizer: culled if dot(apex - cam, cone_axis) >= cutoff * length
    return dot >= c.cone_cutoff * std::sqrt(len2);
}

template <typename T>
void write_pod(std::vector<uint8_t>& buf, const T& val) {
    const auto* p = reinterpret_cast<const uint8_t*>(&val);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template <typename T>
bool write_vec(std::vector<uint8_t>& buf, const std::vector<T>& v) {
    if (v.size() > std::numeric_limits<uint32_t>::max()) return false;
    const uint32_t count = static_cast<uint32_t>(v.size());
    write_pod(buf, count);
    if (count > 0) {
        const auto* p = reinterpret_cast<const uint8_t*>(v.data());
        buf.insert(buf.end(), p, p + static_cast<size_t>(count) * sizeof(T));
    }
    return true;
}

bool write_string(std::vector<uint8_t>& buf, const std::string& s) {
    if (s.size() > kMaxMaterialNameLen) return false;
    const uint32_t len = static_cast<uint32_t>(s.size());
    write_pod(buf, len);
    if (len > 0) {
        buf.insert(buf.end(), s.begin(), s.end());
    }
    return true;
}

bool write_compressed_verts(std::vector<uint8_t>& buf, const void* data, uint32_t count, uint32_t stride) {
    write_pod(buf, count);
    if (count == 0) return true;
    const size_t bound = meshopt_encodeVertexBufferBound(count, stride);
    std::vector<uint8_t> enc(bound);
    const size_t enc_size = meshopt_encodeVertexBuffer(enc.data(), bound, data, count, stride);
    if (enc_size == 0 || enc_size > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    const uint32_t enc_u32 = static_cast<uint32_t>(enc_size);
    write_pod(buf, enc_u32);
    buf.insert(buf.end(), enc.begin(), enc.begin() + static_cast<ptrdiff_t>(enc_size));
    return true;
}

struct Reader {
    const uint8_t* ptr = nullptr;
    size_t remaining = 0;

    template <typename T>
    bool read_pod(T& out) {
        if (remaining < sizeof(T)) return false;
        std::memcpy(&out, ptr, sizeof(T));
        ptr += sizeof(T);
        remaining -= sizeof(T);
        return true;
    }

    template <typename T>
    bool read_vec(std::vector<T>& out, uint32_t max_count = std::numeric_limits<uint32_t>::max()) {
        uint32_t count = 0;
        if (!read_pod(count)) return false;
        if (count > max_count) return false;
        if (static_cast<size_t>(count) > remaining / sizeof(T)) return false;
        const size_t bytes = static_cast<size_t>(count) * sizeof(T);
        out.resize(count);
        if (bytes > 0) {
            std::memcpy(out.data(), ptr, bytes);
            ptr += bytes;
            remaining -= bytes;
        }
        return true;
    }

    template <typename T>
    bool read_compressed_verts(std::vector<T>& out, uint32_t floats_per_elem = 1, uint32_t max_elems = kMaxVerticesPerSurface) {
        uint32_t elem_count = 0;
        if (!read_pod(elem_count)) return false;
        if (elem_count == 0) {
            out.clear();
            return true;
        }
        if (elem_count > max_elems) return false;
        uint32_t enc_size = 0;
        if (!read_pod(enc_size) || enc_size == 0 || remaining < enc_size) return false;
        const size_t stride = static_cast<size_t>(floats_per_elem) * sizeof(T);
        const size_t total_elems = static_cast<size_t>(elem_count) * floats_per_elem;
        out.resize(total_elems);
        if (meshopt_decodeVertexBuffer(out.data(), elem_count, stride, ptr, enc_size) != 0) {
            out.clear();
            return false;
        }
        ptr += enc_size;
        remaining -= enc_size;
        return true;
    }

    bool read_compressed_indices(std::vector<uint32_t>& out, uint32_t max_count = kMaxIndicesPerSurface) {
        uint32_t count = 0;
        if (!read_pod(count)) return false;
        if (count == 0) {
            out.clear();
            return true;
        }
        if (count > max_count || (count % 3u) != 0u) return false;
        uint32_t enc_size = 0;
        if (!read_pod(enc_size) || enc_size == 0 || remaining < enc_size) return false;
        out.resize(count);
        if (meshopt_decodeIndexBuffer(out.data(), count, sizeof(uint32_t), ptr, enc_size) != 0) {
            out.clear();
            return false;
        }
        ptr += enc_size;
        remaining -= enc_size;
        return true;
    }

    bool read_string(std::string& out) {
        uint32_t len = 0;
        if (!read_pod(len)) return false;
        if (len > kMaxMaterialNameLen || remaining < len) return false;
        out.assign(reinterpret_cast<const char*>(ptr), len);
        ptr += len;
        remaining -= len;
        return true;
    }
};

// Distance margin to the exact threshold flip radius for a bounding sphere with given mesh-space error.
inline float sphere_flip_margin(float cx, float cy, float cz, float radius, float error, const CameraCutParams& cam) {
    if (cam.is_orthogonal || error >= FLT_MAX * 0.5f || error <= 0.0f || cam.error_threshold <= 0.0f) {
        return FLT_MAX;
    }
    const float dx = cx - cam.cam_x;
    const float dy = cy - cam.cam_y;
    const float dz = cz - cam.cam_z;
    const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    const float flip_dist = radius + (error * (cam.proj_y * 0.5f)) / cam.error_threshold;
    return std::fabs(dist - flip_dist);
}

bool build_surface_pages_from_flat(SurfaceDag& dag, const std::vector<uint32_t>& flat_indices, uint32_t target_clusters_per_page) {
    dag.pages.clear();
    dag.page_indices.clear();
    dag.group_to_page.assign(dag.groups.size(), 0u);
    dag.page_resident.clear();
    dag.total_cluster_indices = 0;
    if (dag.groups.empty() || dag.clusters.empty()) {
        return false;
    }

    // Pre-validate every group cluster range and cluster index range BEFORE indexing (blocks legacy v1/v2 OOB!)
    for (const auto& g : dag.groups) {
        if (g.cluster_offset > dag.clusters.size() || g.cluster_count > dag.clusters.size() - g.cluster_offset) {
            return false;
        }
        const uint32_t c_end = g.cluster_offset + g.cluster_count;
        for (uint32_t ci = g.cluster_offset; ci < c_end; ++ci) {
            const auto& c = dag.clusters[ci];
            if (c.index_offset > flat_indices.size() || c.index_count > flat_indices.size() - c.index_offset) {
                return false;
            }
        }
    }

    // Partition groups by depth from coarsest down to finest:
    // Page 0 ALWAYS holds every terminal root group (error >= 1e30) so the mesh is 100% renderable on Frame 0!
    // Pages 1..P-1 hold non-root groups strictly ordered by descending depth (coarsest -> finest).
    std::vector<uint32_t> root_groups;
    std::vector<uint32_t> detail_groups;
    root_groups.reserve(dag.groups.size());
    detail_groups.reserve(dag.groups.size());

    for (uint32_t gi = 0; gi < dag.groups.size(); ++gi) {
        if (dag.groups[gi].error >= 1e30f) {
            root_groups.push_back(gi);
        } else {
            detail_groups.push_back(gi);
        }
    }

    std::stable_sort(detail_groups.begin(), detail_groups.end(), [&](uint32_t a, uint32_t b) {
        if (dag.groups[a].depth != dag.groups[b].depth) {
            return dag.groups[a].depth > dag.groups[b].depth;
        }
        return dag.groups[a].error > dag.groups[b].error;
    });

    std::vector<std::vector<uint32_t>> page_groups;
    page_groups.emplace_back(std::move(root_groups));

    const uint32_t target = std::max<uint32_t>(target_clusters_per_page, 8u);
    size_t idx = 0;
    while (idx < detail_groups.size()) {
        const int32_t cur_depth = dag.groups[detail_groups[idx]].depth;
        std::vector<uint32_t> pg;
        uint32_t c_acc = 0;
        while (idx < detail_groups.size()) {
            const uint32_t gi = detail_groups[idx];
            const int32_t d = dag.groups[gi].depth;
            if (!pg.empty() && d != cur_depth && c_acc >= target) {
                break;
            }
            if (!pg.empty() && d == cur_depth && c_acc >= target * 2u) {
                break;
            }
            pg.push_back(gi);
            c_acc += dag.groups[gi].cluster_count;
            idx++;
        }
        if (!pg.empty()) {
            page_groups.push_back(std::move(pg));
        }
    }

    dag.pages.resize(page_groups.size());
    dag.page_indices.resize(page_groups.size());
    dag.page_resident.assign(page_groups.size(), 1u);

    uint32_t running_index_offset = 0;
    for (uint32_t pi = 0; pi < page_groups.size(); ++pi) {
        PageDesc pd;
        pd.page_index = pi;
        pd.index_offset = running_index_offset;
        pd.min_depth = INT32_MAX;
        pd.max_depth = INT32_MIN;
        uint32_t g_min = UINT32_MAX, c_min = UINT32_MAX;
        uint32_t c_cnt = 0;

        auto& pbuf = dag.page_indices[pi];
        pbuf.clear();

        for (uint32_t gi : page_groups[pi]) {
            dag.group_to_page[gi] = pi;
            const auto& g = dag.groups[gi];
            g_min = std::min(g_min, gi);
            pd.min_depth = std::min(pd.min_depth, g.depth);
            pd.max_depth = std::max(pd.max_depth, g.depth);
            const uint32_t c_end = g.cluster_offset + g.cluster_count;
            for (uint32_t ci = g.cluster_offset; ci < c_end; ++ci) {
                auto& c = dag.clusters[ci];
                c_min = std::min(c_min, ci);
                const uint32_t new_off = running_index_offset + static_cast<uint32_t>(pbuf.size());
                pbuf.insert(
                    pbuf.end(),
                    flat_indices.begin() + static_cast<ptrdiff_t>(c.index_offset),
                    flat_indices.begin() + static_cast<ptrdiff_t>(c.index_offset + c.index_count)
                );
                c.index_offset = new_off;
                c_cnt++;
            }
        }

        pd.group_start = (g_min == UINT32_MAX) ? 0u : g_min;
        pd.group_count = static_cast<uint32_t>(page_groups[pi].size());
        pd.cluster_start = (c_min == UINT32_MAX) ? 0u : c_min;
        pd.cluster_count = c_cnt;
        pd.index_count = static_cast<uint32_t>(pbuf.size());
        pd.uncompressed_size = pd.index_count * static_cast<uint32_t>(sizeof(uint32_t));
        if (pd.min_depth == INT32_MAX) { pd.min_depth = 0; pd.max_depth = 0; }
        running_index_offset += pd.index_count;
        dag.pages[pi] = pd;
    }

    dag.total_cluster_indices = running_index_offset;
    dag.residency_generation++;
    return true;
}

} // namespace

bool validate_loaded_surface(const SurfaceDag& s, std::string* out_error) {
    auto fail = [&](const std::string& msg) -> bool {
        if (out_error) *out_error = msg;
        return false;
    };

    if (s.vertex_count == 0 || s.vertex_count > kMaxVerticesPerSurface) {
        return fail("Invalid vertex_count.");
    }
    const size_t vc = static_cast<size_t>(s.vertex_count);
    if (s.positions.size() != vc * 3u) {
        return fail("Positions buffer length mismatch.");
    }
    if (!s.normals.empty() && s.normals.size() != vc * 3u) return fail("Normals buffer length mismatch.");
    if (!s.tangents.empty() && s.tangents.size() != vc * 4u) return fail("Tangents buffer length mismatch.");
    if (!s.uvs.empty() && s.uvs.size() != vc * 2u) return fail("UV buffer length mismatch.");
    if (!s.uv2s.empty() && s.uv2s.size() != vc * 2u) return fail("UV2 buffer length mismatch.");
    if (!s.colors.empty() && s.colors.size() != vc * 4u) return fail("Colors buffer length mismatch.");
    for (int ch = 0; ch < 4; ++ch) {
        if (!s.custom[ch].empty() && s.custom[ch].size() != vc * 4u) {
            return fail("CUSTOM vertex attribute buffer length mismatch.");
        }
    }

    if (s.level_count == 0 || s.level_count > kMaxLevels) {
        return fail("Invalid level_count (must be 1..64).");
    }
    if (s.groups.empty() || s.groups.size() > kMaxGroupsPerSurface) {
        return fail("Invalid groups count.");
    }
    if (s.clusters.empty() || s.clusters.size() > kMaxClustersPerSurface) {
        return fail("Invalid clusters count.");
    }
    if (s.bvh_nodes.size() > kMaxBvhNodesPerSurface) {
        return fail("Invalid bvh_nodes count.");
    }
    if (s.total_cluster_indices > kMaxIndicesPerSurface) {
        return fail("Invalid total_cluster_indices.");
    }
    if (s.max_cut_indices > kMaxIndicesPerSurface) {
        return fail("Invalid max_cut_indices.");
    }
    if (!finite3(s.aabb_min[0], s.aabb_min[1], s.aabb_min[2]) || !finite3(s.aabb_max[0], s.aabb_max[1], s.aabb_max[2])) {
        return fail("Non-finite surface AABB.");
    }

    if (s.pages.empty() || s.pages.size() > kMaxPagesPerSurface) {
        return fail("Invalid page count.");
    }
    if (s.group_to_page.size() != s.groups.size()) {
        return fail("group_to_page length does not match groups.");
    }
    if (s.page_resident.size() != s.pages.size() || s.page_indices.size() != s.pages.size()) {
        return fail("page_resident or page_indices length mismatch.");
    }

    // Validate pages & resident vertex indices
    for (size_t pi = 0; pi < s.pages.size(); ++pi) {
        const PageDesc& pd = s.pages[pi];
        if (pd.page_index != static_cast<uint32_t>(pi)) {
            return fail("PageDesc.page_index does not match its slot.");
        }
        if ((pd.index_count % 3u) != 0u) {
            return fail("Page index_count is not a multiple of 3.");
        }
        if (pd.min_depth < 0 || pd.max_depth < pd.min_depth || static_cast<uint32_t>(pd.max_depth) >= s.level_count) {
            return fail("Page min_depth/max_depth out of [0, level_count).");
        }
        if (pd.index_offset > s.total_cluster_indices || pd.index_count > s.total_cluster_indices - pd.index_offset) {
            return fail("Page index range exceeds total_cluster_indices.");
        }
        if (s.page_resident[pi] != 0u) {
            const auto& pbuf = s.page_indices[pi];
            if (pbuf.size() != pd.index_count) {
                return fail("Resident page_indices size mismatch.");
            }
            for (uint32_t vid : pbuf) {
                if (vid >= s.vertex_count) {
                    return fail("Resident page contains out-of-range vertex index.");
                }
            }
        }
    }

    // Validate groups
    for (size_t gi = 0; gi < s.groups.size(); ++gi) {
        const GroupGpu& g = s.groups[gi];
        if (!finite3(g.center_x, g.center_y, g.center_z) || !std::isfinite(g.radius) || g.radius < 0.0f) {
            return fail("Group has non-finite or negative bounds.");
        }
        if (std::isnan(g.error) || g.error < 0.0f) {
            return fail("Group has NaN or negative error.");
        }
        if (g.depth < 0 || static_cast<uint32_t>(g.depth) >= s.level_count) {
            return fail("Group depth out of [0, level_count).");
        }
        if (g.cluster_offset > s.clusters.size() || g.cluster_count > s.clusters.size() - g.cluster_offset) {
            return fail("Group cluster range out of bounds.");
        }
        if (s.group_to_page[gi] >= s.pages.size()) {
            return fail("group_to_page entry out of bounds.");
        }
        const uint32_t c_end = g.cluster_offset + g.cluster_count;
        for (uint32_t ci = g.cluster_offset; ci < c_end; ++ci) {
            if (s.clusters[ci].group_id != static_cast<uint32_t>(gi)) {
                return fail("Group cluster range references cluster with mismatched group_id.");
            }
        }
    }

    // Validate clusters
    for (size_t ci = 0; ci < s.clusters.size(); ++ci) {
        const ClusterGpu& c = s.clusters[ci];
        if (!finite3(c.center_x, c.center_y, c.center_z) || !std::isfinite(c.radius) || c.radius < 0.0f) {
            return fail("Cluster has non-finite or negative bounds.");
        }
        if (!finite3(c.cone_apex_x, c.cone_apex_y, c.cone_apex_z) ||
            !finite3(c.cone_axis_x, c.cone_axis_y, c.cone_axis_z) ||
            !std::isfinite(c.cone_cutoff)) {
            return fail("Cluster has non-finite normal cone.");
        }
        if (c.group_id >= s.groups.size()) {
            return fail("Cluster group_id out of bounds.");
        }
        if (c.refined_group != -1) {
            if (c.refined_group < 0 || static_cast<size_t>(c.refined_group) >= s.groups.size()) {
                return fail("Cluster refined_group out of bounds.");
            }
            if (s.groups[c.group_id].depth <= s.groups[static_cast<size_t>(c.refined_group)].depth) {
                return fail("Cluster DAG depth is not strictly decreasing.");
            }
        }
        if ((c.index_count % 3u) != 0u) {
            return fail("Cluster index_count is not a multiple of 3.");
        }
        const uint32_t pi = s.group_to_page[c.group_id];
        const PageDesc& pd = s.pages[pi];
        if (c.index_offset < pd.index_offset ||
            (c.index_offset - pd.index_offset) > pd.index_count ||
            c.index_count > pd.index_count - (c.index_offset - pd.index_offset)) {
            return fail("Cluster index range lies outside its owning page.");
        }
    }

    // Validate BVH nodes (bounds, child ranges, leaf group_id, and 3-color cycle detection!)
    if (!s.bvh_nodes.empty()) {
        if (s.bvh_nodes.size() < s.level_count) {
            return fail("BVH node array smaller than level_count.");
        }
        for (size_t ni = 0; ni < s.bvh_nodes.size(); ++ni) {
            const NodeGpu& n = s.bvh_nodes[ni];
            if (!finite3(n.center_x, n.center_y, n.center_z) || !std::isfinite(n.radius) || n.radius < 0.0f) {
                return fail("BVH node has non-finite or negative bounds.");
            }
            if (std::isnan(n.error) || n.error < 0.0f) {
                return fail("BVH node has NaN or negative error.");
            }
            if (n.group_id >= 0) {
                if (static_cast<size_t>(n.group_id) >= s.groups.size()) {
                    return fail("BVH leaf group_id out of bounds.");
                }
            } else {
                if (n.group_id != -1) {
                    return fail("BVH node has invalid negative group_id.");
                }
                if (n.child_offset > s.bvh_nodes.size() || n.child_count > s.bvh_nodes.size() - n.child_offset) {
                    return fail("BVH internal node child range out of bounds.");
                }
            }
        }

        // Iterative 3-color DFS from roots [0..level_count) to prove strict tree (acyclic + no shared child explosion!)
        std::vector<uint8_t> color(s.bvh_nodes.size(), 0u); // 0=unvisited, 1=visiting, 2=done
        std::vector<std::pair<uint32_t, uint32_t>> stack;
        stack.reserve(64);
        for (uint32_t r = 0; r < s.level_count; ++r) {
            if (color[r] != 0u) return fail("BVH root referenced multiple times.");
            color[r] = 1u;
            stack.push_back({r, 0u});
            while (!stack.empty()) {
                auto& top = stack.back();
                const NodeGpu& n = s.bvh_nodes[top.first];
                if (n.group_id >= 0 || top.second >= n.child_count) {
                    color[top.first] = 2u;
                    stack.pop_back();
                    continue;
                }
                const uint32_t child = n.child_offset + top.second;
                top.second++;
                if (color[child] != 0u) {
                    return fail("Cyclic or DAG-shared BVH child detected.");
                }
                color[child] = 1u;
                stack.push_back({child, 0u});
            }
        }
    }

    return true;
}

bool bake_surface(const SurfaceInput& input, const BakeConfig& cfg, SurfaceDag& out_dag, std::string* out_error) {
    out_dag = SurfaceDag{};

    if (input.positions.empty() || (input.positions.size() % 3) != 0) {
        if (out_error) *out_error = "SurfaceInput.positions must be non-empty and a multiple of 3 floats.";
        return false;
    }
    if (input.indices.empty() || (input.indices.size() % 3) != 0) {
        if (out_error) *out_error = "SurfaceInput.indices must be non-empty and a multiple of 3 uint32s.";
        return false;
    }

    const uint32_t vcount = static_cast<uint32_t>(input.positions.size() / 3);
    const bool has_normals = input.normals.size() == static_cast<size_t>(vcount) * 3;
    const bool has_tangents = input.tangents.size() == static_cast<size_t>(vcount) * 4;
    const bool has_uvs = input.uvs.size() == static_cast<size_t>(vcount) * 2;
    const bool has_uv2s = input.uv2s.size() == static_cast<size_t>(vcount) * 2;
    const bool has_colors = input.colors.size() == static_cast<size_t>(vcount) * 4;
    bool has_custom[4] = {false, false, false, false};
    for (int ch = 0; ch < 4; ++ch) {
        has_custom[ch] = input.custom[ch].size() == static_cast<size_t>(vcount) * 4;
    }

    for (uint32_t idx : input.indices) {
        if (idx >= vcount) {
            if (out_error) *out_error = "SurfaceInput.indices contains out-of-range vertex index.";
            return false;
        }
    }

    out_dag.vertex_count = vcount;
    out_dag.original_triangle_count = static_cast<uint32_t>(input.indices.size() / 3);
    out_dag.positions = input.positions;
    if (has_normals) out_dag.normals = input.normals;
    if (has_tangents) out_dag.tangents = input.tangents;
    if (has_uvs) out_dag.uvs = input.uvs;
    if (has_uv2s) out_dag.uv2s = input.uv2s;
    if (has_colors) out_dag.colors = input.colors;
    for (int ch = 0; ch < 4; ++ch) {
        if (has_custom[ch]) out_dag.custom[ch] = input.custom[ch];
    }
    out_dag.material_name = input.material_name;

    out_dag.aabb_min[0] = out_dag.aabb_min[1] = out_dag.aabb_min[2] = FLT_MAX;
    out_dag.aabb_max[0] = out_dag.aabb_max[1] = out_dag.aabb_max[2] = -FLT_MAX;
    for (uint32_t i = 0; i < vcount; ++i) {
        const float x = input.positions[i * 3 + 0];
        const float y = input.positions[i * 3 + 1];
        const float z = input.positions[i * 3 + 2];
        out_dag.aabb_min[0] = std::min(out_dag.aabb_min[0], x);
        out_dag.aabb_min[1] = std::min(out_dag.aabb_min[1], y);
        out_dag.aabb_min[2] = std::min(out_dag.aabb_min[2], z);
        out_dag.aabb_max[0] = std::max(out_dag.aabb_max[0], x);
        out_dag.aabb_max[1] = std::max(out_dag.aabb_max[1], y);
        out_dag.aabb_max[2] = std::max(out_dag.aabb_max[2], z);
    }

    std::vector<float> attr_data;
    float attr_weights[12] = {};
    size_t attr_count = 0;
    unsigned int protect_mask = 0;

    if (has_normals) {
        attr_weights[attr_count + 0] = cfg.normal_weight;
        attr_weights[attr_count + 1] = cfg.normal_weight;
        attr_weights[attr_count + 2] = cfg.normal_weight;
        attr_count += 3;
    }
    if (has_uvs) {
        if (cfg.protect_uv_seams) {
            protect_mask |= (1u << attr_count) | (1u << (attr_count + 1));
        }
        attr_weights[attr_count + 0] = cfg.uv_weight;
        attr_weights[attr_count + 1] = cfg.uv_weight;
        attr_count += 2;
    }
    if (has_uv2s) {
        if (cfg.protect_uv_seams) {
            protect_mask |= (1u << attr_count) | (1u << (attr_count + 1));
        }
        attr_weights[attr_count + 0] = cfg.uv_weight * 0.5f;
        attr_weights[attr_count + 1] = cfg.uv_weight * 0.5f;
        attr_count += 2;
    }
    if (has_colors) {
        attr_weights[attr_count + 0] = cfg.color_weight;
        attr_weights[attr_count + 1] = cfg.color_weight;
        attr_weights[attr_count + 2] = cfg.color_weight;
        attr_weights[attr_count + 3] = cfg.color_weight;
        attr_count += 4;
    }

    if (attr_count > 0) {
        attr_data.resize(static_cast<size_t>(vcount) * attr_count);
        for (uint32_t i = 0; i < vcount; ++i) {
            float* dst = &attr_data[static_cast<size_t>(i) * attr_count];
            size_t k = 0;
            if (has_normals) {
                dst[k++] = input.normals[i * 3 + 0];
                dst[k++] = input.normals[i * 3 + 1];
                dst[k++] = input.normals[i * 3 + 2];
            }
            if (has_uvs) {
                dst[k++] = input.uvs[i * 2 + 0];
                dst[k++] = input.uvs[i * 2 + 1];
            }
            if (has_uv2s) {
                dst[k++] = input.uv2s[i * 2 + 0];
                dst[k++] = input.uv2s[i * 2 + 1];
            }
            if (has_colors) {
                dst[k++] = input.colors[i * 4 + 0];
                dst[k++] = input.colors[i * 4 + 1];
                dst[k++] = input.colors[i * 4 + 2];
                dst[k++] = input.colors[i * 4 + 3];
            }
        }
    }

    clodConfig clod_cfg = clodDefaultConfig(cfg.max_triangles);
    if (cfg.max_vertices >= clod_cfg.max_vertices) {
        clod_cfg.max_vertices = cfg.max_vertices;
    }
    clod_cfg.optimize_clusters = cfg.optimize_clusters;
    clod_cfg.optimize_bounds = true;
    clod_cfg.simplify_fallback_permissive = true;
    clod_cfg.simplify_fallback_sloppy = true;

    clodMesh cmesh = {};
    cmesh.indices = input.indices.data();
    cmesh.index_count = input.indices.size();
    cmesh.vertex_count = vcount;
    cmesh.vertex_positions = input.positions.data();
    cmesh.vertex_positions_stride = sizeof(float) * 3;
    if (attr_count > 0) {
        cmesh.vertex_attributes = attr_data.data();
        cmesh.vertex_attributes_stride = sizeof(float) * attr_count;
        cmesh.attribute_weights = attr_weights;
        cmesh.attribute_count = attr_count;
        cmesh.attribute_protect_mask = protect_mask;
    }

    std::vector<clodGroup> raw_groups;
    raw_groups.reserve(256);
    std::vector<uint32_t> flat_indices;
    flat_indices.reserve(input.indices.size() * 2u);

    int max_depth = 0;

    clodBuild(clod_cfg, cmesh, [&](clodGroup group, const clodCluster* clusters, size_t cluster_count) -> int {
        const uint32_t group_id = static_cast<uint32_t>(out_dag.groups.size());
        max_depth = std::max(max_depth, group.depth);

        raw_groups.push_back(group);

        GroupGpu gg = {};
        gg.center_x = group.simplified.center[0];
        gg.center_y = group.simplified.center[1];
        gg.center_z = group.simplified.center[2];
        gg.radius = group.simplified.radius;
        gg.error = group.simplified.error;
        gg.depth = group.depth;
        gg.cluster_offset = static_cast<uint32_t>(out_dag.clusters.size());
        gg.cluster_count = static_cast<uint32_t>(cluster_count);
        out_dag.groups.push_back(gg);

        for (size_t i = 0; i < cluster_count; ++i) {
            const clodCluster& c = clusters[i];

            meshopt_Bounds mb = meshopt_computeClusterBounds(
                c.indices,
                c.index_count,
                input.positions.data(),
                vcount,
                sizeof(float) * 3
            );

            ClusterGpu cg = {};
            cg.center_x = c.bounds.center[0];
            cg.center_y = c.bounds.center[1];
            cg.center_z = c.bounds.center[2];
            cg.radius = c.bounds.radius;

            cg.cone_apex_x = mb.cone_apex[0];
            cg.cone_apex_y = mb.cone_apex[1];
            cg.cone_apex_z = mb.cone_apex[2];
            cg.cone_cutoff = mb.cone_cutoff;

            cg.cone_axis_x = mb.cone_axis[0];
            cg.cone_axis_y = mb.cone_axis[1];
            cg.cone_axis_z = mb.cone_axis[2];
            cg.refined_group = c.refined;

            cg.group_id = group_id;
            cg.index_offset = static_cast<uint32_t>(flat_indices.size());
            cg.index_count = static_cast<uint32_t>(c.index_count);
            cg.vertex_count = static_cast<uint32_t>(c.vertex_count);

            flat_indices.insert(flat_indices.end(), c.indices, c.indices + c.index_count);
            out_dag.clusters.push_back(cg);
        }

        return static_cast<int>(group_id);
    });

    if (out_dag.groups.empty() || out_dag.clusters.empty()) {
        if (out_error) *out_error = "clodBuild produced no clusters.";
        return false;
    }

    out_dag.level_count = static_cast<uint32_t>(max_depth + 1);

    uint32_t leaf_indices = 0;
    for (const auto& c : out_dag.clusters) {
        if (c.refined_group == -1) {
            leaf_indices += c.index_count;
        }
    }
    out_dag.max_cut_indices = std::max(leaf_indices + leaf_indices / 4u + 384u, static_cast<uint32_t>(input.indices.size()));

    const size_t node_width = std::max<uint32_t>(2u, cfg.bvh_node_width);
    const size_t bound = clodBuildHierarchyBound(raw_groups.size(), node_width, out_dag.level_count);
    std::vector<clodNode> raw_nodes(bound);
    const size_t node_count = clodBuildHierarchy(
        raw_nodes.data(),
        raw_groups.data(),
        raw_groups.size(),
        node_width,
        out_dag.level_count
    );

    out_dag.bvh_nodes.resize(node_count);
    for (size_t i = 0; i < node_count; ++i) {
        const clodNode& n = raw_nodes[i];
        NodeGpu& dst = out_dag.bvh_nodes[i];
        dst.center_x = n.bounds.center[0];
        dst.center_y = n.bounds.center[1];
        dst.center_z = n.bounds.center[2];
        dst.radius = n.bounds.radius;
        dst.error = n.bounds.error;
        dst.group_id = n.group;
        dst.child_offset = n.child_offset;
        dst.child_count = n.child_count;
    }

    build_surface_pages_from_flat(out_dag, flat_indices, 32);
    return true;
}

void build_surface_pages(SurfaceDag& dag, uint32_t target_clusters_per_page) {
    if (dag.groups.empty() || dag.clusters.empty()) {
        dag.pages.clear();
        dag.page_indices.clear();
        dag.group_to_page.clear();
        dag.page_resident.clear();
        dag.total_cluster_indices = 0;
        return;
    }
    if (!is_surface_fully_resident(dag)) {
        return; // Cannot repack partially resident pages without losing data
    }
    std::vector<uint32_t> flat;
    flat.resize(dag.total_cluster_indices, 0u);
    for (size_t pi = 0; pi < dag.pages.size(); ++pi) {
        const PageDesc& pd = dag.pages[pi];
        if (pd.index_count > 0 && static_cast<size_t>(pd.index_offset) + pd.index_count <= flat.size()) {
            std::memcpy(flat.data() + pd.index_offset, dag.page_indices[pi].data(), static_cast<size_t>(pd.index_count) * sizeof(uint32_t));
        }
    }
    build_surface_pages_from_flat(dag, flat, target_clusters_per_page);
}

float project_error(float cx, float cy, float cz, float radius, float error, const CameraCutParams& cam) {
    if (error >= FLT_MAX * 0.5f) {
        return FLT_MAX;
    }
    if (error <= 0.0f) {
        return 0.0f;
    }
    if (cam.is_orthogonal) {
        return error / std::max(cam.ortho_half_height, 1e-6f);
    }
    const float dx = cx - cam.cam_x;
    const float dy = cy - cam.cam_y;
    const float dz = cz - cam.cam_z;
    const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    const float denom = std::max(dist - radius, cam.znear_local);
    return (error / denom) * (cam.proj_y * 0.5f);
}

void evaluate_cut(const SurfaceDag& dag, const CameraCutParams& cam, CutResult& out_cut) {
    out_cut.active_clusters.clear();
    out_cut.requested_pages.clear();
    out_cut.active_triangles = 0;
    out_cut.visited_nodes = 0;
    out_cut.frustum_culled_clusters = 0;
    out_cut.cone_culled_clusters = 0;
    out_cut.streaming_clamped_clusters = 0;
    out_cut.max_used_page = 0;
    out_cut.decision_slack = FLT_MAX;

    if (dag.groups.empty() || dag.clusters.empty()) {
        out_cut.decision_slack = 0.0f;
        return;
    }

    const float thresh = cam.error_threshold;
    float min_slack = FLT_MAX;

    // Detect if out-of-core streaming has any non-resident pages.
    // Depth-monotonic residency boundary `min_active_depth`: all groups with depth >= min_active_depth
    // (PLUS terminal Page 0 root groups at any depth!) are guaranteed resident.
    bool streaming_partial = false;
    int32_t min_active_depth = 0;
    uint32_t first_missing_page = UINT32_MAX;
    const bool has_page_map = (!dag.pages.empty() && dag.page_resident.size() == dag.pages.size() && dag.group_to_page.size() == dag.groups.size());
    if (has_page_map) {
        for (uint32_t pi = 0; pi < dag.pages.size(); ++pi) {
            if (dag.page_resident[pi] == 0u) {
                streaming_partial = true;
                first_missing_page = pi;
                min_active_depth = dag.pages[pi].max_depth + 1;
                break;
            }
        }
    }

    if (streaming_partial) {
        out_cut.scratch_page_prio.assign(dag.pages.size(), -1.0f);
        auto& page_prio = out_cut.scratch_page_prio;

        for (uint32_t gi = 0; gi < dag.groups.size(); ++gi) {
            const GroupGpu& g = dag.groups[gi];
            const uint32_t g_page = dag.group_to_page[gi];
            // CRITICAL: Never skip terminal root groups (Page 0 / error >= 1e30) even when stuck at low depth!
            const bool is_root_group = (g_page == 0u || g.error >= 1e30f);
            if (g.depth < min_active_depth && !is_root_group) {
                continue;
            }
            if (dag.page_resident[g_page] == 0u) {
                continue;
            }

            out_cut.visited_nodes++;
            min_slack = std::min(min_slack, sphere_flip_margin(g.center_x, g.center_y, g.center_z, g.radius, g.error, cam));
            if (project_error(g.center_x, g.center_y, g.center_z, g.radius, g.error, cam) <= thresh) {
                continue;
            }

            const uint32_t end = g.cluster_offset + g.cluster_count;
            for (uint32_t ci = g.cluster_offset; ci < end; ++ci) {
                const ClusterGpu& c = dag.clusters[ci];
                bool clamped_here = false;
                float clamped_err = 0.0f;
                uint32_t clamped_target_p = UINT32_MAX;
                if (c.refined_group >= 0) {
                    const uint32_t rg_id = static_cast<uint32_t>(c.refined_group);
                    const GroupGpu& rg = dag.groups[rg_id];
                    const float child_err = project_error(rg.center_x, rg.center_y, rg.center_z, rg.radius, rg.error, cam);
                    min_slack = std::min(min_slack, sphere_flip_margin(rg.center_x, rg.center_y, rg.center_z, rg.radius, rg.error, cam));
                    if (child_err > thresh) {
                        const uint32_t target_p = dag.group_to_page[rg_id];
                        const bool rg_active = (rg.depth >= min_active_depth || target_p == 0u) && (dag.page_resident[target_p] != 0u);
                        if (rg_active) {
                            continue; // Refined group is resident and active — let it draw instead
                        }
                        clamped_here = true;
                        clamped_err = child_err;
                        clamped_target_p = target_p;
                    }
                }
                // Run frustum & cone culling BEFORE requesting detail pages so culled clusters never waste I/O!
                if (cam.enable_frustum_cull) {
                    float fmargin = FLT_MAX;
                    const bool culled = sphere_frustum_test(c.center_x, c.center_y, c.center_z, c.radius, cam.frustum_planes, fmargin);
                    min_slack = std::min(min_slack, fmargin);
                    if (culled) {
                        out_cut.frustum_culled_clusters++;
                        continue;
                    }
                }
                if (cam.enable_cone_cull && !cam.is_orthogonal && cluster_backface_culled(c, cam)) {
                    out_cut.cone_culled_clusters++;
                    continue;
                }
                if (clamped_here) {
                    out_cut.streaming_clamped_clusters++;
                    if (first_missing_page < dag.pages.size()) {
                        page_prio[first_missing_page] = std::max(page_prio[first_missing_page], clamped_err);
                    }
                    if (clamped_target_p < dag.pages.size() && dag.page_resident[clamped_target_p] == 0u) {
                        page_prio[clamped_target_p] = std::max(page_prio[clamped_target_p], clamped_err);
                    }
                }
                out_cut.active_clusters.push_back(ci);
                out_cut.active_triangles += c.index_count / 3u;
                out_cut.max_used_page = std::max(out_cut.max_used_page, g_page);
            }
        }

        for (uint32_t pi = 0; pi < page_prio.size(); ++pi) {
            if (page_prio[pi] >= 0.0f) {
                out_cut.requested_pages.push_back(PageRequest{pi, page_prio[pi]});
            }
        }
        std::sort(out_cut.requested_pages.begin(), out_cut.requested_pages.end(), [](const PageRequest& a, const PageRequest& b) {
            if (a.priority != b.priority) return a.priority > b.priority;
            return a.page_index < b.page_index; // Prefix-first tie-breaker!
        });
        out_cut.decision_slack = (min_slack >= FLT_MAX * 0.5f) ? 1e6f : min_slack;
        return;
    }

    auto process_group = [&](uint32_t group_id) {
        const GroupGpu& g = dag.groups[group_id];
        min_slack = std::min(min_slack, sphere_flip_margin(g.center_x, g.center_y, g.center_z, g.radius, g.error, cam));
        if (project_error(g.center_x, g.center_y, g.center_z, g.radius, g.error, cam) <= thresh) {
            return;
        }
        const uint32_t g_page = has_page_map ? dag.group_to_page[group_id] : 0u;
        const uint32_t end = g.cluster_offset + g.cluster_count;
        for (uint32_t ci = g.cluster_offset; ci < end; ++ci) {
            const ClusterGpu& c = dag.clusters[ci];
            if (c.refined_group >= 0) {
                const GroupGpu& rg = dag.groups[static_cast<uint32_t>(c.refined_group)];
                min_slack = std::min(min_slack, sphere_flip_margin(rg.center_x, rg.center_y, rg.center_z, rg.radius, rg.error, cam));
                if (project_error(rg.center_x, rg.center_y, rg.center_z, rg.radius, rg.error, cam) > thresh) {
                    continue;
                }
            }
            if (cam.enable_frustum_cull) {
                float fmargin = FLT_MAX;
                const bool culled = sphere_frustum_test(c.center_x, c.center_y, c.center_z, c.radius, cam.frustum_planes, fmargin);
                min_slack = std::min(min_slack, fmargin);
                if (culled) {
                    out_cut.frustum_culled_clusters++;
                    continue;
                }
            }
            if (cam.enable_cone_cull && !cam.is_orthogonal && cluster_backface_culled(c, cam)) {
                out_cut.cone_culled_clusters++;
                continue;
            }
            out_cut.active_clusters.push_back(ci);
            out_cut.active_triangles += c.index_count / 3u;
            out_cut.max_used_page = std::max(out_cut.max_used_page, g_page);
        }
    };

    // Fast BVH traversal across per-level roots [0..level_count) with reusable growable stack (never drops nodes!)
    if (!dag.bvh_nodes.empty() && dag.level_count > 0) {
        auto& stack = out_cut.scratch_bvh_stack;
        stack.clear();
        const uint32_t root_count = std::min<uint32_t>(dag.level_count, static_cast<uint32_t>(dag.bvh_nodes.size()));
        for (uint32_t r = 0; r < root_count; ++r) {
            stack.push_back(r);
        }

        while (!stack.empty()) {
            const uint32_t ni = stack.back();
            stack.pop_back();
            out_cut.visited_nodes++;
            const NodeGpu& n = dag.bvh_nodes[ni];

            if (project_error(n.center_x, n.center_y, n.center_z, n.radius, n.error, cam) <= thresh) {
                min_slack = std::min(min_slack, sphere_flip_margin(n.center_x, n.center_y, n.center_z, n.radius, n.error, cam));
                continue;
            }
            if (cam.enable_frustum_cull) {
                float fmargin = FLT_MAX;
                const bool culled = sphere_frustum_test(n.center_x, n.center_y, n.center_z, n.radius, cam.frustum_planes, fmargin);
                min_slack = std::min(min_slack, fmargin);
                if (culled) {
                    continue;
                }
            }

            if (n.group_id >= 0) {
                process_group(static_cast<uint32_t>(n.group_id));
            } else {
                const uint32_t c_end = n.child_offset + n.child_count;
                for (uint32_t ci = n.child_offset; ci < c_end; ++ci) {
                    stack.push_back(ci);
                }
            }
        }
    } else {
        for (uint32_t gi = 0; gi < dag.groups.size(); ++gi) {
            process_group(gi);
        }
    }

    out_cut.decision_slack = (min_slack >= FLT_MAX * 0.5f) ? 1e6f : min_slack;
}

void evaluate_uniform_lod_cut(const SurfaceDag& dag, float mesh_error_threshold, CutResult& out_cut) {
    out_cut.active_clusters.clear();
    out_cut.requested_pages.clear();
    out_cut.active_triangles = 0;
    out_cut.visited_nodes = 0;
    out_cut.frustum_culled_clusters = 0;
    out_cut.cone_culled_clusters = 0;
    out_cut.streaming_clamped_clusters = 0;
    out_cut.max_used_page = 0;

    if (dag.groups.empty() || dag.clusters.empty()) {
        return;
    }

    // Respect partial residency so uniform cuts never emit clusters from non-resident pages!
    bool streaming_partial = false;
    int32_t min_active_depth = 0;
    const bool has_page_map = (!dag.pages.empty() && dag.page_resident.size() == dag.pages.size() && dag.group_to_page.size() == dag.groups.size());
    if (has_page_map) {
        for (uint32_t pi = 0; pi < dag.pages.size(); ++pi) {
            if (dag.page_resident[pi] == 0u) {
                streaming_partial = true;
                min_active_depth = dag.pages[pi].max_depth + 1;
                break;
            }
        }
    }

    for (uint32_t gi = 0; gi < dag.groups.size(); ++gi) {
        const GroupGpu& g = dag.groups[gi];
        const uint32_t g_page = has_page_map ? dag.group_to_page[gi] : 0u;
        if (streaming_partial) {
            const bool is_root_group = (g_page == 0u || g.error >= 1e30f);
            if (g.depth < min_active_depth && !is_root_group) continue;
            if (dag.page_resident[g_page] == 0u) continue;
        }
        out_cut.visited_nodes++;
        if (g.error <= mesh_error_threshold) {
            continue;
        }
        const uint32_t end = g.cluster_offset + g.cluster_count;
        for (uint32_t ci = g.cluster_offset; ci < end; ++ci) {
            const ClusterGpu& c = dag.clusters[ci];
            if (c.refined_group >= 0) {
                const uint32_t rg_id = static_cast<uint32_t>(c.refined_group);
                const GroupGpu& rg = dag.groups[rg_id];
                if (rg.error > mesh_error_threshold) {
                    if (!streaming_partial) {
                        continue;
                    }
                    const uint32_t target_p = dag.group_to_page[rg_id];
                    const bool rg_active = (rg.depth >= min_active_depth || target_p == 0u) && (dag.page_resident[target_p] != 0u);
                    if (rg_active) {
                        continue;
                    }
                    out_cut.streaming_clamped_clusters++;
                }
            }
            out_cut.active_clusters.push_back(ci);
            out_cut.active_triangles += c.index_count / 3u;
            out_cut.max_used_page = std::max(out_cut.max_used_page, g_page);
        }
    }
}

void cluster_debug_color(uint32_t cluster_id, int32_t depth, float out_rgb[3]) {
    uint32_t h = (cluster_id + 1u) * 0x9E3779B1u ^ (static_cast<uint32_t>(depth + 1) * 0x85EBCA77u);
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;

    const float hue = static_cast<float>(h & 0xFFFFu) / 65535.0f * 6.0f;
    const float sat = 0.58f + 0.30f * (static_cast<float>((h >> 16) & 0xFFu) / 255.0f);
    const float val = 0.62f + 0.32f * (static_cast<float>((h >> 24) & 0xFFu) / 255.0f);

    const float c = val * sat;
    const float x = c * (1.0f - std::fabs(std::fmod(hue, 2.0f) - 1.0f));
    const float m = val - c;
    float r = 0, g = 0, b = 0;
    if (hue < 1.0f)      { r = c; g = x; b = 0; }
    else if (hue < 2.0f) { r = x; g = c; b = 0; }
    else if (hue < 3.0f) { r = 0; g = c; b = x; }
    else if (hue < 4.0f) { r = 0; g = x; b = c; }
    else if (hue < 5.0f) { r = x; g = 0; b = c; }
    else                 { r = c; g = 0; b = x; }

    out_rgb[0] = r + m;
    out_rgb[1] = g + m;
    out_rgb[2] = b + m;
}

void lod_level_heatmap_color(int32_t depth, uint32_t level_count, float out_rgb[3]) {
    const float denom = static_cast<float>(std::max<uint32_t>(level_count > 1 ? level_count - 1 : 1, 1));
    const float t = std::clamp(static_cast<float>(depth) / denom, 0.0f, 1.0f);
    static constexpr float stops[5][3] = {
        {0.10f, 0.35f, 0.95f},
        {0.08f, 0.78f, 0.85f},
        {0.18f, 0.84f, 0.38f},
        {0.98f, 0.74f, 0.12f},
        {0.92f, 0.16f, 0.22f},
    };
    const float scaled = t * 4.0f;
    const int idx = std::min(static_cast<int>(scaled), 3);
    const float f = scaled - static_cast<float>(idx);
    for (int c = 0; c < 3; ++c) {
        out_rgb[c] = stops[idx][c] + (stops[idx + 1][c] - stops[idx][c]) * f;
    }
}

void error_heatmap_color(float error_ratio, float out_rgb[3]) {
    const float t = std::clamp(error_ratio, 0.0f, 1.0f);
    static constexpr float stops[4][3] = {
        {0.08f, 0.42f, 0.68f},
        {0.16f, 0.82f, 0.40f},
        {0.98f, 0.86f, 0.14f},
        {0.96f, 0.14f, 0.24f},
    };
    const float scaled = t * 3.0f;
    const int idx = std::min(static_cast<int>(scaled), 2);
    const float f = scaled - static_cast<float>(idx);
    for (int c = 0; c < 3; ++c) {
        out_rgb[c] = stops[idx][c] + (stops[idx + 1][c] - stops[idx][c]) * f;
    }
}

uint32_t pack_cut_indices(const SurfaceDag& dag, const CutResult& cut, std::vector<uint32_t>& out_indices) {
    out_indices.resize(static_cast<size_t>(cut.active_triangles) * 3u);
    return pack_cut_indices_raw(dag, cut, out_indices.data(), static_cast<uint32_t>(out_indices.size()));
}

uint32_t pack_cut_indices_raw(const SurfaceDag& dag, const CutResult& cut, uint32_t* dst, uint32_t dst_capacity) {
    uint32_t written = 0;
    for (uint32_t ci : cut.active_clusters) {
        if (ci >= dag.clusters.size()) continue;
        const ClusterGpu& c = dag.clusters[ci];
        if (c.index_count > dst_capacity - written) {
            break;
        }
        const uint32_t* src = get_cluster_indices(dag, c);
        if (!src) {
            continue;
        }
        std::memcpy(dst + written, src, static_cast<size_t>(c.index_count) * sizeof(uint32_t));
        written += c.index_count;
    }
    return written;
}

bool verify_cut_invariance(const SurfaceDag& dag, const CutResult& cut, std::string* out_error) {
    std::unordered_set<uint32_t> active_set;
    std::vector<uint8_t> active_group(dag.groups.size(), 0u);
    active_set.reserve(cut.active_clusters.size());

    for (uint32_t ci : cut.active_clusters) {
        if (ci >= dag.clusters.size()) {
            if (out_error) *out_error = "Cut contains out-of-range cluster index.";
            return false;
        }
        if (!active_set.insert(ci).second) {
            if (out_error) *out_error = "Duplicate cluster emitted in cut.";
            return false;
        }
        active_group[dag.clusters[ci].group_id] = 1u;
    }

    // Full transitive descendant check (catches 1-hop, 2-hop, and N-hop ancestor/descendant overlaps!)
    std::vector<uint8_t> visited_desc(dag.groups.size(), 0u);
    std::vector<uint32_t> stack;
    stack.reserve(128);

    for (uint32_t ci : cut.active_clusters) {
        const int32_t rg = dag.clusters[ci].refined_group;
        if (rg < 0) continue;
        const uint32_t rg_u = static_cast<uint32_t>(rg);
        if (rg_u >= dag.groups.size()) {
            if (out_error) *out_error = "Cluster refined_group out of bounds.";
            return false;
        }
        if (active_group[rg_u]) {
            if (out_error) *out_error = "Cut invariance violation: both coarse cluster and its refined group are active.";
            return false;
        }
        if (!visited_desc[rg_u]) {
            visited_desc[rg_u] = 1u;
            stack.push_back(rg_u);
            while (!stack.empty()) {
                const uint32_t g_idx = stack.back();
                stack.pop_back();
                const GroupGpu& g = dag.groups[g_idx];
                const uint32_t c_end = g.cluster_offset + g.cluster_count;
                for (uint32_t k = g.cluster_offset; k < c_end; ++k) {
                    const int32_t child_g = dag.clusters[k].refined_group;
                    if (child_g < 0) continue;
                    const uint32_t cg_u = static_cast<uint32_t>(child_g);
                    if (cg_u >= dag.groups.size()) continue;
                    if (active_group[cg_u]) {
                        if (out_error) *out_error = "Cut invariance violation: ancestor cluster and transitive descendant group are both active.";
                        return false;
                    }
                    if (!visited_desc[cg_u]) {
                        visited_desc[cg_u] = 1u;
                        stack.push_back(cg_u);
                    }
                }
            }
        }
    }
    return true;
}

DagValidationReport validate_dag(const std::vector<SurfaceDag>& surfaces) {
    DagValidationReport rep;
    rep.surface_count = static_cast<uint32_t>(surfaces.size());
    if (surfaces.empty()) {
        rep.errors.push_back("GraniteMesh has 0 surfaces.");
        return rep;
    }

    for (size_t si = 0; si < surfaces.size(); ++si) {
        const auto& s = surfaces[si];
        const std::string pfx = "Surface " + std::to_string(si) + ": ";

        std::string struct_err;
        if (!validate_loaded_surface(s, &struct_err)) {
            rep.indices_in_range_ok = false;
            rep.errors.push_back(pfx + struct_err);
            continue;
        }

        rep.total_groups += static_cast<uint32_t>(s.groups.size());
        rep.total_clusters += static_cast<uint32_t>(s.clusters.size());
        rep.max_levels = std::max(rep.max_levels, s.level_count);

        for (float v : s.positions) {
            if (!std::isfinite(v)) {
                rep.finite_bounds_ok = false;
                rep.errors.push_back(pfx + "non-finite vertex position.");
                break;
            }
        }

        uint32_t surf_roots = 0;
        for (size_t gi = 0; gi < s.groups.size(); ++gi) {
            if (s.groups[gi].error >= 1e30f) {
                surf_roots++;
            }
        }
        rep.root_groups += surf_roots;
        if (surf_roots == 0) {
            rep.errors.push_back(pfx + "no terminal root group (error >= 1e30).");
        }

        uint32_t surf_leaves = 0;
        for (size_t ci = 0; ci < s.clusters.size(); ++ci) {
            const auto& c = s.clusters[ci];
            if (c.refined_group == -1) {
                surf_leaves++;
            } else {
                const auto& pg = s.groups[c.group_id];
                const auto& cg = s.groups[static_cast<uint32_t>(c.refined_group)];
                if (pg.error < cg.error) {
                    rep.monotonic_error_ok = false;
                    rep.errors.push_back(pfx + "non-monotonic error: parent group " + std::to_string(c.group_id) +
                        " error < refined group " + std::to_string(c.refined_group));
                    break;
                }
                if (pg.depth <= cg.depth) {
                    rep.hierarchy_depth_ok = false;
                    rep.errors.push_back(pfx + "invalid DAG depth: parent depth <= child depth.");
                    break;
                }
            }
        }
        rep.leaf_clusters += surf_leaves;
        if (surf_leaves == 0) {
            rep.errors.push_back(pfx + "no leaf clusters (refined_group == -1).");
        }

        // Verify non-empty cuts & transitive cut invariance at close, mid, and far distances
        const float dx = s.aabb_max[0] - s.aabb_min[0];
        const float dy = s.aabb_max[1] - s.aabb_min[1];
        const float dz = s.aabb_max[2] - s.aabb_min[2];
        const float diag = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1.0f);
        const float cx = 0.5f * (s.aabb_min[0] + s.aabb_max[0]);
        const float cy = 0.5f * (s.aabb_min[1] + s.aabb_max[1]);
        const float cz = 0.5f * (s.aabb_min[2] + s.aabb_max[2]);

        CutResult cut;
        for (float mult : {0.6f, 4.0f, 25.0f}) {
            CameraCutParams cam;
            cam.cam_x = cx;
            cam.cam_y = cy;
            cam.cam_z = cz + diag * mult;
            cam.proj_y = 1.428f;
            cam.error_threshold = 1.5f / 1080.0f;
            evaluate_cut(s, cam, cut);
            if (cut.active_clusters.empty() || cut.active_triangles == 0) {
                rep.cut_invariance_ok = false;
                rep.errors.push_back(pfx + "cut produced 0 active triangles at distance mult " + std::to_string(mult));
                break;
            }
            std::string inv_err;
            if (!verify_cut_invariance(s, cut, &inv_err)) {
                rep.cut_invariance_ok = false;
                rep.errors.push_back(pfx + inv_err);
                break;
            }
        }
    }

    rep.valid = rep.errors.empty() && rep.monotonic_error_ok && rep.hierarchy_depth_ok &&
                rep.indices_in_range_ok && rep.finite_bounds_ok && rep.cut_invariance_ok;
    return rep;
}

bool serialize_granite(const std::vector<SurfaceDag>& surfaces, std::vector<uint8_t>& out_bytes, bool compress) {
    out_bytes.clear();
    if (surfaces.size() > kMaxSurfaces) {
        return false;
    }

    // Refuse to serialize partially resident surfaces (prevents writing zeroed/corrupted detail pages!)
    for (const auto& s : surfaces) {
        if (!s.clusters.empty() && !is_surface_fully_resident(s)) {
            return false;
        }
    }

    write_pod(out_bytes, kGraniteMagic);
    write_pod(out_bytes, kGraniteVersion); // Format v3: paged + meshopt + UV2/COLOR/CUSTOM0..3
    const uint32_t flags = (compress ? kGraniteFlagMeshoptCompressed : 0u) | kGraniteFlagPagedStreaming;
    write_pod(out_bytes, flags);
    const uint32_t surf_count = static_cast<uint32_t>(surfaces.size());
    write_pod(out_bytes, surf_count);

    const size_t page_table_offset_pos = out_bytes.size();
    uint64_t page_table_offset = 0;
    write_pod(out_bytes, page_table_offset);

    // 1. Write resident surface metadata + static vertex pools + DAG structs (no deep copy of surfaces!)
    std::vector<PageDesc> all_pages;
    for (uint32_t si = 0; si < surf_count; ++si) {
        const auto& s = surfaces[si];
        write_pod(out_bytes, s.vertex_count);
        write_pod(out_bytes, s.original_triangle_count);
        write_pod(out_bytes, s.level_count);
        write_pod(out_bytes, s.max_cut_indices);
        write_pod(out_bytes, s.total_cluster_indices);
        write_pod(out_bytes, s.aabb_min);
        write_pod(out_bytes, s.aabb_max);
        if (!write_string(out_bytes, s.material_name)) {
            out_bytes.clear();
            return false;
        }

        bool ok = false;
        if (compress) {
            ok = write_compressed_verts(out_bytes, s.positions.data(), static_cast<uint32_t>(s.positions.size() / 3), 12) &&
                 write_compressed_verts(out_bytes, s.normals.data(), static_cast<uint32_t>(s.normals.size() / 3), 12) &&
                 write_compressed_verts(out_bytes, s.tangents.data(), static_cast<uint32_t>(s.tangents.size() / 4), 16) &&
                 write_compressed_verts(out_bytes, s.uvs.data(), static_cast<uint32_t>(s.uvs.size() / 2), 8) &&
                 write_compressed_verts(out_bytes, s.uv2s.data(), static_cast<uint32_t>(s.uv2s.size() / 2), 8) &&
                 write_compressed_verts(out_bytes, s.colors.data(), static_cast<uint32_t>(s.colors.size() / 4), 16) &&
                 write_compressed_verts(out_bytes, s.custom[0].data(), static_cast<uint32_t>(s.custom[0].size() / 4), 16) &&
                 write_compressed_verts(out_bytes, s.custom[1].data(), static_cast<uint32_t>(s.custom[1].size() / 4), 16) &&
                 write_compressed_verts(out_bytes, s.custom[2].data(), static_cast<uint32_t>(s.custom[2].size() / 4), 16) &&
                 write_compressed_verts(out_bytes, s.custom[3].data(), static_cast<uint32_t>(s.custom[3].size() / 4), 16) &&
                 write_compressed_verts(out_bytes, s.groups.data(), static_cast<uint32_t>(s.groups.size()), sizeof(GroupGpu)) &&
                 write_compressed_verts(out_bytes, s.clusters.data(), static_cast<uint32_t>(s.clusters.size()), sizeof(ClusterGpu)) &&
                 write_compressed_verts(out_bytes, s.bvh_nodes.data(), static_cast<uint32_t>(s.bvh_nodes.size()), sizeof(NodeGpu));
        } else {
            ok = write_vec(out_bytes, s.positions) &&
                 write_vec(out_bytes, s.normals) &&
                 write_vec(out_bytes, s.tangents) &&
                 write_vec(out_bytes, s.uvs) &&
                 write_vec(out_bytes, s.uv2s) &&
                 write_vec(out_bytes, s.colors) &&
                 write_vec(out_bytes, s.custom[0]) &&
                 write_vec(out_bytes, s.custom[1]) &&
                 write_vec(out_bytes, s.custom[2]) &&
                 write_vec(out_bytes, s.custom[3]) &&
                 write_vec(out_bytes, s.groups) &&
                 write_vec(out_bytes, s.clusters) &&
                 write_vec(out_bytes, s.bvh_nodes);
        }

        if (!ok || !write_vec(out_bytes, s.group_to_page)) {
            out_bytes.clear();
            return false;
        }
        const uint32_t page_cnt = static_cast<uint32_t>(s.pages.size());
        write_pod(out_bytes, page_cnt);
    }

    // 2. Write each page's compressed/raw index payload sequentially and record exact file_offset & compressed_size
    for (uint32_t si = 0; si < surf_count; ++si) {
        const auto& s = surfaces[si];
        for (uint32_t pi = 0; pi < s.pages.size(); ++pi) {
            PageDesc pd = s.pages[pi];
            pd.surface_index = si;
            pd.page_index = pi;
            pd.file_offset = static_cast<uint64_t>(out_bytes.size());

            if (pd.index_count > 0) {
                if (pi >= s.page_indices.size() || s.page_indices[pi].size() != pd.index_count || (pd.index_count % 3u) != 0u) {
                    out_bytes.clear();
                    return false;
                }
                const auto& pbuf = s.page_indices[pi];
                if (compress) {
                    const size_t bound = meshopt_encodeIndexBufferBound(pd.index_count, std::max(s.vertex_count, 1u));
                    std::vector<uint8_t> enc(bound);
                    const size_t enc_size = meshopt_encodeIndexBuffer(enc.data(), bound, pbuf.data(), pd.index_count);
                    if (enc_size == 0 || enc_size > std::numeric_limits<uint32_t>::max()) {
                        out_bytes.clear();
                        return false;
                    }
                    pd.compressed_size = static_cast<uint32_t>(enc_size);
                    out_bytes.insert(out_bytes.end(), enc.begin(), enc.begin() + static_cast<ptrdiff_t>(enc_size));
                } else {
                    const size_t raw_sz = static_cast<size_t>(pd.index_count) * sizeof(uint32_t);
                    if (raw_sz > std::numeric_limits<uint32_t>::max()) {
                        out_bytes.clear();
                        return false;
                    }
                    pd.compressed_size = static_cast<uint32_t>(raw_sz);
                    const auto* p = reinterpret_cast<const uint8_t*>(pbuf.data());
                    out_bytes.insert(out_bytes.end(), p, p + raw_sz);
                }
            } else {
                pd.compressed_size = 0;
            }
            all_pages.push_back(pd);
        }
    }

    // 3. Write Page Table at tail and patch header offset
    page_table_offset = static_cast<uint64_t>(out_bytes.size());
    std::memcpy(out_bytes.data() + page_table_offset_pos, &page_table_offset, sizeof(page_table_offset));
    if (!write_vec(out_bytes, all_pages)) {
        out_bytes.clear();
        return false;
    }
    return true;
}

bool decode_granite_page(const uint8_t* page_bytes, size_t page_size, uint32_t expected_index_count, uint32_t vertex_count, bool compressed, std::vector<uint32_t>& out_indices, std::string* out_error) {
    out_indices.clear();
    if (expected_index_count == 0) {
        return true;
    }
    if ((expected_index_count % 3u) != 0u || expected_index_count > kMaxIndicesPerSurface) {
        if (out_error) *out_error = "Invalid page index count (must be multiple of 3 and within sanity bounds).";
        return false;
    }
    if (!page_bytes || page_size == 0) {
        if (out_error) *out_error = "Empty page payload.";
        return false;
    }
    out_indices.resize(expected_index_count);
    if (!compressed) {
        const size_t expected_bytes = static_cast<size_t>(expected_index_count) * sizeof(uint32_t);
        if (page_size != expected_bytes) {
            if (out_error) *out_error = "Uncompressed page size mismatch.";
            out_indices.clear();
            return false;
        }
        std::memcpy(out_indices.data(), page_bytes, expected_bytes);
    } else {
        if (meshopt_decodeIndexBuffer(out_indices.data(), expected_index_count, sizeof(uint32_t), page_bytes, page_size) != 0) {
            if (out_error) *out_error = "meshopt_decodeIndexBuffer failed on streaming page.";
            out_indices.clear();
            return false;
        }
    }
    for (uint32_t vid : out_indices) {
        if (vid >= vertex_count) {
            if (out_error) *out_error = "Decoded page contains out-of-range vertex index.";
            out_indices.clear();
            return false;
        }
    }
    return true;
}

bool install_surface_page(SurfaceDag& dag, uint32_t page_index, const std::vector<uint32_t>& page_indices) {
    if (page_index >= dag.pages.size()) return false;
    const auto& pd = dag.pages[page_index];
    if (page_indices.size() != pd.index_count) return false;
    if ((pd.index_count % 3u) != 0u) return false;
    for (uint32_t vid : page_indices) {
        if (vid >= dag.vertex_count) return false;
    }
    if (dag.page_indices.size() != dag.pages.size()) {
        dag.page_indices.resize(dag.pages.size());
    }
    if (dag.page_resident.size() != dag.pages.size()) {
        dag.page_resident.assign(dag.pages.size(), 0u);
    }
    dag.page_indices[page_index] = page_indices;
    dag.page_resident[page_index] = 1u;
    dag.residency_generation++;
    return true;
}

bool evict_surface_page(SurfaceDag& dag, uint32_t page_index) {
    // Never evict Page 0 (Root Page)!
    if (page_index == 0 || page_index >= dag.pages.size()) return false;
    if (dag.page_resident.size() != dag.pages.size()) return false;
    if (dag.page_resident[page_index] == 0u) return false;
    dag.page_resident[page_index] = 0u;
    if (page_index < dag.page_indices.size()) {
        // Truly release heap memory back to the allocator!
        std::vector<uint32_t>().swap(dag.page_indices[page_index]);
    }
    dag.residency_generation++;
    return true;
}

namespace {

bool parse_v3_surfaces_metadata(
    Reader& r,
    uint32_t surf_count,
    bool compressed,
    std::vector<SurfaceDag>& out_surfaces,
    std::vector<uint32_t>& expected_page_counts,
    std::string* out_error
) {
    out_surfaces.resize(surf_count);
    expected_page_counts.assign(surf_count, 0u);
    for (uint32_t i = 0; i < surf_count; ++i) {
        auto& s = out_surfaces[i];
        s.pages_compressed = compressed;
        if (!r.read_pod(s.vertex_count) ||
            !r.read_pod(s.original_triangle_count) ||
            !r.read_pod(s.level_count) ||
            !r.read_pod(s.max_cut_indices) ||
            !r.read_pod(s.total_cluster_indices) ||
            !r.read_pod(s.aabb_min) ||
            !r.read_pod(s.aabb_max) ||
            !r.read_string(s.material_name)) {
            if (out_error) *out_error = "Truncated v3 surface header.";
            return false;
        }
        if (s.vertex_count == 0 || s.vertex_count > kMaxVerticesPerSurface ||
            s.level_count == 0 || s.level_count > kMaxLevels ||
            s.total_cluster_indices > kMaxIndicesPerSurface ||
            s.max_cut_indices > kMaxIndicesPerSurface) {
            if (out_error) *out_error = "v3 surface header counts exceed sanity bounds.";
            return false;
        }

        const uint32_t vc = s.vertex_count;
        bool ok = false;
        if (compressed) {
            ok = r.read_compressed_verts(s.positions, 3, vc) &&
                 r.read_compressed_verts(s.normals, 3, vc) &&
                 r.read_compressed_verts(s.tangents, 4, vc) &&
                 r.read_compressed_verts(s.uvs, 2, vc) &&
                 r.read_compressed_verts(s.uv2s, 2, vc) &&
                 r.read_compressed_verts(s.colors, 4, vc) &&
                 r.read_compressed_verts(s.custom[0], 4, vc) &&
                 r.read_compressed_verts(s.custom[1], 4, vc) &&
                 r.read_compressed_verts(s.custom[2], 4, vc) &&
                 r.read_compressed_verts(s.custom[3], 4, vc) &&
                 r.read_compressed_verts(s.groups, 1, kMaxGroupsPerSurface) &&
                 r.read_compressed_verts(s.clusters, 1, kMaxClustersPerSurface) &&
                 r.read_compressed_verts(s.bvh_nodes, 1, kMaxBvhNodesPerSurface);
        } else {
            ok = r.read_vec(s.positions, vc * 3u) &&
                 r.read_vec(s.normals, vc * 3u) &&
                 r.read_vec(s.tangents, vc * 4u) &&
                 r.read_vec(s.uvs, vc * 2u) &&
                 r.read_vec(s.uv2s, vc * 2u) &&
                 r.read_vec(s.colors, vc * 4u) &&
                 r.read_vec(s.custom[0], vc * 4u) &&
                 r.read_vec(s.custom[1], vc * 4u) &&
                 r.read_vec(s.custom[2], vc * 4u) &&
                 r.read_vec(s.custom[3], vc * 4u) &&
                 r.read_vec(s.groups, kMaxGroupsPerSurface) &&
                 r.read_vec(s.clusters, kMaxClustersPerSurface) &&
                 r.read_vec(s.bvh_nodes, kMaxBvhNodesPerSurface);
        }

        if (!ok || !r.read_vec(s.group_to_page, static_cast<uint32_t>(s.groups.size())) || !r.read_pod(expected_page_counts[i])) {
            if (out_error) *out_error = "Corrupted v3 surface metadata.";
            return false;
        }
        if (expected_page_counts[i] == 0 || expected_page_counts[i] > kMaxPagesPerSurface) {
            if (out_error) *out_error = "Invalid v3 expected page count.";
            return false;
        }
    }
    return true;
}

bool deserialize_granite_impl(const uint8_t* data, size_t size, bool streaming_root_only, std::vector<SurfaceDag>& out_surfaces, std::string* out_error) {
    out_surfaces.clear();
    if (!data || size < 12) {
        if (out_error) *out_error = "Truncated .granite buffer.";
        return false;
    }
    Reader r{data, size};

    uint32_t magic = 0, version = 0;
    if (!r.read_pod(magic) || !r.read_pod(version)) {
        if (out_error) *out_error = "Truncated .granite header.";
        return false;
    }
    if (magic != kGraniteMagic) {
        if (out_error) *out_error = "Invalid .granite magic bytes.";
        return false;
    }
    if (version != kGraniteVersionV1 && version != kGraniteVersionV2 && version != kGraniteVersion) {
        if (out_error) *out_error = "Unsupported .granite format version.";
        return false;
    }

    uint32_t flags = 0;
    if (version >= 2u) {
        if (!r.read_pod(flags)) {
            if (out_error) *out_error = "Truncated .granite flags.";
            return false;
        }
    }
    const bool compressed = (flags & kGraniteFlagMeshoptCompressed) != 0u;

    uint32_t surf_count = 0;
    if (!r.read_pod(surf_count) || surf_count == 0 || surf_count > kMaxSurfaces) {
        if (out_error) *out_error = "Invalid .granite surface count.";
        return false;
    }

    if (version <= kGraniteVersionV2) {
        out_surfaces.resize(surf_count);
        for (uint32_t i = 0; i < surf_count; ++i) {
            auto& s = out_surfaces[i];
            if (!r.read_pod(s.vertex_count) ||
                !r.read_pod(s.original_triangle_count) ||
                !r.read_pod(s.level_count) ||
                !r.read_pod(s.max_cut_indices) ||
                !r.read_pod(s.aabb_min) ||
                !r.read_pod(s.aabb_max) ||
                !r.read_string(s.material_name)) {
                if (out_error) *out_error = "Truncated surface header in .granite file.";
                out_surfaces.clear();
                return false;
            }
            if (s.vertex_count == 0 || s.vertex_count > kMaxVerticesPerSurface ||
                s.level_count == 0 || s.level_count > kMaxLevels ||
                s.max_cut_indices > kMaxIndicesPerSurface) {
                if (out_error) *out_error = "v1/v2 surface header counts exceed sanity bounds.";
                out_surfaces.clear();
                return false;
            }

            const uint32_t vc = s.vertex_count;
            std::vector<uint32_t> flat_indices;
            bool ok = false;
            if (version == kGraniteVersionV1) {
                ok = r.read_vec(s.positions, vc * 3u) &&
                     r.read_vec(s.normals, vc * 3u) &&
                     r.read_vec(s.tangents, vc * 4u) &&
                     r.read_vec(s.uvs, vc * 2u) &&
                     r.read_vec(s.groups, kMaxGroupsPerSurface) &&
                     r.read_vec(s.clusters, kMaxClustersPerSurface) &&
                     r.read_vec(s.bvh_nodes, kMaxBvhNodesPerSurface) &&
                     r.read_vec(flat_indices, kMaxIndicesPerSurface);
            } else if (compressed) {
                ok = r.read_compressed_verts(s.positions, 3, vc) &&
                     r.read_compressed_verts(s.normals, 3, vc) &&
                     r.read_compressed_verts(s.tangents, 4, vc) &&
                     r.read_compressed_verts(s.uvs, 2, vc) &&
                     r.read_compressed_verts(s.uv2s, 2, vc) &&
                     r.read_compressed_verts(s.colors, 4, vc) &&
                     r.read_compressed_verts(s.groups, 1, kMaxGroupsPerSurface) &&
                     r.read_compressed_verts(s.clusters, 1, kMaxClustersPerSurface) &&
                     r.read_compressed_verts(s.bvh_nodes, 1, kMaxBvhNodesPerSurface) &&
                     r.read_compressed_indices(flat_indices, kMaxIndicesPerSurface);
            } else {
                ok = r.read_vec(s.positions, vc * 3u) &&
                     r.read_vec(s.normals, vc * 3u) &&
                     r.read_vec(s.tangents, vc * 4u) &&
                     r.read_vec(s.uvs, vc * 2u) &&
                     r.read_vec(s.uv2s, vc * 2u) &&
                     r.read_vec(s.colors, vc * 4u) &&
                     r.read_vec(s.groups, kMaxGroupsPerSurface) &&
                     r.read_vec(s.clusters, kMaxClustersPerSurface) &&
                     r.read_vec(s.bvh_nodes, kMaxBvhNodesPerSurface) &&
                     r.read_vec(flat_indices, kMaxIndicesPerSurface);
            }

            if (!ok) {
                if (out_error) *out_error = "Corrupted or truncated surface payload in .granite file.";
                out_surfaces.clear();
                return false;
            }
            if (!build_surface_pages_from_flat(s, flat_indices, 32)) {
                if (out_error) *out_error = "Invalid group/cluster ranges in legacy v1/v2 .granite file.";
                out_surfaces.clear();
                return false;
            }
            if (!validate_loaded_surface(s, out_error)) {
                out_surfaces.clear();
                return false;
            }
        }
        return true;
    }

    // Format v3: Paged streaming layout
    uint64_t page_table_offset = 0;
    if (!r.read_pod(page_table_offset) || page_table_offset > static_cast<uint64_t>(size)) {
        if (out_error) *out_error = "Invalid v3 page table offset.";
        return false;
    }

    std::vector<uint32_t> expected_page_counts;
    if (!parse_v3_surfaces_metadata(r, surf_count, compressed, out_surfaces, expected_page_counts, out_error)) {
        out_surfaces.clear();
        return false;
    }

    // Read Page Table from page_table_offset
    Reader pt{data + static_cast<size_t>(page_table_offset), size - static_cast<size_t>(page_table_offset)};
    std::vector<PageDesc> all_pages;
    if (!pt.read_vec(all_pages, kMaxPagesPerSurface)) {
        if (out_error) *out_error = "Corrupted v3 page table.";
        out_surfaces.clear();
        return false;
    }

    for (const auto& pd : all_pages) {
        if (pd.surface_index >= surf_count) {
            if (out_error) *out_error = "Invalid surface_index in v3 page table.";
            out_surfaces.clear();
            return false;
        }
        out_surfaces[pd.surface_index].pages.push_back(pd);
    }

    std::vector<uint32_t> decoded;
    for (uint32_t si = 0; si < surf_count; ++si) {
        auto& s = out_surfaces[si];
        if (s.pages.size() != expected_page_counts[si]) {
            if (out_error) *out_error = "v3 page count mismatch against surface header.";
            out_surfaces.clear();
            return false;
        }
        s.page_resident.assign(s.pages.size(), 0u);
        s.page_indices.resize(s.pages.size());

        for (uint32_t pi = 0; pi < s.pages.size(); ++pi) {
            const auto& pd = s.pages[pi];
            // Overflow-safe bounds check for EVERY page descriptor (even deferred streaming pages!)
            if (pd.file_offset > static_cast<uint64_t>(size) ||
                static_cast<uint64_t>(pd.compressed_size) > static_cast<uint64_t>(size) - pd.file_offset) {
                if (out_error) *out_error = "Page payload out of file bounds.";
                out_surfaces.clear();
                return false;
            }
            if (streaming_root_only && pi > 0) {
                continue; // Leave detail pages on disk (0 heap bytes allocated!)
            }
            if (pd.index_count > 0) {
                if (!decode_granite_page(
                        data + static_cast<size_t>(pd.file_offset),
                        pd.compressed_size,
                        pd.index_count,
                        s.vertex_count,
                        compressed,
                        decoded,
                        out_error)) {
                    out_surfaces.clear();
                    return false;
                }
                if (!install_surface_page(s, pi, decoded)) {
                    if (out_error) *out_error = "Failed installing decoded page.";
                    out_surfaces.clear();
                    return false;
                }
            } else {
                s.page_resident[pi] = 1u;
            }
        }

        if (!validate_loaded_surface(s, out_error)) {
            out_surfaces.clear();
            return false;
        }
    }

    return true;
}

} // namespace

bool deserialize_granite(const uint8_t* data, size_t size, std::vector<SurfaceDag>& out_surfaces, std::string* out_error) {
    return deserialize_granite_impl(data, size, false, out_surfaces, out_error);
}

bool deserialize_granite_streaming_header(const uint8_t* data, size_t size, std::vector<SurfaceDag>& out_surfaces, std::string* out_error) {
    return deserialize_granite_impl(data, size, true, out_surfaces, out_error);
}

bool deserialize_granite_streaming_seek(const SeekReader& sr, std::vector<SurfaceDag>& out_surfaces, std::string* out_error) {
    out_surfaces.clear();
    if (!sr.read_at || sr.file_size < 16) {
        if (out_error) *out_error = "Invalid or truncated .granite file.";
        return false;
    }

    // Read fixed 24-byte header prefix (16 bytes for v1/v2, 24 bytes for v3)
    const size_t hdr_len = static_cast<size_t>(std::min<uint64_t>(sr.file_size, 24u));
    uint8_t hdr[24] = {};
    if (!sr.read_at(sr.ctx, 0, hdr, hdr_len)) {
        if (out_error) *out_error = "Failed reading .granite header.";
        return false;
    }

    Reader hr{hdr, hdr_len};
    uint32_t magic = 0, version = 0;
    if (!hr.read_pod(magic) || !hr.read_pod(version)) {
        if (out_error) *out_error = "Truncated .granite header.";
        return false;
    }
    if (magic != kGraniteMagic) {
        if (out_error) *out_error = "Invalid .granite magic bytes.";
        return false;
    }

    // Legacy v1/v2 files have no page table — fall back to full read
    if (version == kGraniteVersionV1 || version == kGraniteVersionV2) {
        if (sr.file_size > 1024ull * 1024ull * 1024ull) {
            if (out_error) *out_error = "Legacy v1/v2 .granite file exceeds 1 GB limit.";
            return false;
        }
        std::vector<uint8_t> full(static_cast<size_t>(sr.file_size));
        if (!sr.read_at(sr.ctx, 0, full.data(), full.size())) {
            if (out_error) *out_error = "Failed reading legacy .granite file.";
            return false;
        }
        return deserialize_granite_impl(full.data(), full.size(), false, out_surfaces, out_error);
    }

    if (version != kGraniteVersion || hdr_len < 24) {
        if (out_error) *out_error = "Unsupported or truncated v3 .granite header.";
        return false;
    }

    uint32_t flags = 0, surf_count = 0;
    uint64_t page_table_offset = 0;
    if (!hr.read_pod(flags) || !hr.read_pod(surf_count) || !hr.read_pod(page_table_offset)) {
        if (out_error) *out_error = "Truncated v3 header fields.";
        return false;
    }
    if (surf_count == 0 || surf_count > kMaxSurfaces) {
        if (out_error) *out_error = "Invalid v3 surface count.";
        return false;
    }
    if (page_table_offset < 24u || page_table_offset > sr.file_size) {
        if (out_error) *out_error = "Invalid v3 page table offset.";
        return false;
    }

    const bool compressed = (flags & kGraniteFlagMeshoptCompressed) != 0u;

    // 1. Seek directly to page_table_offset and read ONLY the page table!
    const uint64_t pt_bytes = sr.file_size - page_table_offset;
    if (pt_bytes > 256ull * 1024ull * 1024ull) {
        if (out_error) *out_error = "v3 page table exceeds sanity limit.";
        return false;
    }
    std::vector<uint8_t> pt_buf(static_cast<size_t>(pt_bytes));
    if (!sr.read_at(sr.ctx, page_table_offset, pt_buf.data(), pt_buf.size())) {
        if (out_error) *out_error = "Failed reading v3 page table.";
        return false;
    }
    Reader pt{pt_buf.data(), pt_buf.size()};
    std::vector<PageDesc> all_pages;
    if (!pt.read_vec(all_pages, kMaxPagesPerSurface)) {
        if (out_error) *out_error = "Corrupted v3 page table.";
        return false;
    }

    // Determine exact byte boundary of resident metadata = min file_offset across all pages (never reads detail pages!)
    uint64_t metadata_end = page_table_offset;
    for (const auto& pd : all_pages) {
        if (pd.file_offset > sr.file_size ||
            static_cast<uint64_t>(pd.compressed_size) > sr.file_size - pd.file_offset) {
            if (out_error) *out_error = "Page payload out of file bounds.";
            return false;
        }
        if (pd.file_offset < 24u) {
            if (out_error) *out_error = "Page payload overlaps file header.";
            return false;
        }
        if (pd.file_offset < metadata_end) {
            metadata_end = pd.file_offset;
        }
    }

    // 2. Read ONLY the metadata region [24 .. metadata_end)
    const uint64_t meta_bytes = metadata_end - 24u;
    if (meta_bytes > 512ull * 1024ull * 1024ull) {
        if (out_error) *out_error = "v3 metadata section exceeds sanity limit.";
        return false;
    }
    std::vector<uint8_t> meta_buf(static_cast<size_t>(meta_bytes));
    if (meta_bytes > 0 && !sr.read_at(sr.ctx, 24u, meta_buf.data(), meta_buf.size())) {
        if (out_error) *out_error = "Failed reading v3 surface metadata.";
        return false;
    }

    Reader mr{meta_buf.data(), meta_buf.size()};
    std::vector<uint32_t> expected_page_counts;
    if (!parse_v3_surfaces_metadata(mr, surf_count, compressed, out_surfaces, expected_page_counts, out_error)) {
        out_surfaces.clear();
        return false;
    }

    for (const auto& pd : all_pages) {
        if (pd.surface_index >= surf_count) {
            if (out_error) *out_error = "Invalid surface_index in v3 page table.";
            out_surfaces.clear();
            return false;
        }
        out_surfaces[pd.surface_index].pages.push_back(pd);
    }

    // 3. Seek and read ONLY Page 0 (Root Page) per surface! Detail pages 1..N are NEVER touched on disk!
    std::vector<uint8_t> page_raw;
    std::vector<uint32_t> decoded;
    for (uint32_t si = 0; si < surf_count; ++si) {
        auto& s = out_surfaces[si];
        if (s.pages.size() != expected_page_counts[si]) {
            if (out_error) *out_error = "v3 page count mismatch against surface header.";
            out_surfaces.clear();
            return false;
        }
        s.page_resident.assign(s.pages.size(), 0u);
        s.page_indices.resize(s.pages.size());

        if (!s.pages.empty()) {
            const auto& pd0 = s.pages[0];
            if (pd0.index_count > 0) {
                page_raw.resize(pd0.compressed_size);
                if (!sr.read_at(sr.ctx, pd0.file_offset, page_raw.data(), page_raw.size())) {
                    if (out_error) *out_error = "Failed reading Page 0 from .granite file.";
                    out_surfaces.clear();
                    return false;
                }
                if (!decode_granite_page(page_raw.data(), page_raw.size(), pd0.index_count, s.vertex_count, compressed, decoded, out_error)) {
                    out_surfaces.clear();
                    return false;
                }
                if (!install_surface_page(s, 0, decoded)) {
                    if (out_error) *out_error = "Failed installing Page 0.";
                    out_surfaces.clear();
                    return false;
                }
            } else {
                s.page_resident[0] = 1u;
            }
        }

        if (!validate_loaded_surface(s, out_error)) {
            out_surfaces.clear();
            return false;
        }
    }

    return true;
}

} // namespace granite
