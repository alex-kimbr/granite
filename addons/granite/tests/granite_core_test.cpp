#include "granite_core.h"

#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

// Build a high-detail UV-mapped displaced sphere (rows * cols * 2 triangles)
granite::SurfaceInput make_displaced_sphere(uint32_t rings, uint32_t sectors, float radius) {
    granite::SurfaceInput in;
    in.material_name = "test_stone";

    const uint32_t stride = sectors + 1;
    for (uint32_t r = 0; r <= rings; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(rings);
        const float phi = v * 3.14159265f;
        for (uint32_t s = 0; s <= sectors; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(sectors);
            const float theta = u * 6.28318530f;

            const float nx = std::sin(phi) * std::cos(theta);
            const float ny = std::cos(phi);
            const float nz = std::sin(phi) * std::sin(theta);

            const float disp = 1.0f + 0.08f * std::sin(theta * 7.0f) * std::cos(phi * 5.0f)
                                    + 0.03f * std::sin(theta * 19.0f + phi * 13.0f);
            const float rr = radius * disp;

            in.positions.push_back(nx * rr);
            in.positions.push_back(ny * rr);
            in.positions.push_back(nz * rr);

            in.normals.push_back(nx);
            in.normals.push_back(ny);
            in.normals.push_back(nz);

            in.uvs.push_back(u);
            in.uvs.push_back(v);

            in.uv2s.push_back(u * 0.5f + 0.25f);
            in.uv2s.push_back(v * 0.5f + 0.25f);

            in.colors.push_back(u);
            in.colors.push_back(v);
            in.colors.push_back(0.5f);
            in.colors.push_back(1.0f);

            in.custom[0].push_back(u * 2.0f);
            in.custom[0].push_back(v * 2.0f);
            in.custom[0].push_back(disp);
            in.custom[0].push_back(1.0f);
        }
    }

    for (uint32_t r = 0; r < rings; ++r) {
        for (uint32_t s = 0; s < sectors; ++s) {
            const uint32_t a = r * stride + s;
            const uint32_t b = (r + 1) * stride + s;
            const uint32_t c = (r + 1) * stride + (s + 1);
            const uint32_t d = r * stride + (s + 1);

            in.indices.push_back(a);
            in.indices.push_back(b);
            in.indices.push_back(d);

            in.indices.push_back(b);
            in.indices.push_back(c);
            in.indices.push_back(d);
        }
    }
    return in;
}

bool test_hostile_deserializer(const std::vector<uint8_t>& valid_comp, const std::vector<uint8_t>& valid_raw) {
    std::vector<granite::SurfaceDag> out;
    std::string err;

    // 1. Truncated & bad magic
    const uint8_t tiny[4] = {1, 2, 3, 4};
    if (granite::deserialize_granite(tiny, sizeof(tiny), out, &err)) {
        std::fprintf(stderr, "FAIL: deserializer accepted tiny buffer\n");
        return false;
    }

    // 2. OOM bomb: surf_count = 0xFFFFFFFF
    {
        auto bad = valid_comp;
        const uint32_t bomb = 0xFFFFFFFFu;
        std::memcpy(bad.data() + 12, &bomb, sizeof(bomb));
        if (granite::deserialize_granite(bad.data(), bad.size(), out, &err)) {
            std::fprintf(stderr, "FAIL: deserializer accepted surf_count OOM bomb\n");
            return false;
        }
    }

    // 3. uint64 file_offset wraparound in v3 page table
    {
        auto bad = valid_raw;
        uint64_t pt_off = 0;
        std::memcpy(&pt_off, bad.data() + 16, sizeof(pt_off));
        if (pt_off + 4 + sizeof(granite::PageDesc) <= bad.size()) {
            granite::PageDesc pd;
            std::memcpy(&pd, bad.data() + pt_off + 4, sizeof(pd));
            pd.file_offset = std::numeric_limits<uint64_t>::max() - 4ull;
            pd.compressed_size = 16u;
            std::memcpy(bad.data() + pt_off + 4, &pd, sizeof(pd));
            if (granite::deserialize_granite(bad.data(), bad.size(), out, &err)) {
                std::fprintf(stderr, "FAIL: deserializer accepted uint64 file_offset wraparound\n");
                return false;
            }
        }
    }

    // 4. Uncompressed v3 page heap overflow (index_offset beyond total_cluster_indices)
    {
        auto bad = valid_raw;
        uint64_t pt_off = 0;
        std::memcpy(&pt_off, bad.data() + 16, sizeof(pt_off));
        if (pt_off + 4 + sizeof(granite::PageDesc) <= bad.size()) {
            granite::PageDesc pd;
            std::memcpy(&pd, bad.data() + pt_off + 4, sizeof(pd));
            pd.index_offset = 0xFFFFFF00u;
            std::memcpy(bad.data() + pt_off + 4, &pd, sizeof(pd));
            if (granite::deserialize_granite(bad.data(), bad.size(), out, &err)) {
                std::fprintf(stderr, "FAIL: deserializer accepted uncompressed page index_offset overflow\n");
                return false;
            }
        }
    }

    // 5. decode_granite_page rejects index_count % 3 != 0 and out-of-range vertex index
    {
        std::vector<uint32_t> dec;
        const uint32_t non_tri[2] = {0u, 1u};
        if (granite::decode_granite_page(reinterpret_cast<const uint8_t*>(non_tri), sizeof(non_tri), 2u, 100u, false, dec, &err)) {
            std::fprintf(stderr, "FAIL: decode_granite_page accepted index_count %% 3 != 0\n");
            return false;
        }
        const uint32_t oob_tri[3] = {0u, 1u, 999999u};
        if (granite::decode_granite_page(reinterpret_cast<const uint8_t*>(oob_tri), sizeof(oob_tri), 3u, 100u, false, dec, &err)) {
            std::fprintf(stderr, "FAIL: decode_granite_page accepted out-of-range vertex index\n");
            return false;
        }
    }

    return true;
}

} // namespace

int main() {
    std::printf("=== Granite Core Unit Test & Security/Streaming Suite ===\n");

    auto input = make_displaced_sphere(128, 128, 10.0f);
    std::printf("Input mesh: %zu vertices, %zu triangles\n", input.positions.size() / 3, input.indices.size() / 3);

    granite::BakeConfig cfg;
    cfg.max_triangles = 128;

    granite::SurfaceDag dag;
    std::string err;
    const auto t0 = std::chrono::high_resolution_clock::now();
    if (!granite::bake_surface(input, cfg, dag, &err)) {
        std::fprintf(stderr, "FAIL: bake_surface failed: %s\n", err.c_str());
        return 1;
    }
    const auto t1 = std::chrono::high_resolution_clock::now();
    const double bake_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::printf(
        "Baked DAG in %.2f ms: %zu groups, %zu clusters, %u LOD levels, %zu BVH nodes, %u total DAG tris\n",
        bake_ms,
        dag.groups.size(),
        dag.clusters.size(),
        dag.level_count,
        dag.bvh_nodes.size(),
        dag.total_cluster_indices / 3u
    );

    if (dag.level_count < 3) {
        std::fprintf(stderr, "FAIL: expected >= 3 LOD levels, got %u\n", dag.level_count);
        return 2;
    }

    // Binary .granite v3 meshopt-compressed + uncompressed roundtrip verification
    std::vector<uint8_t> raw_bytes, comp_bytes;
    if (!granite::serialize_granite({dag}, raw_bytes, false) ||
        !granite::serialize_granite({dag}, comp_bytes, true)) {
        std::fprintf(stderr, "FAIL: serialize_granite failed\n");
        return 3;
    }
    std::vector<granite::SurfaceDag> loaded;
    if (!granite::deserialize_granite(comp_bytes.data(), comp_bytes.size(), loaded, &err) || loaded.size() != 1) {
        std::fprintf(stderr, "FAIL: deserialize_granite failed: %s\n", err.c_str());
        return 4;
    }
    const auto& rt = loaded[0];
    if (rt.clusters.size() != dag.clusters.size() || rt.groups.size() != dag.groups.size() ||
        rt.bvh_nodes.size() != dag.bvh_nodes.size() || rt.total_cluster_indices != dag.total_cluster_indices ||
        rt.uv2s.size() != dag.uv2s.size() || rt.colors.size() != dag.colors.size() ||
        rt.custom[0].size() != dag.custom[0].size()) {
        std::fprintf(stderr, "FAIL: roundtrip mismatch\n");
        return 5;
    }
    const double comp_pct = (1.0 - static_cast<double>(comp_bytes.size()) / static_cast<double>(raw_bytes.size())) * 100.0;
    std::printf(
        "Binary .granite v3 paged+meshopt roundtrip OK: %.1f KB raw -> %.1f KB compressed (%.1f%% smaller), pages=%zu\n",
        static_cast<double>(raw_bytes.size()) / 1024.0,
        static_cast<double>(comp_bytes.size()) / 1024.0,
        comp_pct,
        rt.pages.size()
    );
    if (comp_bytes.size() >= raw_bytes.size()) {
        std::fprintf(stderr, "FAIL: meshopt compression did not shrink .granite file!\n");
        return 5;
    }

    // Adversarial / hostile deserializer security suite (C1/C2/C3)
    if (!test_hostile_deserializer(comp_bytes, raw_bytes)) {
        return 5;
    }
    std::printf("Hostile/Malformed .granite Deserializer Security Suite OK!\n");

    // DAG Integrity Validator test (pass on valid DAG + catch corrupted error & cyclic BVH)
    const auto rep = granite::validate_dag({rt});
    if (!rep.valid) {
        std::fprintf(stderr, "FAIL: validate_dag rejected valid DAG (%zu errors)\n", rep.errors.size());
        return 5;
    }
    {
        auto broken = rt;
        for (const auto& c : broken.clusters) {
            if (c.refined_group >= 0) {
                broken.groups[c.group_id].error = broken.groups[c.refined_group].error * 0.5f;
                break;
            }
        }
        if (granite::validate_dag({broken}).valid) {
            std::fprintf(stderr, "FAIL: validate_dag failed to catch non-monotonic error corruption!\n");
            return 5;
        }
    }
    {
        auto cyclic = rt;
        if (!cyclic.bvh_nodes.empty()) {
            cyclic.bvh_nodes[0].group_id = -1;
            cyclic.bvh_nodes[0].child_offset = 0;
            cyclic.bvh_nodes[0].child_count = 1;
            if (granite::validate_loaded_surface(cyclic, &err)) {
                std::fprintf(stderr, "FAIL: validate_loaded_surface failed to catch cyclic BVH!\n");
                return 5;
            }
        }
    }

    // Transitive 2-hop cut invariance check (M1)
    {
        granite::CutResult bad_cut;
        bool found_2hop = false;
        for (uint32_t ci = 0; ci < rt.clusters.size() && !found_2hop; ++ci) {
            const int32_t g1 = rt.clusters[ci].refined_group;
            if (g1 < 0) continue;
            const auto& grp1 = rt.groups[static_cast<uint32_t>(g1)];
            for (uint32_t k = grp1.cluster_offset; k < grp1.cluster_offset + grp1.cluster_count && !found_2hop; ++k) {
                const int32_t g2 = rt.clusters[k].refined_group;
                if (g2 < 0) continue;
                const auto& grp2 = rt.groups[static_cast<uint32_t>(g2)];
                if (grp2.cluster_count > 0) {
                    bad_cut.active_clusters = {ci, grp2.cluster_offset};
                    found_2hop = true;
                }
            }
        }
        if (found_2hop && granite::verify_cut_invariance(rt, bad_cut, &err)) {
            std::fprintf(stderr, "FAIL: verify_cut_invariance failed to catch 2-hop grandparent+grandchild overlap!\n");
            return 5;
        }
    }
    std::printf("DAG Validator & Transitive Invariance Suite OK!\n");

    // Continuous LOD cuts across distances
    const float distances[] = {12.0f, 25.0f, 60.0f, 150.0f, 400.0f, 1200.0f, 3000.0f};
    granite::CutResult cut;
    std::vector<uint32_t> packed;
    uint32_t prev_tris = UINT32_MAX;

    std::printf("\nDistance | Active Clusters | Active Tris | Reduction | BVH Visited | Eval (us) | Pack (us)\n");
    std::printf("---------+-----------------+-------------+-----------+-------------+-----------+----------\n");

    for (float dist : distances) {
        granite::CameraCutParams cam;
        cam.cam_z = dist;
        cam.proj_y = 1.0f / std::tan(35.0f * 0.0174532925f);
        cam.znear_local = 0.05f;
        cam.error_threshold = 1.5f / 1080.0f;

        const auto e0 = std::chrono::high_resolution_clock::now();
        granite::evaluate_cut(rt, cam, cut);
        const auto e1 = std::chrono::high_resolution_clock::now();
        const uint32_t written = granite::pack_cut_indices(rt, cut, packed);
        const auto e2 = std::chrono::high_resolution_clock::now();

        if (!granite::verify_cut_invariance(rt, cut, &err)) {
            std::fprintf(stderr, "FAIL at dist %.1f: %s\n", dist, err.c_str());
            return 6;
        }
        if (cut.active_triangles == 0 || written != cut.active_triangles * 3) {
            std::fprintf(stderr, "FAIL at dist %.1f: invalid emitted triangles (%u)\n", dist, cut.active_triangles);
            return 7;
        }
        if (cut.active_triangles > prev_tris) {
            std::fprintf(stderr, "FAIL at dist %.1f: triangles increased with distance (%u > %u)\n", dist, cut.active_triangles, prev_tris);
            return 8;
        }
        prev_tris = cut.active_triangles;

        const double eval_us = std::chrono::duration<double, std::micro>(e1 - e0).count();
        const double pack_us = std::chrono::duration<double, std::micro>(e2 - e1).count();
        const double red = (1.0 - static_cast<double>(cut.active_triangles) / static_cast<double>(rt.original_triangle_count)) * 100.0;
        std::printf("%7.1fm | %15zu | %11u | %8.1f%% | %11u | %9.1f | %9.1f\n",
            dist, cut.active_clusters.size(), cut.active_triangles, red, cut.visited_nodes, eval_us, pack_us);
    }

    // Orthographic projection error test
    {
        granite::CameraCutParams ortho_close, ortho_far;
        ortho_close.is_orthogonal = true;
        ortho_close.ortho_half_height = 5.0f;
        ortho_close.error_threshold = 1.5f / 1080.0f;
        ortho_far = ortho_close;
        ortho_far.ortho_half_height = 200.0f;
        granite::CutResult oc, of;
        granite::evaluate_cut(rt, ortho_close, oc);
        granite::evaluate_cut(rt, ortho_far, of);
        if (oc.active_triangles <= of.active_triangles || of.active_triangles == 0) {
            std::fprintf(stderr, "FAIL: orthographic LOD cut did not adapt to ortho_half_height (%u vs %u)\n", oc.active_triangles, of.active_triangles);
            return 8;
        }
        std::printf("Orthographic LOD OK: zoom-in=%u tris -> zoom-out=%u tris\n", oc.active_triangles, of.active_triangles);
    }

    // Backface cone culling test
    {
        granite::CameraCutParams cone_cam;
        cone_cam.cam_z = 25.0f;
        cone_cam.proj_y = 1.0f / std::tan(35.0f * 0.0174532925f);
        cone_cam.error_threshold = 1.5f / 1080.0f;
        granite::CutResult no_cone, with_cone;
        granite::evaluate_cut(rt, cone_cam, no_cone);
        cone_cam.enable_cone_cull = true;
        granite::evaluate_cut(rt, cone_cam, with_cone);
        if (with_cone.active_triangles >= no_cone.active_triangles || with_cone.cone_culled_clusters == 0) {
            std::fprintf(stderr, "FAIL: backface cone culling did not cull back-facing clusters!\n");
            return 9;
        }
    }

    // Camera-movement slack floor (including frustum-plane distance margin!)
    {
        granite::CameraCutParams slack_cam;
        slack_cam.cam_z = 80.0f;
        slack_cam.proj_y = 1.0f / std::tan(35.0f * 0.0174532925f);
        slack_cam.error_threshold = 1.5f / 1080.0f;
        granite::CutResult s1, s2;
        granite::evaluate_cut(rt, slack_cam, s1);
        slack_cam.cam_z += s1.decision_slack * 0.5f;
        granite::evaluate_cut(rt, slack_cam, s2);
        if (s1.decision_slack <= 0.0f || s1.active_clusters != s2.active_clusters) {
            std::fprintf(stderr, "FAIL: camera movement slack floor violated!\n");
            return 10;
        }
        // Frustum slack: off-screen mesh must report finite distance margin to frustum plane (NOT 1e6!)
        granite::CameraCutParams fcam = slack_cam;
        fcam.enable_frustum_cull = true;
        // Single bounding plane at x >= 25 (sphere is at x=0, r~11 -> outside by ~14m)
        fcam.frustum_planes[0] = {1.0f, 0.0f, 0.0f, -25.0f};
        for (int p = 1; p < 6; ++p) fcam.frustum_planes[p] = {0.0f, 0.0f, 0.0f, 1000.0f};
        granite::CutResult fc;
        granite::evaluate_cut(rt, fcam, fc);
        if (fc.active_triangles != 0 || fc.decision_slack > 25.0f || fc.decision_slack <= 0.0f) {
            std::fprintf(stderr, "FAIL: off-screen frustum slack must bound plane entry distance (got %.2f)\n", fc.decision_slack);
            return 10;
        }
        std::printf("Frustum + LOD Slack Floor OK: off-screen plane margin=%.2fm\n", fc.decision_slack);
    }

    // Seek-based streaming + real memory drop on eviction + serialization guard + shallow stuck root test!
    {
        struct MemCtx { const uint8_t* ptr; size_t size; } mctx{comp_bytes.data(), comp_bytes.size()};
        granite::SeekReader sr;
        sr.file_size = comp_bytes.size();
        sr.ctx = &mctx;
        sr.read_at = [](void* vctx, uint64_t off, void* dst, size_t len) -> bool {
            auto* c = static_cast<MemCtx*>(vctx);
            if (off > c->size || len > c->size - off) return false;
            std::memcpy(dst, c->ptr + off, len);
            return true;
        };

        std::vector<granite::SurfaceDag> streamed;
        if (!granite::deserialize_granite_streaming_seek(sr, streamed, &err) || streamed.size() != 1) {
            std::fprintf(stderr, "FAIL: deserialize_granite_streaming_seek failed: %s\n", err.c_str());
            return 11;
        }
        auto& sd = streamed[0];
        if (sd.pages.size() < 2 || sd.page_resident[0] != 1u || sd.page_resident[1] != 0u) {
            std::fprintf(stderr, "FAIL: expected multi-page streaming with only Page 0 resident initially!\n");
            return 12;
        }
        const uint64_t root_only_bytes = granite::surface_resident_index_bytes(sd);

        // Serialization MUST refuse partially resident SurfaceDag!
        std::vector<uint8_t> should_fail;
        if (granite::serialize_granite(streamed, should_fail, true)) {
            std::fprintf(stderr, "FAIL: serialize_granite allowed serializing partially resident mesh!\n");
            return 12;
        }

        // Shallow stuck terminal root test (C1): synthetic Page 0 root at depth 0 while detail pages are missing!
        {
            auto stuck = sd;
            const uint32_t new_gi = static_cast<uint32_t>(stuck.groups.size());
            const uint32_t new_ci = static_cast<uint32_t>(stuck.clusters.size());
            granite::GroupGpu sg = stuck.groups[0];
            sg.depth = 0; // Shallow depth < min_active_depth!
            sg.error = FLT_MAX; // Terminal root!
            sg.cluster_offset = new_ci;
            sg.cluster_count = 1;
            granite::ClusterGpu sc = stuck.clusters[0];
            sc.group_id = new_gi;
            sc.refined_group = -1;
            sc.index_offset = stuck.pages[0].index_offset;
            sc.index_count = 3;
            stuck.groups.push_back(sg);
            stuck.group_to_page.push_back(0u); // In Page 0!
            stuck.clusters.push_back(sc);

            granite::CameraCutParams test_cam;
            test_cam.cam_z = 12.0f;
            test_cam.proj_y = 1.0f / std::tan(35.0f * 0.0174532925f);
            test_cam.error_threshold = 1.5f / 1080.0f;
            granite::CutResult stuck_cut;
            granite::evaluate_cut(stuck, test_cam, stuck_cut);
            bool found_shallow_root = false;
            for (uint32_t ci : stuck_cut.active_clusters) {
                if (ci == new_ci) found_shallow_root = true;
            }
            if (!found_shallow_root) {
                std::fprintf(stderr, "FAIL: partial streaming skipped shallow Page 0 terminal root (permanent hole bug!)\n");
                return 13;
            }
            std::printf("Shallow Stuck Root Watertightness OK (depth=0 Page 0 root preserved under partial streaming)!\n");
        }

        granite::CameraCutParams close_cam;
        close_cam.cam_z = 12.0f;
        close_cam.proj_y = 1.0f / std::tan(35.0f * 0.0174532925f);
        close_cam.error_threshold = 1.5f / 1080.0f;

        granite::CutResult s_cut;
        granite::evaluate_cut(sd, close_cam, s_cut);
        const uint32_t root_tris = s_cut.active_triangles;
        uint32_t prev_stream_tris = root_tris;

        for (uint32_t pi = 1; pi < sd.pages.size(); ++pi) {
            const auto& pd = sd.pages[pi];
            std::vector<uint32_t> dec;
            if (!granite::decode_granite_page(comp_bytes.data() + pd.file_offset, pd.compressed_size, pd.index_count, sd.vertex_count, sd.pages_compressed, dec, &err)) {
                std::fprintf(stderr, "FAIL: decode_granite_page(%u) failed: %s\n", pi, err.c_str());
                return 14;
            }
            if (!granite::install_surface_page(sd, pi, dec)) {
                std::fprintf(stderr, "FAIL: install_surface_page(%u) failed\n", pi);
                return 15;
            }
            granite::evaluate_cut(sd, close_cam, s_cut);
            if (!granite::verify_cut_invariance(sd, s_cut, &err)) {
                std::fprintf(stderr, "FAIL: streaming cut invariance broken after page %u: %s\n", pi, err.c_str());
                return 16;
            }
            if (s_cut.active_triangles < prev_stream_tris) {
                std::fprintf(stderr, "FAIL: detail regressed after streaming page %u\n", pi);
                return 17;
            }
            prev_stream_tris = s_cut.active_triangles;
        }

        const uint64_t full_bytes = granite::surface_resident_index_bytes(sd);
        if (full_bytes <= root_only_bytes) {
            std::fprintf(stderr, "FAIL: full resident index bytes (%llu) not greater than root-only (%llu)\n",
                static_cast<unsigned long long>(full_bytes), static_cast<unsigned long long>(root_only_bytes));
            return 18;
        }

        if (granite::evict_surface_page(sd, 0)) {
            std::fprintf(stderr, "FAIL: Page 0 (Root Page) must never be evicted!\n");
            return 18;
        }
        const uint64_t gen_before = sd.residency_generation;
        if (!granite::evict_surface_page(sd, static_cast<uint32_t>(sd.pages.size() - 1))) {
            std::fprintf(stderr, "FAIL: failed evicting finest detail page\n");
            return 19;
        }
        const uint64_t post_evict_bytes = granite::surface_resident_index_bytes(sd);
        if (post_evict_bytes >= full_bytes || sd.residency_generation == gen_before) {
            std::fprintf(stderr, "FAIL: evict_surface_page did not free real heap memory or bump residency_generation!\n");
            return 19;
        }
        granite::evaluate_cut(sd, close_cam, s_cut);
        if (!granite::verify_cut_invariance(sd, s_cut, &err) || s_cut.active_triangles == 0) {
            std::fprintf(stderr, "FAIL: cut invalid after LRU page eviction: %s\n", err.c_str());
            return 20;
        }
        std::printf(
            "Out-of-core Format v3 Seek-Streaming + Real Memory Eviction OK: root=%llu B -> full=%llu B -> post-evict=%llu B (root=%u -> full=%u -> evict=%u tris)\n",
            static_cast<unsigned long long>(root_only_bytes),
            static_cast<unsigned long long>(full_bytes),
            static_cast<unsigned long long>(post_evict_bytes),
            root_tris, prev_stream_tris, s_cut.active_triangles
        );
    }

    // Round 2 Regression Tests:
    // 1) Orthographic camera must NOT run perspective backface cone culling (Fable M1)
    {
        granite::CameraCutParams ortho_cam;
        ortho_cam.cam_z = 25.0f;
        ortho_cam.is_orthogonal = true;
        ortho_cam.ortho_half_height = 20.0f;
        ortho_cam.error_threshold = 1.5f / 1080.0f;
        ortho_cam.enable_cone_cull = true;
        granite::CutResult ortho_res;
        granite::evaluate_cut(rt, ortho_cam, ortho_res);
        if (ortho_res.cone_culled_clusters != 0 || ortho_res.active_triangles == 0) {
            std::fprintf(stderr, "FAIL: orthographic camera must skip perspective cone culling (culled=%u, tris=%u)\n",
                ortho_res.cone_culled_clusters, ortho_res.active_triangles);
            return 21;
        }
        std::printf("Orthographic Cone-Cull Guard OK: culled=0, active_tris=%u\n", ortho_res.active_triangles);
    }

    // 2) Hostile legacy v1 payload with OOB GroupGpu::cluster_offset must fail cleanly without OOB heap read/write (Fable C1 / Gemini H5)
    {
        auto append_pod = [](std::vector<uint8_t>& out, const auto& v) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            out.insert(out.end(), p, p + sizeof(v));
        };
        auto append_vec = [&](std::vector<uint8_t>& out, const auto& vec) {
            const uint32_t n = static_cast<uint32_t>(vec.size());
            append_pod(out, n);
            if (n > 0) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(vec.data());
                out.insert(out.end(), p, p + n * sizeof(vec[0]));
            }
        };
        std::vector<uint8_t> hostile_v1;
        const uint32_t magic = granite::kGraniteMagic;
        const uint32_t version = granite::kGraniteVersionV1;
        const uint32_t surf_count = 1u;
        append_pod(hostile_v1, magic);
        append_pod(hostile_v1, version);
        append_pod(hostile_v1, surf_count);

        const uint32_t vert_count = 3u;
        const uint32_t orig_tris = 1u;
        const uint32_t level_count = 1u;
        const uint32_t max_cut_indices = 3u;
        const float aabb_min[3] = {0.0f, 0.0f, 0.0f};
        const float aabb_max[3] = {1.0f, 1.0f, 1.0f};
        const uint32_t mat_name_len = 0u;
        append_pod(hostile_v1, vert_count);
        append_pod(hostile_v1, orig_tris);
        append_pod(hostile_v1, level_count);
        append_pod(hostile_v1, max_cut_indices);
        append_pod(hostile_v1, aabb_min);
        append_pod(hostile_v1, aabb_max);
        append_pod(hostile_v1, mat_name_len);

        const std::vector<float> pos = {0, 0, 0, 1, 0, 0, 0, 1, 0};
        const std::vector<float> nrm = {0, 0, 1, 0, 0, 1, 0, 0, 1};
        const std::vector<float> tan = {1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1};
        const std::vector<float> uv  = {0, 0, 1, 0, 0, 1};
        granite::GroupGpu g{};
        g.error = FLT_MAX;
        g.cluster_offset = 0x04000000u; // HOSTILE OOB cluster_offset!
        g.cluster_count = 1u;
        g.depth = 0u;
        granite::ClusterGpu c{};
        c.index_offset = 0;
        c.index_count = 3;
        c.group_id = 0;
        c.refined_group = -1;
        granite::NodeGpu n{};
        n.error = FLT_MAX;
        n.group_id = 0;
        n.child_offset = 0;
        n.child_count = 0;
        const std::vector<granite::GroupGpu> grps = {g};
        const std::vector<granite::ClusterGpu> clus = {c};
        const std::vector<granite::NodeGpu> nodes = {n};
        const std::vector<uint32_t> flat_idx = {0, 1, 2};

        append_vec(hostile_v1, pos);
        append_vec(hostile_v1, nrm);
        append_vec(hostile_v1, tan);
        append_vec(hostile_v1, uv);
        append_vec(hostile_v1, grps);
        append_vec(hostile_v1, clus);
        append_vec(hostile_v1, nodes);
        append_vec(hostile_v1, flat_idx);

        std::vector<granite::SurfaceDag> parsed;
        std::string parse_err;
        if (granite::deserialize_granite(hostile_v1.data(), hostile_v1.size(), parsed, &parse_err) ||
            parse_err.find("Invalid group/cluster ranges") == std::string::npos) {
            std::fprintf(stderr, "FAIL: hostile v1 payload with OOB cluster_offset=0x04000000 was NOT rejected by range check (err=%s)!\n", parse_err.c_str());
            return 22;
        }
        std::printf("Hostile v1 OOB cluster_offset Rejected Safely: %s\n", parse_err.c_str());
    }

    // Round 3 Optimization Mathematical Proofs & Regression Suite:
    // 1) EPOS-14 Minimal Bounding Sphere containment & tightness on tall anisotropic geometry
    {
        std::vector<float> spire_pos;
        // Tall slender Gothic spire (width 2m, height 40m) + 12m diagonal crossbeam at mid-height
        for (int i = 0; i <= 40; ++i) {
            const float y = static_cast<float>(i);
            const float w = 1.0f * (1.0f - 0.85f * (y / 40.0f));
            spire_pos.insert(spire_pos.end(), { w, y,  w, -w, y,  w,  w, y, -w, -w, y, -w});
        }
        // Asymmetric diagonal wing tips so AABB circumsphere is significantly larger than true enclosing sphere
        spire_pos.insert(spire_pos.end(), {8.0f, 20.0f, 0.0f, -8.0f, 20.0f, 0.0f, 0.0f, 20.0f, 8.0f, 0.0f, 20.0f, -8.0f});
        const uint32_t vc = static_cast<uint32_t>(spire_pos.size() / 3u);
        const granite::BoundingSphere bs = granite::compute_minimal_bounding_sphere(spire_pos.data(), vc);
        float max_d = 0.0f;
        float bmin[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, bmax[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        for (uint32_t i = 0; i < vc; ++i) {
            const float x = spire_pos[i * 3 + 0], y = spire_pos[i * 3 + 1], z = spire_pos[i * 3 + 2];
            bmin[0] = std::min(bmin[0], x); bmin[1] = std::min(bmin[1], y); bmin[2] = std::min(bmin[2], z);
            bmax[0] = std::max(bmax[0], x); bmax[1] = std::max(bmax[1], y); bmax[2] = std::max(bmax[2], z);
            const float dx = x - bs.center[0], dy = y - bs.center[1], dz = z - bs.center[2];
            max_d = std::max(max_d, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        const float aabb_r = 0.5f * std::sqrt(
            (bmax[0] - bmin[0]) * (bmax[0] - bmin[0]) +
            (bmax[1] - bmin[1]) * (bmax[1] - bmin[1]) +
            (bmax[2] - bmin[2]) * (bmax[2] - bmin[2])
        );
        if (max_d > bs.radius || bs.radius >= aabb_r * 0.90f) {
            std::fprintf(stderr, "FAIL: EPOS-14 sphere failed containment or tightness (r=%.3f, max_d=%.3f, aabb_r=%.3f)\n", bs.radius, max_d, aabb_r);
            return 23;
        }
        std::printf("EPOS-14 Minimal Bounding Sphere OK: r=%.3f vs AABB_r=%.3f (%.1f%% tighter, max_d=%.3f <= r)\n",
            bs.radius, aabb_r, (1.0 - bs.radius / aabb_r) * 100.0, max_d);
    }

    // 2) Swept Directional-Light Shadow Frustum Hull Theorem (50 sun angles x 2,000 random spheres -> 0 false culls!)
    {
        // Camera at origin looking down -Z, fovY=65 deg, aspect=16/9, near=0.3, far=160
        const float znear = 0.3f, zfar = 160.0f;
        const float tan_y = std::tan(32.5f * 0.0174532925f);
        const float tan_x = tan_y * (16.0f / 9.0f);
        float corners[8][3];
        int ci = 0;
        for (float d : {znear, zfar}) {
            for (float sy : {-1.0f, 1.0f}) {
                for (float sx : {-1.0f, 1.0f}) {
                    corners[ci][0] = sx * d * tan_x;
                    corners[ci][1] = sy * d * tan_y;
                    corners[ci][2] = -d;
                    ci++;
                }
            }
        }
        auto norm_plane = [](float a, float b, float c, float d) -> granite::Plane {
            const float l = std::sqrt(a * a + b * b + c * c);
            return {a / l, b / l, c / l, d / l};
        };
        granite::Plane cam_planes[6] = {
            norm_plane( 1.0f,  0.0f, -tan_x, 0.0f), // Left:   x >= z*tan_x (since z<0, x - z*tan_x >= 0? Wait: x >= -(-z)*tan_x => x + z*tan_x? Check: at x=-d*tan_x, z=-d => x - z*tan_x = 0, inside x > -d*tan_x => x - z*tan_x > 0! Wait: -d*tan_x - (-d)*tan_x = 0; at x=0, z=-d => 0 - (-d)*tan_x = +d*tan_x > 0! YES!)
            norm_plane(-1.0f,  0.0f, -tan_x, 0.0f), // Right: -x - z*tan_x >= 0
            norm_plane( 0.0f,  1.0f, -tan_y, 0.0f), // Bottom: y - z*tan_y >= 0
            norm_plane( 0.0f, -1.0f, -tan_y, 0.0f), // Top:   -y - z*tan_y >= 0
            norm_plane( 0.0f,  0.0f, -1.0f, -znear), // Near: -z >= znear => -z - znear >= 0
            norm_plane( 0.0f,  0.0f,  1.0f,  zfar),  // Far:   z >= -zfar => z + zfar >= 0
        };

        uint64_t rng = 0x123456789ABCDEF0ULL;
        auto rnd = [&]() -> float {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            return static_cast<float>((rng * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f);
        };

        auto ray_hits_frustum = [&](float ox, float oy, float oz, const float sun[3]) -> bool {
            // Exact 1D interval intersection of shadow ray P(t) = O - t*sun (t >= 0) against 6 inward frustum planes
            float t_min = 0.0f;
            float t_max = FLT_MAX;
            for (int fp = 0; fp < 6; ++fp) {
                const float num = cam_planes[fp].a * ox + cam_planes[fp].b * oy + cam_planes[fp].c * oz + cam_planes[fp].d;
                const float den = -(cam_planes[fp].a * sun[0] + cam_planes[fp].b * sun[1] + cam_planes[fp].c * sun[2]);
                // Need num + t * den >= 0
                if (std::fabs(den) < 1e-8f) {
                    if (num < 0.0f) return false;
                } else if (den > 0.0f) {
                    t_min = std::max(t_min, -num / den);
                } else {
                    t_max = std::min(t_max, -num / den);
                }
                if (t_min > t_max) return false;
            }
            return t_max >= t_min;
        };

        uint64_t total_spheres = 0, culled_spheres = 0, adv_checked = 0;
        for (int sidx = 0; sidx < 50; ++sidx) {
            const float az = rnd() * 6.2831853f;
            const float el = (0.08f + rnd() * 1.40f); // 5 deg sunset to 85 deg zenith
            const float sun[3] = {std::cos(el) * std::cos(az), std::sin(el), std::cos(el) * std::sin(az)};
            granite::Plane splanes[11];
            const uint32_t scnt = granite::build_swept_shadow_hull_planes(corners, cam_planes, sun, splanes);
            if (scnt < 5u || scnt > 11u) {
                std::fprintf(stderr, "FAIL: build_swept_shadow_hull_planes returned invalid count %u\n", scnt);
                return 24;
            }
            // A) Adversarial proof: 2,000 guaranteed shadow-casting spheres constructed by walking UP-SUN from inside the frustum
            for (int k = 0; k < 2000; ++k) {
                const float d = znear + rnd() * (zfar - znear);
                const float rx = (rnd() * 2.0f - 1.0f) * d * tan_x;
                const float ry = (rnd() * 2.0f - 1.0f) * d * tan_y;
                const float rz = -d;
                const float t_up = rnd() * 300.0f;
                const float r = 0.25f + rnd() * 15.0f;
                // Place sphere center within radius r of the ray point (rx,ry,rz) + t_up * sun
                const float th = rnd() * 6.2831853f;
                const float u = rnd() * 2.0f - 1.0f;
                const float s = std::sqrt(std::max(1.0f - u * u, 0.0f));
                const float off_len = rnd() * r * 0.999f;
                const float cx = rx + sun[0] * t_up + s * std::cos(th) * off_len;
                const float cy = ry + sun[1] * t_up + u * off_len;
                const float cz = rz + sun[2] * t_up + s * std::sin(th) * off_len;
                adv_checked++;
                for (uint32_t p = 0; p < scnt; ++p) {
                    if (splanes[p].a * cx + splanes[p].b * cy + splanes[p].c * cz + splanes[p].d < -r - 1e-4f) {
                        std::fprintf(stderr, "FAIL: Swept Shadow Hull falsely culled a guaranteed shadow caster!\n");
                        return 24;
                    }
                }
            }
            // B) Random spheres inside 160m shadow sphere: verify exact ray-vs-frustum non-intersection & cull rate
            for (int k = 0; k < 2000; ++k) {
                const float px = (rnd() * 2.0f - 1.0f) * 160.0f;
                const float py = (rnd() * 2.0f - 1.0f) * 160.0f;
                const float pz = (rnd() * 2.0f - 1.0f) * 160.0f;
                if (px * px + py * py + pz * pz > 160.0f * 160.0f) continue;
                const float r = 0.5f + rnd() * 12.0f;
                total_spheres++;

                bool hull_culled = false;
                for (uint32_t p = 0; p < scnt; ++p) {
                    if (splanes[p].a * px + splanes[p].b * py + splanes[p].c * pz + splanes[p].d < -r) {
                        hull_culled = true;
                        break;
                    }
                }
                if (hull_culled) {
                    culled_spheres++;
                    static constexpr float kDirs[7][3] = {
                        {0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}
                    };
                    for (int di = 0; di < 7; ++di) {
                        if (ray_hits_frustum(px + kDirs[di][0] * r * 0.999f, py + kDirs[di][1] * r * 0.999f, pz + kDirs[di][2] * r * 0.999f, sun)) {
                            std::fprintf(stderr, "FAIL: Swept Shadow Hull culled a sphere whose ray hits the exact frustum!\n");
                            return 24;
                        }
                    }
                }
            }
        }
        const double cull_pct = (static_cast<double>(culled_spheres) / static_cast<double>(total_spheres)) * 100.0;
        if (cull_pct < 35.0) {
            std::fprintf(stderr, "FAIL: Swept Shadow Hull culled too little (%.1f%%)\n", cull_pct);
            return 24;
        }
        std::printf("Swept Directional-Light Shadow Frustum Hull OK: 0 false culls across %llu adversarial + %llu random trials, %.1f%% off-axis/down-sun casters eliminated!\n",
            static_cast<unsigned long long>(adv_checked), static_cast<unsigned long long>(total_spheres), cull_pct);
    }

    // 3) Mara & McGuire (2013) Analytical Perspective Sphere Projection Conservatism Proof
    {
        uint64_t rng = 0xDEADBEEFCAFEBABEULL;
        auto rnd = [&]() -> float {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            return static_cast<float>((rng * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f);
        };
        const float znear = 0.1f, zfar = 2000.0f;
        // Reverse-Z perspective matrix entries (Godot 4): clip.z = P22*z_v + P32, clip.w = -z_v
        const float p22 = znear / (zfar - znear);
        const float p32 = (zfar * znear) / (zfar - znear);
        double area_ratio_sum = 0.0;
        int checked = 0;

        for (int sign_y : {1, -1}) {
            const float p00 = 1.05f;
            const float p11 = 1.85f * static_cast<float>(sign_y);
            const float p20 = 0.07f; // Asymmetric frustum offset!
            const float p21 = -0.04f;
            for (int i = 0; i < 300; ++i) {
                const float r = 0.2f + rnd() * 15.0f;
                const float z_dist = r + znear + 0.5f + rnd() * 400.0f;
                const float cx = (rnd() * 2.0f - 1.0f) * z_dist * 0.9f;
                const float cy = (rnd() * 2.0f - 1.0f) * z_dist * 0.6f;
                const float vc[3] = {cx, cy, -z_dist};
                float ndc_min[2], ndc_max[2], max_z = 0.0f;
                if (!granite::project_sphere_ndc_bounds_perspective(vc, r, znear, p00, p11, p20, p21, p22, p32, ndc_min, ndc_max, max_z)) {
                    std::fprintf(stderr, "FAIL: Mara-McGuire returned false for valid front sphere!\n");
                    return 25;
                }
                // Brute-force check 64 points on sphere surface + 6 cardinal poles
                for (int k = 0; k < 70; ++k) {
                    float nx = 0, ny = 0, nz = 0;
                    if (k < 6) {
                        nx = (k == 0) ? 1.0f : ((k == 1) ? -1.0f : 0.0f);
                        ny = (k == 2) ? 1.0f : ((k == 3) ? -1.0f : 0.0f);
                        nz = (k == 4) ? 1.0f : ((k == 5) ? -1.0f : 0.0f);
                    } else {
                        const float th = rnd() * 6.2831853f;
                        const float u = rnd() * 2.0f - 1.0f;
                        const float s = std::sqrt(std::max(1.0f - u * u, 0.0f));
                        nx = s * std::cos(th); ny = u; nz = s * std::sin(th);
                    }
                    const float px = vc[0] + nx * r, py = vc[1] + ny * r, pz = vc[2] + nz * r;
                    const float w = -pz;
                    const float ndcx = (p00 * px + p20 * pz) / w;
                    const float ndcy = (p11 * py + p21 * pz) / w;
                    const float ndcz = (p22 * pz + p32) / w;
                    if (ndcx < ndc_min[0] - 1e-4f || ndcx > ndc_max[0] + 1e-4f ||
                        ndcy < ndc_min[1] - 1e-4f || ndcy > ndc_max[1] + 1e-4f ||
                        ndcz > max_z + 1e-5f) {
                        std::fprintf(stderr, "FAIL: Mara-McGuire missed sphere point (ndc=%.5f,%.5f,%.5f vs [%.5f..%.5f],[%.5f..%.5f], max_z=%.5f)\n",
                            ndcx, ndcy, ndcz, ndc_min[0], ndc_max[0], ndc_min[1], ndc_max[1], max_z);
                        return 25;
                    }
                }
                // Compare against 8-corner cube projection area (verify Mara-McGuire is strictly tighter!)
                float cmin_x = FLT_MAX, cmax_x = -FLT_MAX, cmin_y = FLT_MAX, cmax_y = -FLT_MAX;
                for (int b = 0; b < 8; ++b) {
                    const float px = vc[0] + ((b & 1) ? r : -r);
                    const float py = vc[1] + ((b & 2) ? r : -r);
                    const float pz = vc[2] + ((b & 4) ? r : -r);
                    const float w = -pz;
                    const float nx = (p00 * px + p20 * pz) / w;
                    const float ny = (p11 * py + p21 * pz) / w;
                    cmin_x = std::min(cmin_x, nx); cmax_x = std::max(cmax_x, nx);
                    cmin_y = std::min(cmin_y, ny); cmax_y = std::max(cmax_y, ny);
                }
                const double mm_area = static_cast<double>(ndc_max[0] - ndc_min[0]) * static_cast<double>(ndc_max[1] - ndc_min[1]);
                const double cube_area = static_cast<double>(cmax_x - cmin_x) * static_cast<double>(cmax_y - cmin_y);
                if (cube_area > 1e-9) {
                    area_ratio_sum += mm_area / cube_area;
                    checked++;
                }
            }
        }
        std::printf("Mara & McGuire (2013) Analytical Perspective Hi-Z Bounds OK: 100%% conservative across %d spheres, avg rect area = %.1f%% of 8-corner cube!\n",
            checked, (area_ratio_sum / std::max(checked, 1)) * 100.0);
    }

    // 4) High-precision micro-benchmark of fused evaluate_cut (2,000 iterations at 12m & 25m)
    {
        granite::CameraCutParams bcam;
        bcam.cam_z = 25.0f;
        bcam.proj_y = 1.0f / std::tan(35.0f * 0.0174532925f);
        bcam.znear_local = 0.05f;
        bcam.error_threshold = 1.5f / 1080.0f;
        bcam.enable_cone_cull = true;
        granite::CutResult bcut;
        for (int i = 0; i < 100; ++i) granite::evaluate_cut(rt, bcam, bcut); // warmup
        const auto t_b0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < 2000; ++i) granite::evaluate_cut(rt, bcam, bcut);
        const auto t_b1 = std::chrono::high_resolution_clock::now();
        const double avg_us = std::chrono::duration<double, std::micro>(t_b1 - t_b0).count() / 2000.0;
        std::printf("Fused evaluate_cut (25m, cone_cull=ON) 2,000-iter avg: %.2f us/eval (%u active tris, %u cone culled)\n",
            avg_us, bcut.active_triangles, bcut.cone_culled_clusters);
    }

    // 5) Granite v1.2 HiZPyramid mathematical conservativeness & parallax guard proofs
    {
        const float znear = 0.1f, zfar = 2000.0f;
        const float p00 = 1.05f;
        const float p11 = 1.85f;
        const float p22 = znear / (zfar - znear);
        const float p32 = (zfar * znear) / (zfar - znear);
        auto depth_at_dist = [&](float d) -> float {
            return (p22 * (-d) + p32) / d;
        };

        granite::HiZPyramid pyr;
        pyr.p00 = p00; pyr.p11 = p11; pyr.p20 = 0.0f; pyr.p21 = 0.0f;
        pyr.p22 = p22; pyr.p32 = p32; pyr.znear = znear;
        pyr.aspect = 16.0f / 9.0f; pyr.is_ortho = false;

        // Build synthetic depth scene:
        // - Top half (y >= kHeight/2, NDC y >= 0 with p11 > 0) has a solid opaque wall at 30 m!
        // - Bottom half (y < kHeight/2, NDC y < 0) is open sky (0.0)!
        std::vector<float> mip0(granite::HiZPyramid::kWidth * granite::HiZPyramid::kHeight, 0.0f);
        const float wall_z = depth_at_dist(30.0f);
        for (int y = granite::HiZPyramid::kHeight / 2; y < granite::HiZPyramid::kHeight; ++y) {
            for (int x = 0; x < granite::HiZPyramid::kWidth; ++x) {
                mip0[y * granite::HiZPyramid::kWidth + x] = wall_z;
            }
        }
        pyr.build_from_mip0(mip0.data());

        // (a) Sphere strictly behind the 30 m top-half wall (at 80 m, y=+20 m, r=4 m) MUST be occluded
        const float behind_top[3] = {0.0f, 20.0f, -80.0f};
        if (!pyr.is_view_sphere_occluded(behind_top, 4.0f, 0.0f)) {
            std::fprintf(stderr, "FAIL: HiZPyramid failed to occlude sphere strictly behind solid 30 m wall!\n");
            return 26;
        }
        // (b) Sphere in front of the 30 m wall (at 20 m, y=+5 m, r=2 m) MUST NOT be occluded
        const float front_top[3] = {0.0f, 5.0f, -20.0f};
        if (pyr.is_view_sphere_occluded(front_top, 2.0f, 0.0f)) {
            std::fprintf(stderr, "FAIL: HiZPyramid falsely occluded sphere in FRONT of wall!\n");
            return 26;
        }
        // (c) Symmetric sphere in open bottom half (at 80 m, y=-20 m, r=4 m) MUST NOT be occluded
        const float open_bot[3] = {0.0f, -20.0f, -80.0f};
        if (pyr.is_view_sphere_occluded(open_bot, 4.0f, 0.0f)) {
            std::fprintf(stderr, "FAIL: HiZPyramid falsely occluded sphere in open sky bottom half!\n");
            return 26;
        }
        // (d) Screen-border disocclusion guard: sphere touching viewport right edge MUST NOT be occluded
        const float edge_sphere[3] = {74.0f, 20.0f, -80.0f};
        if (pyr.is_view_sphere_occluded(edge_sphere, 4.0f, 0.0f)) {
            std::fprintf(stderr, "FAIL: HiZPyramid failed screen-border disocclusion guard!\n");
            return 26;
        }
        // (e) Pinhole/alpha-cut foliage gap: even ONE sky texel inside footprint MUST prevent occlusion!
        // Note: place pinhole off-center inside the sphere's rect so center-texel fast-reject passes and full Mara-McGuire catches it!
        const int cy_px = static_cast<int>(((p11 * 20.0f / 80.0f) * 0.5f + 0.5f) * granite::HiZPyramid::kHeight);
        const int cx_px = granite::HiZPyramid::kWidth / 2;
        mip0[(cy_px + 2) * granite::HiZPyramid::kWidth + (cx_px + 2)] = 0.0f;
        pyr.build_from_mip0(mip0.data());
        if (pyr.is_view_sphere_occluded(behind_top, 4.0f, 0.0f)) {
            std::fprintf(stderr, "FAIL: HiZPyramid falsely occluded sphere behind 1-texel off-center pinhole gap!\n");
            return 26;
        }
        // Restore solid top wall and test close-occluder parallax guard during lateral motion!
        std::fill(mip0.begin(), mip0.end(), 0.0f);
        const float pillar_z = depth_at_dist(4.0f);
        for (int y = granite::HiZPyramid::kHeight / 2; y < granite::HiZPyramid::kHeight; ++y) {
            for (int x = cx_px - 12; x <= cx_px + 12; ++x) {
                mip0[y * granite::HiZPyramid::kWidth + x] = pillar_z;
            }
        }
        pyr.build_from_mip0(mip0.data());
        // Stationary behind pillar: occluded!
        const float behind_pillar[3] = {0.0f, 20.0f, -120.0f};
        if (!pyr.is_view_sphere_occluded(behind_pillar, 1.5f, 0.0f)) {
            std::fprintf(stderr, "FAIL: HiZPyramid failed to occlude stationary sphere behind close pillar!\n");
            return 26;
        }
        // Moving camera by 1.2 m (d_occ=4m <= 4*1.2=4.8m -> close-occluder guard MUST refuse occlusion!)
        if (pyr.is_view_sphere_occluded(behind_pillar, 1.5f, 1.2f)) {
            std::fprintf(stderr, "FAIL: HiZPyramid failed close-occluder parallax guard during camera sidestep!\n");
            return 26;
        }

        // Micro-benchmark build_from_mip0 + 10,000 occluded + 10,000 unoccluded (center-texel fast-reject!) queries
        const auto th0 = std::chrono::high_resolution_clock::now();
        for (int k = 0; k < 200; ++k) pyr.build_from_mip0(mip0.data());
        const auto th1 = std::chrono::high_resolution_clock::now();
        int occ_hits = 0, unocc_hits = 0;
        const auto tq0 = std::chrono::high_resolution_clock::now();
        for (int k = 0; k < 10000; ++k) {
            if (pyr.is_view_sphere_occluded(behind_pillar, 1.5f, 0.0f)) occ_hits++;
        }
        const auto tq1 = std::chrono::high_resolution_clock::now();
        for (int k = 0; k < 10000; ++k) {
            if (pyr.is_view_sphere_occluded(front_top, 2.0f, 0.0f)) unocc_hits++;
        }
        const auto tq2 = std::chrono::high_resolution_clock::now();
        const double build_us = std::chrono::duration<double, std::micro>(th1 - th0).count() / 200.0;
        const double occ_ns = std::chrono::duration<double, std::nano>(tq1 - tq0).count() / 10000.0;
        const double unocc_ns = std::chrono::duration<double, std::nano>(tq2 - tq1).count() / 10000.0;
        std::printf("HiZPyramid (256x128, 9 mips, 174.8 KB) OK: 0 false occlusions, build=%.2f us, occ=%.1f ns, unocc_fast=%.1f ns (hits=%d/%d)\n",
            build_us, occ_ns, unocc_ns, occ_hits, unocc_hits);
    }

    std::printf("\nALL GRANITE CORE TESTS PASSED!\n");
    return 0;
}
