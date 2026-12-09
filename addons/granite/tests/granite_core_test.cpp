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

    std::printf("\nALL GRANITE CORE TESTS PASSED!\n");
    return 0;
}
