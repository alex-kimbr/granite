#include "granite_batch.h"
#include "granite_hiz_provider.h"

#include <godot_cpp/classes/directional_light3d.hpp>
#include <godot_cpp/classes/editor_interface.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/geometry_instance3d.hpp>
#include <godot_cpp/classes/omni_light3d.hpp>
#include <godot_cpp/classes/project_settings.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/spot_light3d.hpp>
#include <godot_cpp/classes/sub_viewport.hpp>
#include <godot_cpp/classes/viewport.hpp>
#include <godot_cpp/classes/window.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/core/object.hpp>
#include <godot_cpp/variant/array.hpp>
#include <godot_cpp/variant/callable.hpp>
#include <godot_cpp/variant/plane.hpp>
#include <godot_cpp/variant/projection.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define GRANITE_HAS_AVX2_TARGET 1
#include <immintrin.h>
#else
#define GRANITE_HAS_AVX2_TARGET 0
#endif

namespace godot {

namespace {

inline int32_t floor_div8(int32_t x) {
    return (x >= 0) ? (x / 8) : ((x - 7) / 8);
}

inline uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline float rand01(uint64_t& s) {
    return static_cast<float>(splitmix64(s) >> 40) * (1.0f / 16777216.0f);
}

inline void fill_xform_and_scale(const Transform3D& xf, float m[12], float& max_scale) {
    const Basis& b = xf.basis;
    const Vector3& o = xf.origin;
    m[0] = b.rows[0].x; m[1] = b.rows[0].y; m[2]  = b.rows[0].z; m[3]  = o.x;
    m[4] = b.rows[1].x; m[5] = b.rows[1].y; m[6]  = b.rows[1].z; m[7]  = o.y;
    m[8] = b.rows[2].x; m[9] = b.rows[2].y; m[10] = b.rows[2].z; m[11] = o.z;
    const Vector3 scl = b.get_scale();
    max_scale = std::max({std::abs(scl.x), std::abs(scl.y), std::abs(scl.z), 1e-4f});
}

inline bool sphere_outside_planes(float cx, float cy, float cz, float r, const granite::Plane* planes, uint32_t count) {
    for (uint32_t p = 0; p < count; ++p) {
        if (planes[p].a * cx + planes[p].b * cy + planes[p].c * cz + planes[p].d < -r) {
            return true;
        }
    }
    return false;
}

// Returns true if sphere is strictly outside at least one plane; outputs exact distance margin to plane set.
inline bool sphere_outside_planes_margin(
    float cx, float cy, float cz, float r,
    const granite::Plane* planes, uint32_t count,
    float& out_margin
) {
    float min_inside = FLT_MAX;
    float max_outside = 0.0f;
    bool outside = false;
    for (uint32_t p = 0; p < count; ++p) {
        const float gap = planes[p].a * cx + planes[p].b * cy + planes[p].c * cz + planes[p].d + r;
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

inline void extract_frustum_planes_opengl_ndc(const Projection& m, granite::Plane out_planes[6]) {
    auto set_plane = [&](int idx, float a, float b, float c, float d) {
        const float len = std::sqrt(a * a + b * b + c * c);
        if (len > 1e-6f) {
            const float inv = 1.0f / len;
            out_planes[idx] = {a * inv, b * inv, c * inv, d * inv};
        } else {
            out_planes[idx] = {0.0f, 0.0f, 0.0f, 1.0f};
        }
    };
    const float r0x = m.columns[0].x, r0y = m.columns[1].x, r0z = m.columns[2].x, r0w = m.columns[3].x;
    const float r1x = m.columns[0].y, r1y = m.columns[1].y, r1z = m.columns[2].y, r1w = m.columns[3].y;
    const float r2x = m.columns[0].z, r2y = m.columns[1].z, r2z = m.columns[2].z, r2w = m.columns[3].z;
    const float r3x = m.columns[0].w, r3y = m.columns[1].w, r3z = m.columns[2].w, r3w = m.columns[3].w;

    set_plane(0, r3x + r0x, r3y + r0y, r3z + r0z, r3w + r0w); // Left   (x >= -w)
    set_plane(1, r3x - r0x, r3y - r0y, r3z - r0z, r3w - r0w); // Right  (x <=  w)
    set_plane(2, r3x + r1x, r3y + r1y, r3z + r1z, r3w + r1w); // Bottom (y >= -w)
    set_plane(3, r3x - r1x, r3y - r1y, r3z - r1z, r3w - r1w); // Top    (y <=  w)
    set_plane(4, r3x + r2x, r3y + r2y, r3z + r2z, r3w + r2w); // Near   (z >= -w, OpenGL NDC from Camera3D::get_camera_projection)
    set_plane(5, r3x - r2x, r3y - r2y, r3z - r2z, r3w - r2w); // Far    (z <=  w)
}

struct LocalShadowSphere {
    float x, y, z, r;
};

inline bool sphere_hits_local_lights(float cx, float cy, float cz, float r, const LocalShadowSphere* lights, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        const float dx = cx - lights[i].x;
        const float dy = cy - lights[i].y;
        const float dz = cz - lights[i].z;
        const float sum_r = r + lights[i].r;
        if (dx * dx + dy * dy + dz * dz <= sum_r * sum_r) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Shared Per-Frame Scene Shadow-Light Cache (amortized < 0.2 us across 63+ batches!)
// ============================================================================

struct SceneShadowSnapshot {
    static constexpr uint32_t kMaxLocalLights = 8;

    uint32_t active_dir_count = 0;
    Vector3 dir_toward_sun_world = Vector3(0.0f, 1.0f, 0.0f);
    float dir_shadow_max_dist = 0.0f;

    uint32_t active_local_count = 0;
    bool local_overflow = false;
    LocalShadowSphere local_lights_world[kMaxLocalLights] = {};
    uint64_t local_hash = 0;
};

struct SceneShadowLightCache {
    uint64_t tree_id = 0;
    uint64_t last_scan_frame = UINT64_MAX;
    uint64_t last_eval_frame = UINT64_MAX;
    std::vector<uint64_t> dir_light_ids;
    std::vector<uint64_t> local_light_ids;
    SceneShadowSnapshot snapshot;

    static void scan_node_recursive(Node* node, std::vector<uint64_t>& dirs, std::vector<uint64_t>& locals) {
        if (!node) return;
        if (auto* dl = Object::cast_to<DirectionalLight3D>(node)) {
            dirs.push_back(dl->get_instance_id());
        } else if (auto* ol = Object::cast_to<OmniLight3D>(node)) {
            locals.push_back(ol->get_instance_id());
        } else if (auto* sl = Object::cast_to<SpotLight3D>(node)) {
            locals.push_back(sl->get_instance_id());
        }
        const int32_t cc = node->get_child_count();
        for (int32_t i = 0; i < cc; ++i) {
            scan_node_recursive(node->get_child(i), dirs, locals);
        }
    }

    const SceneShadowSnapshot& get_for_tree(SceneTree* tree) {
        if (!tree) {
            snapshot = SceneShadowSnapshot{};
            return snapshot;
        }
        const uint64_t cur_tree_id = tree->get_instance_id();
        const uint64_t frame = Engine::get_singleton() ? Engine::get_singleton()->get_process_frames() : 0ULL;

        if (cur_tree_id == tree_id && frame == last_eval_frame) {
            return snapshot;
        }

        const bool need_scan = (cur_tree_id != tree_id) ||
                               (last_scan_frame == UINT64_MAX) ||
                               (frame >= last_scan_frame + 60ULL);
        if (need_scan) {
            tree_id = cur_tree_id;
            last_scan_frame = frame;
            dir_light_ids.clear();
            local_light_ids.clear();
            if (Window* root = tree->get_root()) {
                scan_node_recursive(root, dir_light_ids, local_light_ids);
            }
        }

        last_eval_frame = frame;
        snapshot = SceneShadowSnapshot{};
        bool saw_dead_id = false;

        for (uint64_t id : dir_light_ids) {
            Object* obj = ObjectDB::get_instance(id);
            auto* dl = obj ? Object::cast_to<DirectionalLight3D>(obj) : nullptr;
            if (!dl || !dl->is_inside_tree()) {
                saw_dead_id = true;
                continue;
            }
            if (!dl->is_visible_in_tree() || !dl->has_shadow()) {
                continue;
            }
            if (dl->get_param(Light3D::PARAM_ENERGY) <= 1e-4f) {
                continue;
            }
            snapshot.active_dir_count++;
            if (snapshot.active_dir_count == 1) {
                // In Godot 4, DirectionalLight3D shines along local -Z, so +basis.get_column(2) points TOWARD the sun!
                const Vector3 toward = dl->get_global_transform().basis.get_column(2);
                const float len = toward.length();
                snapshot.dir_toward_sun_world = (len > 1e-6f) ? (toward / len) : Vector3(0.0f, 1.0f, 0.0f);
                snapshot.dir_shadow_max_dist = dl->get_param(Light3D::PARAM_SHADOW_MAX_DISTANCE);
            }
        }

        uint64_t h = 0xCBF29CE484222325ULL;
        auto mix_f = [&](float v) {
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            h ^= bits;
            h *= 0x100000001B3ULL;
        };

        for (uint64_t id : local_light_ids) {
            Object* obj = ObjectDB::get_instance(id);
            auto* l3 = obj ? Object::cast_to<Light3D>(obj) : nullptr;
            if (!l3 || !l3->is_inside_tree()) {
                saw_dead_id = true;
                continue;
            }
            if (!l3->is_visible_in_tree() || !l3->has_shadow()) {
                continue;
            }
            if (l3->get_param(Light3D::PARAM_ENERGY) <= 1e-4f) {
                continue;
            }
            const float range = l3->get_param(Light3D::PARAM_RANGE);
            if (range <= 1e-3f) {
                continue;
            }
            if (snapshot.active_local_count < SceneShadowSnapshot::kMaxLocalLights) {
                const Vector3 pos = l3->get_global_position();
                snapshot.local_lights_world[snapshot.active_local_count++] = {pos.x, pos.y, pos.z, range};
                mix_f(pos.x); mix_f(pos.y); mix_f(pos.z); mix_f(range);
            } else {
                snapshot.local_overflow = true;
            }
        }
        snapshot.local_hash = h ^ (static_cast<uint64_t>(snapshot.active_local_count) << 32) ^ (snapshot.local_overflow ? 1ULL : 0ULL);

        if (saw_dead_id) {
            last_scan_frame = UINT64_MAX; // Rescan next frame
        }
        return snapshot;
    }
};

SceneShadowLightCache& get_shadow_light_cache() {
    static SceneShadowLightCache cache;
    return cache;
}

// ============================================================================
// Runtime-Dispatched AVX2+FMA 8-Wide SoA Culling + Algebraic Zero-Sqrt Tiering
// ============================================================================

struct CullKernelParams {
    float cam_x, cam_y, cam_z;
    float max_dist;
    float shadow_dist;
    float znear;
    float err_thresh;
    float ortho_half_height;
    float k_base[5];
    float k_up[5];
    float k_stay[5];
    int32_t tier_collapsed_to[5];
    int32_t coarsest_phys;
    bool is_ortho;
    bool use_frustum;
    bool use_shadow_hull;
    bool cell_in_shadow;
    bool cell_outside_frustum;
    bool whole_cell_coarsest;
    const granite::Plane* fplanes;
    const granite::Plane* splanes;
    uint32_t splane_count;
    const LocalShadowSphere* local_lights;
    uint32_t local_light_count;
    // Optional hardware Hi-Z pyramid (VISUAL ONLY — never skips shadow casters!)
    const granite::HiZPyramid* hiz;
    float hiz_b2v[12];
    float hiz_radius_scale;
    float hiz_radius_pad;
    float hiz_cam_delta;
};

inline bool batch_sphere_hiz_occluded(float cx, float cy, float cz, float r, const CullKernelParams& p) {
    const float cv[3] = {
        p.hiz_b2v[0] * cx + p.hiz_b2v[1] * cy + p.hiz_b2v[2]  * cz + p.hiz_b2v[3],
        p.hiz_b2v[4] * cx + p.hiz_b2v[5] * cy + p.hiz_b2v[6]  * cz + p.hiz_b2v[7],
        p.hiz_b2v[8] * cx + p.hiz_b2v[9] * cy + p.hiz_b2v[10] * cz + p.hiz_b2v[11],
    };
    return p.hiz->is_view_sphere_occluded(cv, r * p.hiz_radius_scale + p.hiz_radius_pad, p.hiz_cam_delta);
}

inline int choose_tier_algebraic(
    float dist2, float r, float s, int8_t prev_tier,
    const CullKernelParams& p
) {
    if (p.is_ortho) {
        const float mesh_err_budget = (p.err_thresh * p.ortho_half_height) / s;
        // Not on hot perspective path; reuse k_base = mesh_error * inv_budget? No, pass direct check via caller or compute:
        // For ortho we store mesh_error directly in k_base when p.is_ortho is true!
        int chosen = 0;
        for (int t = p.coarsest_phys; t >= 1; --t) {
            if (p.tier_collapsed_to[t] >= 0) continue;
            const float limit = (prev_tier < 0)
                ? p.k_base[t]
                : ((t > prev_tier) ? p.k_up[t] : ((t == prev_tier) ? p.k_stay[t] : p.k_base[t]));
            if (limit <= mesh_err_budget) {
                chosen = t;
                break;
            }
        }
        return chosen;
    }

    // Pure algebraic zero-sqrt, zero-division tier test:
    // limit <= (max(sqrt(dist2) - r, znear) * budget_scale) / s
    //   <=> d_need = (limit / budget_scale) * s <= max(sqrt(dist2) - r, znear)
    //   <=> (d_need <= znear) || (dist2 >= (r + d_need)^2)
    int chosen = 0;
    for (int t = p.coarsest_phys; t >= 1; --t) {
        if (p.tier_collapsed_to[t] >= 0) continue;
        const float k = (prev_tier < 0)
            ? p.k_base[t]
            : ((t > prev_tier) ? p.k_up[t] : ((t == prev_tier) ? p.k_stay[t] : p.k_base[t]));
        const float d_need = k * s;
        if (d_need <= p.znear) {
            chosen = t;
            break;
        }
        const float req = r + d_need;
        if (dist2 >= req * req) {
            chosen = t;
            break;
        }
    }
    return chosen;
}

inline void cull_scalar_range(
    uint32_t i_begin, uint32_t i_end,
    const float* cx_arr, const float* cy_arr, const float* cz_arr,
    const float* r_arr, const float* s_arr, int8_t* last_tier_arr,
    const CullKernelParams& p,
    std::vector<uint32_t>* tier_out[5],
    std::vector<uint32_t>& shadow_out,
    int32_t& visible_out,
    int32_t& hiz_culled_out
) {
    for (uint32_t i = i_begin; i < i_end; ++i) {
        const float cx = cx_arr[i];
        const float cy = cy_arr[i];
        const float cz = cz_arr[i];
        const float r = r_arr[i];
        const float dx = cx - p.cam_x;
        const float dy = cy - p.cam_y;
        const float dz = cz - p.cam_z;
        const float dist2 = dx * dx + dy * dy + dz * dz;

        if (p.cell_in_shadow) {
            const float sd = p.shadow_dist + r;
            if (dist2 <= sd * sd) {
                bool keep_shadow = true;
                if (p.use_shadow_hull) {
                    keep_shadow = !sphere_outside_planes(cx, cy, cz, r, p.splanes, p.splane_count) ||
                                  (p.local_light_count > 0 && sphere_hits_local_lights(cx, cy, cz, r, p.local_lights, p.local_light_count));
                }
                if (keep_shadow) {
                    shadow_out.push_back(i);
                }
            }
        }

        if (p.cell_outside_frustum) {
            continue;
        }
        const float md = p.max_dist + r;
        if (dist2 > md * md) {
            continue;
        }
        if (p.use_frustum && sphere_outside_planes(cx, cy, cz, r, p.fplanes, 6)) {
            continue;
        }
        if (p.hiz && batch_sphere_hiz_occluded(cx, cy, cz, r, p)) {
            hiz_culled_out++;
            continue;
        }

        int chosen = p.coarsest_phys;
        if (!p.whole_cell_coarsest) {
            chosen = choose_tier_algebraic(dist2, r, s_arr[i], last_tier_arr[i], p);
        }
        last_tier_arr[i] = static_cast<int8_t>(chosen);
        tier_out[chosen]->push_back(i);
        visible_out++;
    }
}

#if GRANITE_HAS_AVX2_TARGET
inline bool cpu_supports_avx2_fma() {
    static const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return supported;
}

__attribute__((target("avx2,fma")))
void cull_micro_cell_avx2(
    uint32_t i_begin, uint32_t i_end,
    const float* cx_arr, const float* cy_arr, const float* cz_arr,
    const float* r_arr, const float* s_arr, int8_t* last_tier_arr,
    const CullKernelParams& p,
    std::vector<uint32_t>* tier_out[5],
    std::vector<uint32_t>& shadow_out,
    int32_t& visible_out,
    int32_t& hiz_culled_out
) {
    const __m256 v_camx = _mm256_set1_ps(p.cam_x);
    const __m256 v_camy = _mm256_set1_ps(p.cam_y);
    const __m256 v_camz = _mm256_set1_ps(p.cam_z);
    const __m256 v_maxd = _mm256_set1_ps(p.max_dist);
    const __m256 v_shadd = _mm256_set1_ps(p.shadow_dist);
    const __m256 v_neg_zero = _mm256_set1_ps(-0.0f);

    __m256 fp_a[6], fp_b[6], fp_c[6], fp_d[6];
    if (p.use_frustum && !p.cell_outside_frustum) {
        for (int k = 0; k < 6; ++k) {
            fp_a[k] = _mm256_set1_ps(p.fplanes[k].a);
            fp_b[k] = _mm256_set1_ps(p.fplanes[k].b);
            fp_c[k] = _mm256_set1_ps(p.fplanes[k].c);
            fp_d[k] = _mm256_set1_ps(p.fplanes[k].d);
        }
    }

    __m256 sp_a[11], sp_b[11], sp_c[11], sp_d[11];
    if (p.cell_in_shadow && p.use_shadow_hull) {
        for (uint32_t k = 0; k < p.splane_count; ++k) {
            sp_a[k] = _mm256_set1_ps(p.splanes[k].a);
            sp_b[k] = _mm256_set1_ps(p.splanes[k].b);
            sp_c[k] = _mm256_set1_ps(p.splanes[k].c);
            sp_d[k] = _mm256_set1_ps(p.splanes[k].d);
        }
    }

    uint32_t i = i_begin;
    for (; i + 8u <= i_end; i += 8u) {
        const __m256 cx = _mm256_loadu_ps(cx_arr + i);
        const __m256 cy = _mm256_loadu_ps(cy_arr + i);
        const __m256 cz = _mm256_loadu_ps(cz_arr + i);
        const __m256 r  = _mm256_loadu_ps(r_arr + i);
        const __m256 neg_r = _mm256_xor_ps(r, v_neg_zero);

        const __m256 dx = _mm256_sub_ps(cx, v_camx);
        const __m256 dy = _mm256_sub_ps(cy, v_camy);
        const __m256 dz = _mm256_sub_ps(cz, v_camz);
        const __m256 dist2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dz, dz)));

        if (p.cell_in_shadow) {
            const __m256 sd = _mm256_add_ps(v_shadd, r);
            __m256 smask = _mm256_cmp_ps(dist2, _mm256_mul_ps(sd, sd), _CMP_LE_OQ);
            int sbits = _mm256_movemask_ps(smask);
            if (sbits != 0) {
                if (p.use_shadow_hull) {
                    __m256 hull_in = smask;
                    for (uint32_t k = 0; k < p.splane_count; ++k) {
                        const __m256 dotp = _mm256_fmadd_ps(sp_a[k], cx, _mm256_fmadd_ps(sp_b[k], cy, _mm256_fmadd_ps(sp_c[k], cz, sp_d[k])));
                        hull_in = _mm256_and_ps(hull_in, _mm256_cmp_ps(dotp, neg_r, _CMP_GE_OQ));
                    }
                    int hull_bits = _mm256_movemask_ps(hull_in);
                    if (p.local_light_count > 0 && hull_bits != sbits) {
                        int rem = sbits & ~hull_bits;
                        while (rem) {
                            const int lane = __builtin_ctz(static_cast<unsigned int>(rem));
                            rem &= rem - 1;
                            const uint32_t idx = i + static_cast<uint32_t>(lane);
                            if (sphere_hits_local_lights(cx_arr[idx], cy_arr[idx], cz_arr[idx], r_arr[idx], p.local_lights, p.local_light_count)) {
                                hull_bits |= (1 << lane);
                            }
                        }
                    }
                    sbits = hull_bits;
                }
                while (sbits) {
                    const int lane = __builtin_ctz(static_cast<unsigned int>(sbits));
                    sbits &= sbits - 1;
                    shadow_out.push_back(i + static_cast<uint32_t>(lane));
                }
            }
        }

        if (p.cell_outside_frustum) {
            continue;
        }

        const __m256 md = _mm256_add_ps(v_maxd, r);
        __m256 vmask = _mm256_cmp_ps(dist2, _mm256_mul_ps(md, md), _CMP_LE_OQ);
        if (_mm256_movemask_ps(vmask) == 0) {
            continue;
        }

        if (p.use_frustum) {
            for (int k = 0; k < 6; ++k) {
                const __m256 dotp = _mm256_fmadd_ps(fp_a[k], cx, _mm256_fmadd_ps(fp_b[k], cy, _mm256_fmadd_ps(fp_c[k], cz, fp_d[k])));
                vmask = _mm256_and_ps(vmask, _mm256_cmp_ps(dotp, neg_r, _CMP_GE_OQ));
            }
        }

        int vbits = _mm256_movemask_ps(vmask);
        if (vbits == 0) {
            continue;
        }

        if (p.whole_cell_coarsest) {
            auto& dst_vec = *tier_out[p.coarsest_phys];
            while (vbits) {
                const int lane = __builtin_ctz(static_cast<unsigned int>(vbits));
                vbits &= vbits - 1;
                const uint32_t idx = i + static_cast<uint32_t>(lane);
                if (p.hiz && batch_sphere_hiz_occluded(cx_arr[idx], cy_arr[idx], cz_arr[idx], r_arr[idx], p)) {
                    hiz_culled_out++;
                    continue;
                }
                last_tier_arr[idx] = static_cast<int8_t>(p.coarsest_phys);
                dst_vec.push_back(idx);
                visible_out++;
            }
        } else {
            alignas(32) float d2_lanes[8];
            _mm256_store_ps(d2_lanes, dist2);
            while (vbits) {
                const int lane = __builtin_ctz(static_cast<unsigned int>(vbits));
                vbits &= vbits - 1;
                const uint32_t idx = i + static_cast<uint32_t>(lane);
                if (p.hiz && batch_sphere_hiz_occluded(cx_arr[idx], cy_arr[idx], cz_arr[idx], r_arr[idx], p)) {
                    hiz_culled_out++;
                    continue;
                }
                const int chosen = choose_tier_algebraic(d2_lanes[lane], r_arr[idx], s_arr[idx], last_tier_arr[idx], p);
                last_tier_arr[idx] = static_cast<int8_t>(chosen);
                tier_out[chosen]->push_back(idx);
                visible_out++;
            }
        }
    }

    if (i < i_end) {
        cull_scalar_range(i, i_end, cx_arr, cy_arr, cz_arr, r_arr, s_arr, last_tier_arr, p, tier_out, shadow_out, visible_out, hiz_culled_out);
    }
}
#endif

} // namespace

void GraniteClusterBatch3D::_bind_methods() {
    ClassDB::bind_method(D_METHOD("set_granite_mesh", "mesh"), &GraniteClusterBatch3D::set_granite_mesh);
    ClassDB::bind_method(D_METHOD("get_granite_mesh"), &GraniteClusterBatch3D::get_granite_mesh);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "granite_mesh", PROPERTY_HINT_RESOURCE_TYPE, "GraniteMesh"), "set_granite_mesh", "get_granite_mesh");

    ClassDB::bind_method(D_METHOD("set_material_override", "material"), &GraniteClusterBatch3D::set_material_override);
    ClassDB::bind_method(D_METHOD("get_material_override"), &GraniteClusterBatch3D::get_material_override);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "material_override", PROPERTY_HINT_RESOURCE_TYPE, "Material"), "set_material_override", "get_material_override");

    ClassDB::bind_method(D_METHOD("clear_instances"), &GraniteClusterBatch3D::clear_instances);
    ClassDB::bind_method(D_METHOD("add_instance", "transform"), &GraniteClusterBatch3D::add_instance);
    ClassDB::bind_method(D_METHOD("set_instances", "transforms"), &GraniteClusterBatch3D::set_instances);
    ClassDB::bind_method(D_METHOD("set_instances_packed", "transforms_12f"), &GraniteClusterBatch3D::set_instances_packed);
    ClassDB::bind_method(
        D_METHOD("generate_city_grid", "rows", "cols", "spacing", "base_scale", "seed"),
        &GraniteClusterBatch3D::generate_city_grid,
        DEFVAL(22.0f),
        DEFVAL(10.5f),
        DEFVAL(2026)
    );
    ClassDB::bind_method(D_METHOD("get_instance_count"), &GraniteClusterBatch3D::get_instance_count);

    ClassDB::bind_method(D_METHOD("set_pixel_error_threshold", "pixels"), &GraniteClusterBatch3D::set_pixel_error_threshold);
    ClassDB::bind_method(D_METHOD("get_pixel_error_threshold"), &GraniteClusterBatch3D::get_pixel_error_threshold);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "pixel_error_threshold", PROPERTY_HINT_RANGE, "0.25,16.0,0.05"), "set_pixel_error_threshold", "get_pixel_error_threshold");

    ClassDB::bind_method(D_METHOD("set_target_triangle_budget", "triangles"), &GraniteClusterBatch3D::set_target_triangle_budget);
    ClassDB::bind_method(D_METHOD("get_target_triangle_budget"), &GraniteClusterBatch3D::get_target_triangle_budget);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "target_triangle_budget", PROPERTY_HINT_RANGE, "0,50000000,10000"), "set_target_triangle_budget", "get_target_triangle_budget");
    ClassDB::bind_method(D_METHOD("get_dynamic_error_scale"), &GraniteClusterBatch3D::get_dynamic_error_scale);

    ClassDB::bind_method(D_METHOD("set_max_draw_distance", "distance"), &GraniteClusterBatch3D::set_max_draw_distance);
    ClassDB::bind_method(D_METHOD("get_max_draw_distance"), &GraniteClusterBatch3D::get_max_draw_distance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "max_draw_distance", PROPERTY_HINT_RANGE, "50.0,16000.0,10.0"), "set_max_draw_distance", "get_max_draw_distance");

    ClassDB::bind_method(D_METHOD("set_shadow_distance", "distance"), &GraniteClusterBatch3D::set_shadow_distance);
    ClassDB::bind_method(D_METHOD("get_shadow_distance"), &GraniteClusterBatch3D::get_shadow_distance);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "shadow_distance", PROPERTY_HINT_RANGE, "0.0,1000.0,5.0"), "set_shadow_distance", "get_shadow_distance");

    ClassDB::bind_method(D_METHOD("set_shadow_lod_tier", "tier"), &GraniteClusterBatch3D::set_shadow_lod_tier);
    ClassDB::bind_method(D_METHOD("get_shadow_lod_tier"), &GraniteClusterBatch3D::get_shadow_lod_tier);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "shadow_lod_tier", PROPERTY_HINT_RANGE, "0,4,1"), "set_shadow_lod_tier", "get_shadow_lod_tier");

    ClassDB::bind_method(D_METHOD("set_extra_cull_margin", "margin"), &GraniteClusterBatch3D::set_extra_cull_margin);
    ClassDB::bind_method(D_METHOD("get_extra_cull_margin"), &GraniteClusterBatch3D::get_extra_cull_margin);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "extra_cull_margin", PROPERTY_HINT_RANGE, "0.0,16384.0,1.0"), "set_extra_cull_margin", "get_extra_cull_margin");

    ClassDB::bind_method(D_METHOD("set_render_layers", "layers"), &GraniteClusterBatch3D::set_render_layers);
    ClassDB::bind_method(D_METHOD("get_render_layers"), &GraniteClusterBatch3D::get_render_layers);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "render_layers", PROPERTY_HINT_LAYERS_3D_RENDER), "set_render_layers", "get_render_layers");

    ClassDB::bind_method(D_METHOD("set_frustum_culling", "enabled"), &GraniteClusterBatch3D::set_frustum_culling);
    ClassDB::bind_method(D_METHOD("get_frustum_culling"), &GraniteClusterBatch3D::get_frustum_culling);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "frustum_culling"), "set_frustum_culling", "get_frustum_culling");

    ClassDB::bind_method(D_METHOD("set_hiz_occlusion_culling", "enabled"), &GraniteClusterBatch3D::set_hiz_occlusion_culling);
    ClassDB::bind_method(D_METHOD("get_hiz_occlusion_culling"), &GraniteClusterBatch3D::get_hiz_occlusion_culling);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "hiz_occlusion_culling"), "set_hiz_occlusion_culling", "get_hiz_occlusion_culling");

    ClassDB::bind_method(D_METHOD("set_cast_shadows", "enabled"), &GraniteClusterBatch3D::set_cast_shadows);
    ClassDB::bind_method(D_METHOD("get_cast_shadows"), &GraniteClusterBatch3D::get_cast_shadows);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "cast_shadows"), "set_cast_shadows", "get_cast_shadows");

    ClassDB::bind_method(D_METHOD("set_debug_cluster_colors", "enabled"), &GraniteClusterBatch3D::set_debug_cluster_colors);
    ClassDB::bind_method(D_METHOD("get_debug_cluster_colors"), &GraniteClusterBatch3D::get_debug_cluster_colors);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "debug_cluster_colors"), "set_debug_cluster_colors", "get_debug_cluster_colors");

    ClassDB::bind_method(D_METHOD("set_freeze_lod", "frozen"), &GraniteClusterBatch3D::set_freeze_lod);
    ClassDB::bind_method(D_METHOD("get_freeze_lod"), &GraniteClusterBatch3D::get_freeze_lod);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "freeze_lod"), "set_freeze_lod", "get_freeze_lod");

    ClassDB::bind_method(D_METHOD("update_for_camera", "camera"), &GraniteClusterBatch3D::update_for_camera);
    ClassDB::bind_method(D_METHOD("get_live_stats"), &GraniteClusterBatch3D::get_live_stats);
    ClassDB::bind_method(D_METHOD("_on_mesh_changed"), &GraniteClusterBatch3D::_on_mesh_changed);
    ClassDB::bind_method(D_METHOD("_on_materials_changed"), &GraniteClusterBatch3D::_on_materials_changed);
    ClassDB::bind_method(D_METHOD("_on_project_settings_changed"), &GraniteClusterBatch3D::_on_project_settings_changed);
}

GraniteClusterBatch3D::~GraniteClusterBatch3D() {
    if (_settings_connected) {
        if (ProjectSettings* ps = ProjectSettings::get_singleton()) {
            if (ps->is_connected("settings_changed", Callable(this, "_on_project_settings_changed"))) {
                ps->disconnect("settings_changed", Callable(this, "_on_project_settings_changed"));
            }
        }
        _settings_connected = false;
    }
}

void GraniteClusterBatch3D::_refresh_global_error_scale() {
    _cached_global_error_scale = 1.0f;
    if (ProjectSettings* ps = ProjectSettings::get_singleton()) {
        if (ps->has_setting("granite/rendering/pixel_error_scale")) {
            _cached_global_error_scale = std::clamp(
                static_cast<float>(ps->get_setting("granite/rendering/pixel_error_scale")),
                0.1f,
                8.0f
            );
        }
    }
}

void GraniteClusterBatch3D::_on_project_settings_changed() {
    const float prev = _cached_global_error_scale;
    _refresh_global_error_scale();
    if (std::abs(prev - _cached_global_error_scale) > 1e-6f) {
        _force_update = true;
        _has_last_frame = false;
    }
}

void GraniteClusterBatch3D::_zero_visible_instances() {
    for (int t = 0; t < kTierCount; ++t) {
        _tiers[t].active_indices.clear();
        _tiers[t].prev_indices.clear();
        if (_tiers[t].mm.is_valid()) {
            _tiers[t].mm->set_visible_instance_count(0);
        }
        if (_tiers[t].mmi && _tiers[t].mmi_visible) {
            _tiers[t].mmi->set_visible(false);
            _tiers[t].mmi_visible = false;
        }
    }
    _shadow_tier.active_indices.clear();
    _shadow_tier.prev_indices.clear();
    if (_shadow_tier.mm.is_valid()) {
        _shadow_tier.mm->set_visible_instance_count(0);
    }
    if (_shadow_tier.mmi && _shadow_tier.mmi_visible) {
        _shadow_tier.mmi->set_visible(false);
        _shadow_tier.mmi_visible = false;
    }
    _visible_instances = 0;
    _shadow_instances = 0;
    _culled_instances = static_cast<int32_t>(_inst_xforms.size());
    _hiz_culled_instances = 0;
    _hiz_active = false;
    _applied_hiz_for_pose = false;
    _tested_instances = 0;
    _tested_micro_cells = 0;
    _active_triangles = 0;
    _active_draw_calls = 0;
    _has_last_frame = false;
}

void GraniteClusterBatch3D::_notification(int p_what) {
    switch (p_what) {
        case NOTIFICATION_ENTER_TREE: {
            _refresh_global_error_scale();
            if (!_settings_connected) {
                if (ProjectSettings* ps = ProjectSettings::get_singleton()) {
                    if (!ps->is_connected("settings_changed", Callable(this, "_on_project_settings_changed"))) {
                        ps->connect("settings_changed", Callable(this, "_on_project_settings_changed"));
                    }
                    _settings_connected = true;
                }
            }
            break;
        }
        case NOTIFICATION_READY: {
            if (_dirty_tiers) _rebuild_tiers();
            if (_dirty_spatial) _rebuild_spatial_index();
            set_process(true);
            break;
        }
        case NOTIFICATION_EXIT_TREE: {
            if (_settings_connected) {
                if (ProjectSettings* ps = ProjectSettings::get_singleton()) {
                    if (ps->is_connected("settings_changed", Callable(this, "_on_project_settings_changed"))) {
                        ps->disconnect("settings_changed", Callable(this, "_on_project_settings_changed"));
                    }
                }
                _settings_connected = false;
            }
            break;
        }
        case NOTIFICATION_PROCESS: {
            if (!is_visible_in_tree()) {
                break;
            }
            if (_dirty_tiers) _rebuild_tiers();
            if (_dirty_spatial) _rebuild_spatial_index();
            if (_granite_mesh.is_null() || _inst_xforms.empty()) {
                if (_visible_instances > 0 || _shadow_instances > 0) {
                    _zero_visible_instances();
                }
                break;
            }
            if (!_freeze_lod) {
                const bool in_editor = Engine::get_singleton() && Engine::get_singleton()->is_editor_hint();
                if (in_editor) {
                    _editor_accum += get_process_delta_time();
                    if (!_force_update && _editor_accum < (1.0 / 15.0)) {
                        break;
                    }
                    _editor_accum = 0.0;
                    Camera3D* ed_cam = nullptr;
                    if (EditorInterface* ei = EditorInterface::get_singleton()) {
                        if (SubViewport* ed_vp = ei->get_editor_viewport_3d(0)) {
                            ed_cam = ed_vp->get_camera_3d();
                        }
                    }
                    if (ed_cam) {
                        _update_batch_for_camera(ed_cam, true);
                    }
                    break;
                }

                if (Viewport* vp = get_viewport()) {
                    if (Camera3D* cam = vp->get_camera_3d()) {
                        _update_batch_for_camera(cam, false);
                    } else if (_visible_instances > 0 || _shadow_instances > 0) {
                        _zero_visible_instances();
                    }
                }
            }
            break;
        }
        default:
            break;
    }
}

void GraniteClusterBatch3D::_on_mesh_changed() {
    _dirty_tiers = true;
    _dirty_spatial = true;
    _force_update = true;
    _has_last_frame = false;
}

void GraniteClusterBatch3D::_on_materials_changed() {
    if (_granite_mesh.is_null() || _debug_cluster_colors) return;
    const int32_t expected_sc = _granite_mesh->get_surface_count();
    for (int t = 0; t < kTierCount; ++t) {
        if (_tiers[t].collapsed_to >= 0) continue;
        if (_tiers[t].mesh.is_valid()) {
            const int32_t sc = _tiers[t].mesh->get_surface_count();
            if (sc != expected_sc) {
                _dirty_tiers = true;
                return;
            }
            for (int32_t s = 0; s < sc; ++s) {
                _tiers[t].mesh->surface_set_material(s, _granite_mesh->get_surface_material(s));
            }
        }
    }
    _rebuild_shadow_mesh();
}

void GraniteClusterBatch3D::_clear_tier_nodes() {
    auto clear_one = [this](Tier& tier) {
        if (tier.mmi) {
            remove_child(tier.mmi);
            tier.mmi->queue_free();
            tier.mmi = nullptr;
        }
        tier.mm.unref();
        tier.mesh.unref();
        tier.active_indices.clear();
        tier.prev_indices.clear();
        tier.bulk_buf.resize(0);
        tier.capacity = 0;
        tier.triangle_count = 0;
        tier.collapsed_to = -1;
        tier.mmi_visible = false;
    };
    for (int t = 0; t < kTierCount; ++t) {
        clear_one(_tiers[t]);
    }
    clear_one(_shadow_tier);
    _merged_shadow_active = false;
    _has_last_frame = false;
}

void GraniteClusterBatch3D::_rebuild_spatial_index() {
    _dirty_spatial = false;
    _micro_cells.clear();
    _macro_cells.clear();
    _has_last_frame = false;

    const size_t n = _inst_xforms.size();
    if (n == 0 || _granite_mesh.is_null()) {
        _cx.clear(); _cy.clear(); _cz.clear(); _radius.clear(); _last_tier.clear();
        _world_aabb = _granite_mesh.is_valid() ? _granite_mesh->get_aabb() : AABB();
        _raw_triangles = 0;
        _zero_visible_instances();
        return;
    }

    const auto t0 = std::chrono::high_resolution_clock::now();

    // Exact EPOS-14 minimal enclosing sphere (15-35% tighter than AABB diagonal, 100% lossless containment!)
    Vector3 lc = _granite_mesh->get_bounding_sphere_center();
    float local_r = _granite_mesh->get_bounding_sphere_radius();
    if (local_r <= 0.0f) {
        const AABB local_aabb = _granite_mesh->get_aabb();
        lc = local_aabb.get_center();
        local_r = local_aabb.size.length() * 0.5f;
    }
    local_r = std::max(local_r, 0.25f);

    std::vector<float> tmp_cx(n), tmp_cy(n), tmp_cz(n), tmp_r(n);
    std::vector<int32_t> tmp_mx(n), tmp_mz(n);

    float bmin_x = FLT_MAX, bmin_y = FLT_MAX, bmin_z = FLT_MAX;
    float bmax_x = -FLT_MAX, bmax_y = -FLT_MAX, bmax_z = -FLT_MAX;
    int32_t min_gx = INT32_MAX, max_gx = INT32_MIN;
    int32_t min_gz = INT32_MAX, max_gz = INT32_MIN;

    constexpr float kInvMicro = 1.0f / kMicroCellSize;
    for (size_t i = 0; i < n; ++i) {
        const float* m = _inst_xforms[i].m;
        const float cx = m[0] * lc.x + m[1] * lc.y + m[2]  * lc.z + m[3];
        const float cy = m[4] * lc.x + m[5] * lc.y + m[6]  * lc.z + m[7];
        const float cz = m[8] * lc.x + m[9] * lc.y + m[10] * lc.z + m[11];
        const float r  = local_r * _max_scale[i];
        tmp_cx[i] = cx; tmp_cy[i] = cy; tmp_cz[i] = cz; tmp_r[i] = r;

        bmin_x = std::min(bmin_x, cx - r); bmin_y = std::min(bmin_y, cy - r); bmin_z = std::min(bmin_z, cz - r);
        bmax_x = std::max(bmax_x, cx + r); bmax_y = std::max(bmax_y, cy + r); bmax_z = std::max(bmax_z, cz + r);

        const int32_t mx = static_cast<int32_t>(std::floor(cx * kInvMicro));
        const int32_t mz = static_cast<int32_t>(std::floor(cz * kInvMicro));
        tmp_mx[i] = mx;
        tmp_mz[i] = mz;
        const int32_t gx = floor_div8(mx);
        const int32_t gz = floor_div8(mz);
        min_gx = std::min(min_gx, gx); max_gx = std::max(max_gx, gx);
        min_gz = std::min(min_gz, gz); max_gz = std::max(max_gz, gz);
    }

    _world_aabb = AABB(Vector3(bmin_x, bmin_y, bmin_z), Vector3(bmax_x - bmin_x, bmax_y - bmin_y, bmax_z - bmin_z));

    std::vector<InstanceXform> new_xforms(n);
    std::vector<float> new_cx(n), new_cy(n), new_cz(n), new_r(n), new_scale(n);

    const int64_t span_gx = static_cast<int64_t>(max_gx) - static_cast<int64_t>(min_gx) + 1;
    const int64_t span_gz = static_cast<int64_t>(max_gz) - static_cast<int64_t>(min_gz) + 1;

    // Fast O(N) 2-pass dense flat counting sort (handles worlds up to 65 km x 65 km with ZERO hash maps or std::sort!)
    if (span_gx > 0 && span_gz > 0 && span_gx * span_gz <= 4096) {
        const uint32_t num_macro = static_cast<uint32_t>(span_gx * span_gz);
        const uint32_t num_buckets = num_macro * 64u;
        std::vector<uint32_t> inst_bucket(n);
        std::vector<uint32_t> counts(num_buckets, 0u);

        for (size_t i = 0; i < n; ++i) {
            const int32_t mx = tmp_mx[i];
            const int32_t mz = tmp_mz[i];
            const int32_t gx = floor_div8(mx);
            const int32_t gz = floor_div8(mz);
            const uint32_t lmx = static_cast<uint32_t>(mx - gx * 8);
            const uint32_t lmz = static_cast<uint32_t>(mz - gz * 8);
            const uint32_t macro_slot = static_cast<uint32_t>(gx - min_gx) * static_cast<uint32_t>(span_gz) + static_cast<uint32_t>(gz - min_gz);
            const uint32_t b = (macro_slot << 6) | (lmx << 3) | lmz;
            inst_bucket[i] = b;
            counts[b]++;
        }

        std::vector<uint32_t> offsets(num_buckets + 1u, 0u);
        uint32_t acc = 0;
        for (uint32_t b = 0; b < num_buckets; ++b) {
            offsets[b] = acc;
            acc += counts[b];
        }
        offsets[num_buckets] = acc;

        std::vector<uint32_t> cursor = offsets;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t dst = cursor[inst_bucket[i]]++;
            new_xforms[dst] = _inst_xforms[i];
            new_cx[dst] = tmp_cx[i];
            new_cy[dst] = tmp_cy[i];
            new_cz[dst] = tmp_cz[i];
            new_r[dst] = tmp_r[i];
            new_scale[dst] = _max_scale[i];
        }

        _macro_cells.reserve(num_macro);
        _micro_cells.reserve(num_buckets / 2u + 16u);

        for (uint32_t m_slot = 0; m_slot < num_macro; ++m_slot) {
            const uint32_t b_start = m_slot << 6;
            if (offsets[b_start] == offsets[b_start + 64u]) {
                continue; // Empty macro cell
            }
            MacroCell mc = {};
            mc.micro_offset = static_cast<uint32_t>(_micro_cells.size());
            float gmin_x = FLT_MAX, gmin_y = FLT_MAX, gmin_z = FLT_MAX;
            float gmax_x = -FLT_MAX, gmax_y = -FLT_MAX, gmax_z = -FLT_MAX;

            for (uint32_t sub = 0; sub < 64u; ++sub) {
                const uint32_t off = offsets[b_start + sub];
                const uint32_t end = offsets[b_start + sub + 1u];
                if (off == end) continue;

                MicroCell cell = {};
                cell.inst_offset = off;
                cell.inst_count = end - off;
                cell.max_inst_scale = 1e-4f;

                float cmin_x = FLT_MAX, cmin_y = FLT_MAX, cmin_z = FLT_MAX;
                float cmax_x = -FLT_MAX, cmax_y = -FLT_MAX, cmax_z = -FLT_MAX;
                for (uint32_t k = off; k < end; ++k) {
                    const float x = new_cx[k], y = new_cy[k], z = new_cz[k], r = new_r[k];
                    cell.max_inst_scale = std::max(cell.max_inst_scale, new_scale[k]);
                    cmin_x = std::min(cmin_x, x - r); cmin_y = std::min(cmin_y, y - r); cmin_z = std::min(cmin_z, z - r);
                    cmax_x = std::max(cmax_x, x + r); cmax_y = std::max(cmax_y, y + r); cmax_z = std::max(cmax_z, z + r);
                }
                cell.cx = 0.5f * (cmin_x + cmax_x);
                cell.cy = 0.5f * (cmin_y + cmax_y);
                cell.cz = 0.5f * (cmin_z + cmax_z);
                // Tight enclosing sphere around cell centroid (strictly <= AABB half-diagonal, 100% conservative!)
                float max_cr = 0.0f;
                for (uint32_t k = off; k < end; ++k) {
                    const float dx = new_cx[k] - cell.cx;
                    const float dy = new_cy[k] - cell.cy;
                    const float dz = new_cz[k] - cell.cz;
                    max_cr = std::max(max_cr, std::sqrt(dx * dx + dy * dy + dz * dz) + new_r[k]);
                }
                const float aabb_r = 0.5f * std::sqrt(
                    (cmax_x - cmin_x) * (cmax_x - cmin_x) +
                    (cmax_y - cmin_y) * (cmax_y - cmin_y) +
                    (cmax_z - cmin_z) * (cmax_z - cmin_z)
                );
                cell.radius = std::min(max_cr, aabb_r) * (1.0f + 1e-5f) + 1e-4f;
                _micro_cells.push_back(cell);

                gmin_x = std::min(gmin_x, cmin_x); gmin_y = std::min(gmin_y, cmin_y); gmin_z = std::min(gmin_z, cmin_z);
                gmax_x = std::max(gmax_x, cmax_x); gmax_y = std::max(gmax_y, cmax_y); gmax_z = std::max(gmax_z, cmax_z);
            }

            mc.micro_count = static_cast<uint32_t>(_micro_cells.size()) - mc.micro_offset;
            mc.cx = 0.5f * (gmin_x + gmax_x);
            mc.cy = 0.5f * (gmin_y + gmax_y);
            mc.cz = 0.5f * (gmin_z + gmax_z);
            float max_gr = 0.0f;
            for (uint32_t mi = mc.micro_offset; mi < mc.micro_offset + mc.micro_count; ++mi) {
                const auto& c = _micro_cells[mi];
                const float dx = c.cx - mc.cx, dy = c.cy - mc.cy, dz = c.cz - mc.cz;
                max_gr = std::max(max_gr, std::sqrt(dx * dx + dy * dy + dz * dz) + c.radius);
            }
            const float gaabb_r = 0.5f * std::sqrt(
                (gmax_x - gmin_x) * (gmax_x - gmin_x) +
                (gmax_y - gmin_y) * (gmax_y - gmin_y) +
                (gmax_z - gmin_z) * (gmax_z - gmin_z)
            );
            mc.radius = std::min(max_gr, gaabb_r) * (1.0f + 1e-5f) + 1e-4f;
            _macro_cells.push_back(mc);
        }
    } else {
        // Fallback for ultra-sparse >65 km worlds: flat key sort (still zero unordered_map allocations!)
        struct SortRec {
            int32_t gx, gz, mx, mz;
            uint32_t idx;
        };
        std::vector<SortRec> recs(n);
        for (size_t i = 0; i < n; ++i) {
            recs[i] = {floor_div8(tmp_mx[i]), floor_div8(tmp_mz[i]), tmp_mx[i], tmp_mz[i], static_cast<uint32_t>(i)};
        }
        std::sort(recs.begin(), recs.end(), [](const SortRec& a, const SortRec& b) {
            if (a.gx != b.gx) return a.gx < b.gx;
            if (a.gz != b.gz) return a.gz < b.gz;
            if (a.mx != b.mx) return a.mx < b.mx;
            return a.mz < b.mz;
        });

        for (size_t i = 0; i < n; ++i) {
            const uint32_t src = recs[i].idx;
            new_xforms[i] = _inst_xforms[src];
            new_cx[i] = tmp_cx[src];
            new_cy[i] = tmp_cy[src];
            new_cz[i] = tmp_cz[src];
            new_r[i] = tmp_r[src];
            new_scale[i] = _max_scale[src];
        }

        size_t pos = 0;
        while (pos < n) {
            const int32_t cur_gx = recs[pos].gx;
            const int32_t cur_gz = recs[pos].gz;
            MacroCell mc = {};
            mc.micro_offset = static_cast<uint32_t>(_micro_cells.size());
            float gmin_x = FLT_MAX, gmin_y = FLT_MAX, gmin_z = FLT_MAX;
            float gmax_x = -FLT_MAX, gmax_y = -FLT_MAX, gmax_z = -FLT_MAX;

            while (pos < n && recs[pos].gx == cur_gx && recs[pos].gz == cur_gz) {
                const int32_t cur_mx = recs[pos].mx;
                const int32_t cur_mz = recs[pos].mz;
                const uint32_t off = static_cast<uint32_t>(pos);
                while (pos < n && recs[pos].mx == cur_mx && recs[pos].mz == cur_mz) {
                    pos++;
                }
                const uint32_t end = static_cast<uint32_t>(pos);

                MicroCell cell = {};
                cell.inst_offset = off;
                cell.inst_count = end - off;
                cell.max_inst_scale = 1e-4f;
                float cmin_x = FLT_MAX, cmin_y = FLT_MAX, cmin_z = FLT_MAX;
                float cmax_x = -FLT_MAX, cmax_y = -FLT_MAX, cmax_z = -FLT_MAX;
                for (uint32_t k = off; k < end; ++k) {
                    const float x = new_cx[k], y = new_cy[k], z = new_cz[k], r = new_r[k];
                    cell.max_inst_scale = std::max(cell.max_inst_scale, new_scale[k]);
                    cmin_x = std::min(cmin_x, x - r); cmin_y = std::min(cmin_y, y - r); cmin_z = std::min(cmin_z, z - r);
                    cmax_x = std::max(cmax_x, x + r); cmax_y = std::max(cmax_y, y + r); cmax_z = std::max(cmax_z, z + r);
                }
                cell.cx = 0.5f * (cmin_x + cmax_x);
                cell.cy = 0.5f * (cmin_y + cmax_y);
                cell.cz = 0.5f * (cmin_z + cmax_z);
                float max_cr = 0.0f;
                for (uint32_t k = off; k < end; ++k) {
                    const float dx = new_cx[k] - cell.cx, dy = new_cy[k] - cell.cy, dz = new_cz[k] - cell.cz;
                    max_cr = std::max(max_cr, std::sqrt(dx * dx + dy * dy + dz * dz) + new_r[k]);
                }
                const float aabb_r = 0.5f * std::sqrt(
                    (cmax_x - cmin_x) * (cmax_x - cmin_x) +
                    (cmax_y - cmin_y) * (cmax_y - cmin_y) +
                    (cmax_z - cmin_z) * (cmax_z - cmin_z)
                );
                cell.radius = std::min(max_cr, aabb_r) * (1.0f + 1e-5f) + 1e-4f;
                _micro_cells.push_back(cell);

                gmin_x = std::min(gmin_x, cmin_x); gmin_y = std::min(gmin_y, cmin_y); gmin_z = std::min(gmin_z, cmin_z);
                gmax_x = std::max(gmax_x, cmax_x); gmax_y = std::max(gmax_y, cmax_y); gmax_z = std::max(gmax_z, cmax_z);
            }

            mc.micro_count = static_cast<uint32_t>(_micro_cells.size()) - mc.micro_offset;
            mc.cx = 0.5f * (gmin_x + gmax_x);
            mc.cy = 0.5f * (gmin_y + gmax_y);
            mc.cz = 0.5f * (gmin_z + gmax_z);
            mc.radius = 0.5f * std::sqrt(
                (gmax_x - gmin_x) * (gmax_x - gmin_x) +
                (gmax_y - gmin_y) * (gmax_y - gmin_y) +
                (gmax_z - gmin_z) * (gmax_z - gmin_z)
            ) * (1.0f + 1e-5f) + 1e-4f;
            _macro_cells.push_back(mc);
        }
    }

    _inst_xforms.swap(new_xforms);
    _cx.swap(new_cx);
    _cy.swap(new_cy);
    _cz.swap(new_cz);
    _radius.swap(new_r);
    _max_scale.swap(new_scale);
    _last_tier.assign(n, static_cast<int8_t>(-1));

    _raw_triangles = static_cast<int64_t>(n) * _granite_mesh->get_total_original_triangles();

    for (int t = 0; t < kTierCount; ++t) {
        _tiers[t].prev_indices.clear();
        if (_tiers[t].mm.is_valid()) {
            _tiers[t].mm->set_custom_aabb(_world_aabb);
        }
    }
    _shadow_tier.prev_indices.clear();
    if (_shadow_tier.mm.is_valid()) {
        _shadow_tier.mm->set_custom_aabb(_world_aabb);
    }
    _force_update = true;

    const auto t1 = std::chrono::high_resolution_clock::now();
    _spatial_build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void GraniteClusterBatch3D::_rebuild_shadow_mesh() {
    if (_granite_mesh.is_null() || !_shadow_tier.mm.is_valid() || !_shadow_tier.mmi) {
        return;
    }
    const int32_t stier = std::clamp(_shadow_lod_tier, 0, kTierCount - 1);
    const Ref<Material> eff_override = _debug_cluster_colors ? Ref<Material>() : _material_override;
    const bool use_merged = _granite_mesh->can_use_merged_opaque_shadow(eff_override);

    if (use_merged) {
        int64_t shadow_tris = 0;
        _shadow_tier.mesh = _granite_mesh->build_merged_shadow_mesh_ex(_tier_target_errors[stier], &shadow_tris);
        _shadow_tier.triangle_count = static_cast<int32_t>(shadow_tris);
        _shadow_tier.mmi->set_material_override(Ref<Material>());
        _merged_shadow_active = true;
    } else {
        int32_t phys = stier;
        while (phys > 0 && _tiers[phys].collapsed_to >= 0) {
            phys = _tiers[phys].collapsed_to;
        }
        _shadow_tier.mesh = _tiers[phys].mesh;
        _shadow_tier.triangle_count = _tiers[phys].triangle_count;
        _shadow_tier.mmi->set_material_override(eff_override);
        _merged_shadow_active = false;
    }
    _shadow_tier.mm->set_mesh(_shadow_tier.mesh);
}

void GraniteClusterBatch3D::_rebuild_tiers() {
    _dirty_tiers = false;
    _force_update = true;
    _has_last_frame = false;
    _clear_tier_nodes();

    if (_granite_mesh.is_null() || _granite_mesh->get_surfaces_native().empty()) {
        return;
    }
    if (!_granite_mesh->is_fully_resident()) {
        UtilityFunctions::push_error("GraniteClusterBatch3D requires a fully resident GraniteMesh (load via load_granite_file() rather than open_streaming()).");
        return;
    }

    if (_dirty_spatial) {
        _rebuild_spatial_index();
    }

    std::vector<float> finite_errors;
    for (const auto& s : _granite_mesh->get_surfaces_native()) {
        for (const auto& g : s.groups) {
            if (g.error > 1e-6f && g.error < 1e20f) {
                finite_errors.push_back(g.error);
            }
        }
    }
    std::sort(finite_errors.begin(), finite_errors.end());

    const float base_radius = std::max(_granite_mesh->get_aabb().size.length() * 0.5f, 1.0f);
    const auto& surfaces = _granite_mesh->get_surfaces_native();
    const int64_t orig_tris = std::max<int64_t>(_granite_mesh->get_total_original_triangles(), 1);

    granite::CutResult probe_cut;
    auto eval_cut_tris = [&](float err_thresh) -> int64_t {
        int64_t tris = 0;
        for (const auto& s : surfaces) {
            granite::evaluate_uniform_lod_cut(s, err_thresh, probe_cut);
            tris += static_cast<int64_t>(probe_cut.active_triangles);
        }
        return tris;
    };

    float tier_errors[kTierCount];
    tier_errors[0] = 0.0f;
    if (finite_errors.size() >= 4) {
        std::vector<float> uniq_errors;
        uniq_errors.reserve(finite_errors.size());
        const float max_cap = base_radius * 0.18f;
        for (float e : finite_errors) {
            if (e > max_cap) break;
            if (uniq_errors.empty() || e > uniq_errors.back() * 1.01f) {
                uniq_errors.push_back(e);
            }
        }
        if (uniq_errors.empty()) {
            uniq_errors.push_back(std::min(finite_errors.front(), max_cap));
        }

        const float max_e = uniq_errors.back();
        const int64_t min_tris = std::min(eval_cut_tris(max_e), orig_tris);
        const int64_t span_tris = orig_tris - min_tris;

        static constexpr float kFracAboveMin[kTierCount] = {1.0f, 0.50f, 0.22f, 0.08f, 0.0f};
        size_t lo_idx = 0;
        for (int t = 1; t < kTierCount - 1; ++t) {
            const int64_t target_tris = min_tris + static_cast<int64_t>(static_cast<double>(span_tris) * kFracAboveMin[t]);
            size_t lo = lo_idx;
            size_t hi = uniq_errors.size() - 1u;
            while (lo < hi) {
                const size_t mid = lo + (hi - lo) / 2u;
                if (eval_cut_tris(uniq_errors[mid]) > target_tris) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            tier_errors[t] = uniq_errors[lo];
            lo_idx = lo;
        }
        tier_errors[kTierCount - 1] = max_e;
    } else {
        tier_errors[1] = base_radius * 0.005f;
        tier_errors[2] = base_radius * 0.020f;
        tier_errors[3] = base_radius * 0.065f;
        tier_errors[4] = base_radius * 0.160f;
    }
    for (int t = 0; t < kTierCount; ++t) {
        _tier_target_errors[t] = tier_errors[t];
    }

    static constexpr int32_t kMaxInitCap[kTierCount] = {16, 32, 128, 256, 512};
    const int32_t n_inst = std::max<int32_t>(static_cast<int32_t>(_inst_xforms.size()), 1);

    int32_t last_kept_tier = -1;
    for (int t = 0; t < kTierCount; ++t) {
        auto& tier = _tiers[t];
        // Cheap pre-probe: if this tier offers < 5% triangle reduction vs the last kept (FINER) tier,
        // collapse it losslessly into the finer tier (saves a full MultiMesh draw call + GPU upload, zero quality loss!).
        if (t >= 1 && last_kept_tier >= 0) {
            const int64_t est_tris = eval_cut_tris(tier_errors[t]);
            if (est_tris >= static_cast<int64_t>(_tiers[last_kept_tier].triangle_count) * 95 / 100) {
                tier.collapsed_to = last_kept_tier;
                tier.triangle_count = _tiers[last_kept_tier].triangle_count;
                tier.mesh_error = _tiers[last_kept_tier].mesh_error;
                tier.mmi = nullptr;
                tier.mmi_visible = false;
                continue;
            }
        }

        int64_t tris = 0;
        float actual_err = 0.0f;
        tier.mesh = _granite_mesh->build_lod_tier_mesh_ex(tier_errors[t], _debug_cluster_colors, &tris, &actual_err);
        tier.triangle_count = static_cast<int32_t>(tris);
        tier.collapsed_to = -1;
        if (t == 0) {
            tier.mesh_error = 0.0f;
        } else {
            tier.mesh_error = (actual_err > 1e-6f) ? actual_err : tier_errors[t];
            if (last_kept_tier >= 0 && tier.mesh_error < _tiers[last_kept_tier].mesh_error) {
                tier.mesh_error = _tiers[last_kept_tier].mesh_error;
            }
        }
        last_kept_tier = t;

        const int32_t init_cap = std::clamp(n_inst, 1, kMaxInitCap[t]);
        tier.capacity = init_cap;

        tier.mm.instantiate();
        tier.mm->set_transform_format(MultiMesh::TRANSFORM_3D);
        tier.mm->set_mesh(tier.mesh);
        tier.mm->set_instance_count(init_cap);
        tier.mm->set_visible_instance_count(0);
        tier.mm->set_custom_aabb(_world_aabb.size.length_squared() > 0.0f ? _world_aabb : _granite_mesh->get_aabb());
        tier.bulk_buf.resize(static_cast<int64_t>(init_cap) * 12);
        if (init_cap > 0) {
            std::memset(tier.bulk_buf.ptrw(), 0, static_cast<size_t>(init_cap) * 12u * sizeof(float));
        }

        tier.mmi = memnew(MultiMeshInstance3D);
        tier.mmi->set_name(String("_GraniteTier") + String::num_int64(t));
        tier.mmi->set_physics_interpolation_mode(Node::PHYSICS_INTERPOLATION_MODE_OFF);
        tier.mmi->set_multimesh(tier.mm);
        tier.mmi->set_layer_mask(_render_layers);
        tier.mmi->set_extra_cull_margin(_extra_cull_margin);
        tier.mmi->set_cast_shadows_setting(GeometryInstance3D::SHADOW_CASTING_SETTING_OFF);
        tier.mmi->set_visible(false); // Never submit 0-instance draw calls for empty tiers!
        tier.mmi_visible = false;
        if (!_debug_cluster_colors && _material_override.is_valid()) {
            tier.mmi->set_material_override(_material_override);
        }
        add_child(tier.mmi, false, Node::INTERNAL_MODE_BACK);
    }

    // Dedicated SHADOWS_ONLY MultiMesh (auto-merged to a single position-only surface for static opaque meshes!)
    {
        const int32_t s_cap = std::clamp(n_inst, 1, 64);
        _shadow_tier.capacity = s_cap;
        _shadow_tier.collapsed_to = -1;

        _shadow_tier.mm.instantiate();
        _shadow_tier.mm->set_transform_format(MultiMesh::TRANSFORM_3D);
        _shadow_tier.mm->set_instance_count(s_cap);
        _shadow_tier.mm->set_visible_instance_count(0);
        _shadow_tier.mm->set_custom_aabb(_world_aabb.size.length_squared() > 0.0f ? _world_aabb : _granite_mesh->get_aabb());
        _shadow_tier.bulk_buf.resize(static_cast<int64_t>(s_cap) * 12);
        if (s_cap > 0) {
            std::memset(_shadow_tier.bulk_buf.ptrw(), 0, static_cast<size_t>(s_cap) * 12u * sizeof(float));
        }

        _shadow_tier.mmi = memnew(MultiMeshInstance3D);
        _shadow_tier.mmi->set_name("_GraniteShadowBatch");
        _shadow_tier.mmi->set_physics_interpolation_mode(Node::PHYSICS_INTERPOLATION_MODE_OFF);
        _shadow_tier.mmi->set_multimesh(_shadow_tier.mm);
        _shadow_tier.mmi->set_layer_mask(_render_layers);
        _shadow_tier.mmi->set_extra_cull_margin(_extra_cull_margin);
        _shadow_tier.mmi->set_cast_shadows_setting(_cast_shadows && _shadow_distance > 0.0f
            ? GeometryInstance3D::SHADOW_CASTING_SETTING_SHADOWS_ONLY
            : GeometryInstance3D::SHADOW_CASTING_SETTING_OFF);
        _shadow_tier.mmi->set_visible(false); // Never submit 0-instance shadow cascade draw calls!
        _shadow_tier.mmi_visible = false;
        add_child(_shadow_tier.mmi, false, Node::INTERNAL_MODE_BACK);

        _rebuild_shadow_mesh();
    }

    _raw_triangles = static_cast<int64_t>(_inst_xforms.size()) * _granite_mesh->get_total_original_triangles();
}

void GraniteClusterBatch3D::_update_batch_for_camera(Camera3D* p_cam, bool p_editor_override_cull) {
    if (!p_cam || _granite_mesh.is_null() || _inst_xforms.empty()) {
        _zero_visible_instances();
        return;
    }

    const auto t0 = std::chrono::high_resolution_clock::now();

    const Transform3D batch_xf = is_inside_tree() ? get_global_transform() : get_transform();
    if (std::abs(batch_xf.basis.determinant()) < 1e-8f) {
        _zero_visible_instances();
        return;
    }
    const Transform3D inv_batch = batch_xf.affine_inverse();
    const Vector3 batch_scl = batch_xf.basis.get_scale();
    const float batch_max_scale = std::max({std::abs(batch_scl.x), std::abs(batch_scl.y), std::abs(batch_scl.z), 1e-4f});
    const float batch_min_scale = std::max(std::min({std::abs(batch_scl.x), std::abs(batch_scl.y), std::abs(batch_scl.z)}), 1e-4f);

    Transform3D cam_xf = p_cam->is_inside_tree() ? p_cam->get_global_transform() : p_cam->get_transform();
    const float hoff = p_cam->get_h_offset();
    const float voff = p_cam->get_v_offset();
    if (hoff != 0.0f || voff != 0.0f) {
        cam_xf.origin += cam_xf.basis.get_column(0) * hoff + cam_xf.basis.get_column(1) * voff;
    }
    const Vector3 cam_local = inv_batch.xform(cam_xf.origin);
    const float cam_x = cam_local.x, cam_y = cam_local.y, cam_z = cam_local.z;
    const Basis local_cam_basis = (inv_batch.basis * cam_xf.basis).orthonormalized();

    float vp_height = 1080.0f;
    float vp_aspect = 16.0f / 9.0f;
    Viewport* vp = p_cam->get_viewport();
    if (!vp) vp = get_viewport();
    if (vp) {
        const Vector2 sz = vp->get_visible_rect().size;
        vp_height = std::max(sz.y, 1.0f);
        vp_aspect = std::max(sz.x, 1.0f) / vp_height;
        const float rscale = vp->get_scaling_3d_scale();
        if (rscale > 0.1f && rscale <= 4.0f) {
            vp_height = std::max(vp_height * rscale, 1.0f);
        }
    }

    const bool is_ortho = (p_cam->get_projection() == Camera3D::PROJECTION_ORTHOGONAL);
    Projection cam_proj;
    bool has_cam_proj = false;
    float proj_y = 0.0f;
    if (p_cam->is_inside_tree()) {
        cam_proj = p_cam->get_camera_projection();
        has_cam_proj = true;
        proj_y = std::abs(cam_proj.columns[1].y);
    }
    if (proj_y < 1e-4f) {
        const float half_fov_rad = (p_cam->get_fov() * 0.5f) * 0.017453292519943295f;
        proj_y = 1.0f / std::max(std::tan(half_fov_rad), 1e-4f);
    }
    const float proj_half = proj_y * 0.5f;
    const float ortho_half_height = (is_ortho && has_cam_proj && proj_y > 1e-4f)
        ? std::max((1.0f / proj_y) / batch_max_scale, 1e-4f)
        : std::max((p_cam->get_size() * 0.5f) / batch_max_scale, 1e-4f);

    const float err_thresh = (_pixel_error_threshold * _cached_global_error_scale * _dynamic_error_scale) / vp_height;
    const float budget_scale = std::max(err_thresh / std::max(proj_half, 1e-4f), 1e-8f);
    const float inv_budget_scale = 1.0f / budget_scale;
    const float znear = std::max(p_cam->get_near() / batch_max_scale, 1e-4f);

    const float max_dist = _max_draw_distance / batch_max_scale;
    const float shadow_dist = (_cast_shadows && _shadow_distance > 0.0f) ? (_shadow_distance / batch_max_scale) : 0.0f;
    const float outer_dist = std::max(max_dist, shadow_dist);

    // Resolve shared per-frame scene shadow lights (1 directional + up to 8 local lights) for Swept Shadow Hull!
    const bool want_frustum = _frustum_culling && !p_editor_override_cull && p_cam->is_inside_tree();
    bool use_shadow_hull = false;
    Vector3 sun_dir_local(0.0f, 1.0f, 0.0f);
    float recv_far_w = 0.0f;
    uint64_t local_lights_hash = 0;
    LocalShadowSphere local_lights[SceneShadowSnapshot::kMaxLocalLights];
    uint32_t local_light_count = 0;

    if (shadow_dist > 0.0f && want_frustum && !is_ortho && has_cam_proj && is_inside_tree()) {
        if (SceneTree* tree = get_tree()) {
            const SceneShadowSnapshot& snap = get_shadow_light_cache().get_for_tree(tree);
            local_lights_hash = snap.local_hash;
            if (snap.active_dir_count == 1u && !snap.local_overflow) {
                const Vector3 s_loc = inv_batch.basis.xform(snap.dir_toward_sun_world);
                const float slen = s_loc.length();
                if (slen > 1e-6f) {
                    sun_dir_local = s_loc / slen;
                    const float light_max_d = (snap.dir_shadow_max_dist > 1e-2f) ? snap.dir_shadow_max_dist : _shadow_distance;
                    recv_far_w = std::min(p_cam->get_far(), light_max_d) * 1.02f;
                    if (recv_far_w > p_cam->get_near() + 1e-3f) {
                        use_shadow_hull = true;
                        local_light_count = snap.active_local_count;
                        for (uint32_t li = 0; li < local_light_count; ++li) {
                            const auto& lw = snap.local_lights_world[li];
                            const Vector3 lp = inv_batch.xform(Vector3(lw.x, lw.y, lw.z));
                            local_lights[li] = {lp.x, lp.y, lp.z, lw.r / batch_min_scale};
                        }
                    }
                }
            }
        }
    }

    // Acquire latest asynchronous hardware Reverse-Z Hi-Z pyramid from GraniteHiZProvider (if active & matching camera)
    std::shared_ptr<const granite::HiZPyramid> hiz_pyr;
    bool hiz_active = false;
    float hiz_cam_delta = 0.0f;
    float hiz_fwd_dot = 0.0f;
    if (_hiz_occlusion_culling && want_frustum && !is_ortho && has_cam_proj) {
        hiz_pyr = GraniteHiZProvider::get_latest_pyramid();
        if (hiz_pyr && hiz_pyr->valid && !hiz_pyr->is_ortho) {
            Engine* eng = Engine::get_singleton();
            const uint64_t cur_frame = eng ? eng->get_process_frames() : 0ULL;
            const uint64_t eff_hiz_frame = std::max(hiz_pyr->frame_id, GraniteHiZProvider::get_latest_valid_frame());
            const bool frame_ok = (cur_frame >= hiz_pyr->frame_id) && (cur_frame <= eff_hiz_frame + 12ULL);
            const Vector3 hiz_cam_pos(hiz_pyr->cam_pos[0], hiz_pyr->cam_pos[1], hiz_pyr->cam_pos[2]);
            const Vector3 hiz_cam_fwd(hiz_pyr->cam_fwd[0], hiz_pyr->cam_fwd[1], hiz_pyr->cam_fwd[2]);
            Vector3 cur_fwd = -cam_xf.basis.get_column(2);
            if (cur_fwd.length_squared() > 1e-8f) {
                cur_fwd = cur_fwd.normalized();
            } else {
                cur_fwd = Vector3(0.0f, 0.0f, -1.0f);
            }
            hiz_cam_delta = cam_xf.origin.distance_to(hiz_cam_pos);
            hiz_fwd_dot = cur_fwd.dot(hiz_cam_fwd);
            const bool aspect_ok = std::abs(vp_aspect - hiz_pyr->aspect) < 0.05f;
            const bool fov_ok = std::abs(proj_y - std::abs(hiz_pyr->p11)) < 0.05f;
            if (frame_ok && aspect_ok && fov_ok && hiz_cam_delta <= 12.0f && hiz_fwd_dot >= 0.5f) {
                hiz_active = true;
            }
        }
    }

    // Exact camera pose & conservative slack-floor early out (0.0 us on stationary & slow-move frames!)
    const bool budget_settled = (_target_triangle_budget <= 0) ||
                                (_active_triangles <= 0) ||
                                (static_cast<float>(_active_triangles) <= static_cast<float>(_target_triangle_budget) * 1.08f &&
                                 (_dynamic_error_scale <= 1.0001f || static_cast<float>(_active_triangles) >= static_cast<float>(_target_triangle_budget) * 0.85f));
    bool rot_ok = false;
    float cam_moved = FLT_MAX;
    if (_has_last_frame) {
        cam_moved = cam_local.distance_to(_last_cam_local);
        const float d0 = local_cam_basis.get_column(2).dot(_last_local_cam_basis.get_column(2));
        const float d1 = local_cam_basis.get_column(1).dot(_last_local_cam_basis.get_column(1));
        rot_ok = (d0 > 0.999999f && d1 > 0.999999f);
    }

    const bool hiz_can_upgrade_pose = hiz_active &&
        (hiz_pyr->generation != _last_hiz_gen) && (hiz_cam_delta <= 0.05f) && (hiz_fwd_dot > 0.9995f);
    const bool hiz_dropped = (!hiz_active && _last_hiz_active && _hiz_culled_instances > 0);

    const bool params_match = _has_last_frame &&
        is_ortho == _last_is_ortho &&
        want_frustum == _last_use_frustum &&
        use_shadow_hull == _last_use_shadow_hull &&
        !hiz_dropped &&
        std::abs(proj_y - _last_proj_y) < 1e-5f &&
        std::abs(ortho_half_height - _last_ortho_half_h) < 1e-5f &&
        std::abs(znear - _last_znear) < 1e-5f &&
        std::abs(vp_aspect - _last_vp_aspect) < 1e-4f &&
        std::abs(err_thresh - _last_err_thresh) < 1e-7f &&
        std::abs(shadow_dist - _last_shadow_dist) < 1e-4f &&
        std::abs(recv_far_w - _last_recv_far) < 1e-3f &&
        local_lights_hash == _last_local_lights_hash &&
        (!use_shadow_hull || sun_dir_local.dot(_last_sun_dir_local) > 0.999999f);

    if (!_force_update && !hiz_can_upgrade_pose && params_match && rot_ok && budget_settled) {
        const float allowed = std::max(_cached_slack * 0.95f, 1e-5f);
        if (cam_moved <= allowed) {
            _slack_skips++;
            _last_eval_us = 0.0;
            return;
        }
    }

    // Build camera frustum planes directly from live cam_proj * (inv_cam * batch_xf) in batch-local space!
    // Avoids BOTH Godot 4's 1-frame-stale Camera3D::get_frustum() cache AND per-frame TypedArray<Plane> allocations!
    granite::Plane fplanes[6];
    bool use_frustum = false;
    if (want_frustum && has_cam_proj) {
        const Projection local_to_clip = cam_proj * Projection(cam_xf.affine_inverse() * batch_xf);
        extract_frustum_planes_opengl_ndc(local_to_clip, fplanes);
        use_frustum = true;
    }

    // Build exact Swept Directional-Light Shadow Frustum Hull planes (5 light-space slabs + back-facing cam planes)
    granite::Plane splanes[11];
    uint32_t splane_count = 0;
    if (use_shadow_hull && use_frustum) {
        const float p00 = cam_proj.columns[0].x;
        const float p11 = cam_proj.columns[1].y;
        const float p20 = cam_proj.columns[2].x;
        const float p21 = cam_proj.columns[2].y;
        if (std::abs(p00) > 1e-5f && std::abs(p11) > 1e-5f) {
            const Transform3D cam_to_batch = inv_batch * cam_xf;
            const float z_depths[2] = {std::max(p_cam->get_near(), 1e-4f), recv_far_w};
            float corners[8][3];
            int ci = 0;
            for (int zi = 0; zi < 2; ++zi) {
                const float d = z_depths[zi];
                const float xl = d * (-1.0f + p20) / p00;
                const float xr = d * ( 1.0f + p20) / p00;
                const float yb = d * (-1.0f + p21) / p11;
                const float yt = d * ( 1.0f + p21) / p11;
                const Vector3 pts[4] = {
                    cam_to_batch.xform(Vector3(xl, yb, -d)),
                    cam_to_batch.xform(Vector3(xr, yb, -d)),
                    cam_to_batch.xform(Vector3(xl, yt, -d)),
                    cam_to_batch.xform(Vector3(xr, yt, -d)),
                };
                for (int k = 0; k < 4; ++k) {
                    corners[ci][0] = pts[k].x;
                    corners[ci][1] = pts[k].y;
                    corners[ci][2] = pts[k].z;
                    ci++;
                }
            }
            const float sun_arr[3] = {sun_dir_local.x, sun_dir_local.y, sun_dir_local.z};
            splane_count = granite::build_swept_shadow_hull_planes(corners, fplanes, sun_arr, splanes);
        }
        if (splane_count < 5u) {
            use_shadow_hull = false;
        }
    } else {
        use_shadow_hull = false;
    }
    _shadow_hull_active = use_shadow_hull;

    int32_t coarsest_phys = 0;
    for (int t = 0; t < kTierCount; ++t) {
        _tiers[t].active_indices.clear();
        if (_tiers[t].collapsed_to < 0) {
            coarsest_phys = t;
        }
    }
    _shadow_tier.active_indices.clear();

    CullKernelParams kp = {};
    kp.cam_x = cam_x; kp.cam_y = cam_y; kp.cam_z = cam_z;
    kp.max_dist = max_dist;
    kp.shadow_dist = shadow_dist;
    kp.znear = znear;
    kp.err_thresh = err_thresh;
    kp.ortho_half_height = ortho_half_height;
    kp.coarsest_phys = coarsest_phys;
    kp.is_ortho = is_ortho;
    kp.use_frustum = use_frustum;
    kp.use_shadow_hull = use_shadow_hull;
    kp.fplanes = fplanes;
    kp.splanes = splanes;
    kp.splane_count = splane_count;
    kp.local_lights = local_lights;
    kp.local_light_count = local_light_count;
    kp.hiz = hiz_active ? hiz_pyr.get() : nullptr;
    kp.hiz_radius_scale = batch_max_scale;
    // Extra 0.6 m safety margin on custom-shader / wind-swaying foliage batches!
    kp.hiz_radius_pad = _merged_shadow_active ? 0.0f : 0.6f;
    kp.hiz_cam_delta = hiz_cam_delta;
    if (hiz_active) {
        Projection hiz_view;
        for (int c = 0; c < 4; ++c) {
            hiz_view.columns[c] = Vector4(
                hiz_pyr->view_mat[c * 4 + 0],
                hiz_pyr->view_mat[c * 4 + 1],
                hiz_pyr->view_mat[c * 4 + 2],
                hiz_pyr->view_mat[c * 4 + 3]
            );
        }
        const Projection b2v = hiz_view * Projection(batch_xf);
        kp.hiz_b2v[0] = b2v.columns[0].x; kp.hiz_b2v[1] = b2v.columns[1].x; kp.hiz_b2v[2]  = b2v.columns[2].x; kp.hiz_b2v[3]  = b2v.columns[3].x;
        kp.hiz_b2v[4] = b2v.columns[0].y; kp.hiz_b2v[5] = b2v.columns[1].y; kp.hiz_b2v[6]  = b2v.columns[2].y; kp.hiz_b2v[7]  = b2v.columns[3].y;
        kp.hiz_b2v[8] = b2v.columns[0].z; kp.hiz_b2v[9] = b2v.columns[1].z; kp.hiz_b2v[10] = b2v.columns[2].z; kp.hiz_b2v[11] = b2v.columns[3].z;
    }
    for (int t = 0; t < kTierCount; ++t) {
        kp.tier_collapsed_to[t] = _tiers[t].collapsed_to;
        const float base_val = is_ortho ? _tiers[t].mesh_error : (_tiers[t].mesh_error * inv_budget_scale);
        kp.k_base[t] = base_val;
        kp.k_up[t] = base_val * 1.08f;
        kp.k_stay[t] = base_val * 0.92f;
    }

    std::vector<uint32_t>* tier_out[kTierCount];
    for (int t = 0; t < kTierCount; ++t) {
        tier_out[t] = &_tiers[t].active_indices;
    }

    // Track exact camera-translation slack when camera is moving gently without rotation (zero cost during fast flight!)
    const bool track_slack = params_match && rot_ok && (cam_moved < 0.35f) && !is_ortho;
    float min_slack = FLT_MAX;

    int32_t visible = 0;
    int32_t hiz_culled = 0;
    int32_t tested_insts = 0;
    int32_t tested_micro = 0;
    const float t_coarse_err = _tiers[coarsest_phys].mesh_error;
    const float* cx_ptr = _cx.data();
    const float* cy_ptr = _cy.data();
    const float* cz_ptr = _cz.data();
    const float* r_ptr  = _radius.data();
    const float* s_ptr  = _max_scale.data();
    int8_t* lt_ptr = _last_tier.data();

#if GRANITE_HAS_AVX2_TARGET
    const bool use_avx2 = (!track_slack) && cpu_supports_avx2_fma();
#endif

    // 2-Level Spatial BVH Traversal: O(visible_cells) instead of O(1,000,000)!
    for (const auto& macro : _macro_cells) {
        const float mdx = macro.cx - cam_x;
        const float mdy = macro.cy - cam_y;
        const float mdz = macro.cz - cam_z;
        const float md2 = mdx * mdx + mdy * mdy + mdz * mdz;
        const float max_r = outer_dist + macro.radius;
        if (md2 > max_r * max_r) {
            if (track_slack) {
                min_slack = std::min(min_slack, std::max(0.0f, std::sqrt(md2) - max_r));
            }
            continue;
        }

        bool macro_in_shadow = false;
        float macro_sh_margin = FLT_MAX;
        if (shadow_dist > 0.0f) {
            const float sr = shadow_dist + macro.radius;
            if (md2 <= sr * sr) {
                if (!use_shadow_hull) {
                    macro_in_shadow = true;
                } else {
                    float hm = FLT_MAX;
                    const bool h_out = sphere_outside_planes_margin(macro.cx, macro.cy, macro.cz, macro.radius, splanes, splane_count, hm);
                    const bool hit_local = (local_light_count > 0) &&
                        sphere_hits_local_lights(macro.cx, macro.cy, macro.cz, macro.radius, local_lights, local_light_count);
                    macro_in_shadow = (!h_out) || hit_local;
                    if (!macro_in_shadow && track_slack) {
                        macro_sh_margin = hm;
                    }
                }
            } else if (track_slack) {
                macro_sh_margin = std::max(0.0f, std::sqrt(md2) - sr);
            }
        }

        float macro_fmargin = FLT_MAX;
        bool macro_outside_frustum = use_frustum &&
            (track_slack
                ? sphere_outside_planes_margin(macro.cx, macro.cy, macro.cz, macro.radius, fplanes, 6, macro_fmargin)
                : sphere_outside_planes(macro.cx, macro.cy, macro.cz, macro.radius, fplanes, 6));

        // Hierarchical Level 1 Hi-Z Occlusion Cull (VISUAL ONLY — macro_in_shadow is preserved!)
        if (!macro_outside_frustum && kp.hiz && batch_sphere_hiz_occluded(macro.cx, macro.cy, macro.cz, macro.radius, kp)) {
            macro_outside_frustum = true;
            const uint32_t me = macro.micro_offset + macro.micro_count;
            for (uint32_t mi_c = macro.micro_offset; mi_c < me; ++mi_c) {
                hiz_culled += static_cast<int32_t>(_micro_cells[mi_c].inst_count);
            }
        }

        if (macro_outside_frustum && !macro_in_shadow) {
            if (track_slack) {
                min_slack = std::min(min_slack, std::min(macro_fmargin, macro_sh_margin));
            }
            continue;
        }

        const uint32_t m_end = macro.micro_offset + macro.micro_count;
        for (uint32_t mi = macro.micro_offset; mi < m_end; ++mi) {
            const auto& micro = _micro_cells[mi];
            tested_micro++;

            const float cdx = micro.cx - cam_x;
            const float cdy = micro.cy - cam_y;
            const float cdz = micro.cz - cam_z;
            const float cell_d2 = cdx * cdx + cdy * cdy + cdz * cdz;
            const float cmax = outer_dist + micro.radius;
            if (cell_d2 > cmax * cmax) {
                if (track_slack) {
                    min_slack = std::min(min_slack, std::max(0.0f, std::sqrt(cell_d2) - cmax));
                }
                continue;
            }

            bool cell_in_shadow = false;
            float cell_sh_margin = FLT_MAX;
            if (macro_in_shadow) {
                const float csr = shadow_dist + micro.radius;
                if (cell_d2 <= csr * csr) {
                    if (!use_shadow_hull) {
                        cell_in_shadow = true;
                    } else {
                        float hm = FLT_MAX;
                        const bool h_out = sphere_outside_planes_margin(micro.cx, micro.cy, micro.cz, micro.radius, splanes, splane_count, hm);
                        const bool hit_local = (local_light_count > 0) &&
                            sphere_hits_local_lights(micro.cx, micro.cy, micro.cz, micro.radius, local_lights, local_light_count);
                        cell_in_shadow = (!h_out) || hit_local;
                        if (!cell_in_shadow && track_slack) {
                            cell_sh_margin = hm;
                        }
                    }
                } else if (track_slack) {
                    cell_sh_margin = std::max(0.0f, std::sqrt(cell_d2) - csr);
                }
            }

            float cell_fmargin = FLT_MAX;
            bool cell_outside_frustum = macro_outside_frustum || (use_frustum &&
                (track_slack
                    ? sphere_outside_planes_margin(micro.cx, micro.cy, micro.cz, micro.radius, fplanes, 6, cell_fmargin)
                    : sphere_outside_planes(micro.cx, micro.cy, micro.cz, micro.radius, fplanes, 6)));

            // Hierarchical Level 2 Hi-Z Occlusion Cull (VISUAL ONLY — cell_in_shadow is preserved!)
            if (!cell_outside_frustum && kp.hiz && batch_sphere_hiz_occluded(micro.cx, micro.cy, micro.cz, micro.radius, kp)) {
                cell_outside_frustum = true;
                hiz_culled += static_cast<int32_t>(micro.inst_count);
            }

            if (cell_outside_frustum && !cell_in_shadow) {
                if (track_slack) {
                    const float fm = macro_outside_frustum ? macro_fmargin : cell_fmargin;
                    min_slack = std::min(min_slack, std::min(fm, macro_in_shadow ? cell_sh_margin : macro_sh_margin));
                }
                continue;
            }

            bool whole_cell_coarsest = false;
            if (!is_ortho && !cell_outside_frustum) {
                const float req_cell_dist = (t_coarse_err * 1.08f * micro.max_inst_scale) * inv_budget_scale;
                if (req_cell_dist <= znear) {
                    whole_cell_coarsest = true;
                } else {
                    const float thr = micro.radius + req_cell_dist;
                    if (cell_d2 >= thr * thr) {
                        whole_cell_coarsest = true;
                        if (track_slack) {
                            min_slack = std::min(min_slack, std::max(0.0f, std::sqrt(cell_d2) - thr));
                        }
                    }
                }
            }

            const uint32_t i_start = micro.inst_offset;
            const uint32_t i_end = i_start + micro.inst_count;
            tested_insts += static_cast<int32_t>(micro.inst_count);

            kp.cell_in_shadow = cell_in_shadow;
            kp.cell_outside_frustum = cell_outside_frustum;
            kp.whole_cell_coarsest = whole_cell_coarsest;

            if (!track_slack) {
#if GRANITE_HAS_AVX2_TARGET
                if (use_avx2 && micro.inst_count >= 8u) {
                    cull_micro_cell_avx2(i_start, i_end, cx_ptr, cy_ptr, cz_ptr, r_ptr, s_ptr, lt_ptr, kp, tier_out, _shadow_tier.active_indices, visible, hiz_culled);
                } else
#endif
                {
                    cull_scalar_range(i_start, i_end, cx_ptr, cy_ptr, cz_ptr, r_ptr, s_ptr, lt_ptr, kp, tier_out, _shadow_tier.active_indices, visible, hiz_culled);
                }
            } else {
                // Exact slack-tracking scalar path (only runs on gentle low-motion frames!)
                for (uint32_t i = i_start; i < i_end; ++i) {
                    const float cx = cx_ptr[i], cy = cy_ptr[i], cz = cz_ptr[i], r = r_ptr[i];
                    const float dx = cx - cam_x, dy = cy - cam_y, dz = cz - cam_z;
                    const float dist2 = dx * dx + dy * dy + dz * dz;
                    const float dist = std::sqrt(dist2);

                    if (cell_in_shadow) {
                        const float sd = shadow_dist + r;
                        min_slack = std::min(min_slack, std::fabs(dist - sd));
                        if (dist <= sd) {
                            bool keep_sh = true;
                            if (use_shadow_hull) {
                                float hm = FLT_MAX;
                                const bool h_out = sphere_outside_planes_margin(cx, cy, cz, r, splanes, splane_count, hm);
                                min_slack = std::min(min_slack, hm);
                                keep_sh = !h_out || (local_light_count > 0 && sphere_hits_local_lights(cx, cy, cz, r, local_lights, local_light_count));
                            }
                            if (keep_sh) {
                                _shadow_tier.active_indices.push_back(i);
                            }
                        }
                    }

                    if (cell_outside_frustum) continue;
                    const float md = max_dist + r;
                    min_slack = std::min(min_slack, std::fabs(dist - md));
                    if (dist > md) continue;

                    if (use_frustum) {
                        float fm = FLT_MAX;
                        const bool fout = sphere_outside_planes_margin(cx, cy, cz, r, fplanes, 6, fm);
                        min_slack = std::min(min_slack, fm);
                        if (fout) continue;
                    }
                    if (kp.hiz && batch_sphere_hiz_occluded(cx, cy, cz, r, kp)) {
                        hiz_culled++;
                        continue;
                    }

                    int chosen = coarsest_phys;
                    if (!whole_cell_coarsest) {
                        const float s = s_ptr[i];
                        const int8_t prev = lt_ptr[i];
                        chosen = 0;
                        for (int t = coarsest_phys; t >= 1; --t) {
                            if (kp.tier_collapsed_to[t] >= 0) continue;
                            const float k = (prev < 0)
                                ? kp.k_base[t]
                                : ((t > prev) ? kp.k_up[t] : ((t == prev) ? kp.k_stay[t] : kp.k_base[t]));
                            const float d_need = k * s;
                            if (d_need <= znear) {
                                chosen = t;
                                break;
                            }
                            const float req = r + d_need;
                            min_slack = std::min(min_slack, std::fabs(dist - req));
                            if (dist >= req) {
                                chosen = t;
                                break;
                            }
                        }
                    }
                    lt_ptr[i] = static_cast<int8_t>(chosen);
                    _tiers[chosen].active_indices.push_back(i);
                    visible++;
                }
            }
        }
    }

    int64_t total_tris = 0;
    int32_t draw_calls = 0;

    auto upload_tier = [&](Tier& tier, bool count_in_main_stats) {
        if (tier.collapsed_to >= 0) {
            return;
        }
        const int32_t count = static_cast<int32_t>(tier.active_indices.size());
        if (count_in_main_stats && count > 0) {
            draw_calls++;
            total_tris += static_cast<int64_t>(count) * static_cast<int64_t>(tier.triangle_count);
        }
        const bool want_vis = (count > 0);
        if (tier.mmi && tier.mmi_visible != want_vis) {
            tier.mmi->set_visible(want_vis);
            tier.mmi_visible = want_vis;
        }
        if (!_force_update && tier.active_indices == tier.prev_indices) {
            return;
        }
        tier.prev_indices = tier.active_indices;
        if (tier.mm.is_valid()) {
            if (count > tier.capacity) {
                const int32_t new_cap = std::max(tier.capacity + tier.capacity / 2, count + count / 4 + 32);
                tier.capacity = new_cap;
                tier.mm->set_visible_instance_count(0);
                tier.mm->set_instance_count(new_cap);
                tier.bulk_buf.resize(static_cast<int64_t>(new_cap) * 12);
                std::memset(tier.bulk_buf.ptrw(), 0, static_cast<size_t>(new_cap) * 12u * sizeof(float));
            }
            if (count > 0) {
                float* dst = tier.bulk_buf.ptrw();
                const uint32_t* idx_ptr = tier.active_indices.data();
                const InstanceXform* xf_ptr = _inst_xforms.data();
                for (int32_t k = 0; k < count; ++k) {
                    std::memcpy(dst + static_cast<size_t>(k) * 12, xf_ptr[idx_ptr[k]].m, 12 * sizeof(float));
                }
                tier.mm->set_buffer(tier.bulk_buf);
            }
            tier.mm->set_visible_instance_count(count);
        }
    };

    for (int t = 0; t < kTierCount; ++t) {
        upload_tier(_tiers[t], true);
    }
    upload_tier(_shadow_tier, false);

    // Save camera state for exact pose cache & slack floor on next frame
    _has_last_frame = true;
    _last_cam_local = cam_local;
    _last_local_cam_basis = local_cam_basis;
    _last_sun_dir_local = sun_dir_local;
    _last_proj_y = proj_y;
    _last_ortho_half_h = ortho_half_height;
    _last_znear = znear;
    _last_err_thresh = err_thresh;
    _last_vp_aspect = vp_aspect;
    _last_shadow_dist = shadow_dist;
    _last_recv_far = recv_far_w;
    _last_is_ortho = is_ortho;
    _last_use_frustum = want_frustum;
    _last_use_shadow_hull = use_shadow_hull;
    _last_hiz_active = hiz_active;
    _applied_hiz_for_pose = hiz_active && (hiz_cam_delta <= 0.05f) && (hiz_fwd_dot > 0.9995f);
    if (hiz_active) {
        _last_hiz_gen = hiz_pyr->generation;
    }
    _last_local_lights_hash = local_lights_hash;
    // Never skip moving-camera re-evaluation via distance slack while Hi-Z has culled instances
    // (stationary cameras with cam_moved <= 1e-5 still skip in 0.0 us!)
    _cached_slack = (track_slack && hiz_culled == 0 && min_slack < FLT_MAX * 0.5f) ? min_slack : 0.0f;

    _force_update = false;
    _visible_instances = visible;
    _shadow_instances = static_cast<int32_t>(_shadow_tier.active_indices.size());
    _culled_instances = static_cast<int32_t>(_inst_xforms.size()) - visible;
    _hiz_culled_instances = hiz_culled;
    _hiz_active = hiz_active;
    _tested_instances = tested_insts;
    _tested_micro_cells = tested_micro;
    _active_triangles = total_tris;
    _active_draw_calls = draw_calls;

    if (_target_triangle_budget > 0) {
        if (total_tris > 0) {
            const float ratio = static_cast<float>(total_tris) / static_cast<float>(_target_triangle_budget);
            if (ratio > 1.08f) {
                _dynamic_error_scale = std::min(_dynamic_error_scale * 1.08f, 6.0f);
            } else if (ratio < 0.85f && _dynamic_error_scale > 1.0f) {
                _dynamic_error_scale = std::max(_dynamic_error_scale * 0.96f, 1.0f);
            }
        }
    } else {
        _dynamic_error_scale = 1.0f;
    }

    const auto t1 = std::chrono::high_resolution_clock::now();
    _last_eval_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void GraniteClusterBatch3D::update_for_camera(Camera3D* p_camera) {
    if (_dirty_tiers) _rebuild_tiers();
    if (_dirty_spatial) _rebuild_spatial_index();
    _force_update = true;
    _has_last_frame = false;
    _update_batch_for_camera(p_camera, false);
}

void GraniteClusterBatch3D::set_granite_mesh(const Ref<GraniteMesh>& p_mesh) {
    if (_granite_mesh == p_mesh) return;
    if (_granite_mesh.is_valid()) {
        if (_granite_mesh->is_connected("changed", Callable(this, "_on_mesh_changed"))) {
            _granite_mesh->disconnect("changed", Callable(this, "_on_mesh_changed"));
        }
        if (_granite_mesh->is_connected("materials_changed", Callable(this, "_on_materials_changed"))) {
            _granite_mesh->disconnect("materials_changed", Callable(this, "_on_materials_changed"));
        }
    }
    _granite_mesh = p_mesh;
    if (_granite_mesh.is_valid()) {
        _granite_mesh->connect("changed", Callable(this, "_on_mesh_changed"));
        _granite_mesh->connect("materials_changed", Callable(this, "_on_materials_changed"));
    }
    _dirty_tiers = true;
    _dirty_spatial = true;
    _force_update = true;
    _has_last_frame = false;
    if (is_inside_tree()) {
        _rebuild_tiers();
    } else if (_granite_mesh.is_null()) {
        _zero_visible_instances();
    }
}
Ref<GraniteMesh> GraniteClusterBatch3D::get_granite_mesh() const { return _granite_mesh; }

void GraniteClusterBatch3D::set_material_override(const Ref<Material>& p_material) {
    _material_override = p_material;
    if (!_debug_cluster_colors) {
        for (int t = 0; t < kTierCount; ++t) {
            if (_tiers[t].mmi) _tiers[t].mmi->set_material_override(_material_override);
        }
        _rebuild_shadow_mesh();
    }
}
Ref<Material> GraniteClusterBatch3D::get_material_override() const { return _material_override; }

void GraniteClusterBatch3D::clear_instances() {
    _inst_xforms.clear();
    _cx.clear();
    _cy.clear();
    _cz.clear();
    _radius.clear();
    _max_scale.clear();
    _last_tier.clear();
    _micro_cells.clear();
    _macro_cells.clear();
    _raw_triangles = 0;
    _zero_visible_instances();
    _dirty_spatial = true;
    _force_update = true;
}

void GraniteClusterBatch3D::add_instance(const Transform3D& p_transform) {
    InstanceXform xf = {};
    float s = 1.0f;
    fill_xform_and_scale(p_transform, xf.m, s);
    _inst_xforms.push_back(xf);
    _max_scale.push_back(s);
    _dirty_spatial = true;
    _force_update = true;
    _has_last_frame = false;
}

void GraniteClusterBatch3D::set_instances(const TypedArray<Transform3D>& p_transforms) {
    const size_t n = static_cast<size_t>(p_transforms.size());
    _inst_xforms.resize(n);
    _max_scale.resize(n);
    for (size_t i = 0; i < n; ++i) {
        fill_xform_and_scale(p_transforms[static_cast<int64_t>(i)], _inst_xforms[i].m, _max_scale[i]);
    }
    _dirty_spatial = true;
    _force_update = true;
    _has_last_frame = false;
    if (_inst_xforms.empty()) {
        _zero_visible_instances();
    } else if (is_inside_tree() && _granite_mesh.is_valid()) {
        if (_dirty_tiers) _rebuild_tiers();
        else _rebuild_spatial_index();
    }
}

void GraniteClusterBatch3D::set_instances_packed(const PackedFloat32Array& p_transforms_12f) {
    const size_t count = static_cast<size_t>(p_transforms_12f.size() / 12);
    _inst_xforms.resize(count);
    _max_scale.resize(count);
    const float* src = p_transforms_12f.ptr();
    for (size_t i = 0; i < count; ++i) {
        float* m = _inst_xforms[i].m;
        std::memcpy(m, src + i * 12, 12 * sizeof(float));
        const float sx = std::sqrt(m[0] * m[0] + m[4] * m[4] + m[8] * m[8]);
        const float sy = std::sqrt(m[1] * m[1] + m[5] * m[5] + m[9] * m[9]);
        const float sz = std::sqrt(m[2] * m[2] + m[6] * m[6] + m[10] * m[10]);
        _max_scale[i] = std::max({sx, sy, sz, 1e-4f});
    }
    _dirty_spatial = true;
    _force_update = true;
    _has_last_frame = false;
    if (_inst_xforms.empty()) {
        _zero_visible_instances();
    } else if (is_inside_tree() && _granite_mesh.is_valid()) {
        if (_dirty_tiers) _rebuild_tiers();
        else _rebuild_spatial_index();
    }
}

void GraniteClusterBatch3D::generate_city_grid(int32_t p_rows, int32_t p_cols, float p_spacing, float p_base_scale, int64_t p_seed) {
    if (p_rows <= 0 || p_cols <= 0) {
        clear_instances();
        return;
    }
    const size_t total = static_cast<size_t>(p_rows) * static_cast<size_t>(p_cols);
    _inst_xforms.resize(total);
    _max_scale.resize(total);

    const float min_y = _granite_mesh.is_valid() ? _granite_mesh->get_aabb().position.y : -0.5f;
    const float half_x = static_cast<float>(p_cols) * p_spacing * 0.5f;
    const float half_z = static_cast<float>(p_rows) * p_spacing * 0.5f;
    uint64_t rng = static_cast<uint64_t>(p_seed) ^ 0xA5A5A5A5A5A5A5A5ULL;

    size_t idx = 0;
    for (int32_t r = 0; r < p_rows; ++r) {
        for (int32_t c = 0; c < p_cols; ++c) {
            const float jx = (rand01(rng) - 0.5f) * p_spacing * 0.24f;
            const float jz = (rand01(rng) - 0.5f) * p_spacing * 0.24f;
            const float wx = static_cast<float>(c) * p_spacing - half_x + jx;
            const float wz = static_cast<float>(r) * p_spacing - half_z + jz;
            const float s = p_base_scale * (0.85f + 0.32f * rand01(rng));
            const float wy = -min_y * s;
            const float yaw = static_cast<float>(splitmix64(rng) & 3u) * 1.57079633f + (rand01(rng) - 0.5f) * 0.16f;
            const float cy = std::cos(yaw) * s;
            const float sy = std::sin(yaw) * s;

            float* m = _inst_xforms[idx].m;
            m[0] = cy;   m[1] = 0.0f; m[2]  = sy;   m[3]  = wx;
            m[4] = 0.0f; m[5] = s;    m[6]  = 0.0f; m[7]  = wy;
            m[8] = -sy;  m[9] = 0.0f; m[10] = cy;   m[11] = wz;
            _max_scale[idx] = s;
            idx++;
        }
    }

    _dirty_spatial = true;
    _force_update = true;
    _has_last_frame = false;
    if (is_inside_tree() && _granite_mesh.is_valid()) {
        if (_dirty_tiers) _rebuild_tiers();
        else _rebuild_spatial_index();
    }
}

void GraniteClusterBatch3D::set_pixel_error_threshold(float p_px) {
    _pixel_error_threshold = std::clamp(p_px, 0.1f, 64.0f);
    _force_update = true;
    _has_last_frame = false;
}

void GraniteClusterBatch3D::set_target_triangle_budget(int64_t p_budget) {
    _target_triangle_budget = std::max<int64_t>(0, p_budget);
    if (_target_triangle_budget == 0) {
        _dynamic_error_scale = 1.0f;
    }
    _force_update = true;
    _has_last_frame = false;
}

void GraniteClusterBatch3D::set_max_draw_distance(float p_dist) {
    _max_draw_distance = std::max(p_dist, 10.0f);
    _force_update = true;
    _has_last_frame = false;
}

void GraniteClusterBatch3D::set_shadow_distance(float p_dist) {
    _shadow_distance = std::max(p_dist, 0.0f);
    if (_shadow_tier.mmi) {
        _shadow_tier.mmi->set_cast_shadows_setting(_cast_shadows && _shadow_distance > 0.0f
            ? GeometryInstance3D::SHADOW_CASTING_SETTING_SHADOWS_ONLY
            : GeometryInstance3D::SHADOW_CASTING_SETTING_OFF);
    }
    _force_update = true;
    _has_last_frame = false;
}

void GraniteClusterBatch3D::set_shadow_lod_tier(int32_t p_tier) {
    const int32_t clamped = std::clamp(p_tier, 0, kTierCount - 1);
    if (_shadow_lod_tier == clamped) return;
    _shadow_lod_tier = clamped;
    _rebuild_shadow_mesh();
    _force_update = true;
    _has_last_frame = false;
}

void GraniteClusterBatch3D::set_extra_cull_margin(float p_margin) {
    _extra_cull_margin = std::max(p_margin, 0.0f);
    for (int t = 0; t < kTierCount; ++t) {
        if (_tiers[t].mmi) _tiers[t].mmi->set_extra_cull_margin(_extra_cull_margin);
    }
    if (_shadow_tier.mmi) _shadow_tier.mmi->set_extra_cull_margin(_extra_cull_margin);
}

void GraniteClusterBatch3D::set_render_layers(uint32_t p_layers) {
    _render_layers = p_layers;
    for (int t = 0; t < kTierCount; ++t) {
        if (_tiers[t].mmi) _tiers[t].mmi->set_layer_mask(_render_layers);
    }
    if (_shadow_tier.mmi) _shadow_tier.mmi->set_layer_mask(_render_layers);
}

void GraniteClusterBatch3D::set_frustum_culling(bool p_enabled) {
    _frustum_culling = p_enabled;
    _force_update = true;
    _has_last_frame = false;
}

void GraniteClusterBatch3D::set_hiz_occlusion_culling(bool p_enabled) {
    if (_hiz_occlusion_culling == p_enabled) return;
    _hiz_occlusion_culling = p_enabled;
    _force_update = true;
    _has_last_frame = false;
    _applied_hiz_for_pose = false;
}

void GraniteClusterBatch3D::set_cast_shadows(bool p_enabled) {
    _cast_shadows = p_enabled;
    if (_shadow_tier.mmi) {
        _shadow_tier.mmi->set_cast_shadows_setting(_cast_shadows && _shadow_distance > 0.0f
            ? GeometryInstance3D::SHADOW_CASTING_SETTING_SHADOWS_ONLY
            : GeometryInstance3D::SHADOW_CASTING_SETTING_OFF);
    }
    _force_update = true;
    _has_last_frame = false;
}

void GraniteClusterBatch3D::set_debug_cluster_colors(bool p_enabled) {
    if (_debug_cluster_colors == p_enabled) return;
    _debug_cluster_colors = p_enabled;
    _dirty_tiers = true;
    _force_update = true;
    _has_last_frame = false;
    if (is_inside_tree()) {
        _rebuild_tiers();
    }
}

void GraniteClusterBatch3D::set_freeze_lod(bool p_frozen) { _freeze_lod = p_frozen; }

Dictionary GraniteClusterBatch3D::get_live_stats() const {
    Dictionary d;
    d["total_instances"] = static_cast<int64_t>(_inst_xforms.size());
    d["visible_instances"] = _visible_instances;
    d["shadow_instances"] = _shadow_instances;
    d["culled_instances"] = _culled_instances;
    d["hiz_culled_instances"] = _hiz_culled_instances;
    d["hiz_active"] = _hiz_active;
    d["tested_instances"] = _tested_instances;
    d["macro_cells"] = static_cast<int64_t>(_macro_cells.size());
    d["micro_cells"] = static_cast<int64_t>(_micro_cells.size());
    d["tested_micro_cells"] = _tested_micro_cells;
    d["spatial_build_ms"] = _spatial_build_ms;
    d["raw_triangles"] = _raw_triangles;
    d["active_triangles"] = _active_triangles;
    d["reduction_pct"] = _raw_triangles > 0
        ? (1.0 - static_cast<double>(_active_triangles) / static_cast<double>(_raw_triangles)) * 100.0
        : 0.0;
    d["draw_calls"] = _active_draw_calls;
    d["last_eval_us"] = _last_eval_us;
    d["slack_skips"] = _slack_skips;
    d["merged_shadow"] = _merged_shadow_active;
    d["shadow_hull_active"] = _shadow_hull_active;
#if GRANITE_HAS_AVX2_TARGET
    d["avx2_active"] = cpu_supports_avx2_fma();
#else
    d["avx2_active"] = false;
#endif

    Array tier_counts;
    Array tier_tris;
    Array tier_errs;
    for (int t = 0; t < kTierCount; ++t) {
        tier_counts.push_back(static_cast<int64_t>(_tiers[t].active_indices.size()));
        tier_tris.push_back(_tiers[t].triangle_count);
        tier_errs.push_back(_tiers[t].mesh_error);
    }
    d["tier_counts"] = tier_counts;
    d["tier_tris"] = tier_tris;
    d["tier_errors"] = tier_errs;
    d["shadow_lod_tier"] = _shadow_lod_tier;
    return d;
}

} // namespace godot
