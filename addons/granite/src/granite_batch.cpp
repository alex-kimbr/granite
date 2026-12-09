#include "granite_batch.h"

#include <godot_cpp/classes/editor_interface.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/geometry_instance3d.hpp>
#include <godot_cpp/classes/project_settings.hpp>
#include <godot_cpp/classes/sub_viewport.hpp>
#include <godot_cpp/classes/viewport.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/array.hpp>
#include <godot_cpp/variant/callable.hpp>
#include <godot_cpp/variant/plane.hpp>
#include <godot_cpp/variant/projection.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace godot {

namespace {

inline uint64_t cell_key(int32_t cx, int32_t cz) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(cx)) << 32) | static_cast<uint32_t>(cz);
}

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

inline void fill_entry_from_transform(const Transform3D& xf, float m[12], float& max_scale) {
    const Basis& b = xf.basis;
    const Vector3& o = xf.origin;
    m[0] = b.rows[0].x; m[1] = b.rows[0].y; m[2]  = b.rows[0].z; m[3]  = o.x;
    m[4] = b.rows[1].x; m[5] = b.rows[1].y; m[6]  = b.rows[1].z; m[7]  = o.y;
    m[8] = b.rows[2].x; m[9] = b.rows[2].y; m[10] = b.rows[2].z; m[11] = o.z;
    const Vector3 scl = b.get_scale();
    max_scale = std::max({std::abs(scl.x), std::abs(scl.y), std::abs(scl.z), 1e-4f});
}

inline bool sphere_outside_planes(float cx, float cy, float cz, float r, const granite::Plane planes[6]) {
    for (int p = 0; p < 6; ++p) {
        if (planes[p].a * cx + planes[p].b * cy + planes[p].c * cz + planes[p].d < -r) {
            return true;
        }
    }
    return false;
}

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

    ClassDB::bind_method(D_METHOD("set_frustum_culling", "enabled"), &GraniteClusterBatch3D::set_frustum_culling);
    ClassDB::bind_method(D_METHOD("get_frustum_culling"), &GraniteClusterBatch3D::get_frustum_culling);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "frustum_culling"), "set_frustum_culling", "get_frustum_culling");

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
    }
}

void GraniteClusterBatch3D::_zero_visible_instances() {
    for (int t = 0; t < kTierCount; ++t) {
        _tiers[t].active_indices.clear();
        _tiers[t].prev_indices.clear();
        if (_tiers[t].mm.is_valid()) {
            _tiers[t].mm->set_visible_instance_count(0);
        }
    }
    _shadow_tier.active_indices.clear();
    _shadow_tier.prev_indices.clear();
    if (_shadow_tier.mm.is_valid()) {
        _shadow_tier.mm->set_visible_instance_count(0);
    }
    _visible_instances = 0;
    _shadow_instances = 0;
    _culled_instances = static_cast<int32_t>(_instances.size());
    _tested_instances = 0;
    _tested_micro_cells = 0;
    _active_triangles = 0;
    _active_draw_calls = 0;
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
            if (_granite_mesh.is_null() || _instances.empty()) {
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
}

void GraniteClusterBatch3D::_on_materials_changed() {
    if (_granite_mesh.is_null() || _debug_cluster_colors) return;
    const int32_t expected_sc = _granite_mesh->get_surface_count();
    for (int t = 0; t < kTierCount; ++t) {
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
    };
    for (int t = 0; t < kTierCount; ++t) {
        clear_one(_tiers[t]);
    }
    clear_one(_shadow_tier);
}

void GraniteClusterBatch3D::_rebuild_spatial_index() {
    _dirty_spatial = false;
    _micro_cells.clear();
    _macro_cells.clear();

    if (_instances.empty() || _granite_mesh.is_null()) {
        _world_aabb = _granite_mesh.is_valid() ? _granite_mesh->get_aabb() : AABB();
        _raw_triangles = 0;
        _zero_visible_instances();
        return;
    }

    const auto t0 = std::chrono::high_resolution_clock::now();

    const AABB local_aabb = _granite_mesh->get_aabb();
    const Vector3 lc = local_aabb.get_center();
    const float local_r = std::max(local_aabb.size.length() * 0.5f, 0.25f);

    Vector3 bmin(1e30f, 1e30f, 1e30f);
    Vector3 bmax(-1e30f, -1e30f, -1e30f);

    std::unordered_map<uint64_t, std::vector<uint32_t>> micro_buckets;
    micro_buckets.reserve(std::min<size_t>(_instances.size() / 8 + 16, 131072));

    for (uint32_t i = 0; i < static_cast<uint32_t>(_instances.size()); ++i) {
        auto& e = _instances[i];
        e.cx = e.m[0] * lc.x + e.m[1] * lc.y + e.m[2]  * lc.z + e.m[3];
        e.cy = e.m[4] * lc.x + e.m[5] * lc.y + e.m[6]  * lc.z + e.m[7];
        e.cz = e.m[8] * lc.x + e.m[9] * lc.y + e.m[10] * lc.z + e.m[11];
        e.radius = local_r * e.max_scale;
        e.last_tier = -1;

        bmin.x = std::min(bmin.x, e.cx - e.radius); bmin.y = std::min(bmin.y, e.cy - e.radius); bmin.z = std::min(bmin.z, e.cz - e.radius);
        bmax.x = std::max(bmax.x, e.cx + e.radius); bmax.y = std::max(bmax.y, e.cy + e.radius); bmax.z = std::max(bmax.z, e.cz + e.radius);

        const int32_t mx = static_cast<int32_t>(std::floor(e.cx / kMicroCellSize));
        const int32_t mz = static_cast<int32_t>(std::floor(e.cz / kMicroCellSize));
        micro_buckets[cell_key(mx, mz)].push_back(i);
    }

    _world_aabb = AABB(bmin, bmax - bmin);

    // Exact integer floor division by 8 (1024 / 128 = 8) avoids float precision drift at large coordinates!
    std::unordered_map<uint64_t, std::vector<uint64_t>> macro_buckets;
    macro_buckets.reserve(micro_buckets.size() / 16 + 16);
    for (const auto& kv : micro_buckets) {
        const int32_t mx = static_cast<int32_t>(kv.first >> 32);
        const int32_t mz = static_cast<int32_t>(kv.first & 0xFFFFFFFFu);
        const int32_t gx = floor_div8(mx);
        const int32_t gz = floor_div8(mz);
        macro_buckets[cell_key(gx, gz)].push_back(kv.first);
    }

    std::vector<InstanceEntry> reordered;
    reordered.reserve(_instances.size());
    _micro_cells.reserve(micro_buckets.size());
    _macro_cells.reserve(macro_buckets.size());

    for (const auto& gkv : macro_buckets) {
        MacroCell mc = {};
        mc.micro_offset = static_cast<uint32_t>(_micro_cells.size());
        mc.micro_count = static_cast<uint32_t>(gkv.second.size());

        Vector3 gmin(1e30f, 1e30f, 1e30f), gmax(-1e30f, -1e30f, -1e30f);

        for (uint64_t mkey : gkv.second) {
            const auto& idxs = micro_buckets[mkey];
            MicroCell cell = {};
            cell.inst_offset = static_cast<uint32_t>(reordered.size());
            cell.inst_count = static_cast<uint32_t>(idxs.size());
            cell.max_inst_scale = 1e-4f;

            Vector3 cmin(1e30f, 1e30f, 1e30f), cmax(-1e30f, -1e30f, -1e30f);
            for (uint32_t oi : idxs) {
                const auto& e = _instances[oi];
                reordered.push_back(e);
                cell.max_inst_scale = std::max(cell.max_inst_scale, e.max_scale);
                cmin.x = std::min(cmin.x, e.cx - e.radius); cmin.y = std::min(cmin.y, e.cy - e.radius); cmin.z = std::min(cmin.z, e.cz - e.radius);
                cmax.x = std::max(cmax.x, e.cx + e.radius); cmax.y = std::max(cmax.y, e.cy + e.radius); cmax.z = std::max(cmax.z, e.cz + e.radius);
            }
            const Vector3 cc = (cmin + cmax) * 0.5f;
            cell.cx = cc.x; cell.cy = cc.y; cell.cz = cc.z;
            cell.radius = (cmax - cmin).length() * 0.5f;
            _micro_cells.push_back(cell);

            gmin.x = std::min(gmin.x, cmin.x); gmin.y = std::min(gmin.y, cmin.y); gmin.z = std::min(gmin.z, cmin.z);
            gmax.x = std::max(gmax.x, cmax.x); gmax.y = std::max(gmax.y, cmax.y); gmax.z = std::max(gmax.z, cmax.z);
        }

        const Vector3 gc = (gmin + gmax) * 0.5f;
        mc.cx = gc.x; mc.cy = gc.y; mc.cz = gc.z;
        mc.radius = (gmax - gmin).length() * 0.5f;
        _macro_cells.push_back(mc);
    }

    _instances.swap(reordered);
    _raw_triangles = static_cast<int64_t>(_instances.size()) * _granite_mesh->get_total_original_triangles();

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

void GraniteClusterBatch3D::_rebuild_tiers() {
    _dirty_tiers = false;
    _force_update = true;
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

    // Monotonic cut-triangle evaluator used once per tier build (~0.1 ms total) to pick smooth ~2x triangle steps!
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
        // Deduplicate nearly-identical errors and cap ceiling at 0.18 * radius so outlier roots never block Tier 4.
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

        // Smooth geometric triangle targets across Tiers 1..3 (50%, 22%, 8% above coarse floor) + coarsest Tier 4.
        // Because tier.mesh_error is tightened to exact actual_error below, pixel-error accuracy stays 100% exact!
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

    // Tier-proportional initial capacities avoid uploading megabytes of unused tail for sparse near tiers!
    static constexpr int32_t kMaxInitCap[kTierCount] = {64, 256, 1024, 2048, 4096};
    const int32_t n_inst = std::max<int32_t>(static_cast<int32_t>(_instances.size()), 1);

    for (int t = 0; t < kTierCount; ++t) {
        auto& tier = _tiers[t];
        int64_t tris = 0;
        float actual_err = 0.0f;
        // Zero GPU readbacks: build_lod_tier_mesh_ex returns exact triangle count and true max simplified error directly!
        tier.mesh = _granite_mesh->build_lod_tier_mesh_ex(tier_errors[t], _debug_cluster_colors, &tris, &actual_err);
        tier.triangle_count = static_cast<int32_t>(tris);
        if (t == 0) {
            tier.mesh_error = 0.0f;
        } else {
            // Tighten mesh_error to the true highest simplified group error actually present in this tier cut
            tier.mesh_error = (actual_err > 1e-6f) ? actual_err : tier_errors[t];
            if (tier.mesh_error < _tiers[t - 1].mesh_error) {
                tier.mesh_error = _tiers[t - 1].mesh_error;
            }
        }

        const int32_t init_cap = std::clamp(n_inst, 1, kMaxInitCap[t]);
        tier.capacity = init_cap;

        tier.mm.instantiate();
        tier.mm->set_transform_format(MultiMesh::TRANSFORM_3D);
        tier.mm->set_mesh(tier.mesh);
        tier.mm->set_instance_count(init_cap);
        tier.mm->set_visible_instance_count(0);
        tier.mm->set_custom_aabb(_world_aabb.size.length_squared() > 0.0f ? _world_aabb : _granite_mesh->get_aabb());
        tier.bulk_buf.resize(static_cast<int64_t>(init_cap) * 12);

        tier.mmi = memnew(MultiMeshInstance3D);
        tier.mmi->set_name(String("_GraniteTier") + String::num_int64(t));
        tier.mmi->set_multimesh(tier.mm);
        tier.mmi->set_extra_cull_margin(_extra_cull_margin);
        // Camera-culled LOD tiers never cast shadows when the dedicated unculled shadow tier is active!
        tier.mmi->set_cast_shadows_setting(GeometryInstance3D::SHADOW_CASTING_SETTING_OFF);
        if (!_debug_cluster_colors && _material_override.is_valid()) {
            tier.mmi->set_material_override(_material_override);
        }
        add_child(tier.mmi, false, Node::INTERNAL_MODE_BACK);
    }

    // Dedicated SHADOWS_ONLY MultiMesh (configurable shadow_lod_tier, default Tier 3) driven strictly by _shadow_distance,
    // independent of camera frustum so off-screen buildings still cast crisp shadows into view!
    {
        const int32_t s_cap = std::clamp(n_inst, 1, 512);
        const int32_t stier = std::clamp(_shadow_lod_tier, 0, kTierCount - 1);
        _shadow_tier.mesh = _tiers[stier].mesh;
        _shadow_tier.triangle_count = _tiers[stier].triangle_count;
        _shadow_tier.capacity = s_cap;

        _shadow_tier.mm.instantiate();
        _shadow_tier.mm->set_transform_format(MultiMesh::TRANSFORM_3D);
        _shadow_tier.mm->set_mesh(_shadow_tier.mesh);
        _shadow_tier.mm->set_instance_count(s_cap);
        _shadow_tier.mm->set_visible_instance_count(0);
        _shadow_tier.mm->set_custom_aabb(_world_aabb.size.length_squared() > 0.0f ? _world_aabb : _granite_mesh->get_aabb());
        _shadow_tier.bulk_buf.resize(static_cast<int64_t>(s_cap) * 12);

        _shadow_tier.mmi = memnew(MultiMeshInstance3D);
        _shadow_tier.mmi->set_name("_GraniteShadowBatch");
        _shadow_tier.mmi->set_multimesh(_shadow_tier.mm);
        _shadow_tier.mmi->set_extra_cull_margin(_extra_cull_margin);
        _shadow_tier.mmi->set_cast_shadows_setting(_cast_shadows && _shadow_distance > 0.0f
            ? GeometryInstance3D::SHADOW_CASTING_SETTING_SHADOWS_ONLY
            : GeometryInstance3D::SHADOW_CASTING_SETTING_OFF);
        if (!_debug_cluster_colors && _material_override.is_valid()) {
            _shadow_tier.mmi->set_material_override(_material_override);
        }
        add_child(_shadow_tier.mmi, false, Node::INTERNAL_MODE_BACK);
    }

    _raw_triangles = static_cast<int64_t>(_instances.size()) * _granite_mesh->get_total_original_triangles();
}

void GraniteClusterBatch3D::_update_batch_for_camera(Camera3D* p_cam, bool p_editor_override_cull) {
    if (!p_cam || _granite_mesh.is_null() || _instances.empty()) {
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

    const Vector3 cam_world = p_cam->is_inside_tree() ? p_cam->get_global_position() : p_cam->get_position();
    const Vector3 cam_local = inv_batch.xform(cam_world);
    const float cam_x = cam_local.x, cam_y = cam_local.y, cam_z = cam_local.z;

    float vp_height = 1080.0f;
    Viewport* vp = p_cam->get_viewport();
    if (!vp) vp = get_viewport();
    if (vp) {
        vp_height = std::max(vp->get_visible_rect().size.y, 1.0f);
        const float rscale = vp->get_scaling_3d_scale();
        if (rscale > 0.1f && rscale <= 4.0f) {
            vp_height = std::max(vp_height * rscale, 1.0f);
        }
    }

    const bool is_ortho = (p_cam->get_projection() == Camera3D::PROJECTION_ORTHOGONAL);
    float proj_y = 0.0f;
    if (p_cam->is_inside_tree()) {
        proj_y = std::abs(p_cam->get_camera_projection().columns[1].y);
    }
    if (proj_y < 1e-4f) {
        const float half_fov_rad = (p_cam->get_fov() * 0.5f) * 0.017453292519943295f;
        proj_y = 1.0f / std::max(std::tan(half_fov_rad), 1e-4f);
    }
    const float proj_half = proj_y * 0.5f;
    const float ortho_half_height = (is_ortho && p_cam->is_inside_tree() && proj_y > 1e-4f)
        ? std::max((1.0f / proj_y) / batch_max_scale, 1e-4f)
        : std::max((p_cam->get_size() * 0.5f) / batch_max_scale, 1e-4f);

    const float err_thresh = (_pixel_error_threshold * _cached_global_error_scale * _dynamic_error_scale) / vp_height;
    const float budget_scale = err_thresh / std::max(proj_half, 1e-4f);
    const float znear = std::max(p_cam->get_near() / batch_max_scale, 1e-4f);

    granite::Plane fplanes[6];
    bool use_frustum = false;
    if (_frustum_culling && !p_editor_override_cull && p_cam->is_inside_tree()) {
        TypedArray<Plane> wplanes = p_cam->get_frustum();
        if (wplanes.size() >= 6) {
            use_frustum = true;
            for (int i = 0; i < 6; ++i) {
                Plane wp = wplanes[i];
                Vector3 p0_local = inv_batch.xform(wp.normal * wp.d);
                Vector3 n_in = batch_xf.basis.transposed().xform(-wp.normal);
                const float nlen = n_in.length();
                if (nlen > 1e-6f) n_in /= nlen;
                fplanes[i] = {n_in.x, n_in.y, n_in.z, -n_in.dot(p0_local)};
            }
        }
    }

    for (int t = 0; t < kTierCount; ++t) {
        _tiers[t].active_indices.clear();
    }
    _shadow_tier.active_indices.clear();

    int32_t visible = 0;
    int32_t tested_insts = 0;
    int32_t tested_micro = 0;
    const float max_dist = _max_draw_distance / batch_max_scale;
    const float shadow_dist = (_cast_shadows && _shadow_distance > 0.0f) ? (_shadow_distance / batch_max_scale) : 0.0f;
    const float outer_dist = std::max(max_dist, shadow_dist);
    const float t4_err = _tiers[kTierCount - 1].mesh_error;

    // 2-Level Spatial BVH Traversal: O(visible_cells) instead of O(1,000,000)!
    for (const auto& macro : _macro_cells) {
        const float mdx = macro.cx - cam_x;
        const float mdy = macro.cy - cam_y;
        const float mdz = macro.cz - cam_z;
        const float md2 = mdx * mdx + mdy * mdy + mdz * mdz;
        const float max_r = outer_dist + macro.radius;
        if (md2 > max_r * max_r) {
            continue;
        }
        const bool macro_in_shadow_range = (shadow_dist > 0.0f) && (md2 <= (shadow_dist + macro.radius) * (shadow_dist + macro.radius));
        const bool macro_outside_frustum = use_frustum && sphere_outside_planes(macro.cx, macro.cy, macro.cz, macro.radius, fplanes);
        if (macro_outside_frustum && !macro_in_shadow_range) {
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
                continue;
            }
            const bool cell_in_shadow = (shadow_dist > 0.0f) && (cell_d2 <= (shadow_dist + micro.radius) * (shadow_dist + micro.radius));
            const bool cell_outside_frustum = macro_outside_frustum || (use_frustum && sphere_outside_planes(micro.cx, micro.cy, micro.cz, micro.radius, fplanes));
            if (cell_outside_frustum && !cell_in_shadow) {
                continue;
            }

            // Fast-path using true per-cell max_inst_scale (valid for arbitrarily huge landmarks!)
            bool whole_cell_coarsest = false;
            if (!is_ortho && !cell_outside_frustum) {
                const float min_cell_dist = std::max(std::sqrt(cell_d2) - micro.radius, znear);
                whole_cell_coarsest = (t4_err * 1.08f <= (min_cell_dist * budget_scale) / micro.max_inst_scale);
            }

            const uint32_t i_end = micro.inst_offset + micro.inst_count;
            for (uint32_t i = micro.inst_offset; i < i_end; ++i) {
                auto& inst = _instances[i];
                tested_insts++;

                const float dx = inst.cx - cam_x;
                const float dy = inst.cy - cam_y;
                const float dz = inst.cz - cam_z;
                const float dist2 = dx * dx + dy * dy + dz * dz;

                // Unculled shadow caster collection within shadow_distance (covers buildings behind camera!)
                if (cell_in_shadow) {
                    const float sd = shadow_dist + inst.radius;
                    if (dist2 <= sd * sd) {
                        _shadow_tier.active_indices.push_back(i);
                    }
                }

                if (cell_outside_frustum) {
                    continue;
                }
                const float md = max_dist + inst.radius;
                if (dist2 > md * md) {
                    continue;
                }
                if (use_frustum && sphere_outside_planes(inst.cx, inst.cy, inst.cz, inst.radius, fplanes)) {
                    continue;
                }

                int chosen = kTierCount - 1;
                if (!whole_cell_coarsest) {
                    float mesh_err_budget = 0.0f;
                    if (is_ortho) {
                        mesh_err_budget = (err_thresh * ortho_half_height) / inst.max_scale;
                    } else {
                        const float dist = std::sqrt(dist2);
                        const float denom = std::max(dist - inst.radius, znear);
                        mesh_err_budget = (denom * budget_scale) / inst.max_scale;
                    }

                    chosen = 0;
                    for (int t = kTierCount - 1; t >= 1; --t) {
                        float limit = _tiers[t].mesh_error;
                        if (inst.last_tier >= 0) {
                            // Symmetric hysteresis: harder to coarsen above last_tier, sticky to stay at last_tier
                            if (t > inst.last_tier) limit *= 1.08f;
                            else if (t == inst.last_tier) limit *= 0.92f;
                        }
                        if (limit <= mesh_err_budget) {
                            chosen = t;
                            break;
                        }
                    }
                }
                inst.last_tier = chosen;
                _tiers[chosen].active_indices.push_back(i);
                visible++;
            }
        }
    }

    int64_t total_tris = 0;
    int32_t draw_calls = 0;

    auto upload_tier = [&](Tier& tier, bool count_in_main_stats) {
        const int32_t count = static_cast<int32_t>(tier.active_indices.size());
        if (count_in_main_stats && count > 0) {
            draw_calls++;
            total_tris += static_cast<int64_t>(count) * static_cast<int64_t>(tier.triangle_count);
        }
        if (!_force_update && tier.active_indices == tier.prev_indices) {
            return;
        }
        tier.prev_indices = tier.active_indices;
        if (tier.mm.is_valid()) {
            if (count > tier.capacity) {
                const int32_t new_cap = std::max(tier.capacity * 2, count + 256);
                tier.capacity = new_cap;
                tier.mm->set_instance_count(new_cap);
                tier.bulk_buf.resize(static_cast<int64_t>(new_cap) * 12);
            }
            if (count > 0) {
                float* dst = tier.bulk_buf.ptrw();
                for (int32_t k = 0; k < count; ++k) {
                    std::memcpy(dst + static_cast<size_t>(k) * 12, _instances[tier.active_indices[static_cast<size_t>(k)]].m, 12 * sizeof(float));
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

    _force_update = false;
    _visible_instances = visible;
    _shadow_instances = static_cast<int32_t>(_shadow_tier.active_indices.size());
    _culled_instances = static_cast<int32_t>(_instances.size()) - visible;
    _tested_instances = tested_insts;
    _tested_micro_cells = tested_micro;
    _active_triangles = total_tris;
    _active_draw_calls = draw_calls;

    // Smooth dynamic triangle budget auto-tuner (never resets when briefly looking at sky!)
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
        if (_shadow_tier.mmi) _shadow_tier.mmi->set_material_override(_material_override);
    }
}
Ref<Material> GraniteClusterBatch3D::get_material_override() const { return _material_override; }

void GraniteClusterBatch3D::clear_instances() {
    _instances.clear();
    _micro_cells.clear();
    _macro_cells.clear();
    _raw_triangles = 0;
    _zero_visible_instances();
    _dirty_spatial = true;
    _force_update = true;
}

void GraniteClusterBatch3D::add_instance(const Transform3D& p_transform) {
    InstanceEntry e = {};
    fill_entry_from_transform(p_transform, e.m, e.max_scale);
    _instances.push_back(e);
    _dirty_spatial = true;
    _force_update = true;
}

void GraniteClusterBatch3D::set_instances(const TypedArray<Transform3D>& p_transforms) {
    _instances.clear();
    _instances.resize(static_cast<size_t>(p_transforms.size()));
    for (int64_t i = 0; i < p_transforms.size(); ++i) {
        fill_entry_from_transform(p_transforms[i], _instances[static_cast<size_t>(i)].m, _instances[static_cast<size_t>(i)].max_scale);
    }
    _dirty_spatial = true;
    _force_update = true;
    if (_instances.empty()) {
        _zero_visible_instances();
    } else if (is_inside_tree() && _granite_mesh.is_valid()) {
        if (_dirty_tiers) _rebuild_tiers();
        else _rebuild_spatial_index();
    }
}

void GraniteClusterBatch3D::set_instances_packed(const PackedFloat32Array& p_transforms_12f) {
    const int64_t count = p_transforms_12f.size() / 12;
    _instances.clear();
    _instances.resize(static_cast<size_t>(count));
    const float* src = p_transforms_12f.ptr();
    for (int64_t i = 0; i < count; ++i) {
        auto& e = _instances[static_cast<size_t>(i)];
        std::memcpy(e.m, src + i * 12, 12 * sizeof(float));
        const float sx = std::sqrt(e.m[0] * e.m[0] + e.m[4] * e.m[4] + e.m[8] * e.m[8]);
        const float sy = std::sqrt(e.m[1] * e.m[1] + e.m[5] * e.m[5] + e.m[9] * e.m[9]);
        const float sz = std::sqrt(e.m[2] * e.m[2] + e.m[6] * e.m[6] + e.m[10] * e.m[10]);
        e.max_scale = std::max({sx, sy, sz, 1e-4f});
    }
    _dirty_spatial = true;
    _force_update = true;
    if (_instances.empty()) {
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
    _instances.clear();
    _instances.resize(total);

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

            auto& e = _instances[idx++];
            e.m[0] = cy;   e.m[1] = 0.0f; e.m[2]  = sy;   e.m[3]  = wx;
            e.m[4] = 0.0f; e.m[5] = s;    e.m[6]  = 0.0f; e.m[7]  = wy;
            e.m[8] = -sy;  e.m[9] = 0.0f; e.m[10] = cy;   e.m[11] = wz;
            e.max_scale = s;
        }
    }

    _dirty_spatial = true;
    _force_update = true;
    if (is_inside_tree() && _granite_mesh.is_valid()) {
        if (_dirty_tiers) _rebuild_tiers();
        else _rebuild_spatial_index();
    }
}

void GraniteClusterBatch3D::set_pixel_error_threshold(float p_px) {
    _pixel_error_threshold = std::clamp(p_px, 0.1f, 64.0f);
    _force_update = true;
}

void GraniteClusterBatch3D::set_target_triangle_budget(int64_t p_budget) {
    _target_triangle_budget = std::max<int64_t>(0, p_budget);
    if (_target_triangle_budget == 0) {
        _dynamic_error_scale = 1.0f;
    }
    _force_update = true;
}

void GraniteClusterBatch3D::set_max_draw_distance(float p_dist) {
    _max_draw_distance = std::max(p_dist, 10.0f);
    _force_update = true;
}

void GraniteClusterBatch3D::set_shadow_distance(float p_dist) {
    _shadow_distance = std::max(p_dist, 0.0f);
    if (_shadow_tier.mmi) {
        _shadow_tier.mmi->set_cast_shadows_setting(_cast_shadows && _shadow_distance > 0.0f
            ? GeometryInstance3D::SHADOW_CASTING_SETTING_SHADOWS_ONLY
            : GeometryInstance3D::SHADOW_CASTING_SETTING_OFF);
    }
    _force_update = true;
}

void GraniteClusterBatch3D::set_shadow_lod_tier(int32_t p_tier) {
    const int32_t clamped = std::clamp(p_tier, 0, kTierCount - 1);
    if (_shadow_lod_tier == clamped) return;
    _shadow_lod_tier = clamped;
    if (_tiers[_shadow_lod_tier].mesh.is_valid()) {
        _shadow_tier.mesh = _tiers[_shadow_lod_tier].mesh;
        _shadow_tier.triangle_count = _tiers[_shadow_lod_tier].triangle_count;
        if (_shadow_tier.mm.is_valid()) {
            _shadow_tier.mm->set_mesh(_shadow_tier.mesh);
        }
    }
    _force_update = true;
}

void GraniteClusterBatch3D::set_extra_cull_margin(float p_margin) {
    _extra_cull_margin = std::max(p_margin, 0.0f);
    for (int t = 0; t < kTierCount; ++t) {
        if (_tiers[t].mmi) _tiers[t].mmi->set_extra_cull_margin(_extra_cull_margin);
    }
    if (_shadow_tier.mmi) _shadow_tier.mmi->set_extra_cull_margin(_extra_cull_margin);
}

void GraniteClusterBatch3D::set_frustum_culling(bool p_enabled) {
    _frustum_culling = p_enabled;
    _force_update = true;
}

void GraniteClusterBatch3D::set_cast_shadows(bool p_enabled) {
    _cast_shadows = p_enabled;
    if (_shadow_tier.mmi) {
        _shadow_tier.mmi->set_cast_shadows_setting(_cast_shadows && _shadow_distance > 0.0f
            ? GeometryInstance3D::SHADOW_CASTING_SETTING_SHADOWS_ONLY
            : GeometryInstance3D::SHADOW_CASTING_SETTING_OFF);
    }
    _force_update = true;
}

void GraniteClusterBatch3D::set_debug_cluster_colors(bool p_enabled) {
    if (_debug_cluster_colors == p_enabled) return;
    _debug_cluster_colors = p_enabled;
    _dirty_tiers = true;
    _force_update = true;
    if (is_inside_tree()) {
        _rebuild_tiers();
    }
}

void GraniteClusterBatch3D::set_freeze_lod(bool p_frozen) { _freeze_lod = p_frozen; }

Dictionary GraniteClusterBatch3D::get_live_stats() const {
    Dictionary d;
    d["total_instances"] = static_cast<int64_t>(_instances.size());
    d["visible_instances"] = _visible_instances;
    d["shadow_instances"] = _shadow_instances;
    d["culled_instances"] = _culled_instances;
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
