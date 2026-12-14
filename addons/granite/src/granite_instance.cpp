#include "granite_instance.h"
#include "granite_hiz_provider.h"

#include <godot_cpp/classes/editor_interface.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/project_settings.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/sub_viewport.hpp>
#include <godot_cpp/classes/viewport.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/array.hpp>
#include <godot_cpp/variant/callable.hpp>
#include <godot_cpp/variant/color.hpp>
#include <godot_cpp/variant/packed_color_array.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector2_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/plane.hpp>
#include <godot_cpp/variant/projection.hpp>
#include <godot_cpp/variant/typed_array.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace godot {

void GraniteMeshInstance3D::_bind_methods() {
    ClassDB::bind_method(D_METHOD("set_granite_mesh", "mesh"), &GraniteMeshInstance3D::set_granite_mesh);
    ClassDB::bind_method(D_METHOD("get_granite_mesh"), &GraniteMeshInstance3D::get_granite_mesh);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "granite_mesh", PROPERTY_HINT_RESOURCE_TYPE, "GraniteMesh"), "set_granite_mesh", "get_granite_mesh");

    ClassDB::bind_method(D_METHOD("set_page_streamer", "streamer"), &GraniteMeshInstance3D::set_page_streamer);
    ClassDB::bind_method(D_METHOD("get_page_streamer"), &GraniteMeshInstance3D::get_page_streamer);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "page_streamer", PROPERTY_HINT_NONE, "", PROPERTY_USAGE_NONE), "set_page_streamer", "get_page_streamer");

    ClassDB::bind_method(D_METHOD("set_material_override", "material"), &GraniteMeshInstance3D::set_material_override);
    ClassDB::bind_method(D_METHOD("get_material_override"), &GraniteMeshInstance3D::get_material_override);
    ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "material_override", PROPERTY_HINT_RESOURCE_TYPE, "Material"), "set_material_override", "get_material_override");

    ClassDB::bind_method(D_METHOD("set_pixel_error_threshold", "pixels"), &GraniteMeshInstance3D::set_pixel_error_threshold);
    ClassDB::bind_method(D_METHOD("get_pixel_error_threshold"), &GraniteMeshInstance3D::get_pixel_error_threshold);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "pixel_error_threshold", PROPERTY_HINT_RANGE, "0.25,16.0,0.05"), "set_pixel_error_threshold", "get_pixel_error_threshold");

    ClassDB::bind_method(D_METHOD("set_frustum_culling", "enabled"), &GraniteMeshInstance3D::set_frustum_culling);
    ClassDB::bind_method(D_METHOD("get_frustum_culling"), &GraniteMeshInstance3D::get_frustum_culling);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "frustum_culling"), "set_frustum_culling", "get_frustum_culling");

    ClassDB::bind_method(D_METHOD("set_backface_cone_culling", "enabled"), &GraniteMeshInstance3D::set_backface_cone_culling);
    ClassDB::bind_method(D_METHOD("get_backface_cone_culling"), &GraniteMeshInstance3D::get_backface_cone_culling);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "backface_cone_culling"), "set_backface_cone_culling", "get_backface_cone_culling");

    ClassDB::bind_method(D_METHOD("set_hiz_occlusion_culling", "enabled"), &GraniteMeshInstance3D::set_hiz_occlusion_culling);
    ClassDB::bind_method(D_METHOD("get_hiz_occlusion_culling"), &GraniteMeshInstance3D::get_hiz_occlusion_culling);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "hiz_occlusion_culling"), "set_hiz_occlusion_culling", "get_hiz_occlusion_culling");

    ClassDB::bind_method(D_METHOD("set_freeze_lod", "frozen"), &GraniteMeshInstance3D::set_freeze_lod);
    ClassDB::bind_method(D_METHOD("get_freeze_lod"), &GraniteMeshInstance3D::get_freeze_lod);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "freeze_lod"), "set_freeze_lod", "get_freeze_lod");

    BIND_ENUM_CONSTANT(DEBUG_OFF);
    BIND_ENUM_CONSTANT(DEBUG_CLUSTERS);
    BIND_ENUM_CONSTANT(DEBUG_LOD_LEVEL);
    BIND_ENUM_CONSTANT(DEBUG_ERROR_HEATMAP);

    ClassDB::bind_method(D_METHOD("set_debug_mode", "mode"), &GraniteMeshInstance3D::set_debug_mode);
    ClassDB::bind_method(D_METHOD("get_debug_mode"), &GraniteMeshInstance3D::get_debug_mode);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "debug_mode", PROPERTY_HINT_ENUM, "Off,Cluster Colors,LOD Level Heatmap,Error Heatmap"), "set_debug_mode", "get_debug_mode");

    ClassDB::bind_method(D_METHOD("set_debug_cluster_colors", "enabled"), &GraniteMeshInstance3D::set_debug_cluster_colors);
    ClassDB::bind_method(D_METHOD("get_debug_cluster_colors"), &GraniteMeshInstance3D::get_debug_cluster_colors);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "debug_cluster_colors"), "set_debug_cluster_colors", "get_debug_cluster_colors");

    ClassDB::bind_method(D_METHOD("set_cast_shadows", "enabled"), &GraniteMeshInstance3D::set_cast_shadows);
    ClassDB::bind_method(D_METHOD("get_cast_shadows"), &GraniteMeshInstance3D::get_cast_shadows);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "cast_shadows"), "set_cast_shadows", "get_cast_shadows");

    ClassDB::bind_method(D_METHOD("set_extra_cull_margin", "margin"), &GraniteMeshInstance3D::set_extra_cull_margin);
    ClassDB::bind_method(D_METHOD("get_extra_cull_margin"), &GraniteMeshInstance3D::get_extra_cull_margin);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "extra_cull_margin", PROPERTY_HINT_RANGE, "0.0,16384.0,1.0"), "set_extra_cull_margin", "get_extra_cull_margin");

    ClassDB::bind_method(D_METHOD("update_for_camera", "camera"), &GraniteMeshInstance3D::update_for_camera);
    ClassDB::bind_method(D_METHOD("get_active_cluster_count"), &GraniteMeshInstance3D::get_active_cluster_count);
    ClassDB::bind_method(D_METHOD("get_active_triangle_count"), &GraniteMeshInstance3D::get_active_triangle_count);
    ClassDB::bind_method(D_METHOD("get_total_triangle_count"), &GraniteMeshInstance3D::get_total_triangle_count);
    ClassDB::bind_method(D_METHOD("get_frustum_culled_count"), &GraniteMeshInstance3D::get_frustum_culled_count);
    ClassDB::bind_method(D_METHOD("get_cone_culled_count"), &GraniteMeshInstance3D::get_cone_culled_count);
    ClassDB::bind_method(D_METHOD("get_last_eval_us"), &GraniteMeshInstance3D::get_last_eval_us);
    ClassDB::bind_method(D_METHOD("get_gpu_upload_count"), &GraniteMeshInstance3D::get_gpu_upload_count);
    ClassDB::bind_method(D_METHOD("get_slack_skip_count"), &GraniteMeshInstance3D::get_slack_skip_count);
    ClassDB::bind_method(D_METHOD("get_decision_slack"), &GraniteMeshInstance3D::get_decision_slack);
    ClassDB::bind_method(D_METHOD("get_live_stats"), &GraniteMeshInstance3D::get_live_stats);
    ClassDB::bind_method(D_METHOD("_on_mesh_changed"), &GraniteMeshInstance3D::_on_mesh_changed);
    ClassDB::bind_method(D_METHOD("_on_materials_changed"), &GraniteMeshInstance3D::_on_materials_changed);
    ClassDB::bind_method(D_METHOD("_on_project_settings_changed"), &GraniteMeshInstance3D::_on_project_settings_changed);
}

GraniteMeshInstance3D::~GraniteMeshInstance3D() {
    _unregister_from_streamer();
    if (_settings_connected) {
        if (ProjectSettings* ps = ProjectSettings::get_singleton()) {
            if (ps->is_connected("settings_changed", Callable(this, "_on_project_settings_changed"))) {
                ps->disconnect("settings_changed", Callable(this, "_on_project_settings_changed"));
            }
        }
        _settings_connected = false;
    }
}

void GraniteMeshInstance3D::_register_with_streamer() {
    if (_streamer_mesh_id > 0) return;
    if (_page_streamer.is_valid() && _granite_mesh.is_valid() && !_granite_mesh->get_source_file_path().is_empty()) {
        _streamer_mesh_id = _page_streamer->register_mesh(_granite_mesh);
    }
}

void GraniteMeshInstance3D::_unregister_from_streamer() {
    if (_page_streamer.is_valid() && _streamer_mesh_id > 0) {
        _page_streamer->unregister_mesh(_streamer_mesh_id);
    }
    _streamer_mesh_id = 0;
}

void GraniteMeshInstance3D::_refresh_global_error_scale() {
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

void GraniteMeshInstance3D::_on_project_settings_changed() {
    const float prev = _cached_global_error_scale;
    _refresh_global_error_scale();
    if (std::abs(prev - _cached_global_error_scale) > 1e-6f) {
        _force_cut = true;
    }
}

void GraniteMeshInstance3D::_notification(int p_what) {
    switch (p_what) {
        case NOTIFICATION_ENTER_TREE: {
            _register_with_streamer();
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
            _ensure_visual();
            if (_dirty_mesh || (_granite_mesh.is_valid() && _runtime_mesh.is_null())) {
                _rebuild_runtime_mesh();
            }
            set_process(true);
            break;
        }
        case NOTIFICATION_EXIT_TREE: {
            _unregister_from_streamer();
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
        case NOTIFICATION_PREDELETE: {
            _unregister_from_streamer();
            break;
        }
        case NOTIFICATION_PROCESS: {
            if (!is_visible_in_tree()) {
                break;
            }
            if (_dirty_mesh) {
                _rebuild_runtime_mesh();
            }
            if (_page_streamer.is_valid() && _streamer_mesh_id > 0) {
                _page_streamer->poll_completed(4);
            }
            // Observe per-mesh residency generation so sibling instances & LRU evictions wake us immediately!
            if (_granite_mesh.is_valid()) {
                const uint64_t rgen = _granite_mesh->get_residency_generation();
                if (rgen != _last_residency_gen) {
                    _last_residency_gen = rgen;
                    _force_cut = true;
                    // Refresh shadow proxy once streaming reaches full residency (or every 8 page updates)
                    if (_shadow_visual && _shadow_visual->is_visible() &&
                        (_granite_mesh->is_fully_resident() || (rgen >= _shadow_residency_gen + 8ULL))) {
                        _shadow_mesh.unref();
                        _update_shadow_setup();
                    }
                }
            }
            if (!_freeze_lod && _granite_mesh.is_valid() && _runtime_mesh.is_valid()) {
                const bool in_editor = Engine::get_singleton() && Engine::get_singleton()->is_editor_hint();
                if (in_editor) {
                    _editor_accum += get_process_delta_time();
                    if (!_force_cut && _editor_accum < (1.0 / 15.0)) {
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
                        // Disable camera-specific frustum/cone culling in editor so multi-view orbiting never clips!
                        _update_cut_for_camera(ed_cam, true);
                    }
                    break;
                }

                if (Viewport* vp = get_viewport()) {
                    if (Camera3D* cam = vp->get_camera_3d()) {
                        _update_cut_for_camera(cam, false);
                    }
                }
            }
            break;
        }
        default:
            break;
    }
}

void GraniteMeshInstance3D::_ensure_visual() {
    if (!_visual) {
        _visual = memnew(MeshInstance3D);
        _visual->set_name("_GraniteVisual");
        _visual->set_physics_interpolation_mode(Node::PHYSICS_INTERPOLATION_MODE_OFF);
        _visual->set_extra_cull_margin(_extra_cull_margin);
        if (_material_override.is_valid()) {
            _visual->set_material_override(_material_override);
        }
        add_child(_visual, false, Node::INTERNAL_MODE_BACK);
    }
    _update_shadow_setup();
}

void GraniteMeshInstance3D::_update_shadow_setup() {
    if (!_visual) return;

    // When cast_shadows is ON and camera-specific culling (frustum or backface cone) is active,
    // use a lightweight unculled SHADOWS_ONLY proxy mesh from the DAG so buildings behind/beside
    // the camera and backlit walls ALWAYS cast complete, hole-free shadows!
    const bool need_shadow_proxy = _cast_shadows && (_frustum_culling || _backface_cone_culling || _hiz_occlusion_culling) && _granite_mesh.is_valid();
    if (need_shadow_proxy) {
        _visual->set_cast_shadows_setting(GeometryInstance3D::SHADOW_CASTING_SETTING_OFF);
        if (!_shadow_visual) {
            _shadow_visual = memnew(MeshInstance3D);
            _shadow_visual->set_name("_GraniteShadowProxy");
            _shadow_visual->set_physics_interpolation_mode(Node::PHYSICS_INTERPOLATION_MODE_OFF);
            _shadow_visual->set_cast_shadows_setting(GeometryInstance3D::SHADOW_CASTING_SETTING_SHADOWS_ONLY);
            _shadow_visual->set_extra_cull_margin(_extra_cull_margin);
            add_child(_shadow_visual, false, Node::INTERNAL_MODE_BACK);
        }
        const bool use_merged_shadow = _granite_mesh->can_use_merged_opaque_shadow(_material_override);
        if (_shadow_mesh.is_null() && !_granite_mesh->get_surfaces_native().empty()) {
            // Single hero landmarks cast 1-draw-call merged LOD0 shadows so fine belfry louvres & recesses never leak light!
            const float shadow_err = 0.0f;
            _shadow_mesh = use_merged_shadow
                ? _granite_mesh->build_merged_shadow_mesh_ex(shadow_err, nullptr)
                : _granite_mesh->build_lod_tier_mesh(shadow_err, false);
            _shadow_residency_gen = _granite_mesh->get_residency_generation();
        }
        _shadow_visual->set_mesh(_shadow_mesh);
        _shadow_visual->set_material_override(use_merged_shadow ? Ref<Material>() : _material_override);
        _shadow_visual->set_visible(true);
    } else {
        _visual->set_cast_shadows_setting(_cast_shadows
            ? GeometryInstance3D::SHADOW_CASTING_SETTING_ON
            : GeometryInstance3D::SHADOW_CASTING_SETTING_OFF);
        if (_shadow_visual) {
            _shadow_visual->set_visible(false);
        }
    }
}

void GraniteMeshInstance3D::_on_mesh_changed() {
    _dirty_mesh = true;
    _force_cut = true;
    _force_full_upload = true;
    _shadow_mesh.unref();
    if (is_inside_tree()) {
        _register_with_streamer();
    }
}

void GraniteMeshInstance3D::_on_materials_changed() {
    if (_granite_mesh.is_null()) return;
    if (_runtime_mesh.is_valid()) {
        const int32_t sc = _runtime_mesh->get_surface_count();
        for (int32_t si = 0; si < sc; ++si) {
            Ref<Material> mat = _granite_mesh->get_surface_material(si);
            _runtime_mesh->surface_set_material(si, mat);
        }
    }
    if (_shadow_mesh.is_valid()) {
        _shadow_mesh.unref();
        _update_shadow_setup();
    }
}

void GraniteMeshInstance3D::_rebuild_runtime_mesh() {
    _dirty_mesh = false;
    _force_cut = true;
    _force_full_upload = true;
    _surfaces.clear();
    _shadow_mesh.unref();
    _active_clusters = 0;
    _active_triangles = 0;
    _total_triangles = 0;

    _ensure_visual();

    if (_granite_mesh.is_null() || _granite_mesh->get_surfaces_native().empty()) {
        _runtime_mesh.unref();
        if (_visual) _visual->set_mesh(Ref<Mesh>());
        if (_shadow_visual) _shadow_visual->set_mesh(Ref<Mesh>());
        return;
    }

    _runtime_mesh.instantiate();
    const auto& native_surfaces = _granite_mesh->get_surfaces_native();
    _surfaces.resize(native_surfaces.size());
    _last_residency_gen = _granite_mesh->get_residency_generation();

    RenderingServer* rs = RenderingServer::get_singleton();

    for (size_t si = 0; si < native_surfaces.size(); ++si) {
        const auto& dag = native_surfaces[si];
        auto& rt = _surfaces[si];
        _total_triangles += static_cast<int32_t>(dag.original_triangle_count);

        Array arrays;
        arrays.resize(Mesh::ARRAY_MAX);

        PackedVector3Array verts;
        verts.resize(static_cast<int64_t>(dag.vertex_count));
        Vector3* vdst = verts.ptrw();
        for (uint32_t i = 0; i < dag.vertex_count; ++i) {
            vdst[i] = Vector3(dag.positions[i * 3 + 0], dag.positions[i * 3 + 1], dag.positions[i * 3 + 2]);
        }
        arrays[Mesh::ARRAY_VERTEX] = verts;

        if (!dag.normals.empty()) {
            PackedVector3Array norms;
            norms.resize(static_cast<int64_t>(dag.vertex_count));
            Vector3* ndst = norms.ptrw();
            for (uint32_t i = 0; i < dag.vertex_count; ++i) {
                ndst[i] = Vector3(dag.normals[i * 3 + 0], dag.normals[i * 3 + 1], dag.normals[i * 3 + 2]);
            }
            arrays[Mesh::ARRAY_NORMAL] = norms;
        }

        if (!dag.tangents.empty()) {
            PackedFloat32Array tangs;
            tangs.resize(static_cast<int64_t>(dag.tangents.size()));
            std::memcpy(tangs.ptrw(), dag.tangents.data(), dag.tangents.size() * sizeof(float));
            arrays[Mesh::ARRAY_TANGENT] = tangs;
        }

        if (!dag.uvs.empty()) {
            PackedVector2Array uvs;
            uvs.resize(static_cast<int64_t>(dag.vertex_count));
            Vector2* uvdst = uvs.ptrw();
            for (uint32_t i = 0; i < dag.vertex_count; ++i) {
                uvdst[i] = Vector2(dag.uvs[i * 2 + 0], dag.uvs[i * 2 + 1]);
            }
            arrays[Mesh::ARRAY_TEX_UV] = uvs;
        }

        if (!dag.uv2s.empty()) {
            PackedVector2Array uv2s;
            uv2s.resize(static_cast<int64_t>(dag.vertex_count));
            Vector2* uv2dst = uv2s.ptrw();
            for (uint32_t i = 0; i < dag.vertex_count; ++i) {
                uv2dst[i] = Vector2(dag.uv2s[i * 2 + 0], dag.uv2s[i * 2 + 1]);
            }
            arrays[Mesh::ARRAY_TEX_UV2] = uv2s;
        }

        if (!dag.colors.empty()) {
            PackedColorArray cols;
            cols.resize(static_cast<int64_t>(dag.vertex_count));
            Color* cdst = cols.ptrw();
            for (uint32_t i = 0; i < dag.vertex_count; ++i) {
                cdst[i] = Color(dag.colors[i * 4 + 0], dag.colors[i * 4 + 1], dag.colors[i * 4 + 2], dag.colors[i * 4 + 3]);
            }
            arrays[Mesh::ARRAY_COLOR] = cols;
        }

        uint64_t custom_flags = 0;
        static constexpr Mesh::ArrayType kCustomTypes[4] = {
            Mesh::ARRAY_CUSTOM0, Mesh::ARRAY_CUSTOM1, Mesh::ARRAY_CUSTOM2, Mesh::ARRAY_CUSTOM3
        };
        static constexpr uint64_t kCustomRgbaFloatFlags[4] = {
            static_cast<uint64_t>(Mesh::ARRAY_CUSTOM_RGBA_FLOAT) << Mesh::ARRAY_FORMAT_CUSTOM0_SHIFT,
            static_cast<uint64_t>(Mesh::ARRAY_CUSTOM_RGBA_FLOAT) << Mesh::ARRAY_FORMAT_CUSTOM1_SHIFT,
            static_cast<uint64_t>(Mesh::ARRAY_CUSTOM_RGBA_FLOAT) << Mesh::ARRAY_FORMAT_CUSTOM2_SHIFT,
            static_cast<uint64_t>(Mesh::ARRAY_CUSTOM_RGBA_FLOAT) << Mesh::ARRAY_FORMAT_CUSTOM3_SHIFT
        };
        for (int ch = 0; ch < 4; ++ch) {
            if (!dag.custom[ch].empty()) {
                PackedFloat32Array carr;
                carr.resize(static_cast<int64_t>(dag.custom[ch].size()));
                std::memcpy(carr.ptrw(), dag.custom[ch].data(), dag.custom[ch].size() * sizeof(float));
                arrays[kCustomTypes[ch]] = carr;
                custom_flags |= kCustomRgbaFloatFlags[ch];
            }
        }

        const uint32_t cap = ((std::max(dag.max_cut_indices, 3u) + 2u) / 3u) * 3u;
        PackedInt32Array init_indices;
        init_indices.resize(static_cast<int64_t>(cap));
        int32_t* idst = init_indices.ptrw();
        std::memset(idst, 0, static_cast<size_t>(cap) * sizeof(int32_t));

        uint32_t init_written = 0;
        for (const auto& c : dag.clusters) {
            if (dag.groups[c.group_id].error >= 1e30f) {
                const uint32_t* src = granite::get_cluster_indices(dag, c);
                if (src && init_written + c.index_count <= cap) {
                    for (uint32_t k = 0; k < c.index_count; ++k) {
                        idst[init_written + k] = static_cast<int32_t>(src[k]);
                    }
                    init_written += c.index_count;
                }
            }
        }
        arrays[Mesh::ARRAY_INDEX] = init_indices;

        _runtime_mesh->add_surface_from_arrays(
            Mesh::PRIMITIVE_TRIANGLES,
            arrays,
            TypedArray<Array>(),
            Dictionary(),
            static_cast<BitField<Mesh::ArrayFormat>>(custom_flags)
        );

        Ref<Material> mat = _granite_mesh->get_surface_material(static_cast<int32_t>(si));
        if (mat.is_valid()) {
            _runtime_mesh->surface_set_material(static_cast<int32_t>(si), mat);
        }

        // Pure-CPU exact index stride query (ZERO GPU readbacks!)
        rt.capacity_indices = cap;
        rt.prev_active_indices = init_written;
        rt.index_stride = (dag.vertex_count <= 65536u) ? 2 : 4;
        if (rs) {
            const BitField<RenderingServer::ArrayFormat> rs_fmt =
                static_cast<BitField<RenderingServer::ArrayFormat>>(static_cast<int64_t>(_runtime_mesh->surface_get_format(static_cast<int32_t>(si))));
            const uint32_t stride = rs->mesh_surface_get_format_index_stride(rs_fmt, static_cast<int32_t>(dag.vertex_count));
            if (stride == 2 || stride == 4) {
                rt.index_stride = static_cast<int32_t>(stride);
            }
        }
        rt.upload_buf.resize(0);
    }

    _runtime_mesh->set_custom_aabb(_granite_mesh->get_aabb());
    _update_shadow_setup();
    if (_visual) {
        if (_debug_mode != DEBUG_OFF) {
            _rebuild_debug_mesh();
        } else {
            _visual->set_mesh(_runtime_mesh);
            _visual->set_material_override(_material_override);
        }
    }
}

void GraniteMeshInstance3D::_upload_cached_cuts_to_gpu() {
    if (_granite_mesh.is_null() || _runtime_mesh.is_null()) return;
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs) return;
    const auto& native_surfaces = _granite_mesh->get_surfaces_native();
    const RID mesh_rid = _runtime_mesh->get_rid();

    for (size_t si = 0; si < native_surfaces.size() && si < _surfaces.size(); ++si) {
        const auto& dag = native_surfaces[si];
        auto& rt = _surfaces[si];
        if (rt.cut.active_clusters.empty() && rt.prev_active_indices == 0) continue;

        const uint32_t active_idx = std::min(rt.cut.active_triangles * 3u, rt.capacity_indices);
        const uint32_t dirty_idx = rt.capacity_indices;
        if (dirty_idx == 0) continue;

        const int64_t dirty_bytes = static_cast<int64_t>(dirty_idx) * rt.index_stride;
        rt.upload_buf.resize(dirty_bytes);
        uint8_t* dst_raw = rt.upload_buf.ptrw();

        if (rt.index_stride == 2) {
            auto* dst16 = reinterpret_cast<uint16_t*>(dst_raw);
            uint32_t w = 0;
            for (uint32_t ci : rt.cut.active_clusters) {
                const auto& c = dag.clusters[ci];
                if (w + c.index_count > rt.capacity_indices) break;
                const uint32_t* src = granite::get_cluster_indices(dag, c);
                if (!src) continue;
                for (uint32_t k = 0; k < c.index_count; ++k) {
                    dst16[w + k] = static_cast<uint16_t>(src[k]);
                }
                w += c.index_count;
            }
            if (w < dirty_idx) {
                std::memset(dst16 + w, 0, static_cast<size_t>(dirty_idx - w) * sizeof(uint16_t));
            }
        } else {
            auto* dst32 = reinterpret_cast<uint32_t*>(dst_raw);
            const uint32_t w = granite::pack_cut_indices_raw(dag, rt.cut, dst32, rt.capacity_indices);
            if (w < dirty_idx) {
                std::memset(dst32 + w, 0, static_cast<size_t>(dirty_idx - w) * sizeof(uint32_t));
            }
        }

        rs->mesh_surface_update_index_region(mesh_rid, static_cast<int32_t>(si), 0, rt.upload_buf);
        rt.prev_active_indices = active_idx;
        _gpu_uploads++;
    }
}

void GraniteMeshInstance3D::_rebuild_debug_mesh() {
    if (_dirty_mesh) {
        _rebuild_runtime_mesh();
        return;
    }
    if (!_visual || _granite_mesh.is_null()) return;
    if (_debug_material.is_null()) {
        _debug_material.instantiate();
        _debug_material->set_flag(BaseMaterial3D::FLAG_ALBEDO_FROM_VERTEX_COLOR, true);
        _debug_material->set_roughness(0.75f);
    }
    _debug_mesh.instantiate();
    const auto& native_surfaces = _granite_mesh->get_surfaces_native();
    int32_t out_surf = 0;

    for (size_t si = 0; si < native_surfaces.size() && si < _surfaces.size(); ++si) {
        const auto& dag = native_surfaces[si];
        const auto& cut = _surfaces[si].cut;
        if (cut.active_triangles == 0) continue;

        const int64_t icount = static_cast<int64_t>(cut.active_triangles) * 3;
        PackedVector3Array verts;
        PackedVector3Array norms;
        PackedColorArray cols;
        verts.resize(icount);
        if (!dag.normals.empty()) norms.resize(icount);
        cols.resize(icount);

        Vector3* vdst = verts.ptrw();
        Vector3* ndst = !dag.normals.empty() ? norms.ptrw() : nullptr;
        Color* cdst = cols.ptrw();

        int64_t w = 0;
        for (uint32_t ci : cut.active_clusters) {
            if (ci >= dag.clusters.size()) continue;
            const auto& c = dag.clusters[ci];
            const uint32_t* src = granite::get_cluster_indices(dag, c);
            if (!src) continue;
            const int32_t depth = dag.groups[c.group_id].depth;
            float rgb[3] = {1.0f, 1.0f, 1.0f};
            if (_debug_mode == DEBUG_LOD_LEVEL) {
                granite::lod_level_heatmap_color(depth, dag.level_count, rgb);
            } else if (_debug_mode == DEBUG_ERROR_HEATMAP) {
                float ratio = 0.0f;
                if (c.refined_group >= 0 && _last_cut_params.error_threshold > 1e-7f) {
                    const auto& rg = dag.groups[static_cast<uint32_t>(c.refined_group)];
                    const float proj_err = granite::project_error(rg.center_x, rg.center_y, rg.center_z, rg.radius, rg.error, _last_cut_params);
                    ratio = proj_err / _last_cut_params.error_threshold;
                }
                granite::error_heatmap_color(ratio, rgb);
            } else {
                granite::cluster_debug_color(ci, depth, rgb);
            }
            const Color col(rgb[0], rgb[1], rgb[2], 1.0f);
            for (uint32_t k = 0; k < c.index_count; ++k) {
                const uint32_t vi = src[k];
                vdst[w] = Vector3(dag.positions[vi * 3], dag.positions[vi * 3 + 1], dag.positions[vi * 3 + 2]);
                if (ndst) {
                    ndst[w] = Vector3(dag.normals[vi * 3], dag.normals[vi * 3 + 1], dag.normals[vi * 3 + 2]);
                }
                cdst[w] = col;
                w++;
            }
        }

        if (w == 0) continue;
        if (w != icount) {
            verts.resize(w);
            if (ndst) norms.resize(w);
            cols.resize(w);
        }

        Array arrays;
        arrays.resize(Mesh::ARRAY_MAX);
        arrays[Mesh::ARRAY_VERTEX] = verts;
        if (ndst) arrays[Mesh::ARRAY_NORMAL] = norms;
        arrays[Mesh::ARRAY_COLOR] = cols;
        _debug_mesh->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
        _debug_mesh->surface_set_material(out_surf++, _debug_material);
    }

    _debug_mesh->set_custom_aabb(_granite_mesh->get_aabb());
    _visual->set_mesh(_debug_mesh);
    _visual->set_material_override(Ref<Material>());
}

void GraniteMeshInstance3D::_update_cut_for_camera(Camera3D* p_cam, bool p_editor_override_cull) {
    if (!p_cam || _granite_mesh.is_null() || _runtime_mesh.is_null()) return;
    const auto& native_surfaces = _granite_mesh->get_surfaces_native();
    if (native_surfaces.size() != _surfaces.size()) return;

    const auto t0 = std::chrono::high_resolution_clock::now();

    const Transform3D world_xf = is_inside_tree() ? get_global_transform() : get_transform();
    if (std::abs(world_xf.basis.determinant()) < 1e-8f) {
        return;
    }
    const Transform3D inv_xf = world_xf.affine_inverse();
    Transform3D cam_xf = p_cam->is_inside_tree() ? p_cam->get_global_transform() : p_cam->get_transform();
    const float hoff = p_cam->get_h_offset();
    const float voff = p_cam->get_v_offset();
    if (hoff != 0.0f || voff != 0.0f) {
        cam_xf.origin += cam_xf.basis.get_column(0) * hoff + cam_xf.basis.get_column(1) * voff;
    }
    const Vector3 cam_world = cam_xf.origin;
    const Vector3 cam_local = inv_xf.xform(cam_world);

    const Vector3 scl = world_xf.basis.get_scale();
    const float max_scale = std::max({std::abs(scl.x), std::abs(scl.y), std::abs(scl.z), 1e-4f});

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
    float proj_y = 0.0f;
    if (p_cam->is_inside_tree()) {
        proj_y = std::abs(p_cam->get_camera_projection().columns[1].y);
    }
    if (proj_y < 1e-4f) {
        const float half_fov_rad = (p_cam->get_fov() * 0.5f) * 0.017453292519943295f;
        proj_y = 1.0f / std::max(std::tan(half_fov_rad), 1e-4f);
    }
    const float ortho_half_height = (is_ortho && p_cam->is_inside_tree() && proj_y > 1e-4f)
        ? std::max((1.0f / proj_y) / max_scale, 1e-4f)
        : std::max((p_cam->get_size() * 0.5f) / max_scale, 1e-4f);
    const float znear_local = std::max(p_cam->get_near() / max_scale, 1e-4f);

    const float eff_thresh = (_pixel_error_threshold * _cached_global_error_scale) / vp_height;
    const bool use_frustum = _frustum_culling && !p_editor_override_cull;
    const bool use_cone = _backface_cone_culling && !p_editor_override_cull && !is_ortho;

    // Local-space camera basis catches BOTH camera rotation AND node rotation!
    const Basis cam_basis = p_cam->is_inside_tree() ? p_cam->get_global_basis() : p_cam->get_basis();
    const Basis local_cam_basis = (inv_xf.basis * cam_basis).orthonormalized();

    // Acquire latest asynchronous hardware Reverse-Z Hi-Z pyramid from GraniteHiZProvider
    std::shared_ptr<const granite::HiZPyramid> hiz_pyr;
    bool hiz_active = false;
    float hiz_cam_delta = 0.0f;
    float hiz_fwd_dot = 0.0f;
    if (_hiz_occlusion_culling && use_frustum && !is_ortho && p_cam->is_inside_tree()) {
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
            hiz_cam_delta = cam_world.distance_to(hiz_cam_pos);
            hiz_fwd_dot = cur_fwd.dot(hiz_cam_fwd);
            const bool aspect_ok = std::abs(vp_aspect - hiz_pyr->aspect) < 0.05f;
            const bool fov_ok = std::abs(proj_y - std::abs(hiz_pyr->p11)) < 0.05f;
            if (frame_ok && aspect_ok && fov_ok && hiz_cam_delta <= 12.0f && hiz_fwd_dot >= 0.5f) {
                hiz_active = true;
            }
        }
    }

    const bool hiz_can_upgrade_pose = hiz_active && !_applied_hiz_for_pose &&
        (hiz_pyr->generation != _last_hiz_gen) && (hiz_cam_delta <= 0.05f) && (hiz_fwd_dot > 0.9995f);
    const bool hiz_dropped = (!hiz_active && _hiz_culled);

    // Camera-movement slack floor: skip DAG traversal in 0.0 us when camera & node stayed inside guaranteed margin!
    if (!_force_cut && !hiz_can_upgrade_pose && !hiz_dropped && _debug_mode != DEBUG_ERROR_HEATMAP &&
        is_ortho == _last_is_ortho &&
        std::abs(proj_y - _last_proj_y) < 1e-5f &&
        std::abs(ortho_half_height - _last_ortho_half_h) < 1e-5f &&
        std::abs(znear_local - _last_znear_local) < 1e-5f &&
        std::abs(vp_aspect - _last_vp_aspect) < 1e-4f &&
        std::abs(eff_thresh - _last_eff_thresh) < 1e-7f) {
        const float moved_local = cam_local.distance_to(_last_cam_local);
        bool rot_ok = true;
        if (use_frustum) {
            const float d0 = local_cam_basis.get_column(2).dot(_last_local_cam_basis.get_column(2));
            const float d1 = local_cam_basis.get_column(1).dot(_last_local_cam_basis.get_column(1));
            rot_ok = (d0 > 0.999999f && d1 > 0.999999f);
        }
        const float cone_cap_local = 0.05f / max_scale;
        const float allowed_move = _hiz_culled
            ? 1e-5f
            : (use_cone ? std::min(_decision_slack * 0.95f, cone_cap_local) : (_decision_slack * 0.95f));
        if (rot_ok && moved_local <= allowed_move) {
            // Still touch active resident pages AND re-submit any deferred page requests while stationary!
            if (_page_streamer.is_valid() && _streamer_mesh_id > 0) {
                for (size_t si = 0; si < _surfaces.size(); ++si) {
                    const uint32_t max_p = _surfaces[si].cut.max_used_page;
                    for (uint32_t pi = 0; pi <= max_p; ++pi) {
                        _page_streamer->touch_page(_streamer_mesh_id, static_cast<int32_t>(si), static_cast<int32_t>(pi));
                    }
                    for (const auto& req : _surfaces[si].cut.requested_pages) {
                        _page_streamer->request_page(_streamer_mesh_id, static_cast<int32_t>(si), static_cast<int32_t>(req.page_index), req.priority);
                    }
                }
            }
            _slack_skips++;
            _last_eval_us = 0.0;
            return;
        }
    }

    // Whole-mesh hardware Hi-Z occlusion early out (VISUAL ONLY — _shadow_visual stays active!)
    if (hiz_active && _visual && (!_cast_shadows || (_shadow_visual && _shadow_visual->is_visible()))) {
        Vector3 lc = _granite_mesh->get_bounding_sphere_center();
        float local_r = _granite_mesh->get_bounding_sphere_radius();
        if (local_r <= 0.0f) {
            const AABB ab = _granite_mesh->get_aabb();
            lc = ab.get_center();
            local_r = ab.size.length() * 0.5f;
        }
        if (local_r > 0.0f) {
            const Vector3 wc = world_xf.xform(lc);
            const float* m = hiz_pyr->view_mat;
            const float cv[3] = {
                m[0] * wc.x + m[4] * wc.y + m[8]  * wc.z + m[12],
                m[1] * wc.x + m[5] * wc.y + m[9]  * wc.z + m[13],
                m[2] * wc.x + m[6] * wc.y + m[10] * wc.z + m[14],
            };
            const float r_pad = _granite_mesh->can_use_merged_opaque_shadow(_material_override) ? 0.0f : 0.6f;
            if (hiz_pyr->is_view_sphere_occluded(cv, local_r * max_scale + r_pad, hiz_cam_delta)) {
                _visual->set_visible(false);
                _hiz_culled = true;
                _last_cam_local = cam_local;
                _last_local_cam_basis = local_cam_basis;
                _last_proj_y = proj_y;
                _last_vp_aspect = vp_aspect;
                _last_is_ortho = is_ortho;
                _last_ortho_half_h = ortho_half_height;
                _last_znear_local = znear_local;
                _last_eff_thresh = eff_thresh;
                _decision_slack = 0.0f;
                _applied_hiz_for_pose = (hiz_cam_delta <= 0.05f) && (hiz_fwd_dot > 0.9995f);
                _last_hiz_gen = hiz_pyr->generation;
                _force_cut = false;
                _active_clusters = 0;
                _active_triangles = 0;
                _frustum_culled = 0;
                _cone_culled = 0;
                const auto t1 = std::chrono::high_resolution_clock::now();
                _last_eval_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                return;
            }
        }
    }
    _hiz_culled = false;

    granite::CameraCutParams params;
    params.cam_x = cam_local.x;
    params.cam_y = cam_local.y;
    params.cam_z = cam_local.z;
    params.proj_y = proj_y;
    params.is_orthogonal = is_ortho;
    params.ortho_half_height = ortho_half_height;
    params.znear_local = znear_local;
    params.error_threshold = eff_thresh;
    params.enable_cone_cull = use_cone;
    params.enable_frustum_cull = false;
    _last_cut_params = params;

    if (use_frustum && p_cam->is_inside_tree()) {
        // Compute live batch-local frustum planes directly from cam_proj * (inv_cam * world_xf)
        // (zero 1-frame Camera3D::get_frustum() lag and zero TypedArray<Plane> allocation!)
        const Projection local_to_clip = p_cam->get_camera_projection() * Projection(cam_xf.affine_inverse() * world_xf);
        auto set_plane = [&](int idx, float a, float b, float c, float d) {
            const float len = std::sqrt(a * a + b * b + c * c);
            if (len > 1e-6f) {
                const float inv = 1.0f / len;
                params.frustum_planes[idx] = {a * inv, b * inv, c * inv, d * inv};
            } else {
                params.frustum_planes[idx] = {0.0f, 0.0f, 0.0f, 1.0f};
            }
        };
        const float r0x = local_to_clip.columns[0].x, r0y = local_to_clip.columns[1].x, r0z = local_to_clip.columns[2].x, r0w = local_to_clip.columns[3].x;
        const float r1x = local_to_clip.columns[0].y, r1y = local_to_clip.columns[1].y, r1z = local_to_clip.columns[2].y, r1w = local_to_clip.columns[3].y;
        const float r2x = local_to_clip.columns[0].z, r2y = local_to_clip.columns[1].z, r2z = local_to_clip.columns[2].z, r2w = local_to_clip.columns[3].z;
        const float r3x = local_to_clip.columns[0].w, r3y = local_to_clip.columns[1].w, r3z = local_to_clip.columns[2].w, r3w = local_to_clip.columns[3].w;
        set_plane(0, r3x + r0x, r3y + r0y, r3z + r0z, r3w + r0w);
        set_plane(1, r3x - r0x, r3y - r0y, r3z - r0z, r3w - r0w);
        set_plane(2, r3x + r1x, r3y + r1y, r3z + r1z, r3w + r1w);
        set_plane(3, r3x - r1x, r3y - r1y, r3z - r1z, r3w - r1w);
        set_plane(4, r3x + r2x, r3y + r2y, r3z + r2z, r3w + r2w);
        set_plane(5, r3x - r2x, r3y - r2y, r3z - r2z, r3w - r2w);
        params.enable_frustum_cull = true;
    }

    RenderingServer* rs = RenderingServer::get_singleton();
    const RID mesh_rid = _runtime_mesh->get_rid();

    int32_t total_active_clusters = 0;
    int32_t total_active_tris = 0;
    int32_t total_frustum_culled = 0;
    int32_t total_cone_culled = 0;
    float min_slack = 1e6f;
    bool any_cut_changed = false;

    for (size_t si = 0; si < native_surfaces.size(); ++si) {
        const auto& dag = native_surfaces[si];
        auto& rt = _surfaces[si];

        granite::evaluate_cut(dag, params, rt.cut);
        total_active_clusters += static_cast<int32_t>(rt.cut.active_clusters.size());
        total_active_tris += static_cast<int32_t>(rt.cut.active_triangles);
        total_frustum_culled += static_cast<int32_t>(rt.cut.frustum_culled_clusters);
        total_cone_culled += static_cast<int32_t>(rt.cut.cone_culled_clusters);
        min_slack = std::min(min_slack, rt.cut.decision_slack);

        // Touch actively used resident pages AND enqueue missing pages on the async worker!
        if (_page_streamer.is_valid() && _streamer_mesh_id > 0) {
            for (uint32_t pi = 0; pi <= rt.cut.max_used_page; ++pi) {
                _page_streamer->touch_page(_streamer_mesh_id, static_cast<int32_t>(si), static_cast<int32_t>(pi));
            }
            for (const auto& req : rt.cut.requested_pages) {
                _page_streamer->request_page(_streamer_mesh_id, static_cast<int32_t>(si), static_cast<int32_t>(req.page_index), req.priority);
            }
        }

        if (!_force_cut && rt.cut.active_clusters == rt.prev_clusters) {
            continue;
        }
        rt.prev_clusters = rt.cut.active_clusters;
        any_cut_changed = true;

        if (_debug_mode != DEBUG_OFF) {
            continue;
        }

        const uint32_t active_idx = std::min(rt.cut.active_triangles * 3u, rt.capacity_indices);
        // Only upload full capacity after a mesh rebuild; residency & camera changes upload strictly the dirty range!
        const uint32_t dirty_idx = _force_full_upload
            ? rt.capacity_indices
            : std::max(active_idx, rt.prev_active_indices);

        if (dirty_idx > 0 && rs) {
            const int64_t dirty_bytes = static_cast<int64_t>(dirty_idx) * rt.index_stride;
            rt.upload_buf.resize(dirty_bytes);
            uint8_t* dst_raw = rt.upload_buf.ptrw();

            if (rt.index_stride == 2) {
                auto* dst16 = reinterpret_cast<uint16_t*>(dst_raw);
                uint32_t w = 0;
                for (uint32_t ci : rt.cut.active_clusters) {
                    const auto& c = dag.clusters[ci];
                    if (w + c.index_count > rt.capacity_indices) break;
                    const uint32_t* src = granite::get_cluster_indices(dag, c);
                    if (!src) continue;
                    for (uint32_t k = 0; k < c.index_count; ++k) {
                        dst16[w + k] = static_cast<uint16_t>(src[k]);
                    }
                    w += c.index_count;
                }
                if (w < dirty_idx) {
                    std::memset(dst16 + w, 0, static_cast<size_t>(dirty_idx - w) * sizeof(uint16_t));
                }
            } else {
                auto* dst32 = reinterpret_cast<uint32_t*>(dst_raw);
                const uint32_t w = granite::pack_cut_indices_raw(dag, rt.cut, dst32, rt.capacity_indices);
                if (w < dirty_idx) {
                    std::memset(dst32 + w, 0, static_cast<size_t>(dirty_idx - w) * sizeof(uint32_t));
                }
            }

            rs->mesh_surface_update_index_region(mesh_rid, static_cast<int32_t>(si), 0, rt.upload_buf);
            _gpu_uploads++;
        }

        rt.prev_active_indices = active_idx;
    }

    if (_debug_mode != DEBUG_OFF && (any_cut_changed || _force_cut || _debug_mode == DEBUG_ERROR_HEATMAP)) {
        _rebuild_debug_mesh();
        _gpu_uploads++;
    }

    if (_visual) {
        const bool can_hide_visual = (total_active_tris == 0) &&
            (!_cast_shadows || (_shadow_visual && _shadow_visual->is_visible()));
        _visual->set_visible(!can_hide_visual);
    }

    _last_cam_local = cam_local;
    _last_local_cam_basis = local_cam_basis;
    _last_proj_y = proj_y;
    _last_vp_aspect = vp_aspect;
    _last_is_ortho = is_ortho;
    _last_ortho_half_h = ortho_half_height;
    _last_znear_local = znear_local;
    _last_eff_thresh = eff_thresh;
    _decision_slack = min_slack;
    _applied_hiz_for_pose = hiz_active && (hiz_cam_delta <= 0.05f) && (hiz_fwd_dot > 0.9995f);
    if (hiz_active) {
        _last_hiz_gen = hiz_pyr->generation;
    }

    _force_cut = false;
    _force_full_upload = false;
    _active_clusters = total_active_clusters;
    _active_triangles = total_active_tris;
    _frustum_culled = total_frustum_culled;
    _cone_culled = total_cone_culled;

    const auto t1 = std::chrono::high_resolution_clock::now();
    _last_eval_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void GraniteMeshInstance3D::update_for_camera(Camera3D* p_camera) {
    if (_dirty_mesh || (_granite_mesh.is_valid() && _runtime_mesh.is_null())) {
        _rebuild_runtime_mesh();
    }
    _force_cut = true;
    _update_cut_for_camera(p_camera, false);
}

void GraniteMeshInstance3D::set_granite_mesh(const Ref<GraniteMesh>& p_mesh) {
    if (_granite_mesh == p_mesh) return;
    _unregister_from_streamer();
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
        if (is_inside_tree()) {
            _register_with_streamer();
        }
    }
    _dirty_mesh = true;
    _force_cut = true;
    // Defer GPU mesh rebuild until inside tree (avoids wasted GPU work during import / headless construction)
    if (is_inside_tree()) {
        _rebuild_runtime_mesh();
    }
}

Ref<GraniteMesh> GraniteMeshInstance3D::get_granite_mesh() const { return _granite_mesh; }

void GraniteMeshInstance3D::set_page_streamer(const Ref<GranitePageStreamer>& p_streamer) {
    if (_page_streamer == p_streamer) return;
    _unregister_from_streamer();
    _page_streamer = p_streamer;
    if (is_inside_tree()) {
        _register_with_streamer();
    }
    _force_cut = true;
}

Ref<GranitePageStreamer> GraniteMeshInstance3D::get_page_streamer() const { return _page_streamer; }

void GraniteMeshInstance3D::set_material_override(const Ref<Material>& p_material) {
    _material_override = p_material;
    if (_visual && _debug_mode == DEBUG_OFF) {
        _visual->set_material_override(_material_override);
    }
    if (_shadow_mesh.is_valid() || _shadow_visual) {
        _shadow_mesh.unref();
        _update_shadow_setup();
    }
}
Ref<Material> GraniteMeshInstance3D::get_material_override() const { return _material_override; }

void GraniteMeshInstance3D::set_pixel_error_threshold(float p_px) {
    _pixel_error_threshold = std::clamp(p_px, 0.1f, 64.0f);
    _force_cut = true;
}
float GraniteMeshInstance3D::get_pixel_error_threshold() const { return _pixel_error_threshold; }

void GraniteMeshInstance3D::set_frustum_culling(bool p_enabled) {
    if (_frustum_culling == p_enabled) return;
    _frustum_culling = p_enabled;
    _force_cut = true;
    _update_shadow_setup();
}
bool GraniteMeshInstance3D::get_frustum_culling() const { return _frustum_culling; }

void GraniteMeshInstance3D::set_backface_cone_culling(bool p_enabled) {
    if (_backface_cone_culling == p_enabled) return;
    _backface_cone_culling = p_enabled;
    _force_cut = true;
    _update_shadow_setup();
}
bool GraniteMeshInstance3D::get_backface_cone_culling() const { return _backface_cone_culling; }

void GraniteMeshInstance3D::set_hiz_occlusion_culling(bool p_enabled) {
    if (_hiz_occlusion_culling == p_enabled) return;
    _hiz_occlusion_culling = p_enabled;
    _force_cut = true;
    _applied_hiz_for_pose = false;
    _update_shadow_setup();
}
bool GraniteMeshInstance3D::get_hiz_occlusion_culling() const { return _hiz_occlusion_culling; }

void GraniteMeshInstance3D::set_freeze_lod(bool p_frozen) { _freeze_lod = p_frozen; }
bool GraniteMeshInstance3D::get_freeze_lod() const { return _freeze_lod; }

void GraniteMeshInstance3D::set_debug_mode(int32_t p_mode) {
    const int32_t clamped = std::clamp(p_mode, static_cast<int32_t>(DEBUG_OFF), static_cast<int32_t>(DEBUG_ERROR_HEATMAP));
    if (_debug_mode == clamped) return;
    _debug_mode = clamped;
    _force_cut = true;
    if (_dirty_mesh && is_inside_tree()) {
        _rebuild_runtime_mesh();
        return;
    }
    if (_visual && _runtime_mesh.is_valid()) {
        if (_debug_mode != DEBUG_OFF) {
            _rebuild_debug_mesh();
        } else {
            // Ensure _runtime_mesh GPU indices reflect the cached cut even if freeze_lod is true!
            if (_freeze_lod) {
                _upload_cached_cuts_to_gpu();
            }
            _visual->set_mesh(_runtime_mesh);
            _visual->set_material_override(_material_override);
        }
    }
}
int32_t GraniteMeshInstance3D::get_debug_mode() const { return _debug_mode; }

void GraniteMeshInstance3D::set_debug_cluster_colors(bool p_enabled) {
    set_debug_mode(p_enabled ? DEBUG_CLUSTERS : DEBUG_OFF);
}
bool GraniteMeshInstance3D::get_debug_cluster_colors() const { return _debug_mode == DEBUG_CLUSTERS; }

void GraniteMeshInstance3D::set_cast_shadows(bool p_enabled) {
    if (_cast_shadows == p_enabled) return;
    _cast_shadows = p_enabled;
    _update_shadow_setup();
}
bool GraniteMeshInstance3D::get_cast_shadows() const { return _cast_shadows; }

void GraniteMeshInstance3D::set_extra_cull_margin(float p_margin) {
    _extra_cull_margin = std::max(0.0f, p_margin);
    if (_visual) _visual->set_extra_cull_margin(_extra_cull_margin);
    if (_shadow_visual) _shadow_visual->set_extra_cull_margin(_extra_cull_margin);
}
float GraniteMeshInstance3D::get_extra_cull_margin() const { return _extra_cull_margin; }

Dictionary GraniteMeshInstance3D::get_live_stats() const {
    Dictionary d;
    d["active_clusters"] = _active_clusters;
    d["active_triangles"] = _active_triangles;
    d["total_triangles"] = _total_triangles;
    d["reduction_pct"] = _total_triangles > 0
        ? (1.0 - static_cast<double>(_active_triangles) / static_cast<double>(_total_triangles)) * 100.0
        : 0.0;
    d["frustum_culled"] = _frustum_culled;
    d["cone_culled"] = _cone_culled;
    d["hiz_culled"] = _hiz_culled;
    d["last_eval_us"] = _last_eval_us;
    d["gpu_uploads"] = _gpu_uploads;
    d["slack_skips"] = _slack_skips;
    d["decision_slack"] = _decision_slack;
    d["debug_mode"] = _debug_mode;
    return d;
}

} // namespace godot
