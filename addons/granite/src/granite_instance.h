#pragma once

#include "granite_mesh.h"
#include "granite_streamer.h"

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/camera3d.hpp>
#include <godot_cpp/classes/geometry_instance3d.hpp>
#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>

#include <cstdint>
#include <vector>

namespace godot {

/// Drop-in Node3D that renders a GraniteMesh with zero-pop continuous Cluster LOD (CLOD).
/// Uploads each surface's static vertex pool ONCE to the GPU, then dynamically updates only
/// the active triangle index cut via RenderingServer::mesh_surface_update_index_region whenever
/// the view-dependent DAG cut changes — keeping 100% compatibility with Godot Forward+ PBR
/// materials, custom ShaderMaterials (e.g. hollow_pbr.gdshader), shadows, SSAO, and fog.
class GraniteMeshInstance3D : public Node3D {
    GDCLASS(GraniteMeshInstance3D, Node3D)

private:
    struct SurfaceRuntime {
        int32_t index_stride = 4; // 2 (uint16) or 4 (uint32) from RenderingServer::mesh_surface_get_format_index_stride
        uint32_t capacity_indices = 0;
        uint32_t prev_active_indices = 0;
        std::vector<uint32_t> prev_clusters;
        granite::CutResult cut;
        PackedByteArray upload_buf;
    };

    Ref<GraniteMesh> _granite_mesh;
    Ref<GranitePageStreamer> _page_streamer;
    int64_t _streamer_mesh_id = 0;
    uint64_t _last_residency_gen = 0;
    uint64_t _shadow_residency_gen = 0;
    Ref<Material> _material_override;
    Ref<ArrayMesh> _runtime_mesh;
    Ref<ArrayMesh> _shadow_mesh;
    Ref<ArrayMesh> _debug_mesh;
    Ref<StandardMaterial3D> _debug_material;
    MeshInstance3D* _visual = nullptr;
    MeshInstance3D* _shadow_visual = nullptr;

    float _pixel_error_threshold = 1.5f;
    float _cached_global_error_scale = 1.0f;
    bool _settings_connected = false;
    bool _frustum_culling = true;
    bool _backface_cone_culling = true;
    bool _hiz_occlusion_culling = true;
    bool _freeze_lod = false;
    int32_t _debug_mode = 0; // 0 = Off, 1 = Cluster Colors, 2 = LOD Level Heatmap, 3 = Error Heatmap
    bool _cast_shadows = true;
    float _extra_cull_margin = 0.0f;

    std::vector<SurfaceRuntime> _surfaces;
    bool _dirty_mesh = false;
    bool _force_cut = true;
    bool _force_full_upload = true;

    // Camera-movement slack floor (skips DAG traversal completely when camera stayed inside guaranteed margin)
    Vector3 _last_cam_local = Vector3(1e30f, 1e30f, 1e30f);
    Basis _last_local_cam_basis;
    float _last_proj_y = -1.0f;
    float _last_vp_aspect = -1.0f;
    bool _last_is_ortho = false;
    float _last_ortho_half_h = -1.0f;
    float _last_znear_local = -1.0f;
    float _last_eff_thresh = -1.0f;
    float _decision_slack = 0.0f;
    bool _hiz_culled = false;
    bool _applied_hiz_for_pose = false;
    uint64_t _last_hiz_gen = 0;
    granite::CameraCutParams _last_cut_params;
    double _editor_accum = 0.0;

    // Live telemetry
    int32_t _active_clusters = 0;
    int32_t _active_triangles = 0;
    int32_t _total_triangles = 0;
    int32_t _frustum_culled = 0;
    int32_t _cone_culled = 0;
    double _last_eval_us = 0.0;
    int32_t _gpu_uploads = 0;
    int32_t _slack_skips = 0;

    void _ensure_visual();
    void _update_shadow_setup();
    void _rebuild_runtime_mesh();
    void _rebuild_debug_mesh();
    void _upload_cached_cuts_to_gpu();
    void _update_cut_for_camera(Camera3D* p_cam, bool p_editor_override_cull = false);
    void _register_with_streamer();
    void _unregister_from_streamer();
    void _refresh_global_error_scale();
    void _on_mesh_changed();
    void _on_materials_changed();
    void _on_project_settings_changed();

protected:
    static void _bind_methods();
    void _notification(int p_what);

public:
    GraniteMeshInstance3D() = default;
    ~GraniteMeshInstance3D() override;

    void set_granite_mesh(const Ref<GraniteMesh>& p_mesh);
    Ref<GraniteMesh> get_granite_mesh() const;

    void set_page_streamer(const Ref<GranitePageStreamer>& p_streamer);
    Ref<GranitePageStreamer> get_page_streamer() const;

    void set_material_override(const Ref<Material>& p_material);
    Ref<Material> get_material_override() const;

    void set_pixel_error_threshold(float p_px);
    float get_pixel_error_threshold() const;

    void set_frustum_culling(bool p_enabled);
    bool get_frustum_culling() const;

    void set_backface_cone_culling(bool p_enabled);
    bool get_backface_cone_culling() const;

    void set_hiz_occlusion_culling(bool p_enabled);
    bool get_hiz_occlusion_culling() const;

    void set_freeze_lod(bool p_frozen);
    bool get_freeze_lod() const;

    enum DebugMode {
        DEBUG_OFF = 0,
        DEBUG_CLUSTERS = 1,
        DEBUG_LOD_LEVEL = 2,
        DEBUG_ERROR_HEATMAP = 3,
    };

    void set_debug_mode(int32_t p_mode);
    int32_t get_debug_mode() const;

    void set_debug_cluster_colors(bool p_enabled);
    bool get_debug_cluster_colors() const;

    void set_cast_shadows(bool p_enabled);
    bool get_cast_shadows() const;

    void set_extra_cull_margin(float p_margin);
    float get_extra_cull_margin() const;

    // Force an immediate cut evaluation against a specific camera (useful for tools/screenshots)
    void update_for_camera(Camera3D* p_camera);

    // Live diagnostics
    int32_t get_active_cluster_count() const { return _active_clusters; }
    int32_t get_active_triangle_count() const { return _active_triangles; }
    int32_t get_total_triangle_count() const { return _total_triangles; }
    int32_t get_frustum_culled_count() const { return _frustum_culled; }
    int32_t get_cone_culled_count() const { return _cone_culled; }
    double get_last_eval_us() const { return _last_eval_us; }
    int32_t get_gpu_upload_count() const { return _gpu_uploads; }
    int32_t get_slack_skip_count() const { return _slack_skips; }
    float get_decision_slack() const { return _decision_slack; }
    Dictionary get_live_stats() const;
};

} // namespace godot

VARIANT_ENUM_CAST(godot::GraniteMeshInstance3D::DebugMode);
