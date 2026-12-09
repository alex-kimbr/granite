#pragma once

#include "granite_mesh.h"

#include <godot_cpp/classes/camera3d.hpp>
#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/classes/rendering_device.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/transform3d.hpp>
#include <godot_cpp/variant/typed_array.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <cstdint>

namespace godot {

/// Multi-instance GPU Cluster-DAG Compute Culler & Benchmark Harness (`shaders/granite_cull.glsl`).
/// Runs on a dedicated local `RenderingDevice` to evaluate & benchmark millions of (instance_id, cluster_id)
/// DAG cut + frustum + local-space cone culling jobs on the GPU via 2D chunked compute dispatch.
/// (For live in-viewport indirect rendering on Godot's main RenderingDevice, use `GraniteCompositorEffect`.)
class GraniteGpuCuller : public RefCounted {
    GDCLASS(GraniteGpuCuller, RefCounted)

private:
    RenderingDevice* _rd = nullptr;
    bool _owns_rd = false;

    RID _shader;
    RID _pipeline;
    RID _groups_buf;
    RID _clusters_buf;
    RID _instances_buf;
    RID _cmds_buf;
    RID _counters_buf;
    RID _uniform_buf;
    RID _uniform_set;

    uint32_t _cluster_count = 0;
    uint32_t _group_count = 0;
    uint32_t _instance_count = 0;
    uint32_t _max_cmds = 0;

    void _cleanup_buffers();
    void _cleanup_all();
    Dictionary _dispatch_internal(
        const Vector3& p_cam_world,
        float p_proj_y,
        bool p_is_ortho,
        float p_ortho_half_height,
        float p_znear,
        float p_viewport_height,
        float p_pixel_error,
        uint32_t p_flags,
        const float p_frustum_planes[6][4]
    );

protected:
    static void _bind_methods();

public:
    GraniteGpuCuller() = default;
    ~GraniteGpuCuller() override;

    Error initialize(const String& p_shader_path = "res://addons/granite/shaders/granite_cull.glsl");

    // Upload a single surface at identity transform (1 instance)
    Error upload_surface(const Ref<GraniteMesh>& p_mesh, int32_t p_surface_index = 0);

    // Upload a surface + N world Transform3D instances
    Error upload_surface_instances(const Ref<GraniteMesh>& p_mesh, int32_t p_surface_index, const TypedArray<Transform3D>& p_transforms);

    // Dispatch compute culler and read back draw_count, active_triangles, frustum/cone culls, and GPU roundtrip us.
    Dictionary dispatch_and_readback(
        const Vector3& p_cam_world,
        float p_fov_deg = 70.0f,
        float p_viewport_height = 1080.0f,
        float p_pixel_error = 1.5f,
        bool p_cone_cull = false
    );

    // Dispatch using a Camera3D (supports perspective, KEEP_WIDTH, orthographic, and 6-plane frustum culling)
    Dictionary dispatch_for_camera(
        Camera3D* p_camera,
        float p_viewport_height = 1080.0f,
        float p_pixel_error = 1.5f,
        bool p_frustum_cull = true,
        bool p_cone_cull = true
    );

    bool is_ready() const { return _rd != nullptr && _pipeline.is_valid() && _cluster_count > 0 && _instance_count > 0; }
    int64_t get_total_job_count() const { return static_cast<int64_t>(_cluster_count) * static_cast<int64_t>(_instance_count); }
    void release();
};

} // namespace godot
