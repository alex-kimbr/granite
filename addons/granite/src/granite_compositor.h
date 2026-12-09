#pragma once

#include "granite_mesh.h"

#include <godot_cpp/classes/compositor_effect.hpp>
#include <godot_cpp/classes/rd_shader_spirv.hpp>
#include <godot_cpp/classes/render_data.hpp>
#include <godot_cpp/classes/rendering_device.hpp>
#include <godot_cpp/variant/color.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/transform3d.hpp>
#include <godot_cpp/variant/typed_array.hpp>
#include <godot_cpp/variant/vector2i.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace godot {

/// Granite v1.0 Experimental GPU-Driven Multi-Draw-Indirect + Conservative Power-of-Two Hi-Z CompositorEffect.
///
/// NOTE: This path renders into Forward+'s resolved color + reverse-Z depth buffers with built-in
/// hemisphere + directional shading (or debug cluster colors). It currently requires MSAA disabled
/// and does not integrate into Godot's PBR material / G-buffer / shadow-receiving pipeline; use
/// `GraniteMeshInstance3D` or `GraniteClusterBatch3D` for full Forward+ PBR materials & shadows.
class GraniteCompositorEffect : public CompositorEffect {
    GDCLASS(GraniteCompositorEffect, CompositorEffect)

private:
    struct StagedData {
        std::vector<float> vertices_interleaved; // 8 floats/vert: pos.xyz, uv.x, norm.xyz, uv.y
        std::vector<granite::GroupGpu> groups;
        std::vector<granite::ClusterGpu> clusters;
        std::vector<uint32_t> cluster_indices;
        std::vector<float> instances_16f;        // 16 floats/instance (64B InstanceGpu: 3x4 + scale + det_sign)
        uint32_t instance_count = 0;
        uint64_t upload_generation = 0;
        bool has_scene = false;
    };

    struct RenderConfig {
        float pixel_error_threshold = 1.5f;
        float global_error_scale = 1.0f;
        bool frustum_culling = true;
        bool cone_culling = true;
        bool hiz_occlusion_culling = true;
        bool debug_cluster_colors = false;
        int32_t max_stream_triangles = 500000;
        Vector3 sun_direction = Vector3(0.45f, 0.78f, 0.42f);
        float sun_energy = 1.65f;
        Color albedo_tint = Color(0.84f, 0.78f, 0.70f, 1.0f);
    };

    struct PreloadedShaders {
        Ref<RDShaderSPIRV> hiz_copy;
        Ref<RDShaderSPIRV> hiz_down;
        Ref<RDShaderSPIRV> cull;
        Ref<RDShaderSPIRV> draw;
        bool loaded = false;
    };

    // All render-thread-owned RenderingDevice RIDs live inside a shared_ptr<RdState>
    // so main-thread destructor / release_gpu_resources() can safely hand cleanup off to
    // RenderingServer::call_on_render_thread() without ever racing _render_callback()!
    struct RdState {
        struct FbSlot {
            RID color_tex;
            RID depth_tex;
            RID fb;
        };
        static constexpr int kFbCacheSlots = 4;

        RenderingDevice* rd = nullptr;
        bool shaders_initialized = false;
        bool shaders_failed = false;

        RID hiz_copy_shader;
        RID hiz_copy_pipeline;
        RID hiz_down_shader;
        RID hiz_down_pipeline;
        RID cull_shader;
        RID cull_pipeline;
        RID draw_shader;
        RID draw_pipeline;
        int64_t draw_fb_format = -1;
        RID nearest_sampler;

        // Power-of-two Hi-Z pyramid
        Vector2i hiz_size = Vector2i(0, 0);
        uint32_t hiz_mips = 0;
        RID hiz_tex;
        std::vector<RID> hiz_mip_views;
        RID hiz_copy_depth_tex;
        RID hiz_copy_set;
        std::vector<RID> hiz_down_sets;

        // Small multi-viewport framebuffer cache (avoids thrashing in split-screen / 4-view editor)
        FbSlot fb_cache[kFbCacheSlots];
        int fb_next_evict = 0;

        // GPU scene buffers
        RID vertices_buf;
        RID groups_buf;
        RID clusters_buf;
        RID instances_buf;
        RID cluster_indices_buf;
        RID visible_stream_buf;
        RID indirect_cmd_buf;
        RID counters_buf;
        RID cull_ubo;
        RID draw_ubo;
        RID cull_uniform_set;
        RID cull_bound_hiz_tex;
        RID draw_uniform_set;

        uint64_t uploaded_generation = 0;
        uint32_t gpu_cluster_count = 0;
        uint32_t gpu_instance_count = 0;
        uint32_t gpu_max_stream_verts = 0;

        void free_hiz();
        void free_scene();
        void free_all();
    };

    // Main/render thread synchronized bridge
    mutable std::mutex _stage_mutex;
    StagedData _staged;
    RenderConfig _config;
    PreloadedShaders _preloaded_shaders;
    std::shared_ptr<RdState> _rd_state;

    // Telemetry (all read/written strictly under _stage_mutex!)
    bool _readback_requested = false;
    bool _readback_in_flight = false;
    bool _msaa_warned = false;
    bool _settings_connected = false;
    uint64_t _frames_rendered = 0;
    uint32_t _telemetry_clusters = 0;
    uint32_t _telemetry_instances = 0;
    Vector2i _telemetry_hiz_size = Vector2i(0, 0);
    uint32_t _telemetry_hiz_mips = 0;
    uint32_t _last_counters[6] = {0, 0, 0, 0, 0, 0};

    void _preload_shaders_main_thread();
    void _refresh_global_error_scale();
    void _on_project_settings_changed();
    void _on_counters_readback(const PackedByteArray& p_data);

    bool _ensure_shaders(RenderingDevice* p_rd, RdState& p_st, const PreloadedShaders& p_pre);
    bool _ensure_hiz_pyramid(RenderingDevice* p_rd, RdState& p_st, const Vector2i& p_scene_size);
    bool _upload_staged_buffers(RenderingDevice* p_rd, RdState& p_st, const RenderConfig& p_cfg);
    bool _ensure_stream_buffer(RenderingDevice* p_rd, RdState& p_st, uint32_t p_target_verts);
    bool _ensure_draw_pipeline(RenderingDevice* p_rd, RdState& p_st, int64_t p_fb_format);
    RID _get_or_create_fb(RenderingDevice* p_rd, RdState& p_st, const RID& p_color_tex, const RID& p_depth_tex);

    static void _enqueue_rd_free(std::shared_ptr<RdState> p_state);

protected:
    static void _bind_methods();

public:
    GraniteCompositorEffect();
    ~GraniteCompositorEffect() override;

    static void drain_pending_rd_frees();
    static void clear_pending_rd_frees_on_shutdown();

    void _render_callback(int32_t p_effect_callback_type, RenderData* p_render_data) override;

    // Stage a fully-resident GraniteMesh + N world instances for zero-CPU GPU indirect rendering!
    Error set_granite_scene(const Ref<GraniteMesh>& p_mesh, const TypedArray<Transform3D>& p_transforms);
    void clear_granite_scene();

    void set_pixel_error_threshold(float p_px);
    float get_pixel_error_threshold() const;

    void set_frustum_culling(bool p_enabled);
    bool get_frustum_culling() const;

    void set_cone_culling(bool p_enabled);
    bool get_cone_culling() const;

    void set_hiz_occlusion_culling(bool p_enabled);
    bool get_hiz_occlusion_culling() const;

    void set_debug_cluster_colors(bool p_enabled);
    bool get_debug_cluster_colors() const;

    void set_max_stream_triangles(int32_t p_max_tris);
    int32_t get_max_stream_triangles() const;

    void set_sun_direction(const Vector3& p_dir);
    Vector3 get_sun_direction() const;

    void set_sun_energy(float p_energy);
    float get_sun_energy() const;

    void set_albedo_tint(const Color& p_color);
    Color get_albedo_tint() const;

    // Request one asynchronous GPU telemetry counter readback (zero mid-frame pipeline stall!)
    void request_stats_readback();
    Dictionary get_gpu_stats() const;
    void release_gpu_resources();
};

} // namespace godot
