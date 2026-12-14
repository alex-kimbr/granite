#pragma once

#include "granite_core.h"

#include <godot_cpp/classes/compositor_effect.hpp>
#include <godot_cpp/classes/rd_shader_spirv.hpp>
#include <godot_cpp/classes/render_data.hpp>
#include <godot_cpp/classes/rendering_device.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/vector2i.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <cstdint>
#include <memory>
#include <mutex>

namespace godot {

/// Granite v1.2 Asynchronous Hardware Hi-Z Occlusion Provider (CompositorEffect).
///
/// Runs at EFFECT_CALLBACK_TYPE_POST_OPAQUE in Godot's Forward+ renderer:
///   1. Dispatches ONE lightweight compute pass (`granite_hiz_tile_min.glsl`, 128x64 = 16x8 workgroups, ~0.015 ms)
///      to conservatively MIN-reduce Godot's resolved Reverse-Z hardware depth buffer into a 32 KB SSBO.
///   2. Issues a zero-stall asynchronous readback (`RenderingDevice::buffer_get_data_async`, double-buffered).
///   3. On completion, builds the 43.7 KB L1/L2-cache-resident 8-mip `granite::HiZPyramid` (~2 us) and publishes
///      an immutable snapshot via `get_latest_pyramid()` for `GraniteClusterBatch3D` and `GraniteMeshInstance3D`!
///
/// Keeps 100% native Godot Forward+ PBR, custom shaders (`hollow_pbr`, `hollow_foliage`), directional/omni
/// shadows, SSAO, and volumetric fog intact — zero visual compromise!
class GraniteHiZProvider : public CompositorEffect {
    GDCLASS(GraniteHiZProvider, CompositorEffect)

private:
    struct RdState {
        RenderingDevice* rd = nullptr;
        bool shaders_initialized = false;
        bool shaders_failed = false;

        RID shader;
        RID pipeline;
        RID nearest_sampler;
        RID tile_buf[2];
        RID uniform_set[2];
        RID bound_depth_tex[2];
        uint32_t write_idx = 0;

        void free_all();
    };

    struct PendingMeta {
        float view_mat[16] = {};
        float cam_pos[3] = {0.0f, 0.0f, 0.0f};
        float cam_fwd[3] = {0.0f, 0.0f, -1.0f};
        float cam_up[3] = {0.0f, 1.0f, 0.0f};
        float p00 = 1.0f, p11 = 1.0f, p20 = 0.0f, p21 = 0.0f, p22 = 0.0f, p32 = 0.05f;
        float znear = 0.05f;
        float aspect = 16.0f / 9.0f;
        bool is_ortho = false;
        uint64_t frame_id = 0;
        Vector2i internal_size = Vector2i(0, 0);
    };

    mutable std::mutex _mutex;
    Ref<RDShaderSPIRV> _preloaded_spirv;
    std::shared_ptr<RdState> _rd_state;
    PendingMeta _pending_meta;
    PendingMeta _completed_meta;
    bool _has_completed_meta = false;
    bool _readback_in_flight = false;
    bool _msaa_warned = false;
    bool _hiz_enabled = true;
    uint64_t _frames_dispatched = 0;
    uint64_t _frames_skipped_stationary = 0;
    uint64_t _readbacks_completed = 0;
    uint32_t _settle_dispatches_left = 0;
    Vector2i _last_internal_size = Vector2i(0, 0);

    void _preload_shader_main_thread();
    bool _ensure_rd_resources(RenderingDevice* p_rd, RdState& p_st, const Ref<RDShaderSPIRV>& p_pre);
    void _on_hiz_readback(const PackedByteArray& p_data);

    static void _enqueue_rd_free(std::shared_ptr<RdState> p_state);
    static void drain_pending_rd_frees();

protected:
    static void _bind_methods();

public:
    GraniteHiZProvider();
    ~GraniteHiZProvider() override;

    void _render_callback(int32_t p_effect_callback_type, RenderData* p_render_data) override;

    void set_hiz_enabled(bool p_enabled);
    bool get_hiz_enabled() const;

    void release_gpu_resources();
    Dictionary get_hiz_stats() const;
    bool is_world_sphere_occluded(const Vector3& p_world_center, float p_radius, float p_cam_delta = 0.0f) const;

    /// Thread-safe lock-free-friendly snapshot of the most recent completed 128x64 Hi-Z pyramid (or nullptr).
    static std::shared_ptr<const granite::HiZPyramid> get_latest_pyramid();
    static uint64_t get_latest_valid_frame();
    static void clear_latest_pyramid();
    static void clear_pending_rd_frees_on_shutdown();
};

} // namespace godot
