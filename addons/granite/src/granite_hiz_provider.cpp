#include "granite_hiz_provider.h"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/rd_sampler_state.hpp>
#include <godot_cpp/classes/rd_shader_file.hpp>
#include <godot_cpp/classes/rd_shader_source.hpp>
#include <godot_cpp/classes/rd_uniform.hpp>
#include <godot_cpp/classes/render_scene_buffers_rd.hpp>
#include <godot_cpp/classes/render_scene_data.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/resource_loader.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/callable_method_pointer.hpp>
#include <godot_cpp/variant/projection.hpp>
#include <godot_cpp/variant/transform3d.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

namespace godot {

namespace {

constexpr const char* kTileMinShaderPath = "res://addons/granite/shaders/granite_hiz_tile_min.glsl";
constexpr size_t kTileBufBytes = static_cast<size_t>(granite::HiZPyramid::kWidth * granite::HiZPyramid::kHeight) * sizeof(float);

std::mutex g_hiz_pending_frees_mutex;
std::vector<std::shared_ptr<void>> g_hiz_pending_frees;

std::mutex g_hiz_latest_mutex;
std::shared_ptr<const granite::HiZPyramid> g_hiz_latest;
std::atomic<uint64_t> g_hiz_generation{0};
std::atomic<uint64_t> g_hiz_valid_frame{0};

PackedByteArray make_bytes(const void* data, size_t size) {
    PackedByteArray out;
    out.resize(static_cast<int64_t>(size));
    if (size > 0 && data) {
        std::memcpy(out.ptrw(), data, size);
    }
    return out;
}

void write_projection_col_major(const Projection& p, float out16[16]) {
    for (int col = 0; col < 4; ++col) {
        out16[col * 4 + 0] = p.columns[col].x;
        out16[col * 4 + 1] = p.columns[col].y;
        out16[col * 4 + 2] = p.columns[col].z;
        out16[col * 4 + 3] = p.columns[col].w;
    }
}

float extract_reverse_z_near(const Projection& cam_proj) {
    const float denom = cam_proj.columns[2].z - cam_proj.columns[2].w;
    if (std::abs(denom) > 1e-6f) {
        const float n = std::abs((cam_proj.columns[3].z - cam_proj.columns[3].w) / denom);
        if (std::isfinite(n) && n > 1e-4f && n < 1000.0f) {
            return n;
        }
    }
    return 0.05f;
}

Ref<RDShaderSPIRV> load_shader_spirv_main_thread(const String& path) {
    if (ResourceLoader* rl = ResourceLoader::get_singleton()) {
        if (rl->exists(path)) {
            Ref<Resource> res = rl->load(path);
            Ref<RDShaderFile> sf = res;
            if (sf.is_valid()) {
                Ref<RDShaderSPIRV> spv = sf->get_spirv();
                if (spv.is_valid()) {
                    return spv;
                }
            }
        }
    }
    return Ref<RDShaderSPIRV>();
}

RID create_compute_shader_from_spirv_or_file(RenderingDevice* rd, const Ref<RDShaderSPIRV>& preloaded, const String& path) {
    if (preloaded.is_valid()) {
        RID rid = rd->shader_create_from_spirv(preloaded);
        if (rid.is_valid()) return rid;
    }
    Ref<FileAccess> f = FileAccess::open(path, FileAccess::READ);
    if (f.is_null()) {
        UtilityFunctions::push_error(String("GraniteHiZProvider: cannot open ") + path);
        return RID();
    }
    String raw = f->get_as_text();
    f->close();
    String glsl = raw.replace("#[compute]\r\n", "").replace("#[compute]\n", "");

    Ref<RDShaderSource> src;
    src.instantiate();
    src->set_stage_source(RenderingDevice::SHADER_STAGE_COMPUTE, glsl);

    Ref<RDShaderSPIRV> spirv = rd->shader_compile_spirv_from_source(src);
    if (spirv.is_null() || !spirv->get_stage_compile_error(RenderingDevice::SHADER_STAGE_COMPUTE).is_empty()) {
        String err = spirv.is_valid()
            ? spirv->get_stage_compile_error(RenderingDevice::SHADER_STAGE_COMPUTE)
            : String("SPIR-V compile failed");
        UtilityFunctions::push_error(String("GraniteHiZProvider compile error in ") + path + ": " + err);
        return RID();
    }
    return rd->shader_create_from_spirv(spirv);
}

Ref<RDUniform> make_sampler_uniform(int32_t binding, const RID& sampler, const RID& texture) {
    Ref<RDUniform> u;
    u.instantiate();
    u->set_uniform_type(RenderingDevice::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE);
    u->set_binding(binding);
    u->add_id(sampler);
    u->add_id(texture);
    return u;
}

Ref<RDUniform> make_storage_uniform(int32_t binding, const RID& buf) {
    Ref<RDUniform> u;
    u.instantiate();
    u->set_uniform_type(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER);
    u->set_binding(binding);
    u->add_id(buf);
    return u;
}

} // namespace

// ============================================================================
// RdState Render-Thread Cleanup
// ============================================================================

void GraniteHiZProvider::RdState::free_all() {
    if (!rd) return;
    for (int i = 0; i < 2; ++i) {
        if (uniform_set[i].is_valid() && rd->uniform_set_is_valid(uniform_set[i])) {
            rd->free_rid(uniform_set[i]);
        }
        uniform_set[i] = RID();
        bound_depth_tex[i] = RID();
        if (tile_buf[i].is_valid()) {
            rd->free_rid(tile_buf[i]);
            tile_buf[i] = RID();
        }
    }
    if (pipeline.is_valid()) { rd->free_rid(pipeline); pipeline = RID(); }
    if (shader.is_valid()) { rd->free_rid(shader); shader = RID(); }
    if (nearest_sampler.is_valid()) { rd->free_rid(nearest_sampler); nearest_sampler = RID(); }
    shaders_initialized = false;
    shaders_failed = false;
    rd = nullptr;
}

void GraniteHiZProvider::_enqueue_rd_free(std::shared_ptr<RdState> p_state) {
    if (!p_state || !p_state->rd) return;
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || rs->get_rendering_device() != p_state->rd) {
        p_state->rd = nullptr;
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_hiz_pending_frees_mutex);
        g_hiz_pending_frees.push_back(std::move(p_state));
    }
    rs->call_on_render_thread(callable_mp_static(&GraniteHiZProvider::drain_pending_rd_frees));
}

void GraniteHiZProvider::drain_pending_rd_frees() {
    std::vector<std::shared_ptr<void>> to_free;
    {
        std::lock_guard<std::mutex> lock(g_hiz_pending_frees_mutex);
        to_free.swap(g_hiz_pending_frees);
    }
    RenderingServer* rs = RenderingServer::get_singleton();
    RenderingDevice* live_rd = rs ? rs->get_rendering_device() : nullptr;
    for (auto& ptr : to_free) {
        auto st = std::static_pointer_cast<RdState>(ptr);
        if (!st) continue;
        if (!live_rd || st->rd != live_rd) {
            st->rd = nullptr;
            continue;
        }
        st->free_all();
    }
}

void GraniteHiZProvider::clear_pending_rd_frees_on_shutdown() {
    clear_latest_pyramid();
    std::vector<std::shared_ptr<void>> to_drop;
    {
        std::lock_guard<std::mutex> lock(g_hiz_pending_frees_mutex);
        to_drop.swap(g_hiz_pending_frees);
    }
    for (auto& ptr : to_drop) {
        if (auto st = std::static_pointer_cast<RdState>(ptr)) {
            st->rd = nullptr;
        }
    }
}

std::shared_ptr<const granite::HiZPyramid> GraniteHiZProvider::get_latest_pyramid() {
    std::lock_guard<std::mutex> lock(g_hiz_latest_mutex);
    return g_hiz_latest;
}

uint64_t GraniteHiZProvider::get_latest_valid_frame() {
    return g_hiz_valid_frame.load(std::memory_order_acquire);
}

void GraniteHiZProvider::clear_latest_pyramid() {
    std::lock_guard<std::mutex> lock(g_hiz_latest_mutex);
    g_hiz_latest.reset();
    g_hiz_valid_frame.store(0, std::memory_order_release);
}

// ============================================================================
// Lifecycle & Bindings
// ============================================================================

GraniteHiZProvider::GraniteHiZProvider() {
    set_effect_callback_type(EFFECT_CALLBACK_TYPE_POST_OPAQUE);
    set_access_resolved_color(false);
    set_access_resolved_depth(true);
    _preload_shader_main_thread();
}

GraniteHiZProvider::~GraniteHiZProvider() {
    release_gpu_resources();
}

void GraniteHiZProvider::_bind_methods() {
    ClassDB::bind_method(D_METHOD("set_hiz_enabled", "enabled"), &GraniteHiZProvider::set_hiz_enabled);
    ClassDB::bind_method(D_METHOD("get_hiz_enabled"), &GraniteHiZProvider::get_hiz_enabled);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "hiz_enabled"), "set_hiz_enabled", "get_hiz_enabled");

    ClassDB::bind_method(D_METHOD("release_gpu_resources"), &GraniteHiZProvider::release_gpu_resources);
    ClassDB::bind_method(D_METHOD("get_hiz_stats"), &GraniteHiZProvider::get_hiz_stats);
    ClassDB::bind_method(D_METHOD("is_world_sphere_occluded", "world_center", "radius", "cam_delta"),
                         &GraniteHiZProvider::is_world_sphere_occluded, DEFVAL(0.0f));
    ClassDB::bind_method(D_METHOD("_on_hiz_readback", "data"), &GraniteHiZProvider::_on_hiz_readback);
}

void GraniteHiZProvider::_preload_shader_main_thread() {
    Ref<RDShaderSPIRV> spv = load_shader_spirv_main_thread(kTileMinShaderPath);
    std::lock_guard<std::mutex> lock(_mutex);
    _preloaded_spirv = spv;
}

void GraniteHiZProvider::release_gpu_resources() {
    std::shared_ptr<RdState> old_state;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        old_state = std::move(_rd_state);
        _readback_in_flight = false;
        _has_completed_meta = false;
    }
    clear_latest_pyramid();
    if (old_state) {
        _enqueue_rd_free(std::move(old_state));
    }
}

void GraniteHiZProvider::set_hiz_enabled(bool p_enabled) {
    {
        std::lock_guard<std::mutex> lock(_mutex);
        _hiz_enabled = p_enabled;
        _has_completed_meta = false;
        _settle_dispatches_left = p_enabled ? 1u : 0u;
    }
    if (!p_enabled) {
        clear_latest_pyramid();
    }
}

bool GraniteHiZProvider::get_hiz_enabled() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return _hiz_enabled;
}

bool GraniteHiZProvider::_ensure_rd_resources(RenderingDevice* p_rd, RdState& p_st, const Ref<RDShaderSPIRV>& p_pre) {
    if (p_st.shaders_initialized) return true;
    if (p_st.shaders_failed) return false;

    p_st.rd = p_rd;
    p_st.shader = create_compute_shader_from_spirv_or_file(p_rd, p_pre, kTileMinShaderPath);
    if (!p_st.shader.is_valid()) {
        p_st.shaders_failed = true;
        return false;
    }

    p_st.pipeline = p_rd->compute_pipeline_create(p_st.shader);
    if (!p_st.pipeline.is_valid()) {
        p_st.shaders_failed = true;
        return false;
    }

    Ref<RDSamplerState> ss;
    ss.instantiate();
    ss->set_mag_filter(RenderingDevice::SAMPLER_FILTER_NEAREST);
    ss->set_min_filter(RenderingDevice::SAMPLER_FILTER_NEAREST);
    ss->set_mip_filter(RenderingDevice::SAMPLER_FILTER_NEAREST);
    ss->set_repeat_u(RenderingDevice::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE);
    ss->set_repeat_v(RenderingDevice::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE);
    p_st.nearest_sampler = p_rd->sampler_create(ss);

    PackedByteArray zeros;
    zeros.resize(static_cast<int64_t>(kTileBufBytes));
    std::memset(zeros.ptrw(), 0, kTileBufBytes);
    for (int i = 0; i < 2; ++i) {
        p_st.tile_buf[i] = p_rd->storage_buffer_create(static_cast<uint32_t>(kTileBufBytes), zeros);
    }

    if (!p_st.nearest_sampler.is_valid() || !p_st.tile_buf[0].is_valid() || !p_st.tile_buf[1].is_valid()) {
        p_st.shaders_failed = true;
        return false;
    }

    p_st.shaders_initialized = true;
    return true;
}

void GraniteHiZProvider::_on_hiz_readback(const PackedByteArray& p_data) {
    PendingMeta meta;
    bool enabled = false;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        _readback_in_flight = false;
        enabled = _hiz_enabled;
        meta = _pending_meta;
        if (enabled && p_data.size() >= static_cast<int64_t>(kTileBufBytes)) {
            _readbacks_completed++;
            _completed_meta = meta;
            _has_completed_meta = true;
        }
    }

    if (!enabled || p_data.size() < static_cast<int64_t>(kTileBufBytes)) {
        return;
    }

    auto pyr = std::make_shared<granite::HiZPyramid>();
    std::memcpy(pyr->view_mat, meta.view_mat, sizeof(meta.view_mat));
    pyr->cam_pos[0] = meta.cam_pos[0];
    pyr->cam_pos[1] = meta.cam_pos[1];
    pyr->cam_pos[2] = meta.cam_pos[2];
    pyr->cam_fwd[0] = meta.cam_fwd[0];
    pyr->cam_fwd[1] = meta.cam_fwd[1];
    pyr->cam_fwd[2] = meta.cam_fwd[2];
    pyr->p00 = meta.p00;
    pyr->p11 = meta.p11;
    pyr->p20 = meta.p20;
    pyr->p21 = meta.p21;
    pyr->p22 = meta.p22;
    pyr->p32 = meta.p32;
    pyr->znear = meta.znear;
    pyr->aspect = meta.aspect;
    pyr->is_ortho = meta.is_ortho;
    pyr->frame_id = meta.frame_id;
    pyr->generation = g_hiz_generation.fetch_add(1, std::memory_order_relaxed) + 1;

    pyr->build_from_mip0(reinterpret_cast<const float*>(p_data.ptr()));

    {
        std::lock_guard<std::mutex> lock(g_hiz_latest_mutex);
        g_hiz_latest = std::move(pyr);
        g_hiz_valid_frame.store(meta.frame_id, std::memory_order_release);
    }
}

void GraniteHiZProvider::_render_callback(int32_t /*p_effect_callback_type*/, RenderData* p_render_data) {
    if (!p_render_data) return;
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs) return;
    RenderingDevice* rd = rs->get_rendering_device();
    if (!rd) return;

    std::shared_ptr<RdState> st;
    Ref<RDShaderSPIRV> pre;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        if (!_hiz_enabled || _readback_in_flight) {
            return; // At most 1 async readback in flight -> zero GPU sync stall!
        }
        if (!_rd_state) {
            _rd_state = std::make_shared<RdState>();
        }
        st = _rd_state;
        pre = _preloaded_spirv;
    }

    Ref<RenderSceneBuffers> base_bufs = p_render_data->get_render_scene_buffers();
    auto* scene_bufs = Object::cast_to<RenderSceneBuffersRD>(base_bufs.ptr());
    RenderSceneData* scene_data = p_render_data->get_render_scene_data();
    if (!scene_bufs || !scene_data) return;

    // Skip tiny auxiliary/icon viewports and stereo multi-view viewports
    if (scene_bufs->get_view_count() > 1) return;
    const Vector2i internal_size = scene_bufs->get_internal_size();
    if (internal_size.x < 320 || internal_size.y < 180) return;

    // MSAA guard: depth texture is multi-sampled when MSAA 3D is active, not a standard 2D sampler
    if (scene_bufs->get_msaa_3d() != RenderingServer::VIEWPORT_MSAA_DISABLED) {
        bool should_warn = false;
        {
            std::lock_guard<std::mutex> lock(_mutex);
            if (!_msaa_warned) {
                _msaa_warned = true;
                should_warn = true;
            }
        }
        if (should_warn) {
            UtilityFunctions::push_warning("GraniteHiZProvider: MSAA 3D is enabled; hardware Hi-Z occlusion culling skipped.");
        }
        return;
    }

    // Capture exact camera metadata matching this depth buffer BEFORE dispatching so stationary frames skip in 0.00 ms!
    const Transform3D cam_xf = scene_data->get_cam_transform();
    const Projection cam_proj = scene_data->get_cam_projection();
    const bool is_ortho = (std::abs(cam_proj.columns[3].w - 1.0f) < 1e-4f && std::abs(cam_proj.columns[2].w) < 1e-4f);
    Vector3 fwd = -cam_xf.basis.get_column(2);
    if (fwd.length_squared() > 1e-8f) fwd = fwd.normalized();
    else fwd = Vector3(0.0f, 0.0f, -1.0f);
    Vector3 up = cam_xf.basis.get_column(1);
    if (up.length_squared() > 1e-8f) up = up.normalized();
    else up = Vector3(0.0f, 1.0f, 0.0f);

    Engine* eng = Engine::get_singleton();
    const uint64_t cur_frame = eng ? eng->get_process_frames() : 0ULL;

    // Zero-GPU stationary skip: if camera pose & projection match our latest published pyramid, skip compute + DMA
    // (after 1 post-jump settle frame so newly populated Granite batches / streamed chunks enter the depth buffer,
    // plus a gentle refresh every 30 frames in case dynamic world occluders like doors move while standing still!)
    {
        std::lock_guard<std::mutex> lock(_mutex);
        bool pose_same = false;
        if (_has_completed_meta && _completed_meta.internal_size == internal_size &&
            _completed_meta.is_ortho == is_ortho &&
            std::abs(_completed_meta.p00 - cam_proj.columns[0].x) < 1e-5f &&
            std::abs(_completed_meta.p11 - cam_proj.columns[1].y) < 1e-5f) {
            const float dx = cam_xf.origin.x - _completed_meta.cam_pos[0];
            const float dy = cam_xf.origin.y - _completed_meta.cam_pos[1];
            const float dz = cam_xf.origin.z - _completed_meta.cam_pos[2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            const float fdot = fwd.x * _completed_meta.cam_fwd[0] + fwd.y * _completed_meta.cam_fwd[1] + fwd.z * _completed_meta.cam_fwd[2];
            const float udot = up.x * _completed_meta.cam_up[0] + up.y * _completed_meta.cam_up[1] + up.z * _completed_meta.cam_up[2];
            pose_same = (d2 < 1e-6f && fdot > 0.999999f && udot > 0.999999f);
        }
        if (pose_same) {
            if (_settle_dispatches_left > 0u) {
                _settle_dispatches_left--;
            } else {
                const bool recent = (cur_frame >= _completed_meta.frame_id) && (cur_frame < _completed_meta.frame_id + 30ULL);
                if (recent) {
                    _frames_skipped_stationary++;
                    g_hiz_valid_frame.store(cur_frame, std::memory_order_relaxed);
                    return;
                }
            }
        } else {
            _settle_dispatches_left = 1u;
        }
    }

    const RID depth_tex = scene_bufs->get_depth_layer(0);
    if (!depth_tex.is_valid()) return;

    if (!_ensure_rd_resources(rd, *st, pre)) return;

    const uint32_t slot = st->write_idx & 1u;
    st->write_idx = (slot + 1u) & 1u;

    const bool set_ok = st->uniform_set[slot].is_valid() && rd->uniform_set_is_valid(st->uniform_set[slot]);
    if (!set_ok || st->bound_depth_tex[slot] != depth_tex) {
        if (set_ok) {
            rd->free_rid(st->uniform_set[slot]);
        }
        st->uniform_set[slot] = RID();
        TypedArray<RDUniform> u_arr;
        u_arr.push_back(make_sampler_uniform(0, st->nearest_sampler, depth_tex));
        u_arr.push_back(make_storage_uniform(1, st->tile_buf[slot]));
        st->uniform_set[slot] = rd->uniform_set_create(u_arr, st->shader, 0);
        st->bound_depth_tex[slot] = depth_tex;
    }
    if (!st->uniform_set[slot].is_valid()) return;

    // Single-pass 256x128 coalesced warp-per-tile conservative MIN-depth reduction (~0.02-0.04 ms on GPU!)
    int32_t pc[4] = {
        internal_size.x,
        internal_size.y,
        granite::HiZPyramid::kWidth,
        granite::HiZPyramid::kHeight
    };
    const int64_t cl = rd->compute_list_begin();
    rd->compute_list_bind_compute_pipeline(cl, st->pipeline);
    rd->compute_list_bind_uniform_set(cl, st->uniform_set[slot], 0);
    rd->compute_list_set_push_constant(cl, make_bytes(pc, sizeof(pc)), sizeof(pc));
    rd->compute_list_dispatch(
        cl,
        static_cast<uint32_t>(granite::HiZPyramid::kWidth),
        static_cast<uint32_t>(granite::HiZPyramid::kHeight),
        1
    );
    rd->compute_list_end();

    const Projection view_mat(cam_xf.affine_inverse());
    PendingMeta meta;
    write_projection_col_major(view_mat, meta.view_mat);
    meta.cam_pos[0] = cam_xf.origin.x;
    meta.cam_pos[1] = cam_xf.origin.y;
    meta.cam_pos[2] = cam_xf.origin.z;
    meta.cam_fwd[0] = fwd.x;
    meta.cam_fwd[1] = fwd.y;
    meta.cam_fwd[2] = fwd.z;
    meta.cam_up[0] = up.x;
    meta.cam_up[1] = up.y;
    meta.cam_up[2] = up.z;
    meta.p00 = cam_proj.columns[0].x;
    meta.p11 = cam_proj.columns[1].y;
    meta.p20 = cam_proj.columns[2].x;
    meta.p21 = cam_proj.columns[2].y;
    meta.p22 = cam_proj.columns[2].z;
    meta.p32 = cam_proj.columns[3].z;
    meta.znear = extract_reverse_z_near(cam_proj);
    meta.aspect = static_cast<float>(internal_size.x) / static_cast<float>(std::max(internal_size.y, 1));
    meta.is_ortho = is_ortho;
    meta.frame_id = cur_frame;
    meta.internal_size = internal_size;

    {
        std::lock_guard<std::mutex> lock(_mutex);
        _pending_meta = meta;
        _readback_in_flight = true;
        _frames_dispatched++;
        _last_internal_size = internal_size;
    }

    const Error err = rd->buffer_get_data_async(
        st->tile_buf[slot],
        Callable(this, "_on_hiz_readback"),
        0,
        static_cast<uint32_t>(kTileBufBytes)
    );
    if (err != OK) {
        std::lock_guard<std::mutex> lock(_mutex);
        _readback_in_flight = false;
    }
}

bool GraniteHiZProvider::is_world_sphere_occluded(const Vector3& p_world_center, float p_radius, float p_cam_delta) const {
    auto pyr = get_latest_pyramid();
    if (!pyr || !pyr->valid) return false;
    // Transform world point by column-major view_mat[16]
    const float* m = pyr->view_mat;
    const float cv[3] = {
        m[0] * p_world_center.x + m[4] * p_world_center.y + m[8]  * p_world_center.z + m[12],
        m[1] * p_world_center.x + m[5] * p_world_center.y + m[9]  * p_world_center.z + m[13],
        m[2] * p_world_center.x + m[6] * p_world_center.y + m[10] * p_world_center.z + m[14],
    };
    return pyr->is_view_sphere_occluded(cv, p_radius, std::max(p_cam_delta, 0.0f));
}

Dictionary GraniteHiZProvider::get_hiz_stats() const {
    Dictionary d;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        d["enabled"] = _hiz_enabled;
        d["frames_dispatched"] = static_cast<int64_t>(_frames_dispatched);
        d["frames_skipped_stationary"] = static_cast<int64_t>(_frames_skipped_stationary);
        d["readbacks_completed"] = static_cast<int64_t>(_readbacks_completed);
        d["readback_in_flight"] = _readback_in_flight;
        d["internal_size"] = _last_internal_size;
    }
    auto pyr = get_latest_pyramid();
    d["has_valid_pyramid"] = (pyr && pyr->valid);
    if (pyr && pyr->valid) {
        d["generation"] = static_cast<int64_t>(pyr->generation);
        d["frame_id"] = static_cast<int64_t>(pyr->frame_id);
        d["p00"] = pyr->p00;
        d["p11"] = pyr->p11;
        d["p22"] = pyr->p22;
        d["p32"] = pyr->p32;
        d["znear"] = pyr->znear;
        d["aspect"] = pyr->aspect;
        float mn = 1.0f, mx = 0.0f;
        for (int i = 0; i < granite::HiZPyramid::kWidth * granite::HiZPyramid::kHeight; ++i) {
            mn = std::min(mn, pyr->data[i]);
            mx = std::max(mx, pyr->data[i]);
        }
        d["mip0_min_z"] = mn;
        d["mip0_max_z"] = mx;
    }
    return d;
}

} // namespace godot
