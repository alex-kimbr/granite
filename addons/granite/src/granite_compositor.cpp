#include "granite_compositor.h"

#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/project_settings.hpp>
#include <godot_cpp/classes/rd_pipeline_color_blend_state.hpp>
#include <godot_cpp/classes/rd_pipeline_color_blend_state_attachment.hpp>
#include <godot_cpp/classes/rd_pipeline_depth_stencil_state.hpp>
#include <godot_cpp/classes/rd_pipeline_multisample_state.hpp>
#include <godot_cpp/classes/rd_pipeline_rasterization_state.hpp>
#include <godot_cpp/classes/rd_sampler_state.hpp>
#include <godot_cpp/classes/rd_shader_file.hpp>
#include <godot_cpp/classes/rd_shader_source.hpp>
#include <godot_cpp/classes/rd_texture_format.hpp>
#include <godot_cpp/classes/rd_texture_view.hpp>
#include <godot_cpp/classes/rd_uniform.hpp>
#include <godot_cpp/classes/render_scene_buffers_rd.hpp>
#include <godot_cpp/classes/render_scene_data.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/resource_loader.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/callable_method_pointer.hpp>
#include <godot_cpp/variant/plane.hpp>
#include <godot_cpp/variant/projection.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace godot {

namespace {

inline constexpr uint32_t kMaxGroupsPerDim = 65535u;
inline constexpr uint32_t kMaxClustersPerChunk = kMaxGroupsPerDim * 64u;
// Hard TDR safety cap on per-frame GPU cluster*instance jobs (64M jobs <= ~15ms on RTX 5060 Ti)
inline constexpr uint64_t kMaxGpuClusterJobs = 64ULL * 1024ULL * 1024ULL;

std::mutex g_pending_frees_mutex;
std::vector<std::shared_ptr<void>> g_pending_frees_storage; // Type-erased handles or concrete below

struct alignas(16) IndirectCullUbo {
    float view_proj[16];      // Column-major mat4
    float view_mat[16];       // Column-major mat4 (for Mara & McGuire analytical Hi-Z sphere bounds)
    float proj_params[4];     // P00, P11, P22, P32
    float proj_offs[4];       // P20, P21, 0, 0
    float cam_x, cam_y, cam_z, proj_half;
    float error_threshold, znear_world, ortho_half_height, is_ortho;
    uint32_t cluster_count;
    uint32_t instance_count;
    uint32_t flags;
    uint32_t max_stream_verts;
    uint32_t scene_w;
    uint32_t scene_h;
    uint32_t hiz_mip_count;
    uint32_t _hiz_pad;
    float frustum_planes[6][4];
};
static_assert(sizeof(IndirectCullUbo) == 320, "IndirectCullUbo must match std140 layout");

struct alignas(16) IndirectDrawUbo {
    float view_proj[16];
    float sun_x, sun_y, sun_z, sun_energy;
    float alb_r, alb_g, alb_b, debug_mode;
};
static_assert(sizeof(IndirectDrawUbo) == 96, "IndirectDrawUbo must match std140 layout");

PackedByteArray make_bytes(const void* data, size_t size) {
    PackedByteArray out;
    out.resize(static_cast<int64_t>(size));
    if (size > 0 && data) {
        std::memcpy(out.ptrw(), data, size);
    }
    return out;
}

inline int32_t next_pow2(int32_t v) {
    int32_t p = 1;
    while (p < v && p < (1 << 14)) {
        p <<= 1;
    }
    return p;
}

void write_projection_col_major(const Projection& p, float out16[16]) {
    for (int col = 0; col < 4; ++col) {
        out16[col * 4 + 0] = p.columns[col].x;
        out16[col * 4 + 1] = p.columns[col].y;
        out16[col * 4 + 2] = p.columns[col].z;
        out16[col * 4 + 3] = p.columns[col].w;
    }
}

// Accurate near-plane extraction for Godot 4's Reverse-Z projection matrix (clip.z in [0, w], near = 1)
float extract_reverse_z_near(const Projection& cam_proj) {
    // In reverse-Z perspective: z_ndc = (c2.z * z_view + c3.z) / (-z_view) = 1 at z_view = -near
    // => -c2.z * near + c3.z = near => near = c3.z / (1 + c2.z) = (c3.z - c3.w) / (c2.z - c2.w)
    const float denom = cam_proj.columns[2].z - cam_proj.columns[2].w;
    if (std::abs(denom) > 1e-6f) {
        const float n = std::abs((cam_proj.columns[3].z - cam_proj.columns[3].w) / denom);
        if (std::isfinite(n) && n > 1e-4f && n < 1000.0f) {
            return n;
        }
    }
    return 0.05f;
}

// Extract 6 inward-pointing world-space frustum planes from a Godot reverse-Z view_proj matrix
void extract_frustum_planes(const Projection& vp, float out_planes[6][4]) {
    auto row = [&](int r, float out[4]) {
        out[0] = vp.columns[0][r];
        out[1] = vp.columns[1][r];
        out[2] = vp.columns[2][r];
        out[3] = vp.columns[3][r];
    };
    float r0[4], r1[4], r2[4], r3[4];
    row(0, r0); row(1, r1); row(2, r2); row(3, r3);

    auto set_plane = [&](int idx, float a, float b, float c, float d) {
        const float len = std::sqrt(a * a + b * b + c * c);
        if (len > 1e-6f) {
            out_planes[idx][0] = a / len;
            out_planes[idx][1] = b / len;
            out_planes[idx][2] = c / len;
            out_planes[idx][3] = d / len;
        } else {
            out_planes[idx][0] = out_planes[idx][1] = out_planes[idx][2] = 0.0f;
            out_planes[idx][3] = 1.0f;
        }
    };

    set_plane(0, r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]); // Left
    set_plane(1, r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]); // Right
    set_plane(2, r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]); // Bottom
    set_plane(3, r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]); // Top
    set_plane(4, r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]); // Near (reverse-Z: z <= w)
    set_plane(5, r2[0], r2[1], r2[2], r2[3]);                                 // Far  (reverse-Z: z >= 0)
}

// Export-safe shader loader: tries precompiled RDShaderFile via ResourceLoader first (works in .pck exports!),
// then falls back to raw .glsl FileAccess compile for unimported CLI runs.
Ref<RDShaderSPIRV> load_shader_spirv_main_thread(const String& path) {
    if (ResourceLoader* rl = ResourceLoader::get_singleton()) {
        Ref<Resource> res = rl->load(path);
        Ref<RDShaderFile> sf = res;
        if (sf.is_valid()) {
            Ref<RDShaderSPIRV> spv = sf->get_spirv();
            if (spv.is_valid()) {
                return spv;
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
        UtilityFunctions::push_error(String("GraniteCompositorEffect: cannot open ") + path);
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
        UtilityFunctions::push_error(String("GraniteCompositorEffect compile error in ") + path + ": " + err);
        return RID();
    }
    return rd->shader_create_from_spirv(spirv);
}

RID create_graphics_shader_from_spirv_or_file(RenderingDevice* rd, const Ref<RDShaderSPIRV>& preloaded, const String& path) {
    if (preloaded.is_valid()) {
        RID rid = rd->shader_create_from_spirv(preloaded);
        if (rid.is_valid()) return rid;
    }
    Ref<FileAccess> f = FileAccess::open(path, FileAccess::READ);
    if (f.is_null()) {
        UtilityFunctions::push_error(String("GraniteCompositorEffect: cannot open ") + path);
        return RID();
    }
    String raw = f->get_as_text();
    f->close();

    const int64_t frag_pos = raw.find("#[fragment]");
    if (frag_pos < 0) {
        UtilityFunctions::push_error(String("GraniteCompositorEffect: missing #[fragment] marker in ") + path);
        return RID();
    }
    String vs = raw.substr(0, frag_pos).replace("#[vertex]\r\n", "").replace("#[vertex]\n", "");
    String fs = raw.substr(frag_pos).replace("#[fragment]\r\n", "").replace("#[fragment]\n", "");

    Ref<RDShaderSource> src;
    src.instantiate();
    src->set_stage_source(RenderingDevice::SHADER_STAGE_VERTEX, vs);
    src->set_stage_source(RenderingDevice::SHADER_STAGE_FRAGMENT, fs);

    Ref<RDShaderSPIRV> spirv = rd->shader_compile_spirv_from_source(src);
    if (spirv.is_null() ||
        !spirv->get_stage_compile_error(RenderingDevice::SHADER_STAGE_VERTEX).is_empty() ||
        !spirv->get_stage_compile_error(RenderingDevice::SHADER_STAGE_FRAGMENT).is_empty()) {
        String verr = spirv.is_valid() ? spirv->get_stage_compile_error(RenderingDevice::SHADER_STAGE_VERTEX) : String("null");
        String ferr = spirv.is_valid() ? spirv->get_stage_compile_error(RenderingDevice::SHADER_STAGE_FRAGMENT) : String("null");
        UtilityFunctions::push_error(String("GraniteCompositorEffect graphics compile error: VS=") + verr + " FS=" + ferr);
        return RID();
    }
    return rd->shader_create_from_spirv(spirv);
}

Ref<RDUniform> make_uniform(RenderingDevice::UniformType type, int32_t binding, const RID& rid) {
    Ref<RDUniform> u;
    u.instantiate();
    u->set_uniform_type(type);
    u->set_binding(binding);
    u->add_id(rid);
    return u;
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

} // namespace

// ============================================================================
// RdState Render-Thread Cleanup (safe against viewport resize auto-free!)
// ============================================================================

void GraniteCompositorEffect::RdState::free_hiz() {
    if (!rd) return;
    if (cull_uniform_set.is_valid() && rd->uniform_set_is_valid(cull_uniform_set)) {
        rd->free_rid(cull_uniform_set);
    }
    cull_uniform_set = RID();
    cull_bound_hiz_tex = RID();

    if (hiz_copy_set.is_valid() && rd->uniform_set_is_valid(hiz_copy_set)) {
        rd->free_rid(hiz_copy_set);
    }
    hiz_copy_set = RID();
    hiz_copy_depth_tex = RID();

    for (const RID& ds : hiz_down_sets) {
        if (ds.is_valid() && rd->uniform_set_is_valid(ds)) {
            rd->free_rid(ds);
        }
    }
    hiz_down_sets.clear();
    for (const RID& v : hiz_mip_views) {
        if (v.is_valid()) rd->free_rid(v);
    }
    hiz_mip_views.clear();
    if (hiz_tex.is_valid()) { rd->free_rid(hiz_tex); hiz_tex = RID(); }
    hiz_size = Vector2i(0, 0);
    hiz_mips = 0;
}

void GraniteCompositorEffect::RdState::free_scene() {
    if (!rd) return;
    if (cull_uniform_set.is_valid() && rd->uniform_set_is_valid(cull_uniform_set)) {
        rd->free_rid(cull_uniform_set);
    }
    cull_uniform_set = RID();
    cull_bound_hiz_tex = RID();

    if (draw_uniform_set.is_valid() && rd->uniform_set_is_valid(draw_uniform_set)) {
        rd->free_rid(draw_uniform_set);
    }
    draw_uniform_set = RID();

    if (vertices_buf.is_valid()) { rd->free_rid(vertices_buf); vertices_buf = RID(); }
    if (groups_buf.is_valid()) { rd->free_rid(groups_buf); groups_buf = RID(); }
    if (clusters_buf.is_valid()) { rd->free_rid(clusters_buf); clusters_buf = RID(); }
    if (instances_buf.is_valid()) { rd->free_rid(instances_buf); instances_buf = RID(); }
    if (cluster_indices_buf.is_valid()) { rd->free_rid(cluster_indices_buf); cluster_indices_buf = RID(); }
    if (visible_stream_buf.is_valid()) { rd->free_rid(visible_stream_buf); visible_stream_buf = RID(); }
    if (indirect_cmd_buf.is_valid()) { rd->free_rid(indirect_cmd_buf); indirect_cmd_buf = RID(); }
    if (counters_buf.is_valid()) { rd->free_rid(counters_buf); counters_buf = RID(); }
    if (cull_ubo.is_valid()) { rd->free_rid(cull_ubo); cull_ubo = RID(); }
    if (draw_ubo.is_valid()) { rd->free_rid(draw_ubo); draw_ubo = RID(); }

    uploaded_generation = 0;
    gpu_cluster_count = 0;
    gpu_instance_count = 0;
    gpu_max_stream_verts = 0;
}

void GraniteCompositorEffect::RdState::free_all() {
    if (!rd) return;
    free_scene();
    free_hiz();

    for (int i = 0; i < kFbCacheSlots; ++i) {
        if (fb_cache[i].fb.is_valid() && rd->framebuffer_is_valid(fb_cache[i].fb)) {
            rd->free_rid(fb_cache[i].fb);
        }
        fb_cache[i] = FbSlot{};
    }

    if (draw_pipeline.is_valid()) { rd->free_rid(draw_pipeline); draw_pipeline = RID(); }
    draw_fb_format = -1;
    if (hiz_copy_pipeline.is_valid()) { rd->free_rid(hiz_copy_pipeline); hiz_copy_pipeline = RID(); }
    if (hiz_down_pipeline.is_valid()) { rd->free_rid(hiz_down_pipeline); hiz_down_pipeline = RID(); }
    if (cull_pipeline.is_valid()) { rd->free_rid(cull_pipeline); cull_pipeline = RID(); }

    if (hiz_copy_shader.is_valid()) { rd->free_rid(hiz_copy_shader); hiz_copy_shader = RID(); }
    if (hiz_down_shader.is_valid()) { rd->free_rid(hiz_down_shader); hiz_down_shader = RID(); }
    if (cull_shader.is_valid()) { rd->free_rid(cull_shader); cull_shader = RID(); }
    if (draw_shader.is_valid()) { rd->free_rid(draw_shader); draw_shader = RID(); }
    if (nearest_sampler.is_valid()) { rd->free_rid(nearest_sampler); nearest_sampler = RID(); }

    shaders_initialized = false;
    shaders_failed = false;
    rd = nullptr;
}

void GraniteCompositorEffect::_enqueue_rd_free(std::shared_ptr<RdState> p_state) {
    if (!p_state || !p_state->rd) return;
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs || rs->get_rendering_device() != p_state->rd) {
        // RenderingServer/RenderingDevice already torn down — detach without dereferencing dangling RD pointer!
        p_state->rd = nullptr;
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_pending_frees_mutex);
        g_pending_frees_storage.push_back(std::move(p_state));
    }
    rs->call_on_render_thread(callable_mp_static(&GraniteCompositorEffect::drain_pending_rd_frees));
}

void GraniteCompositorEffect::drain_pending_rd_frees() {
    std::vector<std::shared_ptr<void>> to_free;
    {
        std::lock_guard<std::mutex> lock(g_pending_frees_mutex);
        to_free.swap(g_pending_frees_storage);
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

void GraniteCompositorEffect::clear_pending_rd_frees_on_shutdown() {
    // Called on the main thread during GDExtension teardown — never call rd->free_rid() from main thread!
    std::vector<std::shared_ptr<void>> to_drop;
    {
        std::lock_guard<std::mutex> lock(g_pending_frees_mutex);
        to_drop.swap(g_pending_frees_storage);
    }
    for (auto& ptr : to_drop) {
        if (auto st = std::static_pointer_cast<RdState>(ptr)) {
            st->rd = nullptr;
        }
    }
}

// ============================================================================
// Lifecycle & Bindings
// ============================================================================

GraniteCompositorEffect::GraniteCompositorEffect() {
    set_effect_callback_type(EFFECT_CALLBACK_TYPE_POST_OPAQUE);
    set_access_resolved_color(true);
    set_access_resolved_depth(true);
    _refresh_global_error_scale();
    if (ProjectSettings* ps = ProjectSettings::get_singleton()) {
        if (!ps->is_connected("settings_changed", Callable(this, "_on_project_settings_changed"))) {
            ps->connect("settings_changed", Callable(this, "_on_project_settings_changed"));
        }
        _settings_connected = true;
    }
}

GraniteCompositorEffect::~GraniteCompositorEffect() {
    if (_settings_connected) {
        if (ProjectSettings* ps = ProjectSettings::get_singleton()) {
            if (ps->is_connected("settings_changed", Callable(this, "_on_project_settings_changed"))) {
                ps->disconnect("settings_changed", Callable(this, "_on_project_settings_changed"));
            }
        }
        _settings_connected = false;
    }
    release_gpu_resources();
}

void GraniteCompositorEffect::_bind_methods() {
    ClassDB::bind_method(D_METHOD("set_granite_scene", "mesh", "transforms"), &GraniteCompositorEffect::set_granite_scene);
    ClassDB::bind_method(D_METHOD("clear_granite_scene"), &GraniteCompositorEffect::clear_granite_scene);

    ClassDB::bind_method(D_METHOD("set_pixel_error_threshold", "pixels"), &GraniteCompositorEffect::set_pixel_error_threshold);
    ClassDB::bind_method(D_METHOD("get_pixel_error_threshold"), &GraniteCompositorEffect::get_pixel_error_threshold);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "pixel_error_threshold", PROPERTY_HINT_RANGE, "0.25,16.0,0.05"), "set_pixel_error_threshold", "get_pixel_error_threshold");

    ClassDB::bind_method(D_METHOD("set_frustum_culling", "enabled"), &GraniteCompositorEffect::set_frustum_culling);
    ClassDB::bind_method(D_METHOD("get_frustum_culling"), &GraniteCompositorEffect::get_frustum_culling);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "frustum_culling"), "set_frustum_culling", "get_frustum_culling");

    ClassDB::bind_method(D_METHOD("set_cone_culling", "enabled"), &GraniteCompositorEffect::set_cone_culling);
    ClassDB::bind_method(D_METHOD("get_cone_culling"), &GraniteCompositorEffect::get_cone_culling);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "cone_culling"), "set_cone_culling", "get_cone_culling");

    ClassDB::bind_method(D_METHOD("set_hiz_occlusion_culling", "enabled"), &GraniteCompositorEffect::set_hiz_occlusion_culling);
    ClassDB::bind_method(D_METHOD("get_hiz_occlusion_culling"), &GraniteCompositorEffect::get_hiz_occlusion_culling);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "hiz_occlusion_culling"), "set_hiz_occlusion_culling", "get_hiz_occlusion_culling");

    ClassDB::bind_method(D_METHOD("set_debug_cluster_colors", "enabled"), &GraniteCompositorEffect::set_debug_cluster_colors);
    ClassDB::bind_method(D_METHOD("get_debug_cluster_colors"), &GraniteCompositorEffect::get_debug_cluster_colors);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "debug_cluster_colors"), "set_debug_cluster_colors", "get_debug_cluster_colors");

    ClassDB::bind_method(D_METHOD("set_max_stream_triangles", "max_triangles"), &GraniteCompositorEffect::set_max_stream_triangles);
    ClassDB::bind_method(D_METHOD("get_max_stream_triangles"), &GraniteCompositorEffect::get_max_stream_triangles);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "max_stream_triangles", PROPERTY_HINT_RANGE, "10000,4000000,10000"), "set_max_stream_triangles", "get_max_stream_triangles");

    ClassDB::bind_method(D_METHOD("set_sun_direction", "direction"), &GraniteCompositorEffect::set_sun_direction);
    ClassDB::bind_method(D_METHOD("get_sun_direction"), &GraniteCompositorEffect::get_sun_direction);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "sun_direction"), "set_sun_direction", "get_sun_direction");

    ClassDB::bind_method(D_METHOD("set_sun_energy", "energy"), &GraniteCompositorEffect::set_sun_energy);
    ClassDB::bind_method(D_METHOD("get_sun_energy"), &GraniteCompositorEffect::get_sun_energy);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "sun_energy", PROPERTY_HINT_RANGE, "0.0,8.0,0.05"), "set_sun_energy", "get_sun_energy");

    ClassDB::bind_method(D_METHOD("set_albedo_tint", "color"), &GraniteCompositorEffect::set_albedo_tint);
    ClassDB::bind_method(D_METHOD("get_albedo_tint"), &GraniteCompositorEffect::get_albedo_tint);
    ADD_PROPERTY(PropertyInfo(Variant::COLOR, "albedo_tint"), "set_albedo_tint", "get_albedo_tint");

    ClassDB::bind_method(D_METHOD("request_stats_readback"), &GraniteCompositorEffect::request_stats_readback);
    ClassDB::bind_method(D_METHOD("get_gpu_stats"), &GraniteCompositorEffect::get_gpu_stats);
    ClassDB::bind_method(D_METHOD("release_gpu_resources"), &GraniteCompositorEffect::release_gpu_resources);
    ClassDB::bind_method(D_METHOD("_on_project_settings_changed"), &GraniteCompositorEffect::_on_project_settings_changed);
    ClassDB::bind_method(D_METHOD("_on_counters_readback", "data"), &GraniteCompositorEffect::_on_counters_readback);
}

void GraniteCompositorEffect::_refresh_global_error_scale() {
    float scale = 1.0f;
    if (ProjectSettings* ps = ProjectSettings::get_singleton()) {
        if (ps->has_setting("granite/rendering/pixel_error_scale")) {
            scale = std::clamp(static_cast<float>(ps->get_setting("granite/rendering/pixel_error_scale")), 0.1f, 8.0f);
        }
    }
    std::lock_guard<std::mutex> lock(_stage_mutex);
    _config.global_error_scale = scale;
}

void GraniteCompositorEffect::_on_project_settings_changed() {
    _refresh_global_error_scale();
}

void GraniteCompositorEffect::_preload_shaders_main_thread() {
    PreloadedShaders pre;
    pre.hiz_copy = load_shader_spirv_main_thread("res://addons/granite/shaders/granite_hiz_copy.glsl");
    pre.hiz_down = load_shader_spirv_main_thread("res://addons/granite/shaders/granite_hiz_downsample.glsl");
    pre.cull = load_shader_spirv_main_thread("res://addons/granite/shaders/granite_indirect_cull.glsl");
    pre.draw = load_shader_spirv_main_thread("res://addons/granite/shaders/granite_indirect_draw.glsl");
    pre.loaded = true;
    std::lock_guard<std::mutex> lock(_stage_mutex);
    _preloaded_shaders = std::move(pre);
}

Error GraniteCompositorEffect::set_granite_scene(const Ref<GraniteMesh>& p_mesh, const TypedArray<Transform3D>& p_transforms) {
    if (p_mesh.is_null() || p_transforms.is_empty()) {
        return ERR_INVALID_PARAMETER;
    }
    if (!p_mesh->is_fully_resident()) {
        UtilityFunctions::push_error("GraniteCompositorEffect::set_granite_scene requires a fully resident GraniteMesh (load via load_granite_file() or flush streaming pages first).");
        return ERR_INVALID_DATA;
    }
    const auto& surfs = p_mesh->get_surfaces_native();
    if (surfs.empty()) {
        return ERR_INVALID_DATA;
    }

    // Preload precompiled RDShaderFile SPIR-V on the main thread (export-safe!)
    bool need_preload = false;
    {
        std::lock_guard<std::mutex> lock(_stage_mutex);
        need_preload = !_preloaded_shaders.loaded;
    }
    if (need_preload) {
        _preload_shaders_main_thread();
    }

    StagedData next;
    uint32_t vert_base = 0;
    uint32_t group_base = 0;
    uint32_t cluster_base = 0;
    uint32_t index_base = 0;

    for (const auto& s : surfs) {
        if (s.vertex_count == 0 || s.groups.empty() || s.clusters.empty()) continue;

        const bool has_norm = s.normals.size() == static_cast<size_t>(s.vertex_count) * 3;
        const bool has_uv = s.uvs.size() == static_cast<size_t>(s.vertex_count) * 2;
        const size_t old_vf = next.vertices_interleaved.size();
        next.vertices_interleaved.resize(old_vf + static_cast<size_t>(s.vertex_count) * 8);
        float* vdst = next.vertices_interleaved.data() + old_vf;

        for (uint32_t i = 0; i < s.vertex_count; ++i) {
            vdst[i * 8 + 0] = s.positions[i * 3 + 0];
            vdst[i * 8 + 1] = s.positions[i * 3 + 1];
            vdst[i * 8 + 2] = s.positions[i * 3 + 2];
            vdst[i * 8 + 3] = has_uv ? s.uvs[i * 2 + 0] : 0.0f;
            vdst[i * 8 + 4] = has_norm ? s.normals[i * 3 + 0] : 0.0f;
            vdst[i * 8 + 5] = has_norm ? s.normals[i * 3 + 1] : 1.0f;
            vdst[i * 8 + 6] = has_norm ? s.normals[i * 3 + 2] : 0.0f;
            vdst[i * 8 + 7] = has_uv ? s.uvs[i * 2 + 1] : 0.0f;
        }

        for (auto g : s.groups) {
            g.cluster_offset += cluster_base;
            next.groups.push_back(g);
        }

        // Flatten resident per-page index buffers into contiguous GPU index pool
        const size_t old_ic = next.cluster_indices.size();
        next.cluster_indices.resize(old_ic + static_cast<size_t>(s.total_cluster_indices), 0u);
        for (size_t pi = 0; pi < s.pages.size(); ++pi) {
            const auto& pd = s.pages[pi];
            const auto& pbuf = s.page_indices[pi];
            for (uint32_t k = 0; k < pd.index_count && k < pbuf.size(); ++k) {
                next.cluster_indices[old_ic + pd.index_offset + k] = pbuf[k] + vert_base;
            }
        }

        for (auto c : s.clusters) {
            c.group_id += group_base;
            if (c.refined_group >= 0) {
                c.refined_group += static_cast<int32_t>(group_base);
            }
            c.index_offset += index_base;
            next.clusters.push_back(c);
        }

        vert_base += s.vertex_count;
        group_base += static_cast<uint32_t>(s.groups.size());
        cluster_base += static_cast<uint32_t>(s.clusters.size());
        index_base += s.total_cluster_indices;
    }

    if (next.clusters.empty() || next.vertices_interleaved.empty()) {
        return ERR_INVALID_DATA;
    }

    const int64_t raw_cnt = p_transforms.size();
    const uint64_t total_jobs = static_cast<uint64_t>(next.clusters.size()) * static_cast<uint64_t>(raw_cnt);
    if (raw_cnt > 1000000 || total_jobs > kMaxGpuClusterJobs) {
        UtilityFunctions::push_error(
            String("GraniteCompositorEffect::set_granite_scene: total cluster*instance jobs (") +
            String::num_int64(static_cast<int64_t>(total_jobs)) +
            ") exceeds TDR safety cap of 67,108,864. Use GraniteClusterBatch3D for mega-instance fields."
        );
        return ERR_INVALID_PARAMETER;
    }
    const uint32_t inst_cnt = static_cast<uint32_t>(raw_cnt);
    next.instance_count = inst_cnt;
    next.instances_16f.resize(static_cast<size_t>(inst_cnt) * 16, 0.0f);
    for (uint32_t i = 0; i < inst_cnt; ++i) {
        const Transform3D xf = p_transforms[static_cast<int64_t>(i)];
        const Basis& b = xf.basis;
        const Vector3& o = xf.origin;
        float* d = next.instances_16f.data() + static_cast<size_t>(i) * 16;
        d[0] = b.rows[0].x; d[1] = b.rows[0].y; d[2]  = b.rows[0].z; d[3]  = o.x;
        d[4] = b.rows[1].x; d[5] = b.rows[1].y; d[6]  = b.rows[1].z; d[7]  = o.y;
        d[8] = b.rows[2].x; d[9] = b.rows[2].y; d[10] = b.rows[2].z; d[11] = o.z;
        const Vector3 scl = b.get_scale();
        d[12] = std::max({std::abs(scl.x), std::abs(scl.y), std::abs(scl.z), 1e-4f});
        d[13] = (b.determinant() < 0.0f) ? -1.0f : 1.0f;
    }
    next.has_scene = true;

    {
        std::lock_guard<std::mutex> lock(_stage_mutex);
        next.upload_generation = _staged.upload_generation + 1;
        _staged = std::move(next);
    }
    return OK;
}

void GraniteCompositorEffect::clear_granite_scene() {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    const uint64_t next_gen = _staged.upload_generation + 1;
    _staged = StagedData{};
    _staged.upload_generation = next_gen;
    _staged.has_scene = false;
}

void GraniteCompositorEffect::release_gpu_resources() {
    std::shared_ptr<RdState> old_state;
    {
        std::lock_guard<std::mutex> lock(_stage_mutex);
        old_state = std::move(_rd_state);
        _telemetry_clusters = 0;
        _telemetry_instances = 0;
        _telemetry_hiz_size = Vector2i(0, 0);
        _telemetry_hiz_mips = 0;
        _readback_in_flight = false;
        // Preserve _staged CPU data so re-enabling/rendering after release re-uploads cleanly!
    }
    if (old_state) {
        _enqueue_rd_free(std::move(old_state));
    }
}

bool GraniteCompositorEffect::_ensure_shaders(RenderingDevice* p_rd, RdState& p_st, const PreloadedShaders& p_pre) {
    if (p_st.shaders_initialized) return true;
    if (p_st.shaders_failed || !p_rd) return false;
    p_st.rd = p_rd;

    p_st.hiz_copy_shader = create_compute_shader_from_spirv_or_file(p_rd, p_pre.hiz_copy, "res://addons/granite/shaders/granite_hiz_copy.glsl");
    p_st.hiz_down_shader = create_compute_shader_from_spirv_or_file(p_rd, p_pre.hiz_down, "res://addons/granite/shaders/granite_hiz_downsample.glsl");
    p_st.cull_shader = create_compute_shader_from_spirv_or_file(p_rd, p_pre.cull, "res://addons/granite/shaders/granite_indirect_cull.glsl");
    p_st.draw_shader = create_graphics_shader_from_spirv_or_file(p_rd, p_pre.draw, "res://addons/granite/shaders/granite_indirect_draw.glsl");

    if (!p_st.hiz_copy_shader.is_valid() || !p_st.hiz_down_shader.is_valid() || !p_st.cull_shader.is_valid() || !p_st.draw_shader.is_valid()) {
        // Only permanently latch failure once main-thread SPIR-V preloading has completed
        if (p_pre.loaded) {
            p_st.shaders_failed = true;
        }
        return false;
    }

    p_st.hiz_copy_pipeline = p_rd->compute_pipeline_create(p_st.hiz_copy_shader);
    p_st.hiz_down_pipeline = p_rd->compute_pipeline_create(p_st.hiz_down_shader);
    p_st.cull_pipeline = p_rd->compute_pipeline_create(p_st.cull_shader);

    Ref<RDSamplerState> samp;
    samp.instantiate();
    samp->set_mag_filter(RenderingDevice::SAMPLER_FILTER_NEAREST);
    samp->set_min_filter(RenderingDevice::SAMPLER_FILTER_NEAREST);
    samp->set_mip_filter(RenderingDevice::SAMPLER_FILTER_NEAREST);
    samp->set_repeat_u(RenderingDevice::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE);
    samp->set_repeat_v(RenderingDevice::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE);
    samp->set_repeat_w(RenderingDevice::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE);
    p_st.nearest_sampler = p_rd->sampler_create(samp);

    if (!p_st.hiz_copy_pipeline.is_valid() || !p_st.hiz_down_pipeline.is_valid() ||
        !p_st.cull_pipeline.is_valid() || !p_st.nearest_sampler.is_valid()) {
        p_st.shaders_failed = true;
        return false;
    }

    p_st.shaders_initialized = true;
    return true;
}

bool GraniteCompositorEffect::_ensure_hiz_pyramid(RenderingDevice* p_rd, RdState& p_st, const Vector2i& p_scene_size) {
    // Power-of-Two Mip 0 covering ceil(scene_size / 2) with exact 2:1 uniform stride and 0.0 far padding!
    const int32_t valid_w = std::max((p_scene_size.x + 1) / 2, 1);
    const int32_t valid_h = std::max((p_scene_size.y + 1) / 2, 1);
    const Vector2i target(next_pow2(valid_w), next_pow2(valid_h));
    if (p_st.hiz_tex.is_valid() && p_st.hiz_size == target) {
        return true;
    }
    p_st.free_hiz();

    // Full mip chain all the way to 1x1 (no 10-mip cap — handles 4K & 8K cleanly!)
    uint32_t mips = 1;
    int32_t mx = std::max(target.x, target.y);
    while (mx > 1) {
        mx = std::max(mx / 2, 1);
        mips++;
    }

    Ref<RDTextureFormat> fmt;
    fmt.instantiate();
    fmt->set_texture_type(RenderingDevice::TEXTURE_TYPE_2D);
    fmt->set_format(RenderingDevice::DATA_FORMAT_R32_SFLOAT);
    fmt->set_width(static_cast<uint32_t>(target.x));
    fmt->set_height(static_cast<uint32_t>(target.y));
    fmt->set_mipmaps(mips);
    fmt->set_usage_bits(
        RenderingDevice::TEXTURE_USAGE_STORAGE_BIT |
        RenderingDevice::TEXTURE_USAGE_SAMPLING_BIT |
        RenderingDevice::TEXTURE_USAGE_CAN_COPY_TO_BIT
    );

    Ref<RDTextureView> view;
    view.instantiate();
    p_st.hiz_tex = p_rd->texture_create(fmt, view);
    if (!p_st.hiz_tex.is_valid()) {
        return false;
    }

    // Clear all mips to 0.0 (reverse-Z far) immediately so image layout is always valid even if Hi-Z starts disabled!
    p_rd->texture_clear(p_st.hiz_tex, Color(0.0f, 0.0f, 0.0f, 0.0f), 0, mips, 0, 1);

    p_st.hiz_mip_views.resize(mips);
    for (uint32_t m = 0; m < mips; ++m) {
        Ref<RDTextureView> mv;
        mv.instantiate();
        p_st.hiz_mip_views[m] = p_rd->texture_create_shared_from_slice(mv, p_st.hiz_tex, 0, m, 1, RenderingDevice::TEXTURE_SLICE_2D);
        if (!p_st.hiz_mip_views[m].is_valid()) {
            p_st.free_hiz();
            return false;
        }
    }

    p_st.hiz_size = target;
    p_st.hiz_mips = mips;

    p_st.hiz_down_sets.resize(mips > 1 ? (mips - 1) : 0);
    for (uint32_t m = 1; m < mips; ++m) {
        TypedArray<RDUniform> du;
        du.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_IMAGE, 0, p_st.hiz_mip_views[m - 1]));
        du.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_IMAGE, 1, p_st.hiz_mip_views[m]));
        p_st.hiz_down_sets[m - 1] = p_rd->uniform_set_create(du, p_st.hiz_down_shader, 0);
        if (!p_st.hiz_down_sets[m - 1].is_valid()) {
            p_st.free_hiz();
            return false;
        }
    }
    return true;
}

bool GraniteCompositorEffect::_ensure_stream_buffer(RenderingDevice* p_rd, RdState& p_st, uint32_t p_target_verts) {
    if (p_st.visible_stream_buf.is_valid() && p_st.gpu_max_stream_verts == p_target_verts) {
        return true;
    }
    if (p_st.cull_uniform_set.is_valid() && p_rd->uniform_set_is_valid(p_st.cull_uniform_set)) {
        p_rd->free_rid(p_st.cull_uniform_set);
    }
    p_st.cull_uniform_set = RID();
    p_st.cull_bound_hiz_tex = RID();

    if (p_st.draw_uniform_set.is_valid() && p_rd->uniform_set_is_valid(p_st.draw_uniform_set)) {
        p_rd->free_rid(p_st.draw_uniform_set);
    }
    p_st.draw_uniform_set = RID();

    if (p_st.visible_stream_buf.is_valid()) {
        p_rd->free_rid(p_st.visible_stream_buf);
        p_st.visible_stream_buf = RID();
    }

    // 16 bytes per vertex (uvec4: vid, inst_id, cluster_id, pad)
    const uint64_t stream_bytes = static_cast<uint64_t>(p_target_verts) * 16ULL;
    if (stream_bytes > 512ULL * 1024ULL * 1024ULL) {
        return false;
    }
    p_st.visible_stream_buf = p_rd->storage_buffer_create(static_cast<uint32_t>(stream_bytes));
    if (!p_st.visible_stream_buf.is_valid()) {
        return false;
    }
    p_st.gpu_max_stream_verts = p_target_verts;

    TypedArray<RDUniform> draw_uniforms;
    draw_uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 0, p_st.vertices_buf));
    draw_uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 1, p_st.instances_buf));
    draw_uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 2, p_st.visible_stream_buf));
    draw_uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_UNIFORM_BUFFER, 3, p_st.draw_ubo));
    p_st.draw_uniform_set = p_rd->uniform_set_create(draw_uniforms, p_st.draw_shader, 0);
    return p_st.draw_uniform_set.is_valid();
}

bool GraniteCompositorEffect::_upload_staged_buffers(RenderingDevice* p_rd, RdState& p_st, const RenderConfig& p_cfg) {
    StagedData snapshot;
    bool need_upload = false;
    {
        std::lock_guard<std::mutex> lock(_stage_mutex);
        if (!_staged.has_scene) {
            if (p_st.gpu_cluster_count > 0) {
                p_st.free_scene();
            }
            return false;
        }
        if (p_st.uploaded_generation != _staged.upload_generation) {
            // Copy staged data (keeps CPU backup intact so release_gpu_resources() + re-render works!)
            snapshot = _staged;
            need_upload = true;
        }
    }

    const uint32_t target_stream_verts = static_cast<uint32_t>(std::clamp(p_cfg.max_stream_triangles, 10000, 4000000)) * 3u;

    if (!need_upload) {
        if (p_st.gpu_cluster_count == 0 || p_st.gpu_instance_count == 0) {
            return false;
        }
        if (p_st.gpu_max_stream_verts != target_stream_verts) {
            if (!_ensure_stream_buffer(p_rd, p_st, target_stream_verts)) {
                p_st.free_scene();
                return false;
            }
        }
        return p_st.draw_uniform_set.is_valid();
    }

    p_st.free_scene();
    if (snapshot.clusters.empty() || snapshot.instance_count == 0) {
        return false;
    }

    PackedByteArray v_bytes = make_bytes(snapshot.vertices_interleaved.data(), snapshot.vertices_interleaved.size() * sizeof(float));
    PackedByteArray g_bytes = make_bytes(snapshot.groups.data(), snapshot.groups.size() * sizeof(granite::GroupGpu));
    PackedByteArray c_bytes = make_bytes(snapshot.clusters.data(), snapshot.clusters.size() * sizeof(granite::ClusterGpu));
    PackedByteArray i_bytes = make_bytes(snapshot.instances_16f.data(), snapshot.instances_16f.size() * sizeof(float));
    PackedByteArray idx_bytes = make_bytes(snapshot.cluster_indices.data(), snapshot.cluster_indices.size() * sizeof(uint32_t));

    granite::DrawIndirectCmd init_cmd{0u, 1u, 0u, 0u};
    uint32_t zero_cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    IndirectCullUbo cull_ubo = {};
    IndirectDrawUbo draw_ubo = {};

    p_st.vertices_buf = p_rd->storage_buffer_create(static_cast<uint32_t>(v_bytes.size()), v_bytes);
    p_st.groups_buf = p_rd->storage_buffer_create(static_cast<uint32_t>(g_bytes.size()), g_bytes);
    p_st.clusters_buf = p_rd->storage_buffer_create(static_cast<uint32_t>(c_bytes.size()), c_bytes);
    p_st.instances_buf = p_rd->storage_buffer_create(static_cast<uint32_t>(i_bytes.size()), i_bytes);
    p_st.cluster_indices_buf = p_rd->storage_buffer_create(static_cast<uint32_t>(idx_bytes.size()), idx_bytes);
    p_st.indirect_cmd_buf = p_rd->storage_buffer_create(
        sizeof(granite::DrawIndirectCmd),
        make_bytes(&init_cmd, sizeof(init_cmd)),
        RenderingDevice::STORAGE_BUFFER_USAGE_DISPATCH_INDIRECT
    );
    p_st.counters_buf = p_rd->storage_buffer_create(sizeof(zero_cnt), make_bytes(zero_cnt, sizeof(zero_cnt)));
    p_st.cull_ubo = p_rd->uniform_buffer_create(sizeof(cull_ubo), make_bytes(&cull_ubo, sizeof(cull_ubo)));
    p_st.draw_ubo = p_rd->uniform_buffer_create(sizeof(draw_ubo), make_bytes(&draw_ubo, sizeof(draw_ubo)));

    if (!p_st.vertices_buf.is_valid() || !p_st.groups_buf.is_valid() || !p_st.clusters_buf.is_valid() ||
        !p_st.instances_buf.is_valid() || !p_st.cluster_indices_buf.is_valid() ||
        !p_st.indirect_cmd_buf.is_valid() || !p_st.counters_buf.is_valid() ||
        !p_st.cull_ubo.is_valid() || !p_st.draw_ubo.is_valid()) {
        UtilityFunctions::push_error("GraniteCompositorEffect: failed creating GPU storage/uniform buffers.");
        p_st.free_scene();
        return false;
    }

    if (!_ensure_stream_buffer(p_rd, p_st, target_stream_verts)) {
        UtilityFunctions::push_error("GraniteCompositorEffect: failed creating visible stream buffer or draw uniform set.");
        p_st.free_scene();
        return false;
    }

    p_st.gpu_cluster_count = static_cast<uint32_t>(snapshot.clusters.size());
    p_st.gpu_instance_count = snapshot.instance_count;
    p_st.uploaded_generation = snapshot.upload_generation;
    return true;
}

bool GraniteCompositorEffect::_ensure_draw_pipeline(RenderingDevice* p_rd, RdState& p_st, int64_t p_fb_format) {
    if (p_st.draw_pipeline.is_valid() && p_st.draw_fb_format == p_fb_format) {
        return true;
    }
    if (p_st.draw_pipeline.is_valid()) {
        p_rd->free_rid(p_st.draw_pipeline);
        p_st.draw_pipeline = RID();
    }

    Ref<RDPipelineRasterizationState> rast;
    rast.instantiate();
    rast->set_cull_mode(RenderingDevice::POLYGON_CULL_BACK);
    rast->set_front_face(RenderingDevice::POLYGON_FRONT_FACE_CLOCKWISE);

    Ref<RDPipelineMultisampleState> ms;
    ms.instantiate();

    Ref<RDPipelineDepthStencilState> ds;
    ds.instantiate();
    ds->set_enable_depth_test(true);
    ds->set_enable_depth_write(true);
    ds->set_depth_compare_operator(RenderingDevice::COMPARE_OP_GREATER_OR_EQUAL);

    Ref<RDPipelineColorBlendStateAttachment> att;
    att.instantiate();
    att->set_enable_blend(false);

    Ref<RDPipelineColorBlendState> blend;
    blend.instantiate();
    TypedArray<RDPipelineColorBlendStateAttachment> atts;
    atts.push_back(att);
    blend->set_attachments(atts);

    p_st.draw_pipeline = p_rd->render_pipeline_create(
        p_st.draw_shader,
        p_fb_format,
        RenderingDevice::INVALID_FORMAT_ID,
        RenderingDevice::RENDER_PRIMITIVE_TRIANGLES,
        rast,
        ms,
        ds,
        blend
    );
    p_st.draw_fb_format = p_st.draw_pipeline.is_valid() ? p_fb_format : -1;
    return p_st.draw_pipeline.is_valid();
}

RID GraniteCompositorEffect::_get_or_create_fb(RenderingDevice* p_rd, RdState& p_st, const RID& p_color_tex, const RID& p_depth_tex) {
    for (int i = 0; i < RdState::kFbCacheSlots; ++i) {
        auto& slot = p_st.fb_cache[i];
        if (slot.color_tex == p_color_tex && slot.depth_tex == p_depth_tex) {
            if (slot.fb.is_valid() && p_rd->framebuffer_is_valid(slot.fb)) {
                return slot.fb;
            }
            slot.fb = RID();
        }
    }

    const int idx = p_st.fb_next_evict;
    p_st.fb_next_evict = (p_st.fb_next_evict + 1) % RdState::kFbCacheSlots;
    auto& slot = p_st.fb_cache[idx];
    if (slot.fb.is_valid() && p_rd->framebuffer_is_valid(slot.fb)) {
        p_rd->free_rid(slot.fb);
    }
    slot = RdState::FbSlot{};

    TypedArray<RID> fb_texs;
    fb_texs.push_back(p_color_tex);
    fb_texs.push_back(p_depth_tex);
    slot.fb = p_rd->framebuffer_create(fb_texs);
    slot.color_tex = p_color_tex;
    slot.depth_tex = p_depth_tex;
    return slot.fb;
}

void GraniteCompositorEffect::_on_counters_readback(const PackedByteArray& p_data) {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    _readback_in_flight = false;
    if (p_data.size() >= static_cast<int64_t>(sizeof(_last_counters))) {
        std::memcpy(_last_counters, p_data.ptr(), sizeof(_last_counters));
    }
}

void GraniteCompositorEffect::_render_callback(int32_t p_effect_callback_type, RenderData* p_render_data) {
    if (!p_render_data) return;
    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs) return;
    RenderingDevice* rd = rs->get_rendering_device();
    if (!rd) return;

    // Acquire local shared_ptr to RdState + snapshot RenderConfig under _stage_mutex (100% thread-safe!)
    std::shared_ptr<RdState> st;
    RenderConfig cfg;
    PreloadedShaders pre;
    bool has_scene = false;
    {
        std::lock_guard<std::mutex> lock(_stage_mutex);
        has_scene = _staged.has_scene;
        if (!has_scene && (!_rd_state || _rd_state->gpu_cluster_count == 0)) {
            return; // Avoid running _ensure_shaders() before set_granite_scene() preloads SPIR-V in exported .pck builds!
        }
        if (!_rd_state) {
            _rd_state = std::make_shared<RdState>();
        }
        st = _rd_state;
        cfg = _config;
        pre = _preloaded_shaders;
    }

    if (!has_scene) {
        st->free_scene();
        return;
    }
    if (!_ensure_shaders(rd, *st, pre)) return;
    if (!_upload_staged_buffers(rd, *st, cfg)) return;

    Ref<RenderSceneBuffers> base_bufs = p_render_data->get_render_scene_buffers();
    auto* scene_bufs = Object::cast_to<RenderSceneBuffersRD>(base_bufs.ptr());
    RenderSceneData* scene_data = p_render_data->get_render_scene_data();
    if (!scene_bufs || !scene_data) return;

    // MSAA guard: resolved targets are overwritten by MSAA resolve if MSAA is enabled
    if (scene_bufs->get_msaa_3d() != RenderingServer::VIEWPORT_MSAA_DISABLED) {
        bool should_warn = false;
        {
            std::lock_guard<std::mutex> lock(_stage_mutex);
            if (!_msaa_warned) {
                _msaa_warned = true;
                should_warn = true;
            }
        }
        if (should_warn) {
            UtilityFunctions::push_warning("GraniteCompositorEffect: MSAA 3D is enabled; skipping experimental indirect compositor pass (disable MSAA 3D or use GraniteMeshInstance3D/GraniteClusterBatch3D).");
        }
        return;
    }

    const Vector2i internal_size = scene_bufs->get_internal_size();
    if (internal_size.x <= 0 || internal_size.y <= 0) return;

    const RID color_tex = scene_bufs->get_color_layer(0);
    const RID depth_tex = scene_bufs->get_depth_layer(0);
    if (!color_tex.is_valid() || !depth_tex.is_valid()) return;

    if (!_ensure_hiz_pyramid(rd, *st, internal_size)) return;

    // 1. Build Conservative Power-of-Two Reverse-Z Hi-Z Pyramid from resolved scene depth (Pass 1)
    if (cfg.hiz_occlusion_culling) {
        const bool copy_set_ok = st->hiz_copy_set.is_valid() && rd->uniform_set_is_valid(st->hiz_copy_set);
        if (!copy_set_ok || st->hiz_copy_depth_tex != depth_tex) {
            if (copy_set_ok) {
                rd->free_rid(st->hiz_copy_set);
            }
            st->hiz_copy_set = RID();
            TypedArray<RDUniform> copy_u;
            copy_u.push_back(make_sampler_uniform(0, st->nearest_sampler, depth_tex));
            copy_u.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_IMAGE, 1, st->hiz_mip_views[0]));
            st->hiz_copy_set = rd->uniform_set_create(copy_u, st->hiz_copy_shader, 0);
            st->hiz_copy_depth_tex = depth_tex;
        }

        int64_t cl = rd->compute_list_begin();
        if (st->hiz_copy_set.is_valid()) {
            int32_t pc[4] = {internal_size.x, internal_size.y, st->hiz_size.x, st->hiz_size.y};
            rd->compute_list_bind_compute_pipeline(cl, st->hiz_copy_pipeline);
            rd->compute_list_bind_uniform_set(cl, st->hiz_copy_set, 0);
            rd->compute_list_set_push_constant(cl, make_bytes(pc, sizeof(pc)), sizeof(pc));
            rd->compute_list_dispatch(cl, static_cast<uint32_t>((st->hiz_size.x + 7) / 8), static_cast<uint32_t>((st->hiz_size.y + 7) / 8), 1);
            rd->compute_list_add_barrier(cl);
        }

        Vector2i src_sz = st->hiz_size;
        for (uint32_t m = 1; m < st->hiz_mips; ++m) {
            Vector2i dst_sz(std::max(src_sz.x / 2, 1), std::max(src_sz.y / 2, 1));
            const RID& dset = st->hiz_down_sets[m - 1];
            if (dset.is_valid()) {
                int32_t pc[4] = {src_sz.x, src_sz.y, dst_sz.x, dst_sz.y};
                rd->compute_list_bind_compute_pipeline(cl, st->hiz_down_pipeline);
                rd->compute_list_bind_uniform_set(cl, dset, 0);
                rd->compute_list_set_push_constant(cl, make_bytes(pc, sizeof(pc)), sizeof(pc));
                rd->compute_list_dispatch(cl, static_cast<uint32_t>((dst_sz.x + 7) / 8), static_cast<uint32_t>((dst_sz.y + 7) / 8), 1);
                rd->compute_list_add_barrier(cl);
            }
            src_sz = dst_sz;
        }
        rd->compute_list_end();
    }

    // 2. Compute exact camera View-Projection & update GPU Cull + Draw UBOs
    const Transform3D cam_xf = scene_data->get_cam_transform();
    const Projection cam_proj = scene_data->get_cam_projection();
    const Projection view_mat(cam_xf.affine_inverse());
    const Projection view_proj = cam_proj * view_mat;
    const bool is_ortho = (std::abs(cam_proj.columns[3].w - 1.0f) < 1e-4f && std::abs(cam_proj.columns[2].w) < 1e-4f);
    const float proj_y = std::max(std::abs(cam_proj.columns[1].y), 1e-4f);

    IndirectCullUbo cull_u = {};
    write_projection_col_major(view_proj, cull_u.view_proj);
    write_projection_col_major(view_mat, cull_u.view_mat);
    cull_u.proj_params[0] = cam_proj.columns[0].x;
    cull_u.proj_params[1] = cam_proj.columns[1].y;
    cull_u.proj_params[2] = cam_proj.columns[2].z;
    cull_u.proj_params[3] = cam_proj.columns[3].z;
    cull_u.proj_offs[0] = cam_proj.columns[2].x;
    cull_u.proj_offs[1] = cam_proj.columns[2].y;
    cull_u.proj_offs[2] = 0.0f;
    cull_u.proj_offs[3] = 0.0f;
    cull_u.cam_x = cam_xf.origin.x;
    cull_u.cam_y = cam_xf.origin.y;
    cull_u.cam_z = cam_xf.origin.z;
    cull_u.proj_half = proj_y * 0.5f;
    cull_u.error_threshold = (cfg.pixel_error_threshold * cfg.global_error_scale) / static_cast<float>(std::max(internal_size.y, 1));
    cull_u.znear_world = extract_reverse_z_near(cam_proj);
    cull_u.ortho_half_height = is_ortho ? (1.0f / proj_y) : 1.0f;
    cull_u.is_ortho = is_ortho ? 1.0f : 0.0f;
    cull_u.cluster_count = st->gpu_cluster_count;
    cull_u.instance_count = st->gpu_instance_count;
    cull_u.flags = (cfg.frustum_culling ? 1u : 0u) | ((cfg.cone_culling && !is_ortho) ? 2u : 0u) | (cfg.hiz_occlusion_culling ? 4u : 0u);
    cull_u.max_stream_verts = st->gpu_max_stream_verts;
    cull_u.scene_w = static_cast<uint32_t>(internal_size.x);
    cull_u.scene_h = static_cast<uint32_t>(internal_size.y);
    cull_u.hiz_mip_count = st->hiz_mips;
    extract_frustum_planes(view_proj, cull_u.frustum_planes);

    granite::DrawIndirectCmd reset_cmd{0u, 1u, 0u, 0u};
    uint32_t zero_cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    rd->buffer_update(st->indirect_cmd_buf, 0, sizeof(reset_cmd), make_bytes(&reset_cmd, sizeof(reset_cmd)));
    rd->buffer_update(st->counters_buf, 0, sizeof(zero_cnt), make_bytes(zero_cnt, sizeof(zero_cnt)));
    rd->buffer_update(st->cull_ubo, 0, sizeof(cull_u), make_bytes(&cull_u, sizeof(cull_u)));

    const bool cull_set_ok = st->cull_uniform_set.is_valid() && rd->uniform_set_is_valid(st->cull_uniform_set);
    if (!cull_set_ok || st->cull_bound_hiz_tex != st->hiz_tex) {
        if (cull_set_ok) {
            rd->free_rid(st->cull_uniform_set);
        }
        st->cull_uniform_set = RID();
        TypedArray<RDUniform> cull_u_arr;
        cull_u_arr.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 0, st->groups_buf));
        cull_u_arr.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 1, st->clusters_buf));
        cull_u_arr.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 2, st->instances_buf));
        cull_u_arr.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 3, st->cluster_indices_buf));
        cull_u_arr.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 4, st->visible_stream_buf));
        cull_u_arr.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 5, st->indirect_cmd_buf));
        cull_u_arr.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 6, st->counters_buf));
        cull_u_arr.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_UNIFORM_BUFFER, 7, st->cull_ubo));
        cull_u_arr.push_back(make_sampler_uniform(8, st->nearest_sampler, st->hiz_tex));
        st->cull_uniform_set = rd->uniform_set_create(cull_u_arr, st->cull_shader, 0);
        st->cull_bound_hiz_tex = st->hiz_tex;
    }
    if (!st->cull_uniform_set.is_valid()) return;

    // 2D Chunked Compute Dispatch: strictly <= 65535 groups per dimension (100% D3D12 + Vulkan compliant!)
    int64_t cl_cull = rd->compute_list_begin();
    rd->compute_list_bind_compute_pipeline(cl_cull, st->cull_pipeline);
    rd->compute_list_bind_uniform_set(cl_cull, st->cull_uniform_set, 0);
    for (uint32_t inst_base = 0; inst_base < st->gpu_instance_count; inst_base += kMaxGroupsPerDim) {
        const uint32_t inst_chunk = std::min(kMaxGroupsPerDim, st->gpu_instance_count - inst_base);
        for (uint32_t cls_base = 0; cls_base < st->gpu_cluster_count; cls_base += kMaxClustersPerChunk) {
            const uint32_t cls_chunk = std::min(kMaxClustersPerChunk, st->gpu_cluster_count - cls_base);
            const uint32_t groups_x = (cls_chunk + 63u) / 64u;
            uint32_t pc[4] = {cls_base, inst_base, 0u, 0u};
            rd->compute_list_set_push_constant(cl_cull, make_bytes(pc, sizeof(pc)), sizeof(pc));
            rd->compute_list_dispatch(cl_cull, groups_x, inst_chunk, 1);
        }
    }
    rd->compute_list_end();

    // 3. Pass 3: SINGLE Zero-CPU GPU Indirect Draw into Godot's Color + Reverse-Z Depth Framebuffer!
    const RID fb = _get_or_create_fb(rd, *st, color_tex, depth_tex);
    if (!fb.is_valid()) return;

    const int64_t fb_fmt = rd->framebuffer_get_format(fb);
    if (!_ensure_draw_pipeline(rd, *st, fb_fmt)) return;

    IndirectDrawUbo draw_u = {};
    write_projection_col_major(view_proj, draw_u.view_proj);
    const Vector3 sn = cfg.sun_direction.length_squared() > 1e-6f ? cfg.sun_direction.normalized() : Vector3(0.45f, 0.78f, 0.42f);
    draw_u.sun_x = sn.x; draw_u.sun_y = sn.y; draw_u.sun_z = sn.z;
    draw_u.sun_energy = cfg.sun_energy;
    draw_u.alb_r = cfg.albedo_tint.r; draw_u.alb_g = cfg.albedo_tint.g; draw_u.alb_b = cfg.albedo_tint.b;
    draw_u.debug_mode = cfg.debug_cluster_colors ? 1.0f : 0.0f;
    rd->buffer_update(st->draw_ubo, 0, sizeof(draw_u), make_bytes(&draw_u, sizeof(draw_u)));

    int64_t dl = rd->draw_list_begin(fb, RenderingDevice::DRAW_DEFAULT_ALL);
    rd->draw_list_bind_render_pipeline(dl, st->draw_pipeline);
    rd->draw_list_bind_uniform_set(dl, st->draw_uniform_set, 0);
    rd->draw_list_draw_indirect(dl, false, st->indirect_cmd_buf, 0, 1, sizeof(granite::DrawIndirectCmd));
    rd->draw_list_end();

    // Update synchronized telemetry & schedule async (non-stalling!) counter readback when requested
    bool do_async_readback = false;
    {
        std::lock_guard<std::mutex> lock(_stage_mutex);
        _frames_rendered++;
        _telemetry_clusters = st->gpu_cluster_count;
        _telemetry_instances = st->gpu_instance_count;
        _telemetry_hiz_size = st->hiz_size;
        _telemetry_hiz_mips = st->hiz_mips;
        if (_readback_requested && !_readback_in_flight) {
            _readback_requested = false;
            _readback_in_flight = true;
            do_async_readback = true;
        }
    }
    if (do_async_readback) {
        const Error err = rd->buffer_get_data_async(
            st->counters_buf,
            Callable(this, "_on_counters_readback"),
            0,
            sizeof(_last_counters)
        );
        if (err != OK) {
            std::lock_guard<std::mutex> lock(_stage_mutex);
            _readback_in_flight = false;
        }
    }
}

void GraniteCompositorEffect::set_pixel_error_threshold(float p_px) {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    _config.pixel_error_threshold = std::clamp(p_px, 0.1f, 64.0f);
}
float GraniteCompositorEffect::get_pixel_error_threshold() const {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    return _config.pixel_error_threshold;
}

void GraniteCompositorEffect::set_frustum_culling(bool p_enabled) {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    _config.frustum_culling = p_enabled;
}
bool GraniteCompositorEffect::get_frustum_culling() const {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    return _config.frustum_culling;
}

void GraniteCompositorEffect::set_cone_culling(bool p_enabled) {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    _config.cone_culling = p_enabled;
}
bool GraniteCompositorEffect::get_cone_culling() const {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    return _config.cone_culling;
}

void GraniteCompositorEffect::set_hiz_occlusion_culling(bool p_enabled) {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    _config.hiz_occlusion_culling = p_enabled;
}
bool GraniteCompositorEffect::get_hiz_occlusion_culling() const {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    return _config.hiz_occlusion_culling;
}

void GraniteCompositorEffect::set_debug_cluster_colors(bool p_enabled) {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    _config.debug_cluster_colors = p_enabled;
}
bool GraniteCompositorEffect::get_debug_cluster_colors() const {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    return _config.debug_cluster_colors;
}

void GraniteCompositorEffect::set_max_stream_triangles(int32_t p_max_tris) {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    _config.max_stream_triangles = std::clamp(p_max_tris, 10000, 4000000);
}
int32_t GraniteCompositorEffect::get_max_stream_triangles() const {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    return _config.max_stream_triangles;
}

void GraniteCompositorEffect::set_sun_direction(const Vector3& p_dir) {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    _config.sun_direction = p_dir;
}
Vector3 GraniteCompositorEffect::get_sun_direction() const {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    return _config.sun_direction;
}

void GraniteCompositorEffect::set_sun_energy(float p_energy) {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    _config.sun_energy = std::clamp(p_energy, 0.0f, 16.0f);
}
float GraniteCompositorEffect::get_sun_energy() const {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    return _config.sun_energy;
}

void GraniteCompositorEffect::set_albedo_tint(const Color& p_color) {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    _config.albedo_tint = p_color;
}
Color GraniteCompositorEffect::get_albedo_tint() const {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    return _config.albedo_tint;
}

void GraniteCompositorEffect::request_stats_readback() {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    _readback_requested = true;
}

Dictionary GraniteCompositorEffect::get_gpu_stats() const {
    std::lock_guard<std::mutex> lock(_stage_mutex);
    const uint64_t total_jobs = static_cast<uint64_t>(_telemetry_clusters) * static_cast<uint64_t>(_telemetry_instances);
    Dictionary d;
    d["frames_rendered"] = static_cast<int64_t>(_frames_rendered);
    d["gpu_clusters"] = static_cast<int64_t>(_telemetry_clusters);
    d["gpu_instances"] = static_cast<int64_t>(_telemetry_instances);
    d["total_jobs"] = static_cast<int64_t>(total_jobs);
    d["hiz_size"] = _telemetry_hiz_size;
    d["hiz_mips"] = static_cast<int64_t>(_telemetry_hiz_mips);
    d["active_clusters"] = static_cast<int64_t>(_last_counters[0]);
    d["active_triangles"] = static_cast<int64_t>(_last_counters[1]);
    d["frustum_culled"] = static_cast<int64_t>(_last_counters[2]);
    d["cone_culled"] = static_cast<int64_t>(_last_counters[3]);
    d["hiz_culled"] = static_cast<int64_t>(_last_counters[4]);
    d["overflow_dropped"] = static_cast<int64_t>(_last_counters[5]);
    return d;
}

} // namespace godot
