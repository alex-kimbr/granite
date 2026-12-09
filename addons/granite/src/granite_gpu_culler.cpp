#include "granite_gpu_culler.h"

#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/rd_shader_file.hpp>
#include <godot_cpp/classes/rd_shader_source.hpp>
#include <godot_cpp/classes/rd_shader_spirv.hpp>
#include <godot_cpp/classes/rd_uniform.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/resource_loader.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/plane.hpp>
#include <godot_cpp/variant/projection.hpp>
#include <godot_cpp/variant/typed_array.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace godot {

namespace {

inline constexpr uint32_t kMaxGroupsPerDim = 65535u;
inline constexpr uint32_t kMaxClustersPerChunk = kMaxGroupsPerDim * 64u;
// Hard TDR safety cap on single-submit synchronous GPU compute jobs (64M jobs)
inline constexpr uint64_t kMaxGpuClusterJobs = 64ULL * 1024ULL * 1024ULL;

struct alignas(16) InstanceGpu {
    float row0[4];
    float row1[4];
    float row2[4];
    float scale_meta[4]; // x = max_scale, y = det_sign (+1 or -1)
};
static_assert(sizeof(InstanceGpu) == 64, "InstanceGpu must match std430 layout");

struct alignas(16) CullUniformBlock {
    float cam_x, cam_y, cam_z, proj_half;
    float error_threshold, znear_world, ortho_half_height, is_ortho;
    uint32_t cluster_count;
    uint32_t instance_count;
    uint32_t flags;
    uint32_t max_cmds;
    float frustum_planes[6][4];
};
static_assert(sizeof(CullUniformBlock) == 144, "CullUniformBlock must match std140 layout");

PackedByteArray bytes_from_raw(const void* data, size_t size) {
    PackedByteArray out;
    out.resize(static_cast<int64_t>(size));
    if (size > 0 && data) {
        std::memcpy(out.ptrw(), data, size);
    }
    return out;
}

InstanceGpu pack_instance(const Transform3D& xf) {
    InstanceGpu g = {};
    const Basis& b = xf.basis;
    const Vector3& o = xf.origin;
    g.row0[0] = b.rows[0].x; g.row0[1] = b.rows[0].y; g.row0[2] = b.rows[0].z; g.row0[3] = o.x;
    g.row1[0] = b.rows[1].x; g.row1[1] = b.rows[1].y; g.row1[2] = b.rows[1].z; g.row1[3] = o.y;
    g.row2[0] = b.rows[2].x; g.row2[1] = b.rows[2].y; g.row2[2] = b.rows[2].z; g.row2[3] = o.z;
    const Vector3 scl = b.get_scale();
    g.scale_meta[0] = std::max({std::abs(scl.x), std::abs(scl.y), std::abs(scl.z), 1e-4f});
    g.scale_meta[1] = (b.determinant() < 0.0f) ? -1.0f : 1.0f;
    return g;
}

} // namespace

GraniteGpuCuller::~GraniteGpuCuller() {
    _cleanup_all();
}

void GraniteGpuCuller::_bind_methods() {
    ClassDB::bind_method(
        D_METHOD("initialize", "shader_path"),
        &GraniteGpuCuller::initialize,
        DEFVAL("res://addons/granite/shaders/granite_cull.glsl")
    );
    ClassDB::bind_method(
        D_METHOD("upload_surface", "mesh", "surface_index"),
        &GraniteGpuCuller::upload_surface,
        DEFVAL(0)
    );
    ClassDB::bind_method(
        D_METHOD("upload_surface_instances", "mesh", "surface_index", "transforms"),
        &GraniteGpuCuller::upload_surface_instances
    );
    ClassDB::bind_method(
        D_METHOD("dispatch_and_readback", "cam_world", "fov_deg", "viewport_height", "pixel_error", "cone_cull"),
        &GraniteGpuCuller::dispatch_and_readback,
        DEFVAL(70.0f),
        DEFVAL(1080.0f),
        DEFVAL(1.5f),
        DEFVAL(false)
    );
    ClassDB::bind_method(
        D_METHOD("dispatch_for_camera", "camera", "viewport_height", "pixel_error", "frustum_cull", "cone_cull"),
        &GraniteGpuCuller::dispatch_for_camera,
        DEFVAL(1080.0f),
        DEFVAL(1.5f),
        DEFVAL(true),
        DEFVAL(true)
    );
    ClassDB::bind_method(D_METHOD("is_ready"), &GraniteGpuCuller::is_ready);
    ClassDB::bind_method(D_METHOD("get_total_job_count"), &GraniteGpuCuller::get_total_job_count);
    ClassDB::bind_method(D_METHOD("release"), &GraniteGpuCuller::release);
}

void GraniteGpuCuller::_cleanup_buffers() {
    if (!_rd) return;
    if (_uniform_set.is_valid() && _rd->uniform_set_is_valid(_uniform_set)) {
        _rd->free_rid(_uniform_set);
    }
    _uniform_set = RID();
    if (_groups_buf.is_valid()) { _rd->free_rid(_groups_buf); _groups_buf = RID(); }
    if (_clusters_buf.is_valid()) { _rd->free_rid(_clusters_buf); _clusters_buf = RID(); }
    if (_instances_buf.is_valid()) { _rd->free_rid(_instances_buf); _instances_buf = RID(); }
    if (_cmds_buf.is_valid()) { _rd->free_rid(_cmds_buf); _cmds_buf = RID(); }
    if (_counters_buf.is_valid()) { _rd->free_rid(_counters_buf); _counters_buf = RID(); }
    if (_uniform_buf.is_valid()) { _rd->free_rid(_uniform_buf); _uniform_buf = RID(); }
    _cluster_count = 0;
    _group_count = 0;
    _instance_count = 0;
    _max_cmds = 0;
}

void GraniteGpuCuller::_cleanup_all() {
    if (!_rd) return;
    _cleanup_buffers();
    if (_pipeline.is_valid()) { _rd->free_rid(_pipeline); _pipeline = RID(); }
    if (_shader.is_valid()) { _rd->free_rid(_shader); _shader = RID(); }
    if (_owns_rd) {
        memdelete(_rd);
    }
    _rd = nullptr;
    _owns_rd = false;
}

void GraniteGpuCuller::release() {
    _cleanup_all();
}

Error GraniteGpuCuller::initialize(const String& p_shader_path) {
    _cleanup_all();

    RenderingServer* rs = RenderingServer::get_singleton();
    if (!rs) {
        UtilityFunctions::push_error("GraniteGpuCuller: RenderingServer unavailable.");
        return ERR_UNAVAILABLE;
    }

    _rd = rs->create_local_rendering_device();
    if (!_rd) {
        UtilityFunctions::push_warning("GraniteGpuCuller: create_local_rendering_device() returned null.");
        return ERR_UNAVAILABLE;
    }
    _owns_rd = true;

    // Export-safe: try precompiled RDShaderFile via ResourceLoader first, then fall back to raw .glsl FileAccess!
    Ref<RDShaderSPIRV> spirv;
    if (ResourceLoader* rl = ResourceLoader::get_singleton()) {
        Ref<Resource> res = rl->load(p_shader_path);
        Ref<RDShaderFile> sf = res;
        if (sf.is_valid()) {
            spirv = sf->get_spirv();
        }
    }

    if (spirv.is_null()) {
        Ref<FileAccess> f = FileAccess::open(p_shader_path, FileAccess::READ);
        if (f.is_null()) {
            UtilityFunctions::push_error(String("GraniteGpuCuller: cannot open shader ") + p_shader_path);
            _cleanup_all();
            return ERR_FILE_NOT_FOUND;
        }
        String raw = f->get_as_text();
        f->close();

        String glsl = raw.replace("#[compute]\r\n", "").replace("#[compute]\n", "");
        Ref<RDShaderSource> src;
        src.instantiate();
        src->set_stage_source(RenderingDevice::SHADER_STAGE_COMPUTE, glsl);

        spirv = _rd->shader_compile_spirv_from_source(src);
        if (spirv.is_null() || !spirv->get_stage_compile_error(RenderingDevice::SHADER_STAGE_COMPUTE).is_empty()) {
            String err = spirv.is_valid()
                ? spirv->get_stage_compile_error(RenderingDevice::SHADER_STAGE_COMPUTE)
                : String("SPIR-V compilation failed");
            UtilityFunctions::push_error(String("GraniteGpuCuller: compute shader compile error: ") + err);
            _cleanup_all();
            return ERR_COMPILATION_FAILED;
        }
    }

    _shader = _rd->shader_create_from_spirv(spirv);
    if (!_shader.is_valid()) {
        UtilityFunctions::push_error("GraniteGpuCuller: shader_create_from_spirv failed.");
        _cleanup_all();
        return ERR_CANT_CREATE;
    }

    _pipeline = _rd->compute_pipeline_create(_shader);
    if (!_pipeline.is_valid()) {
        UtilityFunctions::push_error("GraniteGpuCuller: compute_pipeline_create failed.");
        _cleanup_all();
        return ERR_CANT_CREATE;
    }

    return OK;
}

Error GraniteGpuCuller::upload_surface(const Ref<GraniteMesh>& p_mesh, int32_t p_surface_index) {
    TypedArray<Transform3D> single;
    single.push_back(Transform3D());
    return upload_surface_instances(p_mesh, p_surface_index, single);
}

Error GraniteGpuCuller::upload_surface_instances(
    const Ref<GraniteMesh>& p_mesh,
    int32_t p_surface_index,
    const TypedArray<Transform3D>& p_transforms
) {
    if (!_rd || !_pipeline.is_valid()) return ERR_UNCONFIGURED;
    if (p_mesh.is_null() || p_transforms.is_empty()) return ERR_INVALID_PARAMETER;
    if (!p_mesh->is_fully_resident()) {
        UtilityFunctions::push_error("GraniteGpuCuller::upload_surface_instances requires a fully resident GraniteMesh.");
        return ERR_INVALID_DATA;
    }
    const auto& surfaces = p_mesh->get_surfaces_native();
    if (p_surface_index < 0 || static_cast<size_t>(p_surface_index) >= surfaces.size()) return ERR_INVALID_PARAMETER;

    _cleanup_buffers();

    const auto& dag = surfaces[static_cast<size_t>(p_surface_index)];
    if (dag.groups.empty() || dag.clusters.empty()) return ERR_INVALID_DATA;

    const uint64_t c_cnt = static_cast<uint64_t>(dag.clusters.size());
    const uint64_t i_cnt = static_cast<uint64_t>(p_transforms.size());
    const uint64_t total_jobs_64 = c_cnt * i_cnt;
    if (i_cnt > 4000000ULL || total_jobs_64 > kMaxGpuClusterJobs) {
        UtilityFunctions::push_error(
            String("GraniteGpuCuller: total cluster*instance jobs (") +
            String::num_int64(static_cast<int64_t>(total_jobs_64)) +
            ") exceeds TDR safety cap of 67,108,864."
        );
        return ERR_INVALID_PARAMETER;
    }

    _group_count = static_cast<uint32_t>(dag.groups.size());
    _cluster_count = static_cast<uint32_t>(c_cnt);
    _instance_count = static_cast<uint32_t>(i_cnt);
    _max_cmds = static_cast<uint32_t>(std::clamp<uint64_t>(total_jobs_64, 1ULL, 262144ULL));

    std::vector<InstanceGpu> insts(_instance_count);
    for (uint32_t i = 0; i < _instance_count; ++i) {
        insts[i] = pack_instance(p_transforms[static_cast<int64_t>(i)]);
    }

    PackedByteArray grp_bytes = bytes_from_raw(dag.groups.data(), dag.groups.size() * sizeof(granite::GroupGpu));
    PackedByteArray cls_bytes = bytes_from_raw(dag.clusters.data(), dag.clusters.size() * sizeof(granite::ClusterGpu));
    PackedByteArray inst_bytes = bytes_from_raw(insts.data(), insts.size() * sizeof(InstanceGpu));

    PackedByteArray cmds_zero;
    cmds_zero.resize(static_cast<int64_t>(_max_cmds) * sizeof(granite::DrawIndexedIndirectCmd));
    std::memset(cmds_zero.ptrw(), 0, static_cast<size_t>(cmds_zero.size()));

    uint32_t zero_counters[4] = {0, 0, 0, 0};
    PackedByteArray cnt_bytes = bytes_from_raw(zero_counters, sizeof(zero_counters));

    CullUniformBlock ub = {};
    PackedByteArray uni_bytes = bytes_from_raw(&ub, sizeof(ub));

    _groups_buf = _rd->storage_buffer_create(static_cast<uint32_t>(grp_bytes.size()), grp_bytes);
    _clusters_buf = _rd->storage_buffer_create(static_cast<uint32_t>(cls_bytes.size()), cls_bytes);
    _instances_buf = _rd->storage_buffer_create(static_cast<uint32_t>(inst_bytes.size()), inst_bytes);
    _cmds_buf = _rd->storage_buffer_create(static_cast<uint32_t>(cmds_zero.size()), cmds_zero);
    _counters_buf = _rd->storage_buffer_create(static_cast<uint32_t>(cnt_bytes.size()), cnt_bytes);
    _uniform_buf = _rd->uniform_buffer_create(static_cast<uint32_t>(uni_bytes.size()), uni_bytes);

    if (!_groups_buf.is_valid() || !_clusters_buf.is_valid() || !_instances_buf.is_valid() ||
        !_cmds_buf.is_valid() || !_counters_buf.is_valid() || !_uniform_buf.is_valid()) {
        UtilityFunctions::push_error("GraniteGpuCuller: failed creating storage/uniform buffers.");
        _cleanup_buffers();
        return ERR_CANT_CREATE;
    }

    auto make_uniform = [](RenderingDevice::UniformType type, int32_t binding, RID rid) {
        Ref<RDUniform> u;
        u.instantiate();
        u->set_uniform_type(type);
        u->set_binding(binding);
        u->add_id(rid);
        return u;
    };

    TypedArray<RDUniform> uniforms;
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 0, _groups_buf));
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 1, _clusters_buf));
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 2, _instances_buf));
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 3, _cmds_buf));
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 4, _counters_buf));
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_UNIFORM_BUFFER, 5, _uniform_buf));

    _uniform_set = _rd->uniform_set_create(uniforms, _shader, 0);
    if (!_uniform_set.is_valid()) {
        UtilityFunctions::push_error("GraniteGpuCuller: uniform_set_create failed.");
        _cleanup_buffers();
        return ERR_CANT_CREATE;
    }

    return OK;
}

Dictionary GraniteGpuCuller::_dispatch_internal(
    const Vector3& p_cam_world,
    float p_proj_y,
    bool p_is_ortho,
    float p_ortho_half_height,
    float p_znear,
    float p_viewport_height,
    float p_pixel_error,
    uint32_t p_flags,
    const float p_frustum_planes[6][4]
) {
    Dictionary out;
    const auto t0 = std::chrono::high_resolution_clock::now();

    CullUniformBlock ub = {};
    ub.cam_x = p_cam_world.x;
    ub.cam_y = p_cam_world.y;
    ub.cam_z = p_cam_world.z;
    ub.proj_half = p_proj_y * 0.5f;
    ub.error_threshold = p_pixel_error / std::max(p_viewport_height, 1.0f);
    ub.znear_world = std::max(p_znear, 1e-4f);
    ub.ortho_half_height = std::max(p_ortho_half_height, 1e-4f);
    ub.is_ortho = p_is_ortho ? 1.0f : 0.0f;
    ub.cluster_count = _cluster_count;
    ub.instance_count = _instance_count;
    ub.flags = p_flags;
    ub.max_cmds = _max_cmds;
    if (p_frustum_planes) {
        std::memcpy(ub.frustum_planes, p_frustum_planes, sizeof(ub.frustum_planes));
    }

    uint32_t zero_counters[4] = {0, 0, 0, 0};
    _rd->buffer_update(_counters_buf, 0, sizeof(zero_counters), bytes_from_raw(zero_counters, sizeof(zero_counters)));
    _rd->buffer_update(_uniform_buf, 0, sizeof(ub), bytes_from_raw(&ub, sizeof(ub)));

    // 2D Chunked Compute Dispatch: strictly <= 65535 groups per dimension!
    int64_t cl = _rd->compute_list_begin();
    _rd->compute_list_bind_compute_pipeline(cl, _pipeline);
    _rd->compute_list_bind_uniform_set(cl, _uniform_set, 0);
    for (uint32_t inst_base = 0; inst_base < _instance_count; inst_base += kMaxGroupsPerDim) {
        const uint32_t inst_chunk = std::min(kMaxGroupsPerDim, _instance_count - inst_base);
        for (uint32_t cls_base = 0; cls_base < _cluster_count; cls_base += kMaxClustersPerChunk) {
            const uint32_t cls_chunk = std::min(kMaxClustersPerChunk, _cluster_count - cls_base);
            const uint32_t groups_x = (cls_chunk + 63u) / 64u;
            uint32_t pc[4] = {cls_base, inst_base, 0u, 0u};
            _rd->compute_list_set_push_constant(cl, bytes_from_raw(pc, sizeof(pc)), sizeof(pc));
            _rd->compute_list_dispatch(cl, groups_x, inst_chunk, 1);
        }
    }
    _rd->compute_list_end();

    _rd->submit();
    _rd->sync();

    PackedByteArray res = _rd->buffer_get_data(_counters_buf);
    uint32_t counters[4] = {0, 0, 0, 0};
    if (res.size() >= static_cast<int64_t>(sizeof(counters))) {
        std::memcpy(counters, res.ptr(), sizeof(counters));
    }

    const auto t1 = std::chrono::high_resolution_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    out["total_jobs"] = get_total_job_count();
    out["active_clusters"] = static_cast<int64_t>(counters[0]);
    out["active_triangles"] = static_cast<int64_t>(counters[1]);
    out["frustum_culled"] = static_cast<int64_t>(counters[2]);
    out["cone_culled"] = static_cast<int64_t>(counters[3]);
    out["gpu_roundtrip_us"] = us;
    return out;
}

Dictionary GraniteGpuCuller::dispatch_and_readback(
    const Vector3& p_cam_world,
    float p_fov_deg,
    float p_viewport_height,
    float p_pixel_error,
    bool p_cone_cull
) {
    if (!is_ready()) {
        Dictionary out;
        out["error"] = "GraniteGpuCuller not initialized or no surface uploaded.";
        return out;
    }
    const float half_fov_rad = (p_fov_deg * 0.5f) * 0.017453292519943295f;
    const float proj_y = 1.0f / std::max(std::tan(half_fov_rad), 1e-4f);
    return _dispatch_internal(
        p_cam_world,
        proj_y,
        false,
        1.0f,
        0.05f,
        p_viewport_height,
        p_pixel_error,
        p_cone_cull ? 2u : 0u,
        nullptr
    );
}

Dictionary GraniteGpuCuller::dispatch_for_camera(
    Camera3D* p_camera,
    float p_viewport_height,
    float p_pixel_error,
    bool p_frustum_cull,
    bool p_cone_cull
) {
    if (!is_ready() || !p_camera) {
        Dictionary out;
        out["error"] = "GraniteGpuCuller not ready or camera null.";
        return out;
    }

    const Vector3 cam_w = p_camera->is_inside_tree() ? p_camera->get_global_position() : p_camera->get_position();
    const bool is_ortho = (p_camera->get_projection() == Camera3D::PROJECTION_ORTHOGONAL);
    float proj_y = 0.0f;
    if (p_camera->is_inside_tree()) {
        proj_y = std::abs(p_camera->get_camera_projection().columns[1].y);
    }
    if (proj_y < 1e-4f) {
        const float half_fov_rad = (p_camera->get_fov() * 0.5f) * 0.017453292519943295f;
        proj_y = 1.0f / std::max(std::tan(half_fov_rad), 1e-4f);
    }
    const float ortho_half_height = (is_ortho && p_camera->is_inside_tree() && proj_y > 1e-4f)
        ? std::max(1.0f / proj_y, 1e-4f)
        : std::max(p_camera->get_size() * 0.5f, 1e-4f);

    float planes[6][4] = {};
    uint32_t flags = (p_cone_cull && !is_ortho) ? 2u : 0u;
    if (p_frustum_cull && p_camera->is_inside_tree()) {
        TypedArray<Plane> wplanes = p_camera->get_frustum();
        if (wplanes.size() >= 6) {
            flags |= 1u;
            for (int i = 0; i < 6; ++i) {
                Plane wp = wplanes[i];
                planes[i][0] = -wp.normal.x;
                planes[i][1] = -wp.normal.y;
                planes[i][2] = -wp.normal.z;
                planes[i][3] = wp.d;
            }
        }
    }

    return _dispatch_internal(
        cam_w,
        proj_y,
        is_ortho,
        ortho_half_height,
        std::max(p_camera->get_near(), 0.05f),
        p_viewport_height,
        p_pixel_error,
        flags,
        (flags & 1u) ? planes : nullptr
    );
}

} // namespace godot
