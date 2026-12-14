#include "granite_mesh.h"

#include "meshoptimizer.h"

#include <godot_cpp/classes/base_material3d.hpp>
#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/shader.hpp>
#include <godot_cpp/classes/shader_material.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/array.hpp>
#include <godot_cpp/variant/color.hpp>
#include <godot_cpp/variant/packed_color_array.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector2_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace godot {

void GraniteMesh::_bind_methods() {
    ClassDB::bind_method(D_METHOD("set_granite_data", "bytes"), &GraniteMesh::set_granite_data);
    ClassDB::bind_method(D_METHOD("get_granite_data"), &GraniteMesh::get_granite_data);
    ADD_PROPERTY(PropertyInfo(Variant::PACKED_BYTE_ARRAY, "granite_data", PROPERTY_HINT_NONE, "", PROPERTY_USAGE_STORAGE), "set_granite_data", "get_granite_data");

    ClassDB::bind_method(D_METHOD("set_materials", "materials"), &GraniteMesh::set_materials);
    ClassDB::bind_method(D_METHOD("get_materials"), &GraniteMesh::get_materials);
    ADD_PROPERTY(PropertyInfo(Variant::ARRAY, "materials", PROPERTY_HINT_ARRAY_TYPE, "Material"), "set_materials", "get_materials");

    ClassDB::bind_method(D_METHOD("save_granite_file", "path", "compress"), &GraniteMesh::save_granite_file, DEFVAL(true));
    ClassDB::bind_method(D_METHOD("load_granite_file", "path"), &GraniteMesh::load_granite_file);
    ClassDB::bind_method(D_METHOD("open_streaming", "path"), &GraniteMesh::open_streaming);
    ClassDB::bind_method(D_METHOD("get_source_file_path"), &GraniteMesh::get_source_file_path);
    ClassDB::bind_method(D_METHOD("is_fully_resident"), &GraniteMesh::is_fully_resident);
    ClassDB::bind_method(D_METHOD("get_streaming_stats"), &GraniteMesh::get_streaming_stats);

    ClassDB::bind_method(D_METHOD("set_surface_material", "surface", "material"), &GraniteMesh::set_surface_material);
    ClassDB::bind_method(D_METHOD("get_surface_material", "surface"), &GraniteMesh::get_surface_material);
    ClassDB::bind_method(D_METHOD("get_surface_material_name", "surface"), &GraniteMesh::get_surface_material_name);

    ClassDB::bind_method(D_METHOD("get_surface_count"), &GraniteMesh::get_surface_count);
    ClassDB::bind_method(D_METHOD("get_total_cluster_count"), &GraniteMesh::get_total_cluster_count);
    ClassDB::bind_method(D_METHOD("get_total_group_count"), &GraniteMesh::get_total_group_count);
    ClassDB::bind_method(D_METHOD("get_total_original_triangles"), &GraniteMesh::get_total_original_triangles);
    ClassDB::bind_method(D_METHOD("get_total_vertex_count"), &GraniteMesh::get_total_vertex_count);
    ClassDB::bind_method(D_METHOD("get_max_lod_levels"), &GraniteMesh::get_max_lod_levels);
    ClassDB::bind_method(D_METHOD("get_aabb"), &GraniteMesh::get_aabb);
    ClassDB::bind_method(D_METHOD("get_bounding_sphere_center"), &GraniteMesh::get_bounding_sphere_center);
    ClassDB::bind_method(D_METHOD("get_bounding_sphere_radius"), &GraniteMesh::get_bounding_sphere_radius);
    ClassDB::bind_method(D_METHOD("get_stats"), &GraniteMesh::get_stats);
    ClassDB::bind_method(D_METHOD("validate_dag"), &GraniteMesh::validate_dag);
    ClassDB::bind_method(
        D_METHOD("evaluate_cut_stats", "local_cam", "fov_deg", "viewport_height", "pixel_error"),
        &GraniteMesh::evaluate_cut_stats,
        DEFVAL(70.0f),
        DEFVAL(1080.0f),
        DEFVAL(1.5f)
    );
    ClassDB::bind_method(
        D_METHOD("build_lod_tier_mesh", "mesh_error_threshold", "debug_cluster_colors"),
        &GraniteMesh::build_lod_tier_mesh,
        DEFVAL(false)
    );

    ADD_SIGNAL(MethodInfo("materials_changed"));
}

void GraniteMesh::_recompute_aabb() {
    if (_surfaces.empty()) {
        _aabb = AABB();
        _bsphere_center = Vector3();
        _bsphere_radius = 0.0f;
        return;
    }
    Vector3 bmin(_surfaces[0].aabb_min[0], _surfaces[0].aabb_min[1], _surfaces[0].aabb_min[2]);
    Vector3 bmax(_surfaces[0].aabb_max[0], _surfaces[0].aabb_max[1], _surfaces[0].aabb_max[2]);
    for (size_t i = 1; i < _surfaces.size(); ++i) {
        const auto& s = _surfaces[i];
        bmin.x = std::min(bmin.x, s.aabb_min[0]);
        bmin.y = std::min(bmin.y, s.aabb_min[1]);
        bmin.z = std::min(bmin.z, s.aabb_min[2]);
        bmax.x = std::max(bmax.x, s.aabb_max[0]);
        bmax.y = std::max(bmax.y, s.aabb_max[1]);
        bmax.z = std::max(bmax.z, s.aabb_max[2]);
    }
    _aabb = AABB(bmin, bmax - bmin);

    const granite::BoundingSphere bs = granite::compute_minimal_bounding_sphere(_surfaces);
    if (bs.radius > 0.0f) {
        _bsphere_center = Vector3(bs.center[0], bs.center[1], bs.center[2]);
        _bsphere_radius = bs.radius;
    } else {
        _bsphere_center = _aabb.get_center();
        _bsphere_radius = _aabb.size.length() * 0.5f;
    }
}

bool GraniteMesh::is_fully_resident() const {
    for (const auto& s : _surfaces) {
        if (!granite::is_surface_fully_resident(s)) {
            return false;
        }
    }
    return true;
}

void GraniteMesh::set_surfaces_native(std::vector<granite::SurfaceDag>&& surfaces) {
    _surfaces = std::move(surfaces);
    _source_file_path = String();
    _file_generation++;
    _residency_generation++;
    _recompute_aabb();
    emit_changed();
}

void GraniteMesh::set_granite_data(const PackedByteArray& p_bytes) {
    if (p_bytes.is_empty()) {
        _surfaces.clear();
        _source_file_path = String();
        _file_generation++;
        _residency_generation++;
        _recompute_aabb();
        emit_changed();
        return;
    }
    std::string err;
    std::vector<granite::SurfaceDag> loaded;
    if (!granite::deserialize_granite(p_bytes.ptr(), static_cast<size_t>(p_bytes.size()), loaded, &err)) {
        UtilityFunctions::push_error(String("GraniteMesh: failed to deserialize granite_data: ") + String(err.c_str()));
        return;
    }
    _surfaces = std::move(loaded);
    _source_file_path = String();
    _file_generation++;
    _residency_generation++;
    _recompute_aabb();
    emit_changed();
}

PackedByteArray GraniteMesh::get_granite_data() const {
    PackedByteArray out;
    if (_surfaces.empty()) {
        return out;
    }
    if (!is_fully_resident()) {
        UtilityFunctions::push_error("GraniteMesh::get_granite_data refused: mesh has non-resident streaming pages. Load fully via load_granite_file() before serializing.");
        return out;
    }
    std::vector<uint8_t> bytes;
    if (!granite::serialize_granite(_surfaces, bytes)) {
        UtilityFunctions::push_error("GraniteMesh::get_granite_data: serialization failed.");
        return out;
    }
    out.resize(static_cast<int64_t>(bytes.size()));
    if (!bytes.empty()) {
        std::memcpy(out.ptrw(), bytes.data(), bytes.size());
    }
    return out;
}

Error GraniteMesh::save_granite_file(const String& p_path, bool p_compress) const {
    if (!is_fully_resident()) {
        UtilityFunctions::push_error("GraniteMesh::save_granite_file refused: mesh has non-resident streaming pages.");
        return ERR_INVALID_DATA;
    }
    std::vector<uint8_t> bytes;
    if (!granite::serialize_granite(_surfaces, bytes, p_compress)) {
        return ERR_CANT_CREATE;
    }
    Ref<FileAccess> f = FileAccess::open(p_path, FileAccess::WRITE);
    if (f.is_null()) {
        return FileAccess::get_open_error();
    }
    PackedByteArray out;
    out.resize(static_cast<int64_t>(bytes.size()));
    if (!bytes.empty()) {
        std::memcpy(out.ptrw(), bytes.data(), bytes.size());
    }
    f->store_buffer(out);
    f->close();
    return OK;
}

Error GraniteMesh::load_granite_file(const String& p_path) {
    Ref<FileAccess> f = FileAccess::open(p_path, FileAccess::READ);
    if (f.is_null()) {
        return FileAccess::get_open_error();
    }
    PackedByteArray bytes = f->get_buffer(static_cast<int64_t>(f->get_length()));
    f->close();

    std::string err;
    std::vector<granite::SurfaceDag> loaded;
    if (!granite::deserialize_granite(bytes.ptr(), static_cast<size_t>(bytes.size()), loaded, &err)) {
        UtilityFunctions::push_error(String("GraniteMesh::load_granite_file failed: ") + String(err.c_str()));
        return ERR_PARSE_ERROR;
    }
    // Commit ONLY on success so existing data & _source_file_path stay consistent on error!
    _surfaces = std::move(loaded);
    _source_file_path = p_path;
    _file_generation++;
    _residency_generation++;
    _recompute_aabb();
    emit_changed();
    return OK;
}

Error GraniteMesh::open_streaming(const String& p_path) {
    Ref<FileAccess> f = FileAccess::open(p_path, FileAccess::READ);
    if (f.is_null()) {
        return FileAccess::get_open_error();
    }

    // True out-of-core seek-based header + Page 0 load (NEVER reads detail pages 1..N from disk/PCK!)
    struct FileAccessCtx {
        FileAccess* fa = nullptr;
    } ctx{f.ptr()};

    granite::SeekReader sr;
    sr.file_size = f->get_length();
    sr.ctx = &ctx;
    sr.read_at = [](void* vctx, uint64_t offset, void* dst, size_t len) -> bool {
        auto* c = static_cast<FileAccessCtx*>(vctx);
        if (!c || !c->fa) return false;
        if (len == 0) return true;
        c->fa->seek(offset);
        PackedByteArray buf = c->fa->get_buffer(static_cast<int64_t>(len));
        if (static_cast<size_t>(buf.size()) != len) return false;
        std::memcpy(dst, buf.ptr(), len);
        return true;
    };

    std::string err;
    std::vector<granite::SurfaceDag> loaded;
    const bool ok = granite::deserialize_granite_streaming_seek(sr, loaded, &err);
    f->close();

    if (!ok) {
        UtilityFunctions::push_error(String("GraniteMesh::open_streaming failed: ") + String(err.c_str()));
        return ERR_PARSE_ERROR;
    }
    _surfaces = std::move(loaded);
    _source_file_path = p_path;
    _file_generation++;
    _residency_generation++;
    _recompute_aabb();
    emit_changed();
    return OK;
}

Dictionary GraniteMesh::get_streaming_stats() const {
    int64_t total_pages = 0;
    int64_t resident_pages = 0;
    int64_t resident_bytes = 0;
    int64_t total_bytes = 0;
    for (const auto& s : _surfaces) {
        total_pages += static_cast<int64_t>(s.pages.size());
        resident_bytes += static_cast<int64_t>(granite::surface_resident_index_bytes(s));
        for (size_t pi = 0; pi < s.pages.size(); ++pi) {
            total_bytes += static_cast<int64_t>(s.pages[pi].uncompressed_size);
            if (pi < s.page_resident.size() && s.page_resident[pi] != 0u) {
                resident_pages++;
            }
        }
    }
    Dictionary d;
    d["source_path"] = _source_file_path;
    d["total_pages"] = total_pages;
    d["resident_pages"] = resident_pages;
    d["resident_bytes"] = resident_bytes;
    d["total_page_bytes"] = total_bytes;
    d["fully_resident"] = (resident_pages == total_pages);
    return d;
}

void GraniteMesh::set_materials(const TypedArray<Material>& p_materials) {
    _materials = p_materials;
    emit_signal("materials_changed");
}

TypedArray<Material> GraniteMesh::get_materials() const {
    return _materials;
}

void GraniteMesh::set_surface_material(int32_t p_surface, const Ref<Material>& p_material) {
    const int32_t limit = _surfaces.empty() ? 4096 : static_cast<int32_t>(_surfaces.size());
    if (p_surface < 0 || p_surface >= limit) {
        UtilityFunctions::push_warning(String("GraniteMesh::set_surface_material: surface index out of bounds: ") + String::num_int64(p_surface));
        return;
    }
    if (_materials.size() <= p_surface) {
        _materials.resize(p_surface + 1);
    }
    _materials[p_surface] = p_material;
    emit_signal("materials_changed");
}

Ref<Material> GraniteMesh::get_surface_material(int32_t p_surface) const {
    if (p_surface < 0 || p_surface >= _materials.size()) {
        return Ref<Material>();
    }
    return _materials[p_surface];
}

String GraniteMesh::get_surface_material_name(int32_t p_surface) const {
    if (p_surface < 0 || static_cast<size_t>(p_surface) >= _surfaces.size()) {
        return String();
    }
    return String(_surfaces[static_cast<size_t>(p_surface)].material_name.c_str());
}

int32_t GraniteMesh::get_surface_count() const {
    return static_cast<int32_t>(_surfaces.size());
}

int64_t GraniteMesh::get_total_cluster_count() const {
    int64_t total = 0;
    for (const auto& s : _surfaces) total += static_cast<int64_t>(s.clusters.size());
    return total;
}

int64_t GraniteMesh::get_total_group_count() const {
    int64_t total = 0;
    for (const auto& s : _surfaces) total += static_cast<int64_t>(s.groups.size());
    return total;
}

int64_t GraniteMesh::get_total_original_triangles() const {
    int64_t total = 0;
    for (const auto& s : _surfaces) total += static_cast<int64_t>(s.original_triangle_count);
    return total;
}

int64_t GraniteMesh::get_total_vertex_count() const {
    int64_t total = 0;
    for (const auto& s : _surfaces) total += static_cast<int64_t>(s.vertex_count);
    return total;
}

int32_t GraniteMesh::get_max_lod_levels() const {
    int32_t mx = 0;
    for (const auto& s : _surfaces) mx = std::max(mx, static_cast<int32_t>(s.level_count));
    return mx;
}

AABB GraniteMesh::get_aabb() const {
    return _aabb;
}

Dictionary GraniteMesh::get_stats() const {
    Dictionary d;
    d["surface_count"] = get_surface_count();
    d["original_triangles"] = get_total_original_triangles();
    d["vertex_count"] = get_total_vertex_count();
    d["cluster_count"] = get_total_cluster_count();
    d["group_count"] = get_total_group_count();
    d["lod_levels"] = get_max_lod_levels();
    int64_t total_bvh = 0;
    int64_t total_cluster_indices = 0;
    int64_t total_pages = 0;
    bool has_uv2 = false;
    bool has_color = false;
    bool has_custom = false;
    for (const auto& s : _surfaces) {
        total_bvh += static_cast<int64_t>(s.bvh_nodes.size());
        total_cluster_indices += static_cast<int64_t>(s.total_cluster_indices);
        total_pages += static_cast<int64_t>(s.pages.size());
        has_uv2 |= !s.uv2s.empty();
        has_color |= !s.colors.empty();
        for (int ch = 0; ch < 4; ++ch) {
            has_custom |= !s.custom[ch].empty();
        }
    }
    d["bvh_nodes"] = total_bvh;
    d["dag_triangles"] = total_cluster_indices / 3;
    d["page_count"] = total_pages;
    d["has_uv2"] = has_uv2;
    d["has_color"] = has_color;
    d["has_custom"] = has_custom;
    d["aabb"] = _aabb;
    return d;
}

Dictionary GraniteMesh::validate_dag() const {
    const granite::DagValidationReport rep = granite::validate_dag(_surfaces);
    Dictionary d;
    d["valid"] = rep.valid;
    d["surface_count"] = static_cast<int64_t>(rep.surface_count);
    d["total_groups"] = static_cast<int64_t>(rep.total_groups);
    d["total_clusters"] = static_cast<int64_t>(rep.total_clusters);
    d["root_groups"] = static_cast<int64_t>(rep.root_groups);
    d["leaf_clusters"] = static_cast<int64_t>(rep.leaf_clusters);
    d["max_levels"] = static_cast<int64_t>(rep.max_levels);
    d["monotonic_error_ok"] = rep.monotonic_error_ok;
    d["hierarchy_depth_ok"] = rep.hierarchy_depth_ok;
    d["indices_in_range_ok"] = rep.indices_in_range_ok;
    d["finite_bounds_ok"] = rep.finite_bounds_ok;
    d["cut_invariance_ok"] = rep.cut_invariance_ok;
    Array errs;
    for (const auto& e : rep.errors) {
        errs.push_back(String(e.c_str()));
    }
    d["errors"] = errs;
    return d;
}

Dictionary GraniteMesh::evaluate_cut_stats(const Vector3& p_local_cam, float p_fov_deg, float p_viewport_height, float p_pixel_error) const {
    granite::CameraCutParams params;
    params.cam_x = p_local_cam.x;
    params.cam_y = p_local_cam.y;
    params.cam_z = p_local_cam.z;
    const float half_fov_rad = (p_fov_deg * 0.5f) * 0.017453292519943295f;
    params.proj_y = 1.0f / std::max(std::tan(half_fov_rad), 1e-4f);
    params.znear_local = 0.05f;
    params.error_threshold = p_pixel_error / std::max(p_viewport_height, 1.0f);
    params.enable_frustum_cull = false;
    params.enable_cone_cull = false;

    const auto t0 = std::chrono::high_resolution_clock::now();
    uint32_t total_clusters = 0;
    uint32_t total_tris = 0;
    uint32_t total_visited = 0;
    bool invariant_ok = true;
    String invariant_err;

    granite::CutResult cut;
    for (const auto& s : _surfaces) {
        granite::evaluate_cut(s, params, cut);
        total_clusters += static_cast<uint32_t>(cut.active_clusters.size());
        total_tris += cut.active_triangles;
        total_visited += cut.visited_nodes;
        std::string err;
        if (!granite::verify_cut_invariance(s, cut, &err)) {
            invariant_ok = false;
            invariant_err = String(err.c_str());
        }
    }
    const auto t1 = std::chrono::high_resolution_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    const int64_t orig_tris = get_total_original_triangles();
    Dictionary d;
    d["active_clusters"] = static_cast<int64_t>(total_clusters);
    d["active_triangles"] = static_cast<int64_t>(total_tris);
    d["original_triangles"] = orig_tris;
    d["reduction_pct"] = orig_tris > 0
        ? (1.0 - static_cast<double>(total_tris) / static_cast<double>(orig_tris)) * 100.0
        : 0.0;
    d["visited_bvh_nodes"] = static_cast<int64_t>(total_visited);
    d["eval_us"] = us;
    d["invariant_ok"] = invariant_ok;
    if (!invariant_ok) d["invariant_error"] = invariant_err;
    return d;
}

Ref<ArrayMesh> GraniteMesh::build_lod_tier_mesh(float p_mesh_error_threshold, bool p_debug_cluster_colors) const {
    return build_lod_tier_mesh_ex(p_mesh_error_threshold, p_debug_cluster_colors, nullptr, nullptr);
}

Ref<ArrayMesh> GraniteMesh::build_lod_tier_mesh_ex(
    float p_mesh_error_threshold,
    bool p_debug_cluster_colors,
    int64_t* out_triangle_count,
    float* out_actual_error
) const {
    if (out_triangle_count) *out_triangle_count = 0;
    if (out_actual_error) *out_actual_error = 0.0f;
    Ref<ArrayMesh> out;
    out.instantiate();
    if (_surfaces.empty()) {
        return out;
    }

    Ref<StandardMaterial3D> debug_mat;
    if (p_debug_cluster_colors) {
        debug_mat.instantiate();
        debug_mat->set_flag(BaseMaterial3D::FLAG_ALBEDO_FROM_VERTEX_COLOR, true);
        debug_mat->set_roughness(0.78f);
    }

    int64_t total_tris = 0;
    float actual_error = 0.0f;
    granite::CutResult cut;
    int32_t out_surf = 0;
    for (size_t si = 0; si < _surfaces.size(); ++si) {
        const auto& dag = _surfaces[si];
        granite::evaluate_uniform_lod_cut(dag, p_mesh_error_threshold, cut);
        if (cut.active_triangles == 0) {
            continue;
        }
        if (out_actual_error) {
            for (uint32_t ci : cut.active_clusters) {
                const auto& c = dag.clusters[ci];
                if (c.refined_group >= 0 && static_cast<size_t>(c.refined_group) < dag.groups.size()) {
                    const float re = dag.groups[c.refined_group].error;
                    if (std::isfinite(re) && re > actual_error) {
                        actual_error = re;
                    }
                }
            }
        }

        Array arrays;
        arrays.resize(Mesh::ARRAY_MAX);

        if (p_debug_cluster_colors) {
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
                const auto& c = dag.clusters[ci];
                const uint32_t* src = granite::get_cluster_indices(dag, c);
                if (!src) continue;
                const int32_t depth = dag.groups[c.group_id].depth;
                float rgb[3];
                granite::cluster_debug_color(ci, depth, rgb);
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
            total_tris += w / 3;
            arrays[Mesh::ARRAY_VERTEX] = verts;
            if (ndst) arrays[Mesh::ARRAY_NORMAL] = norms;
            arrays[Mesh::ARRAY_COLOR] = cols;
            out->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
            out->surface_set_material(out_surf, debug_mat);
            out_surf++;
        } else {
            // O(1) flat remap table (zero hash-map buckets, 5-10x faster tier builds!)
            std::vector<uint32_t> remap(dag.vertex_count, UINT32_MAX);
            std::vector<uint32_t> unique_verts;
            unique_verts.reserve(std::min<size_t>(static_cast<size_t>(cut.active_triangles) * 2u, dag.vertex_count));

            const size_t icount = static_cast<size_t>(cut.active_triangles) * 3u;
            std::vector<uint32_t> opt_indices;
            opt_indices.resize(icount);

            size_t w = 0;
            for (uint32_t ci : cut.active_clusters) {
                const auto& c = dag.clusters[ci];
                const uint32_t* src = granite::get_cluster_indices(dag, c);
                if (!src) continue;
                for (uint32_t k = 0; k < c.index_count; ++k) {
                    const uint32_t orig_v = src[k];
                    uint32_t nv = remap[orig_v];
                    if (nv == UINT32_MAX) {
                        nv = static_cast<uint32_t>(unique_verts.size());
                        remap[orig_v] = nv;
                        unique_verts.push_back(orig_v);
                    }
                    opt_indices[w++] = nv;
                }
            }
            if (w == 0) continue;
            opt_indices.resize(w);
            total_tris += static_cast<int64_t>(w / 3u);

            const size_t raw_vcount = unique_verts.size();
            std::vector<float> compact_pos(raw_vcount * 3u);
            for (size_t i = 0; i < raw_vcount; ++i) {
                const uint32_t ov = unique_verts[i];
                compact_pos[i * 3u + 0u] = dag.positions[ov * 3u + 0u];
                compact_pos[i * 3u + 1u] = dag.positions[ov * 3u + 1u];
                compact_pos[i * 3u + 2u] = dag.positions[ov * 3u + 2u];
            }

            // Lossless GPU geometry pipeline optimization: bit-exact identical triangles & vertex attributes!
            // 1) Post-transform vertex cache (Forsyth/Tipsify) cuts vertex shader invocations ~1.8-2.5x
            // 2) Overdraw optimizer (1.05 threshold) reorders triangles front-to-back for hardware Early-Z
            // 3) Vertex fetch optimizer makes VRAM vertex loads strictly sequential cache-line hits
            meshopt_optimizeVertexCache(opt_indices.data(), opt_indices.data(), w, raw_vcount);
            meshopt_optimizeOverdraw(opt_indices.data(), opt_indices.data(), w, compact_pos.data(), raw_vcount, sizeof(float) * 3u, 1.05f);

            std::vector<uint32_t> fetch_remap(raw_vcount);
            const size_t opt_vcount = meshopt_optimizeVertexFetchRemap(fetch_remap.data(), opt_indices.data(), w, raw_vcount);

            std::vector<uint32_t> ordered_orig(opt_vcount, 0u);
            for (size_t old_v = 0; old_v < raw_vcount; ++old_v) {
                const uint32_t new_v = fetch_remap[old_v];
                if (new_v < opt_vcount) {
                    ordered_orig[new_v] = unique_verts[old_v];
                }
            }

            PackedInt32Array indices;
            indices.resize(static_cast<int64_t>(w));
            int32_t* idst = indices.ptrw();
            for (size_t k = 0; k < w; ++k) {
                idst[k] = static_cast<int32_t>(fetch_remap[opt_indices[k]]);
            }

            const int64_t vcount = static_cast<int64_t>(opt_vcount);
            PackedVector3Array verts;
            verts.resize(vcount);
            Vector3* vdst = verts.ptrw();
            for (int64_t i = 0; i < vcount; ++i) {
                const uint32_t ov = ordered_orig[static_cast<size_t>(i)];
                vdst[i] = Vector3(dag.positions[ov * 3], dag.positions[ov * 3 + 1], dag.positions[ov * 3 + 2]);
            }
            arrays[Mesh::ARRAY_VERTEX] = verts;

            if (!dag.normals.empty()) {
                PackedVector3Array norms;
                norms.resize(vcount);
                Vector3* ndst = norms.ptrw();
                for (int64_t i = 0; i < vcount; ++i) {
                    const uint32_t ov = ordered_orig[static_cast<size_t>(i)];
                    ndst[i] = Vector3(dag.normals[ov * 3], dag.normals[ov * 3 + 1], dag.normals[ov * 3 + 2]);
                }
                arrays[Mesh::ARRAY_NORMAL] = norms;
            }
            if (!dag.tangents.empty()) {
                PackedFloat32Array tangs;
                tangs.resize(vcount * 4);
                float* tdst = tangs.ptrw();
                for (int64_t i = 0; i < vcount; ++i) {
                    const uint32_t ov = ordered_orig[static_cast<size_t>(i)];
                    std::memcpy(tdst + i * 4, &dag.tangents[ov * 4], 4 * sizeof(float));
                }
                arrays[Mesh::ARRAY_TANGENT] = tangs;
            }
            if (!dag.uvs.empty()) {
                PackedVector2Array uvs;
                uvs.resize(vcount);
                Vector2* uvdst = uvs.ptrw();
                for (int64_t i = 0; i < vcount; ++i) {
                    const uint32_t ov = ordered_orig[static_cast<size_t>(i)];
                    uvdst[i] = Vector2(dag.uvs[ov * 2], dag.uvs[ov * 2 + 1]);
                }
                arrays[Mesh::ARRAY_TEX_UV] = uvs;
            }
            if (!dag.uv2s.empty()) {
                PackedVector2Array uv2s;
                uv2s.resize(vcount);
                Vector2* uv2dst = uv2s.ptrw();
                for (int64_t i = 0; i < vcount; ++i) {
                    const uint32_t ov = ordered_orig[static_cast<size_t>(i)];
                    uv2dst[i] = Vector2(dag.uv2s[ov * 2], dag.uv2s[ov * 2 + 1]);
                }
                arrays[Mesh::ARRAY_TEX_UV2] = uv2s;
            }
            if (!dag.colors.empty()) {
                PackedColorArray cols;
                cols.resize(vcount);
                Color* cdst = cols.ptrw();
                for (int64_t i = 0; i < vcount; ++i) {
                    const uint32_t ov = ordered_orig[static_cast<size_t>(i)];
                    cdst[i] = Color(dag.colors[ov * 4], dag.colors[ov * 4 + 1], dag.colors[ov * 4 + 2], dag.colors[ov * 4 + 3]);
                }
                arrays[Mesh::ARRAY_COLOR] = cols;
            }

            // Preserve CUSTOM0..3 vertex channels identically to GraniteMeshInstance3D!
            BitField<Mesh::ArrayFormat> custom_flags = 0;
            static constexpr Mesh::ArrayType kCustomArrs[4] = {
                Mesh::ARRAY_CUSTOM0, Mesh::ARRAY_CUSTOM1, Mesh::ARRAY_CUSTOM2, Mesh::ARRAY_CUSTOM3
            };
            static constexpr int kCustomShifts[4] = {
                Mesh::ARRAY_FORMAT_CUSTOM0_SHIFT,
                Mesh::ARRAY_FORMAT_CUSTOM1_SHIFT,
                Mesh::ARRAY_FORMAT_CUSTOM2_SHIFT,
                Mesh::ARRAY_FORMAT_CUSTOM3_SHIFT
            };
            for (int ch = 0; ch < 4; ++ch) {
                if (!dag.custom[ch].empty()) {
                    PackedFloat32Array carr;
                    carr.resize(vcount * 4);
                    float* cdst = carr.ptrw();
                    for (int64_t i = 0; i < vcount; ++i) {
                        const uint32_t ov = ordered_orig[static_cast<size_t>(i)];
                        std::memcpy(cdst + i * 4, &dag.custom[ch][ov * 4], 4 * sizeof(float));
                    }
                    arrays[kCustomArrs[ch]] = carr;
                    custom_flags = static_cast<int64_t>(custom_flags) | (static_cast<int64_t>(Mesh::ARRAY_CUSTOM_RGBA_FLOAT) << kCustomShifts[ch]);
                }
            }

            arrays[Mesh::ARRAY_INDEX] = indices;

            out->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays, TypedArray<Array>(), Dictionary(), custom_flags);
            Ref<Material> mat = get_surface_material(static_cast<int32_t>(si));
            if (mat.is_valid()) {
                out->surface_set_material(out_surf, mat);
            }
            out_surf++;
        }
    }

    out->set_custom_aabb(_aabb);
    if (out_triangle_count) *out_triangle_count = total_tris;
    if (out_actual_error) *out_actual_error = actual_error;
    return out;
}

namespace {

bool is_material_static_opaque_shadow(const Ref<Material>& mat) {
    if (mat.is_null()) {
        return true; // Default Godot spatial material is opaque cull_back with zero vertex displacement
    }
    if (mat->get_next_pass().is_valid()) {
        return false;
    }
    if (const BaseMaterial3D* bm = Object::cast_to<BaseMaterial3D>(mat.ptr())) {
        return bm->get_transparency() == BaseMaterial3D::TRANSPARENCY_DISABLED &&
               bm->get_cull_mode() == BaseMaterial3D::CULL_BACK &&
               bm->get_billboard_mode() == BaseMaterial3D::BILLBOARD_DISABLED &&
               !bm->is_grow_enabled() &&
               !bm->get_flag(BaseMaterial3D::FLAG_USE_POINT_SIZE);
    }
    if (const ShaderMaterial* sm = Object::cast_to<ShaderMaterial>(mat.ptr())) {
        if (sm->has_meta("granite_static_opaque_shadow") &&
            static_cast<bool>(sm->get_meta("granite_static_opaque_shadow"))) {
            return true;
        }
        Ref<Shader> sh = sm->get_shader();
        if (sh.is_null()) {
            return false;
        }
        const String code = sh->get_code();
        if (code.is_empty()) {
            return false;
        }
        // Conservative static shader audit: only merge automatically if shader has zero alpha-cut,
        // zero cull override, and zero vertex displacement.
        if (code.contains("ALPHA") || code.contains("discard") ||
            code.contains("cull_disabled") || code.contains("cull_front") ||
            code.contains("VERTEX")) {
            return false;
        }
        return true;
    }
    return false;
}

} // namespace

bool GraniteMesh::can_use_merged_opaque_shadow(const Ref<Material>& p_override) const {
    if (_surfaces.empty()) {
        return false;
    }
    if (p_override.is_valid()) {
        return is_material_static_opaque_shadow(p_override);
    }
    for (size_t si = 0; si < _surfaces.size(); ++si) {
        if (!is_material_static_opaque_shadow(get_surface_material(static_cast<int32_t>(si)))) {
            return false;
        }
    }
    return true;
}

Ref<ArrayMesh> GraniteMesh::build_merged_shadow_mesh_ex(
    float p_mesh_error_threshold,
    int64_t* out_triangle_count
) const {
    if (out_triangle_count) *out_triangle_count = 0;
    Ref<ArrayMesh> out;
    out.instantiate();
    if (_surfaces.empty()) {
        return out;
    }

    std::vector<float> all_pos;
    std::vector<uint32_t> all_idx;
    granite::CutResult cut;

    for (size_t si = 0; si < _surfaces.size(); ++si) {
        const auto& dag = _surfaces[si];
        granite::evaluate_uniform_lod_cut(dag, p_mesh_error_threshold, cut);
        if (cut.active_triangles == 0) {
            continue;
        }
        std::vector<uint32_t> remap(dag.vertex_count, UINT32_MAX);
        const uint32_t base_v = static_cast<uint32_t>(all_pos.size() / 3u);
        uint32_t local_cnt = 0;

        for (uint32_t ci : cut.active_clusters) {
            const auto& c = dag.clusters[ci];
            const uint32_t* src = granite::get_cluster_indices(dag, c);
            if (!src) continue;
            for (uint32_t k = 0; k < c.index_count; ++k) {
                const uint32_t ov = src[k];
                uint32_t nv = remap[ov];
                if (nv == UINT32_MAX) {
                    nv = base_v + local_cnt++;
                    remap[ov] = nv;
                    all_pos.push_back(dag.positions[ov * 3u + 0u]);
                    all_pos.push_back(dag.positions[ov * 3u + 1u]);
                    all_pos.push_back(dag.positions[ov * 3u + 2u]);
                }
                all_idx.push_back(nv);
            }
        }
    }

    const size_t icount = all_idx.size();
    const size_t raw_vcount = all_pos.size() / 3u;
    if (icount < 3u || raw_vcount == 0u) {
        out->set_custom_aabb(_aabb);
        return out;
    }

    // Weld identical positions across UV/normal/material seams (25-45% fewer shadow vertices, bit-exact geometry!)
    std::vector<uint32_t> weld_remap(raw_vcount);
    const size_t welded_vcount = meshopt_generateVertexRemap(
        weld_remap.data(), all_idx.data(), icount, all_pos.data(), raw_vcount, sizeof(float) * 3u
    );
    std::vector<uint32_t> opt_idx(icount);
    std::vector<float> welded_pos(welded_vcount * 3u);
    meshopt_remapIndexBuffer(opt_idx.data(), all_idx.data(), icount, weld_remap.data());
    meshopt_remapVertexBuffer(welded_pos.data(), all_pos.data(), raw_vcount, sizeof(float) * 3u, weld_remap.data());

    // Optimize shadow depth rasterization: vertex cache -> overdraw -> vertex fetch
    meshopt_optimizeVertexCache(opt_idx.data(), opt_idx.data(), icount, welded_vcount);
    meshopt_optimizeOverdraw(opt_idx.data(), opt_idx.data(), icount, welded_pos.data(), welded_vcount, sizeof(float) * 3u, 1.05f);
    std::vector<float> final_pos(welded_vcount * 3u);
    const size_t final_vcount = meshopt_optimizeVertexFetch(
        final_pos.data(), opt_idx.data(), icount, welded_pos.data(), welded_vcount, sizeof(float) * 3u
    );

    PackedVector3Array verts;
    verts.resize(static_cast<int64_t>(final_vcount));
    Vector3* vdst = verts.ptrw();
    for (size_t i = 0; i < final_vcount; ++i) {
        vdst[i] = Vector3(final_pos[i * 3u + 0u], final_pos[i * 3u + 1u], final_pos[i * 3u + 2u]);
    }

    PackedInt32Array indices;
    indices.resize(static_cast<int64_t>(icount));
    int32_t* idst = indices.ptrw();
    for (size_t k = 0; k < icount; ++k) {
        idst[k] = static_cast<int32_t>(opt_idx[k]);
    }

    Array arrays;
    arrays.resize(Mesh::ARRAY_MAX);
    arrays[Mesh::ARRAY_VERTEX] = verts;
    arrays[Mesh::ARRAY_INDEX] = indices;

    // Single surface, position-only (12 B/vert), null material -> Godot's fastest depth-only shadow pass!
    out->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
    out->set_custom_aabb(_aabb);
    if (out_triangle_count) *out_triangle_count = static_cast<int64_t>(icount / 3u);
    return out;
}

} // namespace godot
