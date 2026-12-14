#pragma once

#include "granite_core.h"

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/resource.hpp>
#include <godot_cpp/variant/aabb.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/string.hpp>
#include <godot_cpp/variant/typed_array.hpp>

#include <cstdint>
#include <vector>

namespace godot {

class GraniteMesh : public Resource {
    GDCLASS(GraniteMesh, Resource)

private:
    std::vector<granite::SurfaceDag> _surfaces;
    TypedArray<Material> _materials;
    AABB _aabb;
    Vector3 _bsphere_center;
    float _bsphere_radius = 0.0f;
    String _source_file_path;
    uint64_t _file_generation = 1;
    uint64_t _residency_generation = 1;

    void _recompute_aabb();

protected:
    static void _bind_methods();

public:
    GraniteMesh() = default;
    ~GraniteMesh() override = default;

    // Internal C++ accessors (zero-copy for GraniteMeshInstance3D, GranitePageStreamer & GraniteGpuCuller)
    const std::vector<granite::SurfaceDag>& get_surfaces_native() const { return _surfaces; }
    std::vector<granite::SurfaceDag>& get_surfaces_native_mut() { return _surfaces; }
    void set_surfaces_native(std::vector<granite::SurfaceDag>&& surfaces);
    String get_source_file_path() const { return _source_file_path; }
    uint64_t get_file_generation() const { return _file_generation; }
    uint64_t get_residency_generation() const { return _residency_generation; }
    void bump_residency_generation() { _residency_generation++; }
    bool is_fully_resident() const;

    // Serialization property so Godot saves/loads GraniteMesh inside .tres / .res cleanly
    void set_granite_data(const PackedByteArray& p_bytes);
    PackedByteArray get_granite_data() const;

    // Standalone compact binary .granite file IO (Format v3 paged + meshopt-compressed)
    Error save_granite_file(const String& p_path, bool p_compress = true) const;
    Error load_granite_file(const String& p_path);
    // Out-of-core streaming open: seek-reads ONLY header + DAG metadata + Page 0 (Root Page),
    // leaving detail pages on disk/PCK for GranitePageStreamer!
    Error open_streaming(const String& p_path);
    Dictionary get_streaming_stats() const;

    // Materials (one per baked surface)
    void set_materials(const TypedArray<Material>& p_materials);
    TypedArray<Material> get_materials() const;
    void set_surface_material(int32_t p_surface, const Ref<Material>& p_material);
    Ref<Material> get_surface_material(int32_t p_surface) const;
    String get_surface_material_name(int32_t p_surface) const;

    // Inspection, DAG integrity validation & telemetry API (GDScript / C# / Editor)
    int32_t get_surface_count() const;
    int64_t get_total_cluster_count() const;
    int64_t get_total_group_count() const;
    int64_t get_total_original_triangles() const;
    int64_t get_total_vertex_count() const;
    int32_t get_max_lod_levels() const;
    AABB get_aabb() const;
    Vector3 get_bounding_sphere_center() const { return _bsphere_center; }
    float get_bounding_sphere_radius() const { return _bsphere_radius; }
    Dictionary get_stats() const;
    Dictionary validate_dag() const;

    // Headless / diagnostic cut evaluation at an arbitrary local camera position & FOV
    Dictionary evaluate_cut_stats(const Vector3& p_local_cam, float p_fov_deg = 70.0f, float p_viewport_height = 1080.0f, float p_pixel_error = 1.5f) const;

    // Extract a clean, compacted Godot ArrayMesh for a uniform mesh-space error threshold directly from the DAG.
    Ref<ArrayMesh> build_lod_tier_mesh(float p_mesh_error_threshold, bool p_debug_cluster_colors = false) const;
    // Internal helper returning exact triangle count and true max simplified error without any GPU readback
    Ref<ArrayMesh> build_lod_tier_mesh_ex(
        float p_mesh_error_threshold,
        bool p_debug_cluster_colors,
        int64_t* out_triangle_count,
        float* out_actual_error = nullptr
    ) const;

    // Returns true iff every surface (or p_override) is guaranteed static opaque cull-back with no alpha cutout
    // or vertex displacement — allowing all surfaces to merge into ONE position-only shadow draw call losslessly!
    bool can_use_merged_opaque_shadow(const Ref<Material>& p_override = Ref<Material>()) const;

    // Builds a single-surface position-only (12 B/vert) vertex-welded, cache+overdraw optimized shadow ArrayMesh.
    Ref<ArrayMesh> build_merged_shadow_mesh_ex(
        float p_mesh_error_threshold,
        int64_t* out_triangle_count = nullptr
    ) const;
};

} // namespace godot
