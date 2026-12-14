#include "granite_baker.h"
#include "meshoptimizer.h"

#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/array.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/packed_color_array.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector2_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/transform3d.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace godot {

namespace {

inline float half_to_float(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t fbits = 0;
    if (exp == 0) {
        if (mant == 0) {
            fbits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                e--;
            }
            m &= 0x03FFu;
            fbits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        fbits = sign | 0x7F800000u | (mant << 13);
    } else {
        fbits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(float));
    return out;
}

bool extract_surface_input(
    const Ref<Mesh>& p_mesh,
    int32_t p_surf_idx,
    const Transform3D& p_xform,
    bool p_apply_xform,
    granite::SurfaceInput& out_input
) {
    // Only triangle-list surfaces are valid for cluster LOD baking (skip lines/points/strips safely)
    Ref<ArrayMesh> arr_mesh = p_mesh;
    if (arr_mesh.is_valid() && arr_mesh->surface_get_primitive_type(p_surf_idx) != Mesh::PRIMITIVE_TRIANGLES) {
        UtilityFunctions::push_warning(String("GraniteBaker: skipping non-PRIMITIVE_TRIANGLES surface ") + String::num_int64(p_surf_idx));
        return false;
    }

    bool flip_winding = false;
    Basis normal_basis;
    if (p_apply_xform) {
        const float det = p_xform.basis.determinant();
        if (std::abs(det) < 1e-8f) {
            UtilityFunctions::push_warning("GraniteBaker: skipping surface with singular (zero-scale) transform.");
            return false;
        }
        flip_winding = (det < 0.0f);
        normal_basis = p_xform.basis.inverse().transposed();
    }

    Array arrays = p_mesh->surface_get_arrays(p_surf_idx);
    if (arrays.size() < Mesh::ARRAY_MAX) {
        return false;
    }

    PackedVector3Array verts = arrays[Mesh::ARRAY_VERTEX];
    if (verts.is_empty()) {
        return false;
    }

    const int64_t vcount = verts.size();
    PackedVector3Array norms = arrays[Mesh::ARRAY_NORMAL];
    PackedFloat32Array tangents = arrays[Mesh::ARRAY_TANGENT];
    PackedVector2Array uvs = arrays[Mesh::ARRAY_TEX_UV];
    PackedVector2Array uv2s = arrays[Mesh::ARRAY_TEX_UV2];
    PackedColorArray colors = arrays[Mesh::ARRAY_COLOR];
    PackedInt32Array indices = arrays[Mesh::ARRAY_INDEX];

    const bool has_normals = norms.size() == vcount;
    const bool has_tangents = tangents.size() == vcount * 4;
    const bool has_uvs = uvs.size() == vcount;
    const bool has_uv2s = uv2s.size() == vcount;
    const bool has_colors = colors.size() == vcount;

    out_input.positions.resize(static_cast<size_t>(vcount) * 3);
    const Vector3* vptr = verts.ptr();
    for (int64_t i = 0; i < vcount; ++i) {
        Vector3 v = p_apply_xform ? p_xform.xform(vptr[i]) : vptr[i];
        out_input.positions[static_cast<size_t>(i) * 3 + 0] = v.x;
        out_input.positions[static_cast<size_t>(i) * 3 + 1] = v.y;
        out_input.positions[static_cast<size_t>(i) * 3 + 2] = v.z;
    }

    if (has_normals) {
        out_input.normals.resize(static_cast<size_t>(vcount) * 3);
        const Vector3* nptr = norms.ptr();
        for (int64_t i = 0; i < vcount; ++i) {
            Vector3 n = p_apply_xform ? normal_basis.xform(nptr[i]) : nptr[i];
            const float nlen = n.length();
            if (nlen > 1e-8f) {
                n /= nlen;
            } else {
                n = Vector3(0.0f, 1.0f, 0.0f);
            }
            out_input.normals[static_cast<size_t>(i) * 3 + 0] = n.x;
            out_input.normals[static_cast<size_t>(i) * 3 + 1] = n.y;
            out_input.normals[static_cast<size_t>(i) * 3 + 2] = n.z;
        }
    }

    if (has_tangents) {
        out_input.tangents.resize(static_cast<size_t>(vcount) * 4);
        const float* tptr = tangents.ptr();
        for (int64_t i = 0; i < vcount; ++i) {
            Vector3 t(tptr[i * 4 + 0], tptr[i * 4 + 1], tptr[i * 4 + 2]);
            float w = tptr[i * 4 + 3];
            if (p_apply_xform) {
                t = p_xform.basis.xform(t);
                // Gram-Schmidt orthogonalize transformed tangent against transformed normal
                if (has_normals) {
                    const Vector3 n(
                        out_input.normals[static_cast<size_t>(i) * 3 + 0],
                        out_input.normals[static_cast<size_t>(i) * 3 + 1],
                        out_input.normals[static_cast<size_t>(i) * 3 + 2]
                    );
                    t -= n * t.dot(n);
                }
                const float tlen = t.length();
                if (tlen > 1e-8f) {
                    t /= tlen;
                } else {
                    t = Vector3(1.0f, 0.0f, 0.0f);
                }
                // Negate handedness for negative-determinant mirrored transforms
                if (flip_winding) {
                    w = -w;
                }
            }
            out_input.tangents[static_cast<size_t>(i) * 4 + 0] = t.x;
            out_input.tangents[static_cast<size_t>(i) * 4 + 1] = t.y;
            out_input.tangents[static_cast<size_t>(i) * 4 + 2] = t.z;
            out_input.tangents[static_cast<size_t>(i) * 4 + 3] = w;
        }
    }

    if (has_uvs) {
        out_input.uvs.resize(static_cast<size_t>(vcount) * 2);
        const Vector2* uvptr = uvs.ptr();
        for (int64_t i = 0; i < vcount; ++i) {
            out_input.uvs[static_cast<size_t>(i) * 2 + 0] = uvptr[i].x;
            out_input.uvs[static_cast<size_t>(i) * 2 + 1] = uvptr[i].y;
        }
    }

    if (has_uv2s) {
        out_input.uv2s.resize(static_cast<size_t>(vcount) * 2);
        const Vector2* uv2ptr = uv2s.ptr();
        for (int64_t i = 0; i < vcount; ++i) {
            out_input.uv2s[static_cast<size_t>(i) * 2 + 0] = uv2ptr[i].x;
            out_input.uv2s[static_cast<size_t>(i) * 2 + 1] = uv2ptr[i].y;
        }
    }

    if (has_colors) {
        out_input.colors.resize(static_cast<size_t>(vcount) * 4);
        const Color* cptr = colors.ptr();
        for (int64_t i = 0; i < vcount; ++i) {
            out_input.colors[static_cast<size_t>(i) * 4 + 0] = cptr[i].r;
            out_input.colors[static_cast<size_t>(i) * 4 + 1] = cptr[i].g;
            out_input.colors[static_cast<size_t>(i) * 4 + 2] = cptr[i].b;
            out_input.colors[static_cast<size_t>(i) * 4 + 3] = cptr[i].a;
        }
    }

    // Preserve CUSTOM0..3 channels (supports float1..4, RGBA8_UNORM/SNORM, and RG/RGBA_HALF -> float4)
    static constexpr Mesh::ArrayType kCustomTypes[4] = {
        Mesh::ARRAY_CUSTOM0, Mesh::ARRAY_CUSTOM1, Mesh::ARRAY_CUSTOM2, Mesh::ARRAY_CUSTOM3
    };
    static constexpr int kCustomShifts[4] = {
        Mesh::ARRAY_FORMAT_CUSTOM0_SHIFT,
        Mesh::ARRAY_FORMAT_CUSTOM1_SHIFT,
        Mesh::ARRAY_FORMAT_CUSTOM2_SHIFT,
        Mesh::ARRAY_FORMAT_CUSTOM3_SHIFT
    };
    const uint64_t fmt = arr_mesh.is_valid() ? static_cast<uint64_t>(arr_mesh->surface_get_format(p_surf_idx)) : 0ULL;
    for (int ch = 0; ch < 4; ++ch) {
        Variant cv = arrays[kCustomTypes[ch]];
        if (cv.get_type() == Variant::PACKED_FLOAT32_ARRAY) {
            PackedFloat32Array arr = cv;
            if (arr.size() == vcount * 4) {
                out_input.custom[ch].resize(static_cast<size_t>(vcount) * 4);
                std::memcpy(out_input.custom[ch].data(), arr.ptr(), static_cast<size_t>(vcount) * 4 * sizeof(float));
            } else if (vcount > 0 && (arr.size() == vcount || arr.size() == vcount * 2 || arr.size() == vcount * 3)) {
                const int64_t comps = arr.size() / vcount;
                out_input.custom[ch].assign(static_cast<size_t>(vcount) * 4, 0.0f);
                const float* src = arr.ptr();
                for (int64_t i = 0; i < vcount; ++i) {
                    for (int64_t c = 0; c < comps; ++c) {
                        out_input.custom[ch][static_cast<size_t>(i) * 4 + static_cast<size_t>(c)] = src[i * comps + c];
                    }
                }
            }
        } else if (cv.get_type() == Variant::PACKED_BYTE_ARRAY) {
            PackedByteArray barr = cv;
            const uint32_t cfmt = static_cast<uint32_t>((fmt >> kCustomShifts[ch]) & Mesh::ARRAY_FORMAT_CUSTOM_MASK);
            if (cfmt == Mesh::ARRAY_CUSTOM_RGBA8_UNORM && barr.size() == vcount * 4) {
                out_input.custom[ch].resize(static_cast<size_t>(vcount) * 4);
                const uint8_t* src = barr.ptr();
                for (int64_t i = 0; i < vcount * 4; ++i) {
                    out_input.custom[ch][static_cast<size_t>(i)] = static_cast<float>(src[i]) / 255.0f;
                }
            } else if (cfmt == Mesh::ARRAY_CUSTOM_RGBA8_SNORM && barr.size() == vcount * 4) {
                out_input.custom[ch].resize(static_cast<size_t>(vcount) * 4);
                const int8_t* src = reinterpret_cast<const int8_t*>(barr.ptr());
                for (int64_t i = 0; i < vcount * 4; ++i) {
                    out_input.custom[ch][static_cast<size_t>(i)] = std::max(static_cast<float>(src[i]) / 127.0f, -1.0f);
                }
            } else if (cfmt == Mesh::ARRAY_CUSTOM_RGBA_HALF && barr.size() == vcount * 8) {
                out_input.custom[ch].resize(static_cast<size_t>(vcount) * 4);
                const uint16_t* src = reinterpret_cast<const uint16_t*>(barr.ptr());
                for (int64_t i = 0; i < vcount * 4; ++i) {
                    out_input.custom[ch][static_cast<size_t>(i)] = half_to_float(src[i]);
                }
            } else if (cfmt == Mesh::ARRAY_CUSTOM_RG_HALF && barr.size() == vcount * 4) {
                out_input.custom[ch].assign(static_cast<size_t>(vcount) * 4, 0.0f);
                const uint16_t* src = reinterpret_cast<const uint16_t*>(barr.ptr());
                for (int64_t i = 0; i < vcount; ++i) {
                    out_input.custom[ch][static_cast<size_t>(i) * 4 + 0] = half_to_float(src[i * 2 + 0]);
                    out_input.custom[ch][static_cast<size_t>(i) * 4 + 1] = half_to_float(src[i * 2 + 1]);
                }
            }
        }
    }

    if (!indices.is_empty()) {
        const int64_t icount = (indices.size() / 3) * 3;
        out_input.indices.resize(static_cast<size_t>(icount));
        const int32_t* iptr = indices.ptr();
        for (int64_t i = 0; i < icount; ++i) {
            out_input.indices[static_cast<size_t>(i)] = static_cast<uint32_t>(iptr[i]);
        }
    } else {
        const int64_t icount = (vcount / 3) * 3;
        out_input.indices.resize(static_cast<size_t>(icount));
        std::iota(out_input.indices.begin(), out_input.indices.end(), 0u);
    }

    // Flip triangle winding for negative-determinant mirrored transforms so faces stay outward!
    if (flip_winding) {
        for (size_t i = 0; i + 2 < out_input.indices.size(); i += 3) {
            std::swap(out_input.indices[i + 1], out_input.indices[i + 2]);
        }
    }

    return !out_input.indices.empty();
}

void collect_node_meshes(
    Node* p_node,
    const Transform3D& p_parent_xform,
    bool p_include_own_xform,
    const granite::BakeConfig& p_cfg,
    std::vector<granite::SurfaceDag>& out_dags,
    TypedArray<Material>& out_mats
) {
    if (!p_node) return;
    Transform3D local_xform = p_parent_xform;
    if (p_include_own_xform) {
        if (auto* n3 = Object::cast_to<Node3D>(p_node)) {
            local_xform = p_parent_xform * n3->get_transform();
        }
    }

    if (auto* mi = Object::cast_to<MeshInstance3D>(p_node)) {
        // Skip skinned or blend-shape meshes (matches granite_import_plugin.gd static-mesh predicate)
        if (mi->get_skin().is_valid() || mi->get_blend_shape_count() > 0) {
            UtilityFunctions::push_warning(String("GraniteBaker: skipping skinned/blend-shape MeshInstance3D '") + mi->get_name() + "'.");
        } else {
            Ref<Mesh> mesh = mi->get_mesh();
            if (mesh.is_valid()) {
                const int32_t sc = mesh->get_surface_count();
                for (int32_t s = 0; s < sc; ++s) {
                    granite::SurfaceInput input;
                    if (!extract_surface_input(mesh, s, local_xform, true, input)) {
                        continue;
                    }
                    Ref<Material> mat = mi->get_active_material(s);
                    if (mat.is_null()) {
                        mat = mesh->surface_get_material(s);
                    }
                    if (mat.is_valid() && !mat->get_name().is_empty()) {
                        input.material_name = mat->get_name().utf8().get_data();
                    }

                    granite::SurfaceDag dag;
                    std::string err;
                    if (granite::bake_surface(input, p_cfg, dag, &err)) {
                        out_dags.push_back(std::move(dag));
                        out_mats.push_back(mat);
                    } else {
                        UtilityFunctions::push_warning(String("GraniteBaker: skipped surface: ") + String(err.c_str()));
                    }
                }
            }
        }
    }

    const int32_t child_count = p_node->get_child_count();
    for (int32_t i = 0; i < child_count; ++i) {
        collect_node_meshes(p_node->get_child(i), local_xform, true, p_cfg, out_dags, out_mats);
    }
}

} // namespace

void GraniteBaker::_bind_methods() {
    ClassDB::bind_static_method(
        "GraniteBaker",
        D_METHOD("bake_mesh", "mesh", "max_triangles", "uv_weight", "normal_weight", "protect_uv_seams"),
        &GraniteBaker::bake_mesh,
        DEFVAL(128),
        DEFVAL(0.5f),
        DEFVAL(0.5f),
        DEFVAL(true)
    );
    ClassDB::bind_static_method(
        "GraniteBaker",
        D_METHOD("bake_scene_node", "root", "max_triangles", "uv_weight", "normal_weight", "protect_uv_seams"),
        &GraniteBaker::bake_scene_node,
        DEFVAL(128),
        DEFVAL(0.5f),
        DEFVAL(0.5f),
        DEFVAL(true)
    );
    ClassDB::bind_static_method(
        "GraniteBaker",
        D_METHOD("optimize_mesh_lods", "mesh", "generate_lods", "lod_error_safety"),
        &GraniteBaker::optimize_mesh_lods,
        DEFVAL(true),
        DEFVAL(2.0f)
    );
}

Ref<GraniteMesh> GraniteBaker::bake_mesh(
    const Ref<Mesh>& p_mesh,
    int32_t p_max_triangles,
    float p_uv_weight,
    float p_normal_weight,
    bool p_protect_uv_seams
) {
    if (p_mesh.is_null()) {
        UtilityFunctions::push_error("GraniteBaker::bake_mesh: mesh is null.");
        return Ref<GraniteMesh>();
    }

    granite::BakeConfig cfg;
    cfg.max_triangles = static_cast<uint32_t>(std::clamp(p_max_triangles, 32, 256));
    cfg.uv_weight = p_uv_weight;
    cfg.normal_weight = p_normal_weight;
    cfg.protect_uv_seams = p_protect_uv_seams;

    std::vector<granite::SurfaceDag> dags;
    TypedArray<Material> mats;

    const int32_t sc = p_mesh->get_surface_count();
    for (int32_t s = 0; s < sc; ++s) {
        granite::SurfaceInput input;
        if (!extract_surface_input(p_mesh, s, Transform3D(), false, input)) {
            continue;
        }
        Ref<Material> mat = p_mesh->surface_get_material(s);
        if (mat.is_valid() && !mat->get_name().is_empty()) {
            input.material_name = mat->get_name().utf8().get_data();
        }
        granite::SurfaceDag dag;
        std::string err;
        if (granite::bake_surface(input, cfg, dag, &err)) {
            dags.push_back(std::move(dag));
            mats.push_back(mat);
        } else {
            UtilityFunctions::push_warning(String("GraniteBaker: surface ") + String::num_int64(s) + " failed: " + String(err.c_str()));
        }
    }

    if (dags.empty()) {
        UtilityFunctions::push_error("GraniteBaker::bake_mesh: no valid triangle surfaces baked.");
        return Ref<GraniteMesh>();
    }

    Ref<GraniteMesh> result;
    result.instantiate();
    result->set_surfaces_native(std::move(dags));
    result->set_materials(mats);
    return result;
}

Ref<GraniteMesh> GraniteBaker::bake_scene_node(
    Node* p_root,
    int32_t p_max_triangles,
    float p_uv_weight,
    float p_normal_weight,
    bool p_protect_uv_seams
) {
    if (!p_root) {
        UtilityFunctions::push_error("GraniteBaker::bake_scene_node: root is null.");
        return Ref<GraniteMesh>();
    }

    granite::BakeConfig cfg;
    cfg.max_triangles = static_cast<uint32_t>(std::clamp(p_max_triangles, 32, 256));
    cfg.uv_weight = p_uv_weight;
    cfg.normal_weight = p_normal_weight;
    cfg.protect_uv_seams = p_protect_uv_seams;

    std::vector<granite::SurfaceDag> dags;
    TypedArray<Material> mats;

    // Collect geometry relative to root (root's own parent transform is consistently ignored
    // whether root is a Node3D or a MeshInstance3D!)
    collect_node_meshes(p_root, Transform3D(), false, cfg, dags, mats);

    if (dags.empty()) {
        UtilityFunctions::push_error("GraniteBaker::bake_scene_node: no MeshInstance3D surfaces found.");
        return Ref<GraniteMesh>();
    }

    Ref<GraniteMesh> result;
    result.instantiate();
    result->set_surfaces_native(std::move(dags));
    result->set_materials(mats);
    return result;
}

Ref<ArrayMesh> GraniteBaker::optimize_mesh_lods(
    const Ref<ArrayMesh>& p_mesh,
    bool p_generate_lods,
    float p_lod_error_safety
) {
    if (p_mesh.is_null() || p_mesh->get_surface_count() <= 0) {
        return p_mesh;
    }

    const float safety = std::clamp(p_lod_error_safety, 1.0f, 8.0f);
    Ref<ArrayMesh> out;
    out.instantiate();

    static constexpr uint64_t kCustomFormatBits =
        (static_cast<uint64_t>(Mesh::ARRAY_FORMAT_CUSTOM_MASK) << Mesh::ARRAY_FORMAT_CUSTOM0_SHIFT) |
        (static_cast<uint64_t>(Mesh::ARRAY_FORMAT_CUSTOM_MASK) << Mesh::ARRAY_FORMAT_CUSTOM1_SHIFT) |
        (static_cast<uint64_t>(Mesh::ARRAY_FORMAT_CUSTOM_MASK) << Mesh::ARRAY_FORMAT_CUSTOM2_SHIFT) |
        (static_cast<uint64_t>(Mesh::ARRAY_FORMAT_CUSTOM_MASK) << Mesh::ARRAY_FORMAT_CUSTOM3_SHIFT);

    const int32_t sc = p_mesh->get_surface_count();
    for (int32_t s = 0; s < sc; ++s) {
        const Mesh::PrimitiveType prim = p_mesh->surface_get_primitive_type(s);
        Array arrays = p_mesh->surface_get_arrays(s);
        const uint64_t fmt = static_cast<uint64_t>(p_mesh->surface_get_format(s));
        const uint64_t custom_flags = fmt & kCustomFormatBits;
        Ref<Material> mat = p_mesh->surface_get_material(s);

        if (prim != Mesh::PRIMITIVE_TRIANGLES || arrays.size() < Mesh::ARRAY_MAX) {
            out->add_surface_from_arrays(prim, arrays, TypedArray<Array>(), Dictionary(), static_cast<BitField<Mesh::ArrayFormat>>(custom_flags));
            if (mat.is_valid()) out->surface_set_material(s, mat);
            continue;
        }

        PackedVector3Array verts = arrays[Mesh::ARRAY_VERTEX];
        PackedInt32Array idx_arr = arrays[Mesh::ARRAY_INDEX];
        const size_t vcount = static_cast<size_t>(verts.size());
        const size_t icount = (static_cast<size_t>(idx_arr.size()) / 3u) * 3u;
        if (vcount < 3u || icount < 3u) {
            out->add_surface_from_arrays(prim, arrays, TypedArray<Array>(), Dictionary(), static_cast<BitField<Mesh::ArrayFormat>>(custom_flags));
            if (mat.is_valid()) out->surface_set_material(s, mat);
            continue;
        }

        std::vector<float> pos_xyz(vcount * 3u);
        const Vector3* vptr = verts.ptr();
        for (size_t i = 0; i < vcount; ++i) {
            pos_xyz[i * 3u + 0u] = vptr[i].x;
            pos_xyz[i * 3u + 1u] = vptr[i].y;
            pos_xyz[i * 3u + 2u] = vptr[i].z;
        }

        std::vector<uint32_t> base_idx(icount);
        const int32_t* iptr = idx_arr.ptr();
        for (size_t i = 0; i < icount; ++i) {
            base_idx[i] = static_cast<uint32_t>(iptr[i]);
        }

        // Lossless post-transform vertex cache & overdraw optimization on LOD0
        meshopt_optimizeVertexCache(base_idx.data(), base_idx.data(), icount, vcount);
        meshopt_optimizeOverdraw(base_idx.data(), base_idx.data(), icount, pos_xyz.data(), vcount, sizeof(float) * 3u, 1.05f);

        PackedInt32Array opt_idx;
        opt_idx.resize(static_cast<int64_t>(icount));
        int32_t* opt_dst = opt_idx.ptrw();
        for (size_t i = 0; i < icount; ++i) {
            opt_dst[i] = static_cast<int32_t>(base_idx[i]);
        }
        arrays[Mesh::ARRAY_INDEX] = opt_idx;

        const bool has_colors = (arrays[Mesh::ARRAY_COLOR].get_type() == Variant::PACKED_COLOR_ARRAY) &&
                                !PackedColorArray(arrays[Mesh::ARRAY_COLOR]).is_empty();
        Dictionary lods;
        if (p_generate_lods && icount >= 1536u) { // >= 512 triangles; attribute-weighted + dye/piece-seam-locked LODs
            const float mesh_scale = meshopt_simplifyScale(pos_xyz.data(), vcount, sizeof(float) * 3u);
            if (mesh_scale > 1e-5f) {
                PackedVector3Array norms = arrays[Mesh::ARRAY_NORMAL];
                PackedVector2Array uvs = arrays[Mesh::ARRAY_TEX_UV];
                PackedColorArray colors = has_colors ? PackedColorArray(arrays[Mesh::ARRAY_COLOR]) : PackedColorArray();
                const bool use_norms = (norms.size() == static_cast<int64_t>(vcount));
                const bool use_uvs = (uvs.size() == static_cast<int64_t>(vcount));
                const bool use_colors = (colors.size() == static_cast<int64_t>(vcount));

                // Optional per-piece CUSTOM0 bytes (StillCells RGBA_HALF / float4) to hard-lock piece boundaries
                const Variant c0_var = arrays[Mesh::ARRAY_CUSTOM0];
                const uint8_t* c0_bytes = nullptr;
                size_t c0_stride = 0u;
                PackedByteArray c0_barr;
                PackedFloat32Array c0_farr;
                if (c0_var.get_type() == Variant::PACKED_BYTE_ARRAY) {
                    c0_barr = c0_var;
                    if (vcount > 0 && (static_cast<size_t>(c0_barr.size()) % vcount) == 0u) {
                        c0_stride = static_cast<size_t>(c0_barr.size()) / vcount;
                        if (c0_stride >= 4u) c0_bytes = c0_barr.ptr();
                    }
                } else if (c0_var.get_type() == Variant::PACKED_FLOAT32_ARRAY) {
                    c0_farr = c0_var;
                    if (vcount > 0 && (static_cast<size_t>(c0_farr.size()) % vcount) == 0u) {
                        c0_stride = (static_cast<size_t>(c0_farr.size()) / vcount) * sizeof(float);
                        if (c0_stride >= 4u) c0_bytes = reinterpret_cast<const uint8_t*>(c0_farr.ptr());
                    }
                }

                // Build attribute array (normals + UVs + RGBA color with strong COLOR.b weight for u_dye_palette)
                size_t attr_count = 0u;
                float attr_weights[9] = {};
                if (use_norms) {
                    attr_weights[attr_count + 0] = 0.5f;
                    attr_weights[attr_count + 1] = 0.5f;
                    attr_weights[attr_count + 2] = 0.5f;
                    attr_count += 3u;
                }
                if (use_uvs) {
                    attr_weights[attr_count + 0] = 0.5f;
                    attr_weights[attr_count + 1] = 0.5f;
                    attr_count += 2u;
                }
                if (use_colors) {
                    attr_weights[attr_count + 0] = 4.0f;
                    attr_weights[attr_count + 1] = 4.0f;
                    attr_weights[attr_count + 2] = 32.0f; // High weight on COLOR.b palette index
                    attr_weights[attr_count + 3] = 4.0f;
                    attr_count += 4u;
                }

                std::vector<float> attr_data;
                if (attr_count > 0u) {
                    attr_data.resize(vcount * attr_count);
                    const Vector3* nptr = use_norms ? norms.ptr() : nullptr;
                    const Vector2* uvptr = use_uvs ? uvs.ptr() : nullptr;
                    const Color* cptr = use_colors ? colors.ptr() : nullptr;
                    for (size_t i = 0; i < vcount; ++i) {
                        float* dst = &attr_data[i * attr_count];
                        size_t k = 0u;
                        if (use_norms) {
                            dst[k++] = nptr[i].x;
                            dst[k++] = nptr[i].y;
                            dst[k++] = nptr[i].z;
                        }
                        if (use_uvs) {
                            dst[k++] = uvptr[i].x;
                            dst[k++] = uvptr[i].y;
                        }
                        if (use_colors) {
                            dst[k++] = cptr[i].r;
                            dst[k++] = cptr[i].g;
                            dst[k++] = cptr[i].b;
                            dst[k++] = cptr[i].a;
                        }
                    }
                }

                // Lock any vertex touching a COLOR.b dye transition or a CUSTOM0 piece-frame transition
                std::vector<unsigned char> vlock;
                if (use_colors || c0_bytes != nullptr) {
                    vlock.assign(vcount, 0u);
                    const Color* cptr = use_colors ? colors.ptr() : nullptr;
                    for (size_t i = 0; i + 2u < icount; i += 3u) {
                        const uint32_t tri[3] = {base_idx[i], base_idx[i + 1u], base_idx[i + 2u]};
                        for (int e = 0; e < 3; ++e) {
                            const uint32_t a = tri[e];
                            const uint32_t b = tri[(e + 1) % 3];
                            bool seam = false;
                            if (cptr && std::abs(cptr[a].b - cptr[b].b) > 1e-3f) {
                                seam = true;
                            }
                            if (!seam && c0_bytes && std::memcmp(c0_bytes + a * c0_stride, c0_bytes + b * c0_stride, c0_stride) != 0) {
                                seam = true;
                            }
                            if (seam) {
                                vlock[a] = meshopt_SimplifyVertex_Lock;
                                vlock[b] = meshopt_SimplifyVertex_Lock;
                            }
                        }
                    }
                }

                static constexpr float kTargetFracs[3] = {0.50f, 0.25f, 0.12f};
                static constexpr float kMaxErrs[3]     = {0.004f, 0.014f, 0.038f};
                std::vector<uint32_t> tmp(icount);
                size_t prev_count = icount;
                float prev_key = 0.0f;
                for (int l = 0; l < 3; ++l) {
                    const size_t target_idx = std::max<size_t>(
                        (static_cast<size_t>(static_cast<double>(icount) * kTargetFracs[l]) / 3u) * 3u,
                        36u
                    );
                    if (target_idx >= prev_count * 85u / 100u) break;
                    float result_err = 0.0f;
                    size_t out_cnt = 0u;
                    if (attr_count > 0u) {
                        out_cnt = meshopt_simplifyWithAttributes(
                            tmp.data(),
                            base_idx.data(),
                            icount,
                            pos_xyz.data(),
                            vcount,
                            sizeof(float) * 3u,
                            attr_data.data(),
                            sizeof(float) * attr_count,
                            attr_weights,
                            attr_count,
                            vlock.empty() ? nullptr : vlock.data(),
                            target_idx,
                            kMaxErrs[l],
                            meshopt_SimplifyLockBorder,
                            &result_err
                        );
                    } else {
                        out_cnt = meshopt_simplify(
                            tmp.data(),
                            base_idx.data(),
                            icount,
                            pos_xyz.data(),
                            vcount,
                            sizeof(float) * 3u,
                            target_idx,
                            kMaxErrs[l],
                            meshopt_SimplifyLockBorder,
                            &result_err
                        );
                    }
                    if (out_cnt < 3u || out_cnt >= prev_count * 85u / 100u) continue;
                    // Conservative world-space error key (safety >= 2.0-2.5x stricter than Godot ImporterMesh LOD!)
                    const float key = std::max(result_err * mesh_scale * safety, prev_key + 1e-4f);
                    meshopt_optimizeVertexCache(tmp.data(), tmp.data(), out_cnt, vcount);
                    PackedInt32Array lod_arr;
                    lod_arr.resize(static_cast<int64_t>(out_cnt));
                    int32_t* ldst = lod_arr.ptrw();
                    for (size_t k = 0; k < out_cnt; ++k) {
                        ldst[k] = static_cast<int32_t>(tmp[k]);
                    }
                    lods[key] = lod_arr;
                    prev_count = out_cnt;
                    prev_key = key;
                }
            }
        }

        out->add_surface_from_arrays(prim, arrays, TypedArray<Array>(), lods, static_cast<BitField<Mesh::ArrayFormat>>(custom_flags));
        if (mat.is_valid()) {
            out->surface_set_material(s, mat);
        }
    }

    return out;
}

} // namespace godot
