#include "granite_hiz_culler.h"
#include "granite_batch.h"
#include "granite_hiz_provider.h"
#include "granite_instance.h"

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/geometry_instance3d.hpp>
#include <godot_cpp/classes/mesh.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/classes/multi_mesh.hpp>
#include <godot_cpp/classes/multi_mesh_instance3d.hpp>
#include <godot_cpp/classes/viewport.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/core/object.hpp>
#include <godot_cpp/variant/aabb.hpp>
#include <godot_cpp/variant/projection.hpp>
#include <godot_cpp/variant/transform3d.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace godot {

namespace {

int32_t estimate_mesh_triangles(const Ref<Mesh>& p_mesh) {
    if (p_mesh.is_null()) return 0;
    int64_t total = 0;
    Ref<ArrayMesh> am = p_mesh;
    if (am.is_valid()) {
        const int32_t sc = am->get_surface_count();
        for (int32_t s = 0; s < sc; ++s) {
            const int64_t ilen = am->surface_get_array_index_len(s);
            if (ilen > 0) {
                total += ilen / 3;
            } else {
                total += am->surface_get_array_len(s) / 3;
            }
        }
    } else {
        const int32_t sc = p_mesh->get_surface_count();
        for (int32_t s = 0; s < sc; ++s) {
            Array a = p_mesh->surface_get_arrays(s);
            if (a.size() >= Mesh::ARRAY_MAX) {
                PackedInt32Array idx = a[Mesh::ARRAY_INDEX];
                if (!idx.is_empty()) {
                    total += idx.size() / 3;
                } else {
                    PackedVector3Array v = a[Mesh::ARRAY_VERTEX];
                    total += v.size() / 3;
                }
            }
        }
    }
    return static_cast<int32_t>(std::min<int64_t>(total, INT32_MAX));
}

} // namespace

void GraniteHiZCuller3D::_bind_methods() {
    ClassDB::bind_method(D_METHOD("clear"), &GraniteHiZCuller3D::clear);
    ClassDB::bind_method(D_METHOD("register_subtree", "root", "radius_pad"), &GraniteHiZCuller3D::register_subtree, DEFVAL(0.0f));
    ClassDB::bind_method(D_METHOD("register_node", "node", "radius_pad"), &GraniteHiZCuller3D::register_node, DEFVAL(0.0f));
    ClassDB::bind_method(D_METHOD("unregister_node", "node"), &GraniteHiZCuller3D::unregister_node);
    ClassDB::bind_method(D_METHOD("set_hiz_enabled", "enabled"), &GraniteHiZCuller3D::set_hiz_enabled);
    ClassDB::bind_method(D_METHOD("get_hiz_enabled"), &GraniteHiZCuller3D::get_hiz_enabled);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "hiz_enabled"), "set_hiz_enabled", "get_hiz_enabled");

    ClassDB::bind_method(D_METHOD("update_for_camera", "camera"), &GraniteHiZCuller3D::update_for_camera);
    ClassDB::bind_method(D_METHOD("get_live_stats"), &GraniteHiZCuller3D::get_live_stats);
}

void GraniteHiZCuller3D::_notification(int p_what) {
    switch (p_what) {
        case NOTIFICATION_READY: {
            set_process(true);
            break;
        }
        case NOTIFICATION_EXIT_TREE:
        case NOTIFICATION_PREDELETE: {
            _restore_all_visible();
            break;
        }
        case NOTIFICATION_PROCESS: {
            if (_obj_id.empty()) break;
            if (Engine::get_singleton() && Engine::get_singleton()->is_editor_hint()) break;
            if (Viewport* vp = get_viewport()) {
                if (Camera3D* cam = vp->get_camera_3d()) {
                    _update_for_camera(cam);
                }
            }
            break;
        }
        default:
            break;
    }
}

void GraniteHiZCuller3D::_restore_all_visible() {
    if (_hiz_culled_count == 0) return;
    const size_t n = _obj_id.size();
    for (size_t i = 0; i < n; ++i) {
        if (_last_vis[i] == 0u) {
            if (Object* obj = ObjectDB::get_instance(_obj_id[i])) {
                if (auto* gi = Object::cast_to<GeometryInstance3D>(obj)) {
                    gi->set_visible(true);
                }
            }
            _last_vis[i] = 1u;
        }
    }
    _hiz_culled_count = 0;
    _hiz_culled_tris = 0;
    _applied_hiz_for_pose = false;
}

void GraniteHiZCuller3D::clear() {
    _restore_all_visible();
    _wx.clear();
    _wy.clear();
    _wz.clear();
    _wr.clear();
    _max_dist_sq.clear();
    _obj_id.clear();
    _tri_est.clear();
    _last_vis.clear();
    _id_to_idx.clear();
    _has_last_pose = false;
    _applied_hiz_for_pose = false;
}

void GraniteHiZCuller3D::set_hiz_enabled(bool p_enabled) {
    if (_hiz_enabled == p_enabled) return;
    _hiz_enabled = p_enabled;
    if (!_hiz_enabled) {
        _restore_all_visible();
    }
    _has_last_pose = false;
    _applied_hiz_for_pose = false;
}

void GraniteHiZCuller3D::_remove_at(size_t p_idx, bool p_restore_visible) {
    const size_t n = _obj_id.size();
    if (p_idx >= n) return;
    const uint64_t id = _obj_id[p_idx];
    if (_last_vis[p_idx] == 0u) {
        if (p_restore_visible) {
            if (Object* obj = ObjectDB::get_instance(id)) {
                if (auto* gi = Object::cast_to<GeometryInstance3D>(obj)) {
                    gi->set_visible(true);
                }
            }
        }
        _hiz_culled_count = std::max(0, _hiz_culled_count - 1);
        _hiz_culled_tris = std::max<int64_t>(0, _hiz_culled_tris - _tri_est[p_idx]);
    }
    _id_to_idx.erase(id);
    const size_t last = n - 1u;
    if (p_idx != last) {
        const uint64_t moved_id = _obj_id[last];
        _wx[p_idx] = _wx[last];
        _wy[p_idx] = _wy[last];
        _wz[p_idx] = _wz[last];
        _wr[p_idx] = _wr[last];
        _max_dist_sq[p_idx] = _max_dist_sq[last];
        _obj_id[p_idx] = moved_id;
        _tri_est[p_idx] = _tri_est[last];
        _last_vis[p_idx] = _last_vis[last];
        _id_to_idx[moved_id] = p_idx;
    }
    _wx.pop_back();
    _wy.pop_back();
    _wz.pop_back();
    _wr.pop_back();
    _max_dist_sq.pop_back();
    _obj_id.pop_back();
    _tri_est.pop_back();
    _last_vis.pop_back();
}

bool GraniteHiZCuller3D::_try_register_geometry(Node* p_node, float p_radius_pad) {
    if (!p_node) return false;
    auto* gi = Object::cast_to<GeometryInstance3D>(p_node);
    if (!gi || gi->get_cast_shadows_setting() != GeometryInstance3D::SHADOW_CASTING_SETTING_OFF) {
        return false;
    }
    const uint64_t id = gi->get_instance_id();
    const bool already_registered = (_id_to_idx.find(id) != _id_to_idx.end());
    if (!already_registered && !gi->is_visible()) {
        return false;
    }

    int32_t tris = 0;
    bool valid_geom = false;
    AABB local_ab;
    if (auto* mi = Object::cast_to<MeshInstance3D>(gi)) {
        if (mi->get_mesh().is_valid()) {
            tris = estimate_mesh_triangles(mi->get_mesh());
            valid_geom = (tris > 0);
            local_ab = gi->get_aabb();
        }
    } else if (auto* mmi = Object::cast_to<MultiMeshInstance3D>(gi)) {
        Ref<MultiMesh> mm = mmi->get_multimesh();
        if (mm.is_valid() && mm->get_mesh().is_valid()) {
            int32_t cnt = mm->get_visible_instance_count();
            if (cnt < 0) cnt = mm->get_instance_count();
            if (cnt > 0) {
                tris = static_cast<int32_t>(std::min<int64_t>(
                    static_cast<int64_t>(estimate_mesh_triangles(mm->get_mesh())) * static_cast<int64_t>(cnt),
                    INT32_MAX
                ));
                valid_geom = (tris > 0);
                AABB cab = mm->get_custom_aabb();
                local_ab = (cab.size.length_squared() > 1e-8f) ? cab : gi->get_aabb();
            }
        }
    }

    if (!valid_geom || local_ab.size.length_squared() <= 1e-8f) {
        return false;
    }

    const Transform3D xf = gi->is_inside_tree() ? gi->get_global_transform() : gi->get_transform();
    Vector3 wmin(1e30f, 1e30f, 1e30f);
    Vector3 wmax(-1e30f, -1e30f, -1e30f);
    for (int c = 0; c < 8; ++c) {
        const Vector3 p = xf.xform(local_ab.get_endpoint(c));
        wmin = wmin.min(p);
        wmax = wmax.max(p);
    }
    const Vector3 wc = (wmin + wmax) * 0.5f;
    const float wr = (wmax - wmin).length() * 0.5f + std::max(p_radius_pad, 0.0f);
    // Skip huge world-scale shells (radius > 120 m) which always span screen edges anyway
    if (wr <= 0.05f || wr > 120.0f) {
        return false;
    }

    const float vis_end = gi->get_visibility_range_end();
    const float vis_margin = gi->get_visibility_range_end_margin();
    const float max_d = (vis_end > 0.0f) ? (vis_end + vis_margin + wr + 4.0f) : 0.0f;

    auto it = _id_to_idx.find(id);
    if (it != _id_to_idx.end()) {
        const size_t idx = it->second;
        _wx[idx] = wc.x;
        _wy[idx] = wc.y;
        _wz[idx] = wc.z;
        _wr[idx] = wr;
        _max_dist_sq[idx] = max_d * max_d;
        _tri_est[idx] = tris;
        return true;
    }

    const size_t idx = _obj_id.size();
    _wx.push_back(wc.x);
    _wy.push_back(wc.y);
    _wz.push_back(wc.z);
    _wr.push_back(wr);
    _max_dist_sq.push_back(max_d * max_d);
    _obj_id.push_back(id);
    _tri_est.push_back(tris);
    _last_vis.push_back(1u);
    _id_to_idx[id] = idx;
    return true;
}

void GraniteHiZCuller3D::_collect_recursive(Node* p_node, float p_radius_pad) {
    if (!p_node) return;
    // Granite batches & hero instances already run their own native internal Hi-Z culling!
    if (Object::cast_to<GraniteClusterBatch3D>(p_node) || Object::cast_to<GraniteMeshInstance3D>(p_node)) {
        return;
    }

    _try_register_geometry(p_node, p_radius_pad);

    const int32_t cc = p_node->get_child_count();
    for (int32_t i = 0; i < cc; ++i) {
        _collect_recursive(p_node->get_child(i), p_radius_pad);
    }
}

int32_t GraniteHiZCuller3D::register_subtree(Node* p_root, float p_radius_pad) {
    if (!p_root) return 0;
    const size_t before = _obj_id.size();
    _collect_recursive(p_root, p_radius_pad);
    _has_last_pose = false;
    _applied_hiz_for_pose = false;
    return static_cast<int32_t>(_obj_id.size() - before);
}

bool GraniteHiZCuller3D::register_node(Node* p_node, float p_radius_pad) {
    if (!p_node) return false;
    if (Object::cast_to<GraniteClusterBatch3D>(p_node) || Object::cast_to<GraniteMeshInstance3D>(p_node)) {
        return false;
    }
    const bool ok = _try_register_geometry(p_node, p_radius_pad);
    if (ok) {
        _has_last_pose = false;
        _applied_hiz_for_pose = false;
    }
    return ok;
}

bool GraniteHiZCuller3D::unregister_node(Node* p_node) {
    if (!p_node) return false;
    auto it = _id_to_idx.find(p_node->get_instance_id());
    if (it == _id_to_idx.end()) return false;
    _remove_at(it->second, true);
    return true;
}

void GraniteHiZCuller3D::update_for_camera(Camera3D* p_camera) {
    _has_last_pose = false;
    _applied_hiz_for_pose = false;
    _update_for_camera(p_camera);
}

void GraniteHiZCuller3D::_update_for_camera(Camera3D* p_cam) {
    if (!p_cam || _obj_id.empty()) return;

    if (!_hiz_enabled) {
        _restore_all_visible();
        _hiz_active = false;
        _last_eval_us = 0.0;
        return;
    }

    const auto t0 = std::chrono::high_resolution_clock::now();

    const bool is_ortho = (p_cam->get_projection() == Camera3D::PROJECTION_ORTHOGONAL);
    if (is_ortho || !p_cam->is_inside_tree()) {
        _restore_all_visible();
        _hiz_active = false;
        _last_eval_us = 0.0;
        return;
    }

    Transform3D cam_xf = p_cam->get_global_transform();
    const float hoff = p_cam->get_h_offset();
    const float voff = p_cam->get_v_offset();
    if (hoff != 0.0f || voff != 0.0f) {
        cam_xf.origin += cam_xf.basis.get_column(0) * hoff + cam_xf.basis.get_column(1) * voff;
    }
    const Vector3 cam_pos = cam_xf.origin;
    const Basis cam_basis = cam_xf.basis.orthonormalized();

    float vp_aspect = 16.0f / 9.0f;
    Viewport* vp = p_cam->get_viewport();
    if (!vp) vp = get_viewport();
    if (vp) {
        const Vector2 sz = vp->get_visible_rect().size;
        vp_aspect = std::max(sz.x, 1.0f) / std::max(sz.y, 1.0f);
    }
    const float proj_y = std::abs(p_cam->get_camera_projection().columns[1].y);

    std::shared_ptr<const granite::HiZPyramid> hiz_pyr = GraniteHiZProvider::get_latest_pyramid();
    bool hiz_active = false;
    float hiz_cam_delta = 0.0f;
    float hiz_fwd_dot = 0.0f;
    if (hiz_pyr && hiz_pyr->valid && !hiz_pyr->is_ortho) {
        Engine* eng = Engine::get_singleton();
        const uint64_t cur_frame = eng ? eng->get_process_frames() : 0ULL;
        const uint64_t eff_hiz_frame = std::max(hiz_pyr->frame_id, GraniteHiZProvider::get_latest_valid_frame());
        const bool frame_ok = (cur_frame >= hiz_pyr->frame_id) && (cur_frame <= eff_hiz_frame + 12ULL);
        const Vector3 hiz_cam_pos(hiz_pyr->cam_pos[0], hiz_pyr->cam_pos[1], hiz_pyr->cam_pos[2]);
        const Vector3 hiz_cam_fwd(hiz_pyr->cam_fwd[0], hiz_pyr->cam_fwd[1], hiz_pyr->cam_fwd[2]);
        Vector3 cur_fwd = -cam_basis.get_column(2);
        if (cur_fwd.length_squared() > 1e-8f) cur_fwd = cur_fwd.normalized();
        else cur_fwd = Vector3(0.0f, 0.0f, -1.0f);
        hiz_cam_delta = cam_pos.distance_to(hiz_cam_pos);
        hiz_fwd_dot = cur_fwd.dot(hiz_cam_fwd);
        const bool aspect_ok = std::abs(vp_aspect - hiz_pyr->aspect) < 0.05f;
        const bool fov_ok = std::abs(proj_y - std::abs(hiz_pyr->p11)) < 0.05f;
        if (frame_ok && aspect_ok && fov_ok && hiz_cam_delta <= 12.0f && hiz_fwd_dot >= 0.5f) {
            hiz_active = true;
        }
    }

    if (!hiz_active) {
        _restore_all_visible();
        _hiz_active = false;
        _has_last_pose = false;
        _last_eval_us = 0.0;
        return;
    }

    const bool hiz_can_upgrade = (hiz_pyr->generation != _last_hiz_gen) &&
        (hiz_cam_delta <= 0.05f) && (hiz_fwd_dot > 0.9995f);

    if (_has_last_pose && !hiz_can_upgrade &&
        std::abs(proj_y - _last_proj_y) < 1e-5f &&
        std::abs(vp_aspect - _last_vp_aspect) < 1e-4f) {
        const float moved = cam_pos.distance_to(_last_cam_pos);
        const float d0 = cam_basis.get_column(2).dot(_last_cam_basis.get_column(2));
        const float d1 = cam_basis.get_column(1).dot(_last_cam_basis.get_column(1));
        if (moved <= 1e-5f && d0 > 0.999999f && d1 > 0.999999f) {
            _last_eval_us = 0.0;
            return;
        }
    }

    const float* m = hiz_pyr->view_mat;
    const float m0 = m[0], m4 = m[4], m8  = m[8],  m12 = m[12];
    const float m1 = m[1], m5 = m[5], m9  = m[9],  m13 = m[13];
    const float m2 = m[2], m6 = m[6], m10 = m[10], m14 = m[14];

    const float cx_cam = cam_pos.x, cy_cam = cam_pos.y, cz_cam = cam_pos.z;
    const size_t n = _obj_id.size();
    const float* wx_p = _wx.data();
    const float* wy_p = _wy.data();
    const float* wz_p = _wz.data();
    const float* wr_p = _wr.data();
    const float* md2_p = _max_dist_sq.data();
    const uint64_t* id_p = _obj_id.data();
    const int32_t* tri_p = _tri_est.data();
    uint8_t* vis_p = _last_vis.data();
    const granite::HiZPyramid* pyr = hiz_pyr.get();

    int32_t culled = 0;
    int64_t culled_tris = 0;

    for (size_t i = 0; i < n; ++i) {
        const float wx = wx_p[i];
        const float wy = wy_p[i];
        const float wz = wz_p[i];

        bool occluded = false;
        const float max_d2 = md2_p[i];
        bool in_range = true;
        if (max_d2 > 0.0f) {
            const float dx = wx - cx_cam;
            const float dy = wy - cy_cam;
            const float dz = wz - cz_cam;
            in_range = (dx * dx + dy * dy + dz * dz <= max_d2);
        }

        if (in_range) {
            const float cv[3] = {
                m0 * wx + m4 * wy + m8  * wz + m12,
                m1 * wx + m5 * wy + m9  * wz + m13,
                m2 * wx + m6 * wy + m10 * wz + m14,
            };
            occluded = pyr->is_view_sphere_occluded(cv, wr_p[i], hiz_cam_delta);
        }

        const uint8_t want_vis = occluded ? 0u : 1u;
        if (occluded) {
            culled++;
            culled_tris += tri_p[i];
        }
        if (want_vis != vis_p[i]) {
            if (Object* obj = ObjectDB::get_instance(id_p[i])) {
                if (auto* gi = Object::cast_to<GeometryInstance3D>(obj)) {
                    gi->set_visible(want_vis != 0u);
                }
            }
            vis_p[i] = want_vis;
        }
    }

    _has_last_pose = true;
    _last_cam_pos = cam_pos;
    _last_cam_basis = cam_basis;
    _last_proj_y = proj_y;
    _last_vp_aspect = vp_aspect;
    _applied_hiz_for_pose = (hiz_cam_delta <= 0.05f) && (hiz_fwd_dot > 0.9995f);
    _last_hiz_gen = hiz_pyr->generation;
    _hiz_culled_count = culled;
    _hiz_culled_tris = culled_tris;
    _hiz_active = true;

    const auto t1 = std::chrono::high_resolution_clock::now();
    _last_eval_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
}

Dictionary GraniteHiZCuller3D::get_live_stats() const {
    Dictionary d;
    d["registered_count"] = static_cast<int64_t>(_obj_id.size());
    d["hiz_culled_count"] = _hiz_culled_count;
    d["hiz_culled_triangles"] = _hiz_culled_tris;
    d["hiz_active"] = _hiz_active;
    d["last_eval_us"] = _last_eval_us;
    return d;
}

} // namespace godot
