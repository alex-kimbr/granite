#pragma once

#include <godot_cpp/classes/camera3d.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/variant/basis.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace godot {

/// Granite v1.4 General Scene Hardware Hi-Z Occlusion Culler.
///
/// Consumes the same zero-stall 256x128 Reverse-Z conservative MIN pyramid published by `GraniteHiZProvider`
/// to occlusion-cull static or dynamically streamed visual-only (`SHADOW_CASTING_SETTING_OFF`) `MeshInstance3D`
/// or `MultiMeshInstance3D` nodes in Godot (merged micro/still cells, masonry tiles, streamed grass & flora
/// chunks) — without ever touching shadow casters, with O(1) register/unregister, 0.0 us stationary pose
/// caching, and 100% lossless disocclusion safety!
class GraniteHiZCuller3D : public Node3D {
    GDCLASS(GraniteHiZCuller3D, Node3D)

private:
    // Data-Oriented SoA target arrays (hot culling loop stays strictly L1/L2 cache-linear!)
    std::vector<float> _wx;
    std::vector<float> _wy;
    std::vector<float> _wz;
    std::vector<float> _wr;
    std::vector<float> _max_dist_sq; // 0 = no visibility_range_end cap
    std::vector<uint64_t> _obj_id;
    std::vector<int32_t> _tri_est;
    std::vector<uint8_t> _last_vis;  // 1 = visible, 0 = hidden by Hi-Z
    std::unordered_map<uint64_t, size_t> _id_to_idx;

    bool _hiz_enabled = true;
    bool _has_last_pose = false;
    bool _applied_hiz_for_pose = false;
    uint64_t _last_hiz_gen = 0;
    Vector3 _last_cam_pos;
    Basis _last_cam_basis;
    float _last_proj_y = 0.0f;
    float _last_vp_aspect = 0.0f;

    int32_t _hiz_culled_count = 0;
    int64_t _hiz_culled_tris = 0;
    bool _hiz_active = false;
    double _last_eval_us = 0.0;

    bool _try_register_geometry(Node* p_node, float p_radius_pad);
    void _collect_recursive(Node* p_node, float p_radius_pad);
    void _remove_at(size_t p_idx, bool p_restore_visible);
    void _restore_all_visible();
    void _update_for_camera(Camera3D* p_cam);

protected:
    static void _bind_methods();
    void _notification(int p_what);

public:
    GraniteHiZCuller3D() = default;
    ~GraniteHiZCuller3D() override = default;

    void clear();
    int32_t register_subtree(Node* p_root, float p_radius_pad = 0.0f);
    bool register_node(Node* p_node, float p_radius_pad = 0.0f);
    bool unregister_node(Node* p_node);

    void set_hiz_enabled(bool p_enabled);
    bool get_hiz_enabled() const { return _hiz_enabled; }

    void update_for_camera(Camera3D* p_camera);
    Dictionary get_live_stats() const;
};

} // namespace godot
