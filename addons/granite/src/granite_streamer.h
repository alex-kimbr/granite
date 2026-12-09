#pragma once

#include "granite_mesh.h"

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/string.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace godot {

/// Native C++20 Async Out-of-Core Cluster Page Streamer for Granite v1.0.
///
/// Architecture:
///   - Lazily spawns a dedicated background worker thread on first page request (zero idle threads on probe).
///   - Reads compressed/raw Format v3 pages via Godot `FileAccess` (works inside exported `.pck` archives
///     AND on Unicode Windows paths!) and runs `meshopt_decodeIndexBuffer` + vertex-index validation off-thread.
///   - Idempotent per-`GraniteMesh` refcounted registration (`ObjectID`), collision-free `PageKey` hashing,
///     and strict depth-monotonic tail-first LRU eviction that truly frees `page_indices` heap memory.
class GranitePageStreamer : public RefCounted {
    GDCLASS(GranitePageStreamer, RefCounted)

private:
    struct PageKey {
        uint64_t mesh_id = 0;
        uint32_t surface_index = 0;
        uint32_t page_index = 0;
        bool operator==(const PageKey& o) const {
            return mesh_id == o.mesh_id && surface_index == o.surface_index && page_index == o.page_index;
        }
    };

    struct PageKeyHash {
        size_t operator()(const PageKey& k) const noexcept {
            size_t h = std::hash<uint64_t>{}(k.mesh_id);
            h ^= std::hash<uint32_t>{}(k.surface_index) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<uint32_t>{}(k.page_index) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };

    struct StreamJob {
        uint64_t mesh_id = 0;
        uint64_t file_generation = 0;
        std::string res_path_utf8;
        uint32_t surface_index = 0;
        uint32_t page_index = 0;
        uint64_t file_offset = 0;
        uint32_t compressed_size = 0;
        uint32_t expected_index_count = 0;
        uint32_t vertex_count = 0;
        bool compressed = true;
        float priority = 0.0f;
    };

    struct CompletedPage {
        uint64_t mesh_id = 0;
        uint64_t file_generation = 0;
        uint32_t surface_index = 0;
        uint32_t page_index = 0;
        std::vector<uint32_t> indices;
        std::string error;
        double decode_ms = 0.0;
        bool ok = false;
    };

    struct PageLruEntry {
        uint64_t mesh_id = 0;
        uint32_t surface_index = 0;
        uint32_t page_index = 0;
        uint32_t bytes = 0;
        int32_t min_depth = 0;
        uint64_t last_used_frame = 0;
    };

    struct RegisteredMesh {
        uint64_t id = 0;
        uint64_t object_id = 0;
        uint64_t file_generation = 0;
        uint32_t ref_count = 1;
        Ref<GraniteMesh> mesh;
    };

    // Main-thread state
    uint64_t _next_mesh_id = 1;
    uint64_t _fallback_frame_counter = 1;
    uint64_t _memory_budget_bytes = 128ULL * 1024ULL * 1024ULL; // 128 MB default
    uint64_t _resident_bytes = 0;
    uint64_t _streamed_in_count = 0;
    uint64_t _evicted_count = 0;
    uint64_t _failed_count = 0;
    double _total_io_decode_ms = 0.0;

    std::unordered_map<uint64_t, RegisteredMesh> _meshes;
    std::unordered_map<uint64_t, uint64_t> _object_to_mesh_id;
    std::unordered_map<PageKey, PageLruEntry, PageKeyHash> _resident_lru;
    std::unordered_set<PageKey, PageKeyHash> _in_flight;
    std::unordered_map<PageKey, uint64_t, PageKeyHash> _failed_backoff_until_frame;

    // Worker-thread synchronization
    std::mutex _queue_mutex;
    std::condition_variable _queue_cv;
    std::vector<StreamJob> _pending_jobs;
    std::vector<CompletedPage> _completed_pages;
    std::atomic<bool> _stop{false};
    bool _worker_started = false;
    std::thread _worker;

    uint64_t _current_frame();
    void _sync_mesh_generation(RegisteredMesh& p_rm);
    void _ensure_worker_started();
    void _worker_loop();
    void _enforce_budget(bool p_allow_current_frame);

protected:
    static void _bind_methods();

public:
    GranitePageStreamer();
    ~GranitePageStreamer() override;

    // Called during module uninitialization to cleanly join any live worker threads
    static void shutdown_all_active();

    // Register a streaming-opened GraniteMesh (idempotent & refcounted per GraniteMesh instance); returns mesh_id (> 0)
    int64_t register_mesh(const Ref<GraniteMesh>& p_mesh);
    void unregister_mesh(int64_t p_mesh_id);

    // Enqueue a non-resident page for asynchronous background read + meshopt decode
    bool request_page(int64_t p_mesh_id, int32_t p_surface_index, int32_t p_page_index, float p_priority = 1.0f);

    // Mark a page as used on the current frame (protects active pages from LRU eviction)
    void touch_page(int64_t p_mesh_id, int32_t p_surface_index, int32_t p_page_index);

    // Commit up to `p_max_commits` completed background pages on the main thread and enforce LRU budget.
    int32_t poll_completed(int32_t p_max_commits = 8);

    // Wait synchronously until all queued jobs are decoded and committed (with safety timeout in ms)
    int32_t flush_all(int32_t p_timeout_ms = 5000);

    void set_memory_budget_mb(float p_mb);
    float get_memory_budget_mb() const;

    Dictionary get_stats() const;
    void shutdown();
};

} // namespace godot
