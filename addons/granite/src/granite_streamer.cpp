#include "granite_streamer.h"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>

namespace godot {

namespace {
std::mutex g_active_streamers_mutex;
std::unordered_set<GranitePageStreamer*> g_active_streamers;
} // namespace

void GranitePageStreamer::_bind_methods() {
    ClassDB::bind_method(D_METHOD("register_mesh", "mesh"), &GranitePageStreamer::register_mesh);
    ClassDB::bind_method(D_METHOD("unregister_mesh", "mesh_id"), &GranitePageStreamer::unregister_mesh);
    ClassDB::bind_method(
        D_METHOD("request_page", "mesh_id", "surface_index", "page_index", "priority"),
        &GranitePageStreamer::request_page,
        DEFVAL(1.0f)
    );
    ClassDB::bind_method(D_METHOD("touch_page", "mesh_id", "surface_index", "page_index"), &GranitePageStreamer::touch_page);
    ClassDB::bind_method(D_METHOD("poll_completed", "max_commits"), &GranitePageStreamer::poll_completed, DEFVAL(8));
    ClassDB::bind_method(D_METHOD("flush_all", "timeout_ms"), &GranitePageStreamer::flush_all, DEFVAL(5000));
    ClassDB::bind_method(D_METHOD("set_memory_budget_mb", "megabytes"), &GranitePageStreamer::set_memory_budget_mb);
    ClassDB::bind_method(D_METHOD("get_memory_budget_mb"), &GranitePageStreamer::get_memory_budget_mb);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "memory_budget_mb", PROPERTY_HINT_RANGE, "0.25,4096.0,1.0"), "set_memory_budget_mb", "get_memory_budget_mb");
    ClassDB::bind_method(D_METHOD("get_stats"), &GranitePageStreamer::get_stats);
    ClassDB::bind_method(D_METHOD("shutdown"), &GranitePageStreamer::shutdown);
}

GranitePageStreamer::GranitePageStreamer() {
    // Worker thread is started lazily on first request_page() so ClassDB probes spawn zero threads!
    std::lock_guard<std::mutex> lock(g_active_streamers_mutex);
    g_active_streamers.insert(this);
}

GranitePageStreamer::~GranitePageStreamer() {
    shutdown();
    std::lock_guard<std::mutex> lock(g_active_streamers_mutex);
    g_active_streamers.erase(this);
}

void GranitePageStreamer::shutdown_all_active() {
    std::vector<GranitePageStreamer*> snapshot;
    {
        std::lock_guard<std::mutex> lock(g_active_streamers_mutex);
        snapshot.assign(g_active_streamers.begin(), g_active_streamers.end());
    }
    for (GranitePageStreamer* s : snapshot) {
        if (s) s->shutdown();
    }
}

uint64_t GranitePageStreamer::_current_frame() {
    if (Engine* eng = Engine::get_singleton()) {
        const uint64_t pf = eng->get_process_frames();
        if (pf > 0) {
            return pf;
        }
    }
    return _fallback_frame_counter;
}

void GranitePageStreamer::_ensure_worker_started() {
    if (_worker_started || _stop.load(std::memory_order_acquire)) {
        return;
    }
    _worker_started = true;
    _worker = std::thread(&GranitePageStreamer::_worker_loop, this);
}

void GranitePageStreamer::shutdown() {
    bool expected = false;
    if (_stop.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        {
            std::lock_guard<std::mutex> lock(_queue_mutex);
            _pending_jobs.clear();
            _completed_pages.clear();
        }
        _queue_cv.notify_all();
    }
    if (_worker.joinable()) {
        _worker.join();
    }
    _worker_started = false;
    {
        std::lock_guard<std::mutex> lock(_queue_mutex);
        _pending_jobs.clear();
        _completed_pages.clear();
    }
    _meshes.clear();
    _object_to_mesh_id.clear();
    _resident_lru.clear();
    _in_flight.clear();
    _failed_backoff_until_frame.clear();
    _resident_bytes = 0;
}

void GranitePageStreamer::_worker_loop() {
    // Worker-exclusive FileAccess handle cache keyed by (path, generation), closed automatically on idle
    // so Windows never holds stale locks on .granite files during Editor re-bakes!
    std::unordered_map<std::string, std::pair<uint64_t, Ref<FileAccess>>> file_cache;

    auto close_all_handles = [&]() {
        for (auto& kv : file_cache) {
            if (kv.second.second.is_valid() && kv.second.second->is_open()) {
                kv.second.second->close();
            }
        }
        file_cache.clear();
    };

    while (!_stop.load(std::memory_order_acquire)) {
        StreamJob job;
        {
            std::unique_lock<std::mutex> lock(_queue_mutex);
            if (_pending_jobs.empty() && !file_cache.empty()) {
                lock.unlock();
                close_all_handles();
                lock.lock();
            }
            _queue_cv.wait(lock, [this]() {
                return _stop.load(std::memory_order_acquire) || !_pending_jobs.empty();
            });
            if (_stop.load(std::memory_order_acquire)) {
                break;
            }
            auto best_it = std::max_element(_pending_jobs.begin(), _pending_jobs.end(),
                [](const StreamJob& a, const StreamJob& b) { return a.priority < b.priority; });
            job = std::move(*best_it);
            _pending_jobs.erase(best_it);
        }

        CompletedPage done;
        done.mesh_id = job.mesh_id;
        done.file_generation = job.file_generation;
        done.surface_index = job.surface_index;
        done.page_index = job.page_index;

        const auto t0 = std::chrono::high_resolution_clock::now();
        if (job.expected_index_count == 0) {
            done.ok = true;
        } else if (job.compressed_size > 0 && !job.res_path_utf8.empty()) {
            Ref<FileAccess> fa;
            auto fit = file_cache.find(job.res_path_utf8);
            if (fit != file_cache.end() && fit->second.first == job.file_generation &&
                fit->second.second.is_valid() && fit->second.second->is_open()) {
                fa = fit->second.second;
            } else {
                if (fit != file_cache.end() && fit->second.second.is_valid() && fit->second.second->is_open()) {
                    fit->second.second->close();
                }
                const String path = String::utf8(job.res_path_utf8.c_str());
                fa = FileAccess::open(path, FileAccess::READ);
                if (fa.is_valid()) {
                    if (file_cache.size() >= 64) {
                        close_all_handles();
                    }
                    file_cache[job.res_path_utf8] = {job.file_generation, fa};
                }
            }

            if (fa.is_null()) {
                done.error = "Failed to open .granite file for streaming: " + job.res_path_utf8;
            } else {
                const uint64_t flen = fa->get_length();
                if (job.file_offset > flen || static_cast<uint64_t>(job.compressed_size) > flen - job.file_offset) {
                    done.error = "Streaming page offset/size exceeds file length.";
                } else {
                    fa->seek(job.file_offset);
                    PackedByteArray raw = fa->get_buffer(static_cast<int64_t>(job.compressed_size));
                    if (static_cast<uint32_t>(raw.size()) != job.compressed_size) {
                        done.error = "Short read while streaming .granite page.";
                    } else {
                        done.ok = granite::decode_granite_page(
                            raw.ptr(),
                            static_cast<size_t>(raw.size()),
                            job.expected_index_count,
                            job.vertex_count,
                            job.compressed,
                            done.indices,
                            &done.error
                        );
                    }
                }
            }
        } else {
            done.error = "Invalid empty streaming job payload.";
        }
        const auto t1 = std::chrono::high_resolution_clock::now();
        done.decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        {
            std::lock_guard<std::mutex> lock(_queue_mutex);
            if (!_stop.load(std::memory_order_acquire)) {
                _completed_pages.push_back(std::move(done));
            }
        }
    }

    close_all_handles();
}

void GranitePageStreamer::_sync_mesh_generation(RegisteredMesh& p_rm) {
    if (p_rm.mesh.is_null()) return;
    const uint64_t cur_gen = p_rm.mesh->get_file_generation();
    if (p_rm.file_generation == cur_gen) return;

    const uint64_t id = p_rm.id;
    for (auto it = _resident_lru.begin(); it != _resident_lru.end();) {
        if (it->first.mesh_id == id) {
            _resident_bytes = (_resident_bytes >= it->second.bytes) ? (_resident_bytes - it->second.bytes) : 0;
            it = _resident_lru.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = _in_flight.begin(); it != _in_flight.end();) {
        if (it->mesh_id == id) it = _in_flight.erase(it);
        else ++it;
    }
    for (auto it = _failed_backoff_until_frame.begin(); it != _failed_backoff_until_frame.end();) {
        if (it->first.mesh_id == id) it = _failed_backoff_until_frame.erase(it);
        else ++it;
    }
    {
        std::lock_guard<std::mutex> lock(_queue_mutex);
        _pending_jobs.erase(
            std::remove_if(_pending_jobs.begin(), _pending_jobs.end(),
                [id](const StreamJob& j) { return j.mesh_id == id; }),
            _pending_jobs.end()
        );
    }

    const uint64_t cur_frame = _current_frame();
    const auto& surfs = p_rm.mesh->get_surfaces_native();
    for (uint32_t si = 0; si < surfs.size(); ++si) {
        const auto& s = surfs[si];
        for (uint32_t pi = 0; pi < s.pages.size(); ++pi) {
            if (pi < s.page_resident.size() && s.page_resident[pi] != 0u) {
                const PageKey pkey{id, si, pi};
                PageLruEntry entry{id, si, pi, s.pages[pi].uncompressed_size, s.pages[pi].min_depth, cur_frame};
                _resident_lru[pkey] = entry;
                _resident_bytes += entry.bytes;
            }
        }
    }
    p_rm.file_generation = cur_gen;
}

int64_t GranitePageStreamer::register_mesh(const Ref<GraniteMesh>& p_mesh) {
    if (p_mesh.is_null() || _stop.load(std::memory_order_acquire)) return 0;

    // Idempotent per-GraniteMesh registration (refcounted by ObjectID)
    const uint64_t oid = static_cast<uint64_t>(p_mesh->get_instance_id());
    auto oit = _object_to_mesh_id.find(oid);
    if (oit != _object_to_mesh_id.end()) {
        auto mit = _meshes.find(oit->second);
        if (mit != _meshes.end()) {
            mit->second.ref_count++;
            _sync_mesh_generation(mit->second);
            return static_cast<int64_t>(mit->second.id);
        }
        _object_to_mesh_id.erase(oit);
    }

    const String res_path = p_mesh->get_source_file_path();
    if (res_path.is_empty()) {
        UtilityFunctions::push_warning("GranitePageStreamer: mesh has no source file path (call open_streaming() first).");
        return 0;
    }

    const uint64_t id = _next_mesh_id++;

    RegisteredMesh rm;
    rm.id = id;
    rm.object_id = oid;
    rm.file_generation = 0; // Forces _sync_mesh_generation() to populate initial LRU entries
    rm.ref_count = 1;
    rm.mesh = p_mesh;

    _object_to_mesh_id[oid] = id;
    auto& stored = (_meshes[id] = std::move(rm));
    _sync_mesh_generation(stored);
    return static_cast<int64_t>(id);
}

void GranitePageStreamer::unregister_mesh(int64_t p_mesh_id) {
    if (p_mesh_id <= 0) return;
    const uint64_t id = static_cast<uint64_t>(p_mesh_id);
    auto mit = _meshes.find(id);
    if (mit == _meshes.end()) return;

    if (mit->second.ref_count > 1) {
        mit->second.ref_count--;
        return;
    }

    _object_to_mesh_id.erase(mit->second.object_id);
    _meshes.erase(mit);

    for (auto it = _resident_lru.begin(); it != _resident_lru.end();) {
        if (it->first.mesh_id == id) {
            _resident_bytes = (_resident_bytes >= it->second.bytes) ? (_resident_bytes - it->second.bytes) : 0;
            it = _resident_lru.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = _in_flight.begin(); it != _in_flight.end();) {
        if (it->mesh_id == id) it = _in_flight.erase(it);
        else ++it;
    }
    for (auto it = _failed_backoff_until_frame.begin(); it != _failed_backoff_until_frame.end();) {
        if (it->first.mesh_id == id) it = _failed_backoff_until_frame.erase(it);
        else ++it;
    }
    {
        std::lock_guard<std::mutex> lock(_queue_mutex);
        _pending_jobs.erase(
            std::remove_if(_pending_jobs.begin(), _pending_jobs.end(),
                [id](const StreamJob& j) { return j.mesh_id == id; }),
            _pending_jobs.end()
        );
    }
}

bool GranitePageStreamer::request_page(int64_t p_mesh_id, int32_t p_surface_index, int32_t p_page_index, float p_priority) {
    if (_stop.load(std::memory_order_acquire) || p_mesh_id <= 0) return false;

    const uint64_t id = static_cast<uint64_t>(p_mesh_id);
    auto mit = _meshes.find(id);
    if (mit == _meshes.end() || mit->second.mesh.is_null()) return false;
    _sync_mesh_generation(mit->second);

    const String live_path = mit->second.mesh->get_source_file_path();
    if (live_path.is_empty()) return false;

    const auto& surfs = mit->second.mesh->get_surfaces_native();
    if (p_surface_index < 0 || static_cast<size_t>(p_surface_index) >= surfs.size()) return false;
    const auto& s = surfs[static_cast<size_t>(p_surface_index)];
    if (p_page_index < 0 || static_cast<size_t>(p_page_index) >= s.pages.size()) return false;

    const uint32_t si = static_cast<uint32_t>(p_surface_index);
    const uint32_t pi = static_cast<uint32_t>(p_page_index);
    if (pi < s.page_resident.size() && s.page_resident[pi] != 0u) {
        touch_page(p_mesh_id, p_surface_index, p_page_index);
        return false; // Already resident
    }

    const PageKey pkey{id, si, pi};
    if (_in_flight.count(pkey) > 0) {
        return false; // Already queued on background worker
    }

    const uint64_t cur_frame = _current_frame();
    auto bit = _failed_backoff_until_frame.find(pkey);
    if (bit != _failed_backoff_until_frame.end() && cur_frame < bit->second) {
        return false; // Backoff after I/O or decode failure
    }

    const auto& pd = s.pages[pi];

    // Prevent thrashing: if adding this page exceeds the memory budget AND no evictable page older than
    // the 1-frame scene-tree-order grace window exists, do not queue a page that would immediately bounce!
    if (_resident_bytes + pd.uncompressed_size > _memory_budget_bytes) {
        bool has_evictable_older = false;
        for (const auto& kv : _resident_lru) {
            if (kv.second.page_index > 0 && kv.second.last_used_frame + 1ULL < cur_frame) {
                has_evictable_older = true;
                break;
            }
        }
        if (!has_evictable_older) {
            return false;
        }
    }

    _ensure_worker_started();

    StreamJob job;
    job.mesh_id = id;
    job.file_generation = mit->second.mesh->get_file_generation();
    job.res_path_utf8 = live_path.utf8().get_data();
    job.surface_index = si;
    job.page_index = pi;
    job.file_offset = pd.file_offset;
    job.compressed_size = pd.compressed_size;
    job.expected_index_count = pd.index_count;
    job.vertex_count = s.vertex_count;
    job.compressed = s.pages_compressed;
    job.priority = p_priority;

    _in_flight.insert(pkey);
    {
        std::lock_guard<std::mutex> lock(_queue_mutex);
        _pending_jobs.push_back(std::move(job));
    }
    _queue_cv.notify_one();
    return true;
}

void GranitePageStreamer::touch_page(int64_t p_mesh_id, int32_t p_surface_index, int32_t p_page_index) {
    if (p_mesh_id <= 0 || p_surface_index < 0 || p_page_index < 0) return;
    const PageKey pkey{
        static_cast<uint64_t>(p_mesh_id),
        static_cast<uint32_t>(p_surface_index),
        static_cast<uint32_t>(p_page_index)
    };
    auto it = _resident_lru.find(pkey);
    if (it != _resident_lru.end()) {
        it->second.last_used_frame = _current_frame();
    }
}

int32_t GranitePageStreamer::poll_completed(int32_t p_max_commits) {
    if (_stop.load(std::memory_order_acquire)) return 0;

    _fallback_frame_counter++;
    const uint64_t cur_frame = _current_frame();

    std::vector<CompletedPage> ready;
    {
        std::lock_guard<std::mutex> lock(_queue_mutex);
        if (_completed_pages.empty()) {
            return 0;
        }
        const size_t take = std::min<size_t>(
            _completed_pages.size(),
            static_cast<size_t>(std::max(p_max_commits, 1))
        );
        ready.insert(
            ready.end(),
            std::make_move_iterator(_completed_pages.begin()),
            std::make_move_iterator(_completed_pages.begin() + static_cast<ptrdiff_t>(take))
        );
        _completed_pages.erase(_completed_pages.begin(), _completed_pages.begin() + static_cast<ptrdiff_t>(take));
    }

    int32_t installed = 0;
    for (auto& done : ready) {
        const PageKey pkey{done.mesh_id, done.surface_index, done.page_index};
        _in_flight.erase(pkey);
        _total_io_decode_ms += done.decode_ms;

        if (!done.ok) {
            _failed_count++;
            if (_failed_backoff_until_frame.find(pkey) == _failed_backoff_until_frame.end()) {
                UtilityFunctions::push_error(String("GranitePageStreamer page load failed: ") + String(done.error.c_str()));
            }
            _failed_backoff_until_frame[pkey] = cur_frame + 120ULL;
            continue;
        }
        _failed_backoff_until_frame.erase(pkey);

        auto mit = _meshes.find(done.mesh_id);
        if (mit == _meshes.end() || mit->second.mesh.is_null()) continue;
        // Reject stale pages if the mesh was reloaded while this job was in flight!
        if (mit->second.mesh->get_file_generation() != done.file_generation) continue;

        auto& surfs = mit->second.mesh->get_surfaces_native_mut();
        if (done.surface_index >= surfs.size()) continue;
        auto& s = surfs[done.surface_index];
        if (granite::install_surface_page(s, done.page_index, done.indices)) {
            mit->second.mesh->bump_residency_generation();
            const auto& pd = s.pages[done.page_index];
            PageLruEntry entry{done.mesh_id, done.surface_index, done.page_index, pd.uncompressed_size, pd.min_depth, cur_frame};
            if (_resident_lru.find(pkey) == _resident_lru.end()) {
                _resident_bytes += entry.bytes;
            }
            _resident_lru[pkey] = entry;
            _streamed_in_count++;
            installed++;
        }
    }

    _enforce_budget(false);
    return installed;
}

void GranitePageStreamer::_enforce_budget(bool p_allow_current_frame) {
    if (_resident_bytes <= _memory_budget_bytes) {
        return;
    }

    const uint64_t cur_frame = _current_frame();

    // Strict depth-monotonic tail-first LRU eviction:
    // For each (mesh_id, surface_index), ONLY the highest resident page_index > 0 is eligible to evict!
    // Evicting strictly from the tail guarantees residency prefixes [0..k] stay intact with zero collapse!
    struct SurfKey {
        uint64_t mesh_id;
        uint32_t surface_index;
        bool operator==(const SurfKey& o) const {
            return mesh_id == o.mesh_id && surface_index == o.surface_index;
        }
    };
    struct SurfKeyHash {
        size_t operator()(const SurfKey& k) const noexcept {
            return std::hash<uint64_t>{}(k.mesh_id) ^ (std::hash<uint32_t>{}(k.surface_index) * 0x9e3779b97f4a7c15ULL);
        }
    };

    while (_resident_bytes > _memory_budget_bytes) {
        // Find highest resident reloadable page_index > 0 per (mesh_id, surface_index)
        std::unordered_map<SurfKey, PageLruEntry, SurfKeyHash> tails;
        for (const auto& kv : _resident_lru) {
            const PageLruEntry& e = kv.second;
            if (e.page_index == 0) continue; // NEVER evict Page 0 root page!
            // Never evict pages that cannot be reloaded from disk (e.g. legacy or in-memory meshes)
            auto mit = _meshes.find(e.mesh_id);
            if (mit != _meshes.end() && mit->second.mesh.is_valid()) {
                if (mit->second.mesh->get_source_file_path().is_empty()) continue;
                const auto& surfs = mit->second.mesh->get_surfaces_native();
                if (e.surface_index < surfs.size() && e.page_index < surfs[e.surface_index].pages.size()) {
                    const auto& pd = surfs[e.surface_index].pages[e.page_index];
                    if (pd.index_count > 0 && pd.compressed_size == 0) continue;
                }
            }
            const SurfKey sk{e.mesh_id, e.surface_index};
            auto it = tails.find(sk);
            if (it == tails.end() || e.page_index > it->second.page_index) {
                tails[sk] = e;
            }
        }
        if (tails.empty()) {
            break;
        }

        // Pick best tail candidate: protect both cur_frame AND cur_frame-1 (1-frame scene-tree-order grace window!)
        bool found = false;
        PageLruEntry best{};
        for (const auto& kv : tails) {
            const PageLruEntry& c = kv.second;
            if (!p_allow_current_frame && c.last_used_frame + 1ULL >= cur_frame) {
                continue;
            }
            if (!found ||
                c.last_used_frame < best.last_used_frame ||
                (c.last_used_frame == best.last_used_frame && c.min_depth < best.min_depth) ||
                (c.last_used_frame == best.last_used_frame && c.min_depth == best.min_depth && c.page_index > best.page_index)) {
                best = c;
                found = true;
            }
        }
        if (!found) {
            break; // All remaining tail pages were actively rendered on this or previous frame
        }

        auto mit = _meshes.find(best.mesh_id);
        if (mit != _meshes.end() && mit->second.mesh.is_valid()) {
            auto& surfs = mit->second.mesh->get_surfaces_native_mut();
            if (best.surface_index < surfs.size()) {
                if (granite::evict_surface_page(surfs[best.surface_index], best.page_index)) {
                    mit->second.mesh->bump_residency_generation();
                }
            }
        }
        const PageKey pkey{best.mesh_id, best.surface_index, best.page_index};
        _resident_lru.erase(pkey);
        _resident_bytes = (_resident_bytes >= best.bytes) ? (_resident_bytes - best.bytes) : 0;
        _evicted_count++;
    }
}

int32_t GranitePageStreamer::flush_all(int32_t p_timeout_ms) {
    if (_stop.load(std::memory_order_acquire)) return 0;

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(p_timeout_ms, 10));
    int32_t total = 0;
    while (!_stop.load(std::memory_order_acquire)) {
        bool has_work = false;
        {
            std::lock_guard<std::mutex> lock(_queue_mutex);
            has_work = !_pending_jobs.empty() || !_completed_pages.empty();
        }
        if (!has_work && _in_flight.empty()) {
            break;
        }
        total += poll_completed(64);
        if (_in_flight.empty()) {
            bool more = false;
            {
                std::lock_guard<std::mutex> lock(_queue_mutex);
                more = !_completed_pages.empty();
            }
            if (!more) break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            UtilityFunctions::push_warning("GranitePageStreamer::flush_all timed out waiting for background pages.");
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return total;
}

void GranitePageStreamer::set_memory_budget_mb(float p_mb) {
    const float clamped = std::clamp(p_mb, 0.01f, 4096.0f);
    _memory_budget_bytes = static_cast<uint64_t>(clamped * 1024.0 * 1024.0);
    _enforce_budget(true);
}

float GranitePageStreamer::get_memory_budget_mb() const {
    return static_cast<float>(static_cast<double>(_memory_budget_bytes) / (1024.0 * 1024.0));
}

Dictionary GranitePageStreamer::get_stats() const {
    Dictionary d;
    int64_t total_pages = 0;
    int64_t resident_pages = 0;
    int64_t real_index_bytes = 0;
    for (const auto& kv : _meshes) {
        if (kv.second.mesh.is_null()) continue;
        for (const auto& s : kv.second.mesh->get_surfaces_native()) {
            total_pages += static_cast<int64_t>(s.pages.size());
            real_index_bytes += static_cast<int64_t>(granite::surface_resident_index_bytes(s));
            for (uint8_t r : s.page_resident) {
                if (r != 0u) resident_pages++;
            }
        }
    }
    d["registered_meshes"] = static_cast<int64_t>(_meshes.size());
    d["resident_pages"] = resident_pages;
    d["total_pages"] = total_pages;
    d["in_flight_pages"] = static_cast<int64_t>(_in_flight.size());
    d["resident_bytes"] = static_cast<int64_t>(_resident_bytes);
    d["real_index_bytes"] = real_index_bytes;
    d["budget_bytes"] = static_cast<int64_t>(_memory_budget_bytes);
    d["streamed_in_count"] = static_cast<int64_t>(_streamed_in_count);
    d["evicted_count"] = static_cast<int64_t>(_evicted_count);
    d["failed_count"] = static_cast<int64_t>(_failed_count);
    d["total_io_decode_ms"] = _total_io_decode_ms;
    return d;
}

} // namespace godot
