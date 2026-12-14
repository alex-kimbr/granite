# Granite v1.4 — Virtualized Cluster LOD & Hi-Z Occlusion for Godot 4.7+

[![Version](https://img.shields.io/badge/version-v1.4.0-d4a448?style=flat-square)](https://github.com/alex-kimbr/granite/releases)
[![Godot](https://img.shields.io/badge/Godot-4.7%2B-478cbf?style=flat-square&logo=godotengine&logoColor=white)](https://godotengine.org/)
[![C++20](https://img.shields.io/badge/C%2B%2B20-GDExtension%20%2B%20GLSL%20460-00599C?style=flat-square)](https://github.com/alex-kimbr/granite)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

**Granite** is a native **C++20 GDExtension + GLSL 460 Compute** Nanite-style virtualized geometry engine for **Godot 4.7+** (Forward+ D3D12 & Vulkan). It turns raw high-poly meshes and `.glb`/`.gltf` scenes into crack-free **Cluster LOD DAGs** automatically — eliminating manual LOD authoring and scaling open-world scenes to **1,000,000+ high-quality PBR buildings (44+ billion raw triangles) at 330–540+ FPS**.

Works identically in standard **GDScript** Godot and **Godot .NET (C#)** — zero `.NET` dependency in the extension.

---

<p align="center">
  <img src="docs/images/million_mixed_pbr.jpg" alt="1,000,000 Mixed High-Quality PBR Buildings at 542 FPS" width="100%" />
  <br />
  <em><b>1,000,000 high-quality PBR buildings</b> (6.83 BILLION raw triangles across 22 km &times; 22 km, 35 PBR surfaces, directional shadows) running at <b>542.6 FPS (1.84 ms)</b> uncapped at 1080p while flying on an RTX 5060 Ti.</em>
</p>

<p align="center">
  <img src="docs/images/million_basilicas.jpg" alt="1,000,000 Sun Basilica Cathedrals — 44.45 Billion Raw Triangles" width="49%" />
  <img src="docs/images/basilica_clusters.jpg" alt="Continuous Per-Cluster Meshlet LOD Visualization" width="49%" />
  <br />
  <em>Left: <b>1,000,000 Sun Basilica cathedrals</b> (<b>44.45 BILLION raw triangles</b>) at <b>331.5 FPS</b> (and <b>133.6 FPS</b> at 1.0 px error / 3.2 km draw distance). Right: live per-cluster meshlet LOD view on <code>GraniteMeshInstance3D</code>.</em>
</p>

---

## Performance Benchmarks (RTX 5060 Ti, 1920&times;1080, D3D12 Forward+)

All 1M-building runs move the camera continuously at **45 m/s** (`--fly=1`) with live 2-level Spatial BVH culling, full tiling PBR materials (albedo+roughness, normal, AO, metallic, emission, anisotropic filtering), and real-time directional shadows enabled:

| Benchmark Scenario | Raw Geometry | Active Triangles | Reduction | Granite BVH + Upload | GPU Time | Uncapped 1080p FPS |
|---|---:|---:|---:|---:|---:|---:|
| **1,000,000 Mixed HQ PBR City** *(2.0 px, 1.8 km)* | **6.83 BILLION** tris | 3.73M tris | **99.945%** | **141 &mu;s** | **1.47 ms** | **542.6 FPS** *(600 FPS high)* |
| **1,000,000 Sun Basilicas** *(2.0 px, 1.8 km)* | **44.45 BILLION** tris | 9.11M tris | **99.980%** | **96 &mu;s** | **2.57 ms** | **331.5 FPS** *(420 FPS high)* |
| **1,000,000 Sun Basilicas Ultra** *(1.0 px, 3.2 km, 9,567 visible)* | **44.45 BILLION** tris | 27.26M tris | **99.939%** | **158 &mu;s** | **6.81 ms** | **133.6 FPS** *(143 FPS high)* |
| **GPU Compute Culler** *(1,000 buildings &times; 1,017 clusters)* | 44.45M tris | 1.38M tris | **96.9%** | 110k jobs in 1 dispatch | **245 &mu;s** | — |
| **Hi-Z Indirect Compositor** *(POT 1024&times;512, 11 mips)* | 25 basilicas | 25.3k behind wall | **93.6% Hi-Z culled** | 4,109 / 4,388 culled | 1 indirect draw | — |

### Storage & Streaming Efficiency (Format v3 + `meshopt`)

| Metric | Result |
|---|---|
| **`.granite` v3 Compression (`meshoptimizer`)** | **58–75% smaller** than raw Cluster DAGs (e.g., `1,973 KB → 501 KB`) |
| **City Kit Bake Speed** *(11 assets, 95,156 tris → 2,220 clusters)* | **186.3 ms total** (~88 ms for 44.5k-tri cathedral) |
| **Seek-Based Root-Only Open (`open_streaming`)** | **6.9 KB** initial index RAM vs `1,001 KB` full asset (instant load) |
| **Async Background SSD + Decode Flush** | **1.66 ms** for all 24 detail pages (zero main-thread hitch) |
| **Real-RAM Tail-First LRU Eviction** *(0.25 MB cap)* | Drops live heap from **1,001 KB → 241.9 KB** while staying 100% watertight |

---

## Key Features

- **Zero Manual LOD Authoring (`GraniteBaker`):** Automatically partitions single- or multi-surface meshes and `.glb`/`.gltf`/`.fbx`/`.blend` scenes into ~128-triangle meshlet clusters via `meshoptimizer` (`clusterlod.h`), building a crack-free hierarchical Cluster DAG with per-level BVHs and backface normal cones.
- **Full Vertex Attribute Preservation:** Preserves `NORMAL`, Gram-Schmidt `TANGENT`, `UV`, `UV2` (lightmaps), `COLOR`, and `CUSTOM0..3` channels while locking UV seams, flipping winding/tangent signs on mirrored transforms, and cleanly skipping skinned/blend-shape meshes.
- **Continuous Per-Cluster LOD (`GraniteMeshInstance3D`):** Updates GPU index buffers in-place via `RenderingServer::mesh_surface_update_index_region` with zero GPU readbacks, camera-movement slack floor (**0.0 &mu;s** idle frames), unculled `SHADOWS_ONLY` shadow proxy, 4 debug modes (`Off`, `Cluster Colors`, `LOD Level Heatmap`, `Error Heatmap`), and 15 Hz live Editor 3D viewport preview.
- **Million-Instance Open-World Batching (`GraniteClusterBatch3D`):**
  - Automatically extracts 5 seamless LOD tiers using **triangle-targeted binary search** (~2&times; reduction per tier) with **exact per-tier error tightening** — zero manual LOD setup and mathematically exact screen-space error transitions.
  - Organizes instances into a cache-contiguous **2-level Spatial BVH** (`1024 m` macro &rarr; `128 m` micro cells) so per-frame culling is $O(\text{visible cells})$ (~0.1–0.2 ms for 1,000,000 instances).
  - Dedicated unculled `SHADOWS_ONLY` MultiMesh within `shadow_distance` (with configurable `shadow_lod_tier`, default Tier 3) so off-screen buildings still cast crisp shadows without bloating cascade triangle counts.
  - Built-in dynamic `target_triangle_budget` auto-scaler and 12-float bulk `set_instances_packed()` upload (zero Variant boxing).
- **Out-of-Core Format v3 Async Page Streaming (`GranitePageStreamer`):** Dedicated C++20 background worker thread using Godot's export/Unicode-safe `FileAccess` (automatically releasing handles when idle) + off-thread `meshopt` decoding, progressive depth-level index-buffer streaming (`Page 0` always resident), real heap eviction under `memory_budget_mb`, and watertight shallow-root cut clamping.
- **GPU Compute & Experimental Hi-Z Multi-Draw-Indirect (`GraniteGpuCuller` & `GraniteCompositorEffect`):**
  - 5 GLSL 460 compute & graphics shaders (`granite_cull.glsl`, `granite_hiz_copy.glsl`, `granite_hiz_downsample.glsl`, `granite_indirect_cull.glsl`, `granite_indirect_draw.glsl`) with 2D chunked dispatch, full 32-bit visible cluster streams, cofactor normals, mirrored winding handling, conservative full-chain Power-of-Two reverse-Z `R32_SFLOAT` Hi-Z pyramid, and single-call `draw_list_draw_indirect()`.
  - *(Note: `GraniteCompositorEffect` is an experimental post-opaque Forward+ indirect path requiring MSAA disabled; use `GraniteMeshInstance3D` / `GraniteClusterBatch3D` for full PBR lighting, shadow maps, and MSAA.)*
- **Zero-Code Godot Editor Plugin (`addons/granite/plugin.gd`):**
  - **Import Dock:** Check **Granite &rsaquo; Enable Virtualized LOD** on any `.glb`/`.gltf`/`.fbx`/`.blend` to bake, validate, and mount `GraniteMeshInstance3D` automatically while preserving colliders, sockets, hierarchy, and skinned meshes.
  - **Export Plugin:** Automatically bundles `.granite` sidecars into exported builds (respecting `.gdignore`).
  - **Project Settings:** Global `granite/rendering/pixel_error_scale`, `default_pixel_error`, `max_cluster_triangles`, and `compress_meshopt`.
  - **Tools Menu:** *Project &rarr; Tools &rarr; Granite: Validate All .granite DAGs*.

<p align="center">
  <img src="docs/images/hiz_indirect.jpg" alt="Zero-CPU GPU Indirect Draw + Hi-Z Occlusion Culling" width="85%" />
  <br />
  <em>Experimental <code>GraniteCompositorEffect</code>: 25 cathedrals (including mirrored &amp; non-uniformly scaled instances) rendered in a single GPU <code>draw_list_draw_indirect()</code> call with conservative POT Hi-Z occlusion culling.</em>
</p>

---

## What's New in v1.4.0

- **Hardware Reverse-Z Hi-Z Occlusion Culling (`GraniteHiZProvider` + `GraniteHiZCuller3D`):** New `CompositorEffect` pyramid builder (`granite_hiz_tile_min.glsl`) paired with `GraniteHiZCuller3D` for conservative occlusion culling of static geometry cells and **O(1) swap-and-pop dynamic streaming registration (`register_node` / `unregister_node` with `CustomAabb` support)** for grass/flora chunks.
- **Lossless Visual Parity Fixes (Godot 4 Winding & Seam Protection):**
  - Fixed clockwise triangle winding order passed to `meshopt_computeClusterBounds` so cluster backface normal cones never drop front-facing faces on Godot 4 CW meshes.
  - Protected `COLOR.b` palette-dye seams in `clod` (`protect_mask` + attribute weighting) and upgraded `GraniteBaker.optimize_mesh_lods` to attribute-weighted (`NORMAL`, `UV`, `RGBA`) + vertex-locked (`COLOR.b` dye seams, `CUSTOM0` piece boundaries, `meshopt_SimplifyLockBorder`) simplification.
  - Enforced `PHYSICS_INTERPOLATION_MODE_OFF` on `GraniteClusterBatch3D` and `GraniteMeshInstance3D` to eliminate 1-frame transform interpolation flicker when LOD buffers swap.
  - Added `granite_static_opaque_shadow` material metadata optimization and per-batch `shadow_lod_tier` control.
- **Real-World Open-World Verification:** Verified at **2.10× faster GPU time** (`14.91 ms → 7.09 ms`, **56.9% fewer primitives**, **114 FPS avg** at 120 FPS cap on RTX 5060 Ti Vulkan) across a 26,900-prop fantasy city with **100% blind 2.5× zoomed visual parity PASS** (`test_granite_hiz_hw.tscn` & `test_granite_parity_suite.tscn`).

---

## Architecture (9 Native C++20 Classes)

| Class | Role |
|---|---|
| **`GraniteBaker`** | Meshlet clustering, DAG simplification, UV/dye/piece seam locking, `optimize_mesh_lods`, BVH & normal-cone generation |
| **`GraniteMesh`** | Format v3 paged + `meshopt` binary resource (backward-compatible v1/v2/v3), `validate_dag()` |
| **`GranitePageStreamer`** | Background SSD I/O + off-thread `meshopt` decoder with real-RAM LRU budget eviction |
| **`GraniteMeshInstance3D`** | Hero continuous per-cluster LOD node with in-place index-buffer streaming & debug heatmaps |
| **`GraniteClusterBatch3D`** | 1M+ instance open-world renderer (5 calibrated DAG tiers, 2-level Spatial BVH, Hi-Z culling, shadow tier) |
| **`GraniteHiZProvider`** | Forward+ `CompositorEffect` capturing a conservative hardware reverse-Z Hi-Z depth pyramid |
| **`GraniteHiZCuller3D`** | Hierarchical occlusion culler for static mesh cells and O(1) dynamically streamed chunks |
| **`GraniteGpuCuller`** | Standalone GLSL 460 compute culler for massive `(instance, cluster)` GPU dispatch |
| **`GraniteCompositorEffect`** | Experimental Forward+ `CompositorEffect` with POT Hi-Z pyramid & single-call indirect draw |

---

## Quick Start

### Option 1 — Prebuilt Binary (Windows x86_64, Godot 4.7+)
1. Download `granite-v1.0.0-godot4.7-win64.zip` from [GitHub Releases](https://github.com/alex-kimbr/granite/releases).
2. Extract `addons/granite/` into your Godot 4.7+ project's `addons/` folder.
3. Open **Project &rarr; Project Settings &rarr; Plugins** and enable **Granite**.

### Option 2 — GDScript Usage

```gdscript
# 1. Bake any Mesh or PackedScene into a Cluster DAG (or check "Enable Virtualized LOD" in Import Dock!)
var gm: GraniteMesh = GraniteBaker.bake_scene_node(my_scene_root, 128, 0.5, 0.5, true)
gm.save_granite_file("res://models/cathedral.granite", true) # Format v3 + meshopt compressed

# 2. Hero continuous per-cluster LOD with async page streaming
var streamer := GranitePageStreamer.new()
streamer.memory_budget_mb = 128.0

var streamed_mesh := GraniteMesh.new()
streamed_mesh.open_streaming("res://models/cathedral.granite") # Instant root-only open!

var hero := GraniteMeshInstance3D.new()
hero.page_streamer = streamer
hero.granite_mesh = streamed_mesh
hero.pixel_error_threshold = 1.5
add_child(hero)

# 3. Open-world multi-instance batch (scales to 1,000,000+ instances!)
var full_mesh := GraniteMesh.new()
full_mesh.load_granite_file("res://models/house.granite")

var batch := GraniteClusterBatch3D.new()
batch.granite_mesh = full_mesh
batch.pixel_error_threshold = 2.0
batch.shadow_lod_tier = 3
batch.max_draw_distance = 2400.0
add_child(batch)
batch.set_instances(my_transforms) # Or set_instances_packed(packed_12f) / generate_city_grid(...)
```

### Option 3 — C# / Godot .NET
Granite requires **zero** `.NET` dependencies and works directly through Godot's `ClassDB` / `Call` / `Set` API (see `csharp/GraniteBridge.cs` for a ready-to-drop-in strongly typed C# wrapper).

---

## Building from Source

```bash
git clone --recursive https://github.com/alex-kimbr/granite.git
cd granite/addons/granite

# Export your Godot 4.7+ extension API (one time)
godot --headless --dump-extension-api
mv extension_api.json thirdparty/extension_api.json

# Windows (llvm-mingw / Clang, statically linked runtime)
python -m SCons platform=windows use_mingw=yes use_llvm=yes target=template_debug   custom_api_file=thirdparty/extension_api.json -j8
python -m SCons platform=windows use_mingw=yes use_llvm=yes target=template_release custom_api_file=thirdparty/extension_api.json -j8

# Windows (MSVC)
python -m SCons platform=windows target=template_release custom_api_file=thirdparty/extension_api.json -j8

# Linux / macOS
python -m SCons platform=linux target=template_release custom_api_file=thirdparty/extension_api.json -j8
python -m SCons platform=macos target=template_release custom_api_file=thirdparty/extension_api.json -j8
```

---

## Running Demos & Verification Tests

```powershell
# Standalone C++20 core + security/fuzzing + streaming unit suite
clang++ -std=c++20 -O2 -Wall -Wextra -Iaddons/granite/src -Iaddons/granite/thirdparty/meshoptimizer/src -Iaddons/granite/thirdparty/meshoptimizer/demo `
  addons/granite/src/granite_core.cpp addons/granite/tests/granite_core_test.cpp addons/granite/thirdparty/meshoptimizer/src/*.cpp `
  -o addons/granite/bin/granite_core_test.exe
.\addons\granite\bin\granite_core_test.exe

# Godot 4.7+ integration, GPU compute, async streaming & Hi-Z indirect tests
godot --headless --path . -s res://addons/granite/tests/test_granite_godot.gd
godot --path . --resolution 640x360  -s res://addons/granite/tests/test_granite_v2_gpu.gd
godot --path . --resolution 1280x720 res://addons/granite/tests/test_granite_v1_streaming_and_indirect.tscn
godot --path . --resolution 1280x720 res://addons/granite/tests/test_granite_hiz_hw.tscn
godot --path . --resolution 1280x720 res://addons/granite/tests/test_granite_parity_suite.tscn

# Interactive 1,000,000-building mega-city flythrough (WASD+QE, Right-Click look, Shift fast, C clusters, F freeze)
godot --path . --resolution 1920x1080 res://addons/granite/demo/granite_million.tscn
```

---

## Hardening & Quality Assurance

Before tagging `v1.0.0`, Granite underwent **2 full multi-model architecture, memory-safety, concurrency, and GPU-shader audit rounds**, plus automated regression testing covering:
- Malformed/hostile legacy v1/v2 & Format v3 `.granite` payloads (bounds checks, cycle/shared-node BVH tree rejection, NaN/negative error rejection, overflow-safe file-range validation).
- Watertight cut invariance under arbitrary partial streaming and LRU eviction (including shallow terminal roots and 1-frame LRU touch grace window).
- Render-thread-safe `RenderingDevice` teardown, 2D chunked compute dispatch (`<= 65,535`/dim), 64M cluster-job TDR safety cap, reverse-Z POT Hi-Z clamping, and zero GPU readbacks on `GraniteMeshInstance3D` / `GraniteClusterBatch3D`.

## Credits & License
- Built on [godot-cpp](https://github.com/godotengine/godot-cpp) and [meshoptimizer](https://github.com/zeux/meshoptimizer) (`clusterlod.h`, MIT).
- Licensed under the **MIT License** — see [LICENSE](LICENSE).
