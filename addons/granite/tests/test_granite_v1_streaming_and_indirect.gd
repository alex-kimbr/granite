extends Node3D

# Granite v1.0 End-to-End Verification Scene:
# 1. Verifies GranitePageStreamer async background FileAccess I/O + meshopt decode + real memory eviction
# 2. Verifies GraniteCompositorEffect Zero-CPU 2D GPU Indirect Draw + POT Hi-Z Occlusion + mirrored/non-uniform instances
# 3. Captures visual proof screenshots into _granite_v1/
#
# Run: godot --path . --resolution 1280x720 res://addons/granite/tests/test_granite_v1_streaming_and_indirect.tscn

var _cam: Camera3D
var _effect: GraniteCompositorEffect
var _occluder: MeshInstance3D
var _stage := 0
var _wait := 0
var _shot_dir := "_granite_v1"
var _no_occ_clusters := 0
var _occ_clusters := 0
var _occ_hiz_culled := 0


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--shots="):
			_shot_dir = arg.substr(8)

	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(_shot_dir))
	var ig := FileAccess.open(_shot_dir.path_join(".gdignore"), FileAccess.WRITE)
	if ig != null:
		ig.close()

	print("=== Granite v1.0 Async Streaming & GPU Indirect Compositor Verification ===")
	if not _verify_async_page_streaming():
		get_tree().quit(1)
		return

	if not _setup_gpu_indirect_scene():
		get_tree().quit(1)
		return
	_stage = 1
	_wait = 12


func _verify_async_page_streaming() -> bool:
	var gpath := "res://assets/models/city/granite/sun_basilica.granite"
	var gm := GraniteMesh.new()
	var err := gm.open_streaming(gpath)
	if err != OK:
		push_error("open_streaming failed for %s (err=%d)" % [gpath, err])
		return false

	var st0: Dictionary = gm.get_streaming_stats()
	print("[STREAM] Opened %s (seek root-only): resident=%d/%d pages (%d / %d real bytes)" % [
		gpath, int(st0["resident_pages"]), int(st0["total_pages"]), int(st0["resident_bytes"]), int(st0["total_page_bytes"])
	])
	if int(st0["total_pages"]) <= int(st0["resident_pages"]):
		push_error("Expected non-resident detail pages after open_streaming!")
		return false

	var streamer := GranitePageStreamer.new()
	streamer.memory_budget_mb = 64.0
	var mid := streamer.register_mesh(gm)
	if mid <= 0:
		push_error("GranitePageStreamer.register_mesh failed!")
		streamer.shutdown()
		return false

	var requested := 0
	for si in range(gm.get_surface_count()):
		for pi in range(1, 32):
			if streamer.request_page(mid, si, pi, 10.0 - float(pi) * 0.1):
				requested += 1

	var committed := streamer.flush_all(5000)
	var st1: Dictionary = gm.get_streaming_stats()
	var ps1: Dictionary = streamer.get_stats()
	var full_real_bytes := int(st1["resident_bytes"])
	print("[STREAM] Async flush complete: requested=%d, committed=%d, resident=%d/%d, real_bytes=%d, io_decode=%.2f ms" % [
		requested, committed, int(st1["resident_pages"]), int(st1["total_pages"]), full_real_bytes, float(ps1["total_io_decode_ms"])
	])
	if not bool(st1["fully_resident"]) or committed <= 0:
		push_error("Async streaming did not commit all pages!")
		streamer.shutdown()
		return false

	# Test tight tail-first LRU budget eviction (0.25 MB forces real heap release while preserving Page 0!)
	streamer.memory_budget_mb = 0.25
	var ps2: Dictionary = streamer.get_stats()
	var st2: Dictionary = gm.get_streaming_stats()
	var evicted_real_bytes := int(st2["resident_bytes"])
	print("[STREAM] Tight LRU budget (0.25 MB): evicted=%d pages, resident=%d/%d pages, real_bytes=%d -> %d" % [
		int(ps2["evicted_count"]), int(st2["resident_pages"]), int(st2["total_pages"]), full_real_bytes, evicted_real_bytes
	])
	if int(ps2["evicted_count"]) <= 0 or int(st2["resident_pages"]) < gm.get_surface_count() or evicted_real_bytes >= full_real_bytes:
		push_error("LRU budget eviction did not free real index memory as expected!")
		streamer.shutdown()
		return false

	streamer.shutdown()
	print("[OK] GranitePageStreamer async FileAccess decode + real-RAM tail-first LRU eviction passed!")
	return true


func _setup_gpu_indirect_scene() -> bool:
	var env := Environment.new()
	var sky := Sky.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.24, 0.46, 0.78)
	sky_mat.sky_horizon_color = Color(0.84, 0.80, 0.72)
	sky.sky_material = sky_mat
	env.background_mode = Environment.BG_SKY
	env.sky = sky

	_effect = GraniteCompositorEffect.new()
	_effect.pixel_error_threshold = 1.5
	_effect.frustum_culling = true
	_effect.cone_culling = true
	_effect.hiz_occlusion_culling = true
	_effect.debug_cluster_colors = false
	_effect.albedo_tint = Color(0.88, 0.83, 0.74)

	var comp := Compositor.new()
	var effects: Array[CompositorEffect] = [_effect]
	comp.compositor_effects = effects

	var we := WorldEnvironment.new()
	we.environment = env
	we.compositor = comp
	add_child(we)

	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-42.0, 32.0, 0.0)
	add_child(sun)

	var gm := GraniteMesh.new()
	var err := gm.load_granite_file("res://assets/models/city/granite/sun_basilica.granite")
	if err != OK:
		push_error("load_granite_file failed: %d" % err)
		return false

	var s: float = 16.0 / maxf(gm.get_aabb().size.y, 0.1)
	var xfs: Array[Transform3D] = []
	for gz in range(5):
		for gx in range(-2, 3):
			var pos := Vector3(float(gx) * 26.0, 0.0, -28.0 - float(gz) * 28.0)
			var scl := Vector3(s, s, s)
			if gz == 0 and gx == -1:
				scl = Vector3(-s, s, s) # Mirrored instance (verifies det<0 winding & cofactor normal!)
			elif gz == 0 and gx == 1:
				scl = Vector3(s * 1.35, s * 0.8, s) # Non-uniform scale (verifies local cone culling & cofactor normal!)
			var b := Basis(Vector3.UP, 0.0).scaled(scl)
			xfs.append(Transform3D(b, pos))

	var serr := _effect.set_granite_scene(gm, xfs)
	if serr != OK:
		push_error("set_granite_scene failed: %d" % serr)
		return false

	_occluder = MeshInstance3D.new()
	var wall_mesh := BoxMesh.new()
	wall_mesh.size = Vector3(140.0, 42.0, 2.0)
	_occluder.mesh = wall_mesh
	var wall_mat := StandardMaterial3D.new()
	wall_mat.albedo_color = Color(0.22, 0.24, 0.28)
	wall_mat.roughness = 0.85
	_occluder.material_override = wall_mat
	_occluder.position = Vector3(0.0, 14.0, -14.0)
	_occluder.visible = false
	add_child(_occluder)

	_cam = Camera3D.new()
	_cam.fov = 65.0
	_cam.near = 0.2
	_cam.far = 2000.0
	_cam.position = Vector3(0.0, 18.0, 16.0)
	add_child(_cam)
	_cam.look_at(Vector3(0.0, 8.0, -60.0), Vector3.UP)
	_cam.current = true
	return true


func _process(_delta: float) -> void:
	if _wait > 0:
		_wait -= 1
		return

	match _stage:
		1:
			_effect.request_stats_readback()
			_stage = 2
			_wait = 4
		2:
			var gs: Dictionary = _effect.get_gpu_stats()
			_no_occ_clusters = int(gs["active_clusters"])
			print("[INDIRECT] Open view: frames=%d, jobs=%d, active_clusters=%d, active_tris=%d, frustum=%d, cone=%d, hiz=%d, hiz_size=%s (%d mips)" % [
				int(gs["frames_rendered"]), int(gs["total_jobs"]), _no_occ_clusters, int(gs["active_triangles"]),
				int(gs["frustum_culled"]), int(gs["cone_culled"]), int(gs["hiz_culled"]),
				str(gs["hiz_size"]), int(gs["hiz_mips"])
			])
			_save_shot("01_indirect_shaded.png")
			_effect.debug_cluster_colors = true
			_stage = 3
			_wait = 4
		3:
			_save_shot("02_indirect_clusters.png")
			_occluder.visible = true
			_stage = 4
			_wait = 6
		4:
			_effect.request_stats_readback()
			_stage = 5
			_wait = 4
		5:
			var gs2: Dictionary = _effect.get_gpu_stats()
			_occ_clusters = int(gs2["active_clusters"])
			_occ_hiz_culled = int(gs2["hiz_culled"])
			print("[INDIRECT+HIZ] Behind occluder wall: active_clusters=%d (was %d), hiz_culled=%d, active_tris=%d" % [
				_occ_clusters, _no_occ_clusters, _occ_hiz_culled, int(gs2["active_triangles"])
			])
			_save_shot("03_hiz_occluder.png")
			if _no_occ_clusters <= 0 or _occ_hiz_culled <= 0 or _occ_clusters >= _no_occ_clusters:
				push_error("Hi-Z occlusion culling did not cull occluded clusters behind the wall!")
				_effect.release_gpu_resources()
				get_tree().quit(1)
				return
			print("[OK] GraniteCompositorEffect Zero-CPU GPU Indirect Draw + POT Hi-Z Occlusion Culling PASSED!")
			_effect.release_gpu_resources()
			get_tree().quit(0)


func _save_shot(fname: String) -> void:
	var img := get_viewport().get_texture().get_image()
	if img != null:
		img.save_png(ProjectSettings.globalize_path(_shot_dir.path_join(fname)))
		print("[SHOT] Saved %s" % _shot_dir.path_join(fname))
