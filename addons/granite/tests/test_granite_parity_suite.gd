extends Node3D

# Controlled, deterministic, zero-wind Granite v1.3 Visual Parity & Performance Suite.
# Compares RAW Godot (MeshInstance3D / MultiMeshInstance3D, zero LOD, zero Hi-Z) against
# GRANITE v1.3 (GraniteMeshInstance3D + GraniteClusterBatch3D + GraniteHiZProvider + GraniteHiZCuller3D)
# on the exact same camera, lighting, shadows, and real Inward production city assets across 5 scenarios:
#   1. 01_hero_basilica_close   - sun_basilica at 28m (close-up spire, rose window, stonework, shadows)
#   2. 02_hero_basilica_midfar  - sun_basilica at 75m & 175m (CLOD silhouette parity across distances)
#   3. 03_bridge_detail         - stone_bridge + stone_bridge_crown at 24m (Gothic tracery, astrolabe, shadows)
#   4. 04_dense_street_occluded - 2,500 mixed PBR buildings at street level (CLOD + Swept Shadow + 256x128 Hi-Z)
#   5. 05_hill_occluded_village - village + 320 GraniteHiZCuller3D non-shadow stone props behind a hill ridge
#
# Run: godot --path . --rendering-driver vulkan --resolution 1280x720 res://addons/granite/tests/test_granite_parity_suite.tscn -- --out=_granite_parity_controlled

const CITY_DIR := "res://assets/models/city"
const GRANITE_DIR := "res://assets/models/city/granite"

var _out_dir := "_granite_parity_controlled"
var _cam: Camera3D
var _sun: DirectionalLight3D
var _hiz: CompositorEffect
var _stage: Node3D
var _culler: Node3D
var _granite_cache: Dictionary = {}
var _packed_cache: Dictionary = {}
var _mesh_cache: Dictionary = {} # name -> Array[{mesh, xform, mats}]

var _queue: Array[Dictionary] = []
var _idx := 0
var _phase := 0 # 0 = build, 1 = warmup, 2 = measure, 3 = done
var _frame_in_phase := 0
var _gpu_ms_sum := 0.0
var _cpu_rd_sum := 0.0
var _fps_sum := 0.0
var _samples := 0


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			_out_dir = arg.substr(6)

	var abs_out := ProjectSettings.globalize_path("res://" + _out_dir) if not _out_dir.is_absolute_path() else _out_dir
	DirAccess.make_dir_recursive_absolute(abs_out)
	var gdign := FileAccess.open(abs_out.path_join(".gdignore"), FileAccess.WRITE)
	if gdign:
		gdign.store_string("")
		gdign.close()
	_out_dir = abs_out

	DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
	Engine.max_fps = 0
	var vp := get_viewport()
	RenderingServer.viewport_set_measure_render_time(vp.get_viewport_rid(), true)

	# Clean, deterministic, sunlit sky + shadow environment (zero wind, zero cloud drift)
	var env := Environment.new()
	var sky := Sky.new()
	var smat := ProceduralSkyMaterial.new()
	smat.sky_top_color = Color(0.24, 0.44, 0.72)
	smat.sky_horizon_color = Color(0.68, 0.77, 0.86)
	smat.ground_bottom_color = Color(0.22, 0.24, 0.20)
	smat.ground_horizon_color = Color(0.55, 0.60, 0.58)
	sky.sky_material = smat
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.85
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.tonemap_exposure = 1.0

	_hiz = ClassDB.instantiate("GraniteHiZProvider") as CompositorEffect
	assert(_hiz != null, "GraniteHiZProvider missing!")
	var comp := Compositor.new()
	var fx: Array[CompositorEffect] = [_hiz]
	comp.compositor_effects = fx

	var we := WorldEnvironment.new()
	we.environment = env
	we.compositor = comp
	add_child(we)

	_sun = DirectionalLight3D.new()
	_sun.rotation_degrees = Vector3(-36.0, 32.0, 0.0)
	_sun.light_energy = 1.65
	_sun.light_color = Color(1.0, 0.95, 0.86)
	_sun.shadow_enabled = true
	_sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_4_SPLITS
	_sun.directional_shadow_max_distance = 220.0
	add_child(_sun)

	_cam = Camera3D.new()
	_cam.physics_interpolation_mode = Node.PHYSICS_INTERPOLATION_MODE_OFF
	_cam.fov = 58.0
	_cam.near = 0.2
	_cam.far = 1500.0
	_cam.current = true
	add_child(_cam)

	_stage = Node3D.new()
	_stage.name = "Stage"
	add_child(_stage)

	# Preload all city kit assets once
	var assets := [
		"sun_basilica", "stone_bridge", "stone_bridge_crown",
		"house_stone", "house_timber", "house_tall", "market_hall",
		"bell_tower", "gatehouse", "wall_segment", "wall_tower"
	]
	for a in assets:
		_load_asset(a)

	var scenarios := [
		"01_hero_basilica_close",
		"02_hero_basilica_midfar",
		"03_bridge_detail",
		"04_dense_street_occluded",
		"05_hill_occluded_village",
	]
	for sc in scenarios:
		_queue.append({"scenario": sc, "granite": false})
		_queue.append({"scenario": sc, "granite": true})

	print("=== Granite v1.3 Controlled Deterministic Visual Parity Suite ===")
	print("Output dir: %s" % _out_dir)


func _load_asset(asset_name: String) -> void:
	var packed := load(CITY_DIR.path_join(asset_name + ".glb")) as PackedScene
	assert(packed != null, "Missing GLB: " + asset_name)
	_packed_cache[asset_name] = packed

	# Extract flat mesh parts for MultiMesh raw baseline
	var inst := packed.instantiate()
	var parts: Array = []
	_collect_parts(inst, Transform3D.IDENTITY, parts)
	_mesh_cache[asset_name] = parts
	inst.free()

	var gm := GraniteMesh.new()
	var err := gm.load_granite_file(GRANITE_DIR.path_join(asset_name + ".granite"))
	assert(err == OK, "Missing .granite: " + asset_name)
	# Bind exact GLB materials by surface name (matching CityBuilder's production binding)
	var mat_by_name: Dictionary = {}
	var flat_mats: Array = []
	for p in parts:
		for m in p["mats"]:
			if m is Material:
				flat_mats.append(m)
				if m.resource_name != "":
					mat_by_name[m.resource_name] = m
	for s in range(gm.get_surface_count()):
		var sname: String = gm.get_surface_material_name(s)
		if mat_by_name.has(sname):
			gm.set_surface_material(s, mat_by_name[sname])
		elif s < flat_mats.size():
			gm.set_surface_material(s, flat_mats[s])
	_granite_cache[asset_name] = gm


func _collect_parts(n: Node, parent_xf: Transform3D, out: Array) -> void:
	var xf := parent_xf
	if n is Node3D:
		xf = parent_xf * (n as Node3D).transform
	if n is MeshInstance3D:
		var mi := n as MeshInstance3D
		if mi.mesh != null:
			var mats: Array = []
			for s in range(mi.mesh.get_surface_count()):
				var m := mi.get_surface_override_material(s)
				if m == null:
					m = mi.mesh.surface_get_material(s)
				mats.append(m)
			out.append({"mesh": mi.mesh, "xform": xf, "mats": mats})
	for ch in n.get_children():
		_collect_parts(ch, xf, out)


func _add_ground(size: float, color: Color) -> void:
	var mi := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(size, size)
	var mat := StandardMaterial3D.new()
	mat.albedo_color = color
	mat.roughness = 0.92
	plane.material = mat
	mi.mesh = plane
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_stage.add_child(mi)


func _spawn_hero(asset_name: String, xf: Transform3D, use_granite: bool) -> void:
	if use_granite:
		var gm: GraniteMesh = _granite_cache[asset_name]
		var gmi := GraniteMeshInstance3D.new()
		gmi.granite_mesh = gm
		gmi.transform = xf
		gmi.pixel_error_threshold = 1.0
		gmi.cast_shadows = true
		_stage.add_child(gmi)
	else:
		var inst: Node3D = (_packed_cache[asset_name] as PackedScene).instantiate()
		inst.transform = xf
		_stage.add_child(inst)


func _spawn_batch(asset_name: String, xfs: Array[Transform3D], use_granite: bool, cast_shadows: bool = true, max_dist: float = 900.0, shadow_dist: float = 160.0) -> void:
	if use_granite:
		var b := GraniteClusterBatch3D.new()
		b.name = "Granite_" + asset_name
		b.granite_mesh = _granite_cache[asset_name]
		b.pixel_error_threshold = 1.0
		b.max_draw_distance = max_dist
		b.cast_shadows = cast_shadows
		b.shadow_distance = shadow_dist
		b.shadow_lod_tier = 0
		b.frustum_culling = true
		b.hiz_occlusion_culling = true
		b.set_instances(xfs)
		_stage.add_child(b)
	else:
		var parts: Array = _mesh_cache[asset_name]
		for pi in range(parts.size()):
			var part: Dictionary = parts[pi]
			var mm := MultiMesh.new()
			mm.transform_format = MultiMesh.TRANSFORM_3D
			mm.mesh = part["mesh"]
			mm.instance_count = xfs.size()
			var local_xf: Transform3D = part["xform"]
			for i in range(xfs.size()):
				mm.set_instance_transform(i, xfs[i] * local_xf)
			var mmi := MultiMeshInstance3D.new()
			mmi.multimesh = mm
			mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if cast_shadows else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			_stage.add_child(mmi)


func _build_scenario(scenario: String, use_granite: bool) -> void:
	for ch in _stage.get_children():
		_stage.remove_child(ch)
		ch.free()
	_culler = null
	_hiz.set("hiz_enabled", use_granite)
	_hiz.set("enabled", use_granite)

	if scenario == "01_hero_basilica_close":
		_add_ground(400.0, Color(0.36, 0.35, 0.31))
		_spawn_hero("sun_basilica", Transform3D(Basis(Vector3.UP, deg_to_rad(-18.0)), Vector3(0.0, 0.0, 0.0)), use_granite)
		_cam.look_at_from_position(Vector3(34.0, 12.0, 32.0), Vector3(0.0, 14.5, 0.0), Vector3.UP)

	elif scenario == "02_hero_basilica_midfar":
		_add_ground(800.0, Color(0.35, 0.36, 0.30))
		_spawn_hero("sun_basilica", Transform3D(Basis(Vector3.UP, deg_to_rad(-25.0)), Vector3(-24.0, 0.0, -75.0)), use_granite)
		_spawn_hero("sun_basilica", Transform3D(Basis(Vector3.UP, deg_to_rad(20.0)), Vector3(36.0, 0.0, -175.0)), use_granite)
		_spawn_hero("bell_tower", Transform3D(Basis.IDENTITY, Vector3(12.0, 0.0, -95.0)), use_granite)
		_spawn_hero("gatehouse", Transform3D(Basis(Vector3.UP, deg_to_rad(12.0)), Vector3(-5.0, 0.0, -135.0)), use_granite)
		_cam.look_at_from_position(Vector3(0.0, 14.0, 12.0), Vector3(4.0, 14.0, -110.0), Vector3.UP)

	elif scenario == "03_bridge_detail":
		_add_ground(400.0, Color(0.18, 0.29, 0.34)) # calm river water tone
		_spawn_hero("stone_bridge", Transform3D(Basis(Vector3.UP, deg_to_rad(14.0)), Vector3(0.0, 0.0, 0.0)), use_granite)
		_spawn_hero("stone_bridge_crown", Transform3D(Basis(Vector3.UP, deg_to_rad(14.0)), Vector3(0.0, 0.0, 0.0)), use_granite)
		_cam.look_at_from_position(Vector3(16.0, 6.2, 24.5), Vector3(-1.0, 4.8, 0.0), Vector3.UP)

	elif scenario == "04_dense_street_occluded":
		_add_ground(2000.0, Color(0.34, 0.33, 0.30))
		var kinds := ["house_stone", "house_timber", "house_tall", "market_hall", "bell_tower", "gatehouse"]
		var buckets: Dictionary = {}
		for k in kinds:
			buckets[k] = [] as Array[Transform3D]
		var rng := RandomNumberGenerator.new()
		rng.seed = 424242
		# 50x50 = 2,500 real PBR buildings in a dense city grid with a clear central street avenue at x in [-10..+10]
		for gx in range(-25, 25):
			for gz in range(-48, 2):
				var wx := float(gx) * 14.0 + rng.randf_range(-1.2, 1.2)
				var wz := float(gz) * 14.0 + rng.randf_range(-1.2, 1.2)
				if absf(wx) < 9.5 and gz > -18:
					continue # keep player's foreground street corridor open so flanking houses occlude the grid behind!
				var kind: String = kinds[rng.randi() % kinds.size()]
				var yaw := float(rng.randi() % 4) * (PI * 0.5)
				(buckets[kind] as Array[Transform3D]).append(Transform3D(Basis(Vector3.UP, yaw), Vector3(wx, 0.0, wz)))
		for k in kinds:
			_spawn_batch(k, buckets[k], use_granite, true, 900.0, 220.0)
		_cam.look_at_from_position(Vector3(0.0, 3.2, 16.0), Vector3(0.0, 6.5, -120.0), Vector3.UP)

	elif scenario == "05_hill_occluded_village":
		_add_ground(1000.0, Color(0.30, 0.38, 0.26))
		# Large solid opaque stone hill/ridge right in front of the village at z = -34 (height 12 m)
		var ridge := MeshInstance3D.new()
		var rbox := BoxMesh.new()
		rbox.size = Vector3(110.0, 12.0, 14.0)
		var rmat := StandardMaterial3D.new()
		rmat.albedo_color = Color(0.32, 0.36, 0.25)
		rmat.roughness = 0.95
		rbox.material = rmat
		ridge.mesh = rbox
		ridge.position = Vector3(0.0, 6.0, -34.0)
		_stage.add_child(ridge)

		# Buildings behind the ridge: tall bell towers & houses whose roofs/spires peek cleanly OVER the 12 m ridge,
		# plus low houses completely hidden behind the ridge!
		var talls: Array[Transform3D] = []
		var lows: Array[Transform3D] = []
		for i in range(-6, 7):
			var x := float(i) * 11.0
			if i % 2 == 0:
				talls.append(Transform3D(Basis.IDENTITY, Vector3(x, 0.0, -72.0)))
			lows.append(Transform3D(Basis.IDENTITY, Vector3(x, 0.0, -56.0)))
		_spawn_batch("bell_tower", talls, use_granite, true, 600.0, 160.0)
		_spawn_batch("house_stone", lows, use_granite, true, 600.0, 160.0)

		# 320 non-shadow static stone prop meshes (some completely behind the ridge, some right in front, some peeking at edge!)
		# Managed by GraniteHiZCuller3D when Granite is ON!
		var props_root := Node3D.new()
		props_root.name = "StaticProps"
		_stage.add_child(props_root)
		var pmat := StandardMaterial3D.new()
		pmat.albedo_color = Color(0.62, 0.58, 0.50)
		pmat.roughness = 0.85
		var pmesh := BoxMesh.new()
		pmesh.size = Vector3(2.4, 3.2, 2.4)
		pmesh.material = pmat
		var rng := RandomNumberGenerator.new()
		rng.seed = 777111
		for i in range(320):
			var mi := MeshInstance3D.new()
			mi.mesh = pmesh
			mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			if i < 40:
				# Visible in foreground in front of the ridge
				var px := rng.randf_range(-26.0, 26.0)
				var pz := rng.randf_range(-22.0, -8.0)
				mi.position = Vector3(px, 1.6, pz)
			elif i < 80:
				# Peeking right over the top edge of the ridge (y = 11.5..14.0) — MUST NOT BE CULLED!
				var px := rng.randf_range(-38.0, 38.0)
				var pz := rng.randf_range(-52.0, -45.0)
				mi.position = Vector3(px, 12.6, pz)
			else:
				# Completely hidden behind the 12m ridge (y = 1.6, z = -48..-95) — SHOULD BE CULLED by GraniteHiZCuller3D!
				var px := rng.randf_range(-40.0, 40.0)
				var pz := rng.randf_range(-95.0, -48.0)
				mi.position = Vector3(px, 1.6, pz)
			props_root.add_child(mi)

		if use_granite and ClassDB.class_exists("GraniteHiZCuller3D"):
			_culler = ClassDB.instantiate("GraniteHiZCuller3D") as Node3D
			_stage.add_child(_culler)
			_culler.call("register_subtree", props_root, 0.25)

		_cam.look_at_from_position(Vector3(0.0, 4.2, 12.0), Vector3(0.0, 8.5, -55.0), Vector3.UP)


func _process(delta: float) -> void:
	if _idx >= _queue.size():
		print("=== GRANITE PARITY SUITE COMPLETE ===")
		get_tree().quit(0)
		return

	var item := _queue[_idx]
	var scenario: String = item["scenario"]
	var use_granite: bool = item["granite"]
	var mode_tag := "granite" if use_granite else "raw"

	if _phase == 0:
		_build_scenario(scenario, use_granite)
		_phase = 1
		_frame_in_phase = 0
		return

	if _phase == 1:
		# Warmup 24 frames so Hi-Z pyramid, readback, and stationary skip settle completely
		_frame_in_phase += 1
		if _frame_in_phase >= 24:
			_phase = 2
			_frame_in_phase = 0
			_gpu_ms_sum = 0.0
			_cpu_rd_sum = 0.0
			_fps_sum = 0.0
			_samples = 0
		return

	if _phase == 2:
		var vp_rid := get_viewport().get_viewport_rid()
		var gpu_ms := RenderingServer.viewport_get_measured_render_time_gpu(vp_rid)
		var cpu_rd := RenderingServer.viewport_get_measured_render_time_cpu(vp_rid)
		var fps := 1.0 / maxf(delta, 0.0001)
		_gpu_ms_sum += gpu_ms
		_cpu_rd_sum += cpu_rd
		_fps_sum += fps
		_samples += 1
		_frame_in_phase += 1

		if _frame_in_phase >= 30:
			var avg_gpu := _gpu_ms_sum / float(_samples)
			var avg_cpu := _cpu_rd_sum / float(_samples)
			var avg_fps := _fps_sum / float(_samples)
			var draws := int(Performance.get_monitor(Performance.RENDER_TOTAL_DRAW_CALLS_IN_FRAME))
			var prims := int(Performance.get_monitor(Performance.RENDER_TOTAL_PRIMITIVES_IN_FRAME))

			var batch_hiz := 0
			var batch_vis := 0
			var batch_sh := 0
			for ch in _stage.get_children():
				if ch is GraniteClusterBatch3D:
					var st: Dictionary = (ch as GraniteClusterBatch3D).get_live_stats()
					batch_hiz += int(st.get("hiz_culled_instances", 0))
					batch_vis += int(st.get("visible_instances", 0))
					batch_sh += int(st.get("shadow_instances", 0))
			var culler_info := "0/0"
			if _culler != null:
				var cst: Dictionary = _culler.call("get_live_stats")
				culler_info = "%d/%d" % [int(cst.get("hiz_culled_count", 0)), int(cst.get("registered_count", 0))]

			var img := get_viewport().get_texture().get_image()
			var out_path := _out_dir.path_join("%s_%s.png" % [scenario, mode_tag])
			img.save_png(out_path)

			print("PARITY | %-25s | %-7s | fps=%6.1f | gpu=%5.2fms | cpu_rd=%5.2fms | draws=%4d | prims=%7dk | batch_vis=%d hiz=%d sh=%d | culler=%s" % [
				scenario, mode_tag, avg_fps, avg_gpu, avg_cpu, draws, prims / 1000, batch_vis, batch_hiz, batch_sh, culler_info
			])
			_idx += 1
			_phase = 0
