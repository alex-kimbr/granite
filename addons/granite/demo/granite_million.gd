extends Node3D

# GRANITE v1.0 — 1,000,000 HIGH-QUALITY PBR BUILDINGS BENCHMARK
#
# Interactive (default: 1,000,000 mixed high-quality PBR buildings across 22 km x 22 km):
#   godot --path . --resolution 1280x720 res://addons/granite/demo/granite_million.tscn
# Automated benchmark + screenshots:
#   godot --path . --resolution 1280x720 res://addons/granite/demo/granite_million.tscn -- --shots=_granite_million --mode=mixed
#   --mode=mixed     : 1,000,000 high-quality PBR city buildings (house_timber + house_stone + house_tall + bell_tower = 6.82B raw tris)
#   --mode=house     : 1,000,000 house_timber PBR buildings (5.33B raw tris)
#   --mode=basilica  : 1,000,000 sun_basilica cathedrals (44.45B raw tris!)
#   --error=2.0      : pixel error threshold
#   --budget=0       : target_triangle_budget per batch (0 = disabled)
#   --drawdist=1800  : max_draw_distance
#   --shadows=1      : directional shadows on/off
#   --fly=1          : continuously fly camera during measurement to stress live BVH + buffer uploads
#   --maxfps=120     : Engine.max_fps (0 = uncapped)
#
# Controls: WASD + Q/E move, Right-Click drag look, Shift super-fast (220 m/s),
#           C = Nanite Cluster Colors, F = Freeze LOD, +/- = Error threshold, Esc = Quit

const KIT_SETS := {
	"city_ashlar": "ashlar", "city_trim": "trim", "city_flagstone": "flagstone", "city_plaster": "plaster",
	"city_oak": "oak", "city_door": "boards", "city_shutter": "boards", "city_slate": "slate",
	"city_terracotta": "terracotta", "city_gold": "gold", "city_iron": "iron", "city_glass": "glass",
	"city_water": "water", "city_stream": "stream",
}
const KIT_TINTS := {
	"city_door": Color(0.62, 0.5, 0.42),
	"city_shutter": Color(0.55, 0.8, 0.62),
	"city_plaster": Color(1.0, 0.95, 0.86),
}

var _cam: Camera3D
var _sun: DirectionalLight3D
var _batches: Array[GraniteClusterBatch3D] = []
var _hud: Label
var _kit_cache := {}
var _yaw := 0.0
var _pitch := -0.22
var _mode := "mixed"
var _pixel_error := 2.0
var _tri_budget := 0
var _draw_dist := 1800.0
var _shadows_on := true
var _hiz_on := true
var _street_mode := false
var _hiz_provider: CompositorEffect = null
var _fly_mode := false
var _max_fps := 120
var _cluster_colors := false
var _frozen := false
var _shot_dir := ""
var _shot_stage := 0
var _shot_wait := 0
var _gen_ms := 0.0
var _fly_t := 0.0

# Rolling 60-frame timing ring for accurate FPS / frame ms / GPU ms / CPU ms
var _dt_samples: PackedFloat64Array = PackedFloat64Array()
var _gpu_samples: PackedFloat64Array = PackedFloat64Array()
var _cpu_samples: PackedFloat64Array = PackedFloat64Array()
var _sample_idx := 0
var _sample_count := 0
const SAMPLE_WINDOW := 60


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--shots="):
			_shot_dir = arg.substr(8)
		elif arg.begins_with("--mode="):
			_mode = arg.substr(7).to_lower()
		elif arg.begins_with("--error="):
			_pixel_error = float(arg.substr(8))
		elif arg.begins_with("--budget="):
			_tri_budget = int(arg.substr(9))
		elif arg.begins_with("--drawdist="):
			_draw_dist = float(arg.substr(11))
		elif arg.begins_with("--shadows="):
			_shadows_on = int(arg.substr(10)) != 0
		elif arg.begins_with("--hiz="):
			_hiz_on = int(arg.substr(6)) != 0
		elif arg.begins_with("--street="):
			_street_mode = int(arg.substr(9)) != 0
		elif arg.begins_with("--fly="):
			_fly_mode = int(arg.substr(6)) != 0
		elif arg.begins_with("--maxfps="):
			_max_fps = int(arg.substr(9))

	Engine.max_fps = _max_fps
	DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
	RenderingServer.viewport_set_measure_render_time(get_viewport().get_viewport_rid(), true)

	_dt_samples.resize(SAMPLE_WINDOW)
	_gpu_samples.resize(SAMPLE_WINDOW)
	_cpu_samples.resize(SAMPLE_WINDOW)

	_setup_env()
	_setup_cam_and_hud()
	_build_million_city()

	if _shot_dir != "":
		DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(_shot_dir))
		var gdi := ProjectSettings.globalize_path(_shot_dir.path_join(".gdignore"))
		if not FileAccess.file_exists(gdi):
			var f := FileAccess.open(gdi, FileAccess.WRITE)
			if f: f.close()
		_shot_stage = 1
		_shot_wait = 10


func _kit_material(mat_name: String) -> StandardMaterial3D:
	if not KIT_SETS.has(mat_name):
		return null
	if _kit_cache.has(mat_name):
		return _kit_cache[mat_name]
	var dir := "res://assets/textures/city/kit/"
	var set_name: String = KIT_SETS[mat_name]
	var m := StandardMaterial3D.new()
	m.resource_name = mat_name
	m.cull_mode = BaseMaterial3D.CULL_BACK
	m.albedo_texture = load(dir + set_name + "_albedo_rough.png")
	m.albedo_color = KIT_TINTS.get(mat_name, Color.WHITE)
	m.roughness_texture = m.albedo_texture
	m.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_ALPHA
	m.normal_enabled = true
	m.normal_texture = load(dir + set_name + "_normal.png")
	m.ao_enabled = true
	m.ao_texture = load(dir + set_name + "_ao.png")
	m.ao_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_RED
	m.metallic = 1.0 if mat_name == "city_gold" else (0.65 if mat_name == "city_iron" else 0.0)
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	if mat_name == "city_glass":
		m.emission_enabled = true
		m.emission = Color(1.0, 0.6, 0.26)
		m.emission_energy_multiplier = 0.08
	_kit_cache[mat_name] = m
	return m


func _load_hq_granite(asset_name: String) -> GraniteMesh:
	var gm := GraniteMesh.new()
	var gpath := "res://assets/models/city/granite/%s.granite" % asset_name
	var glb_path := "res://assets/models/city/%s.glb" % asset_name
	var err := gm.load_granite_file(gpath) if FileAccess.file_exists(gpath) else ERR_FILE_NOT_FOUND
	if err != OK:
		if ResourceLoader.exists(glb_path):
			var packed := load(glb_path) as PackedScene
			var inst := packed.instantiate()
			gm = GraniteBaker.bake_scene_node(inst, 128, 0.5, 0.5, true)
			inst.free()
		else:
			# Standalone fallback: bake a ~16,384-tri procedural domed tower so the demo runs with zero external assets
			var dome := SphereMesh.new()
			dome.radius = 6.0
			dome.height = 14.0
			dome.radial_segments = 128
			dome.rings = 64
			var mat := StandardMaterial3D.new()
			mat.albedo_color = Color(0.84, 0.78, 0.66)
			mat.roughness = 0.72
			dome.material = mat
			gm = GraniteBaker.bake_mesh(dome, 128, 0.5, 0.5, true)
			return gm
	for s in range(gm.get_surface_count()):
		var mname: String = gm.get_surface_material_name(s)
		var kit := _kit_material(mname)
		if kit != null:
			gm.set_surface_material(s, kit)
		else:
			var mat := gm.get_surface_material(s)
			if mat != null:
				kit = _kit_material(mat.resource_name)
				if kit != null:
					gm.set_surface_material(s, kit)
				elif mat is BaseMaterial3D:
					var dup := mat.duplicate() as BaseMaterial3D
					dup.cull_mode = BaseMaterial3D.CULL_BACK
					gm.set_surface_material(s, dup)
	return gm


func _setup_env() -> void:
	var env := Environment.new()
	var sky := Sky.new()
	var sm := ProceduralSkyMaterial.new()
	sm.sky_top_color = Color(0.24, 0.46, 0.76)
	sm.sky_horizon_color = Color(0.84, 0.80, 0.72)
	sm.ground_bottom_color = Color(0.16, 0.15, 0.13)
	sm.ground_horizon_color = Color(0.60, 0.57, 0.50)
	sky.sky_material = sm
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.fog_enabled = true
	env.fog_light_color = Color(0.76, 0.74, 0.68)
	env.fog_density = 0.00055

	var we := WorldEnvironment.new()
	we.environment = env
	if _hiz_on and ClassDB.class_exists("GraniteHiZProvider"):
		_hiz_provider = ClassDB.instantiate("GraniteHiZProvider") as CompositorEffect
		if _hiz_provider != null:
			var comp := Compositor.new()
			var fx: Array[CompositorEffect] = [_hiz_provider]
			comp.compositor_effects = fx
			we.compositor = comp
	add_child(we)

	_sun = DirectionalLight3D.new()
	_sun.rotation_degrees = Vector3(-36.0, 34.0, 0.0)
	_sun.light_color = Color(1.0, 0.94, 0.84)
	_sun.light_energy = 1.65
	_sun.shadow_enabled = _shadows_on
	_sun.shadow_bias = 0.05
	_sun.shadow_normal_bias = 1.0
	_sun.directional_shadow_max_distance = 160.0
	add_child(_sun)

	var ground := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(26000.0, 26000.0)
	var gmat := StandardMaterial3D.new()
	gmat.albedo_color = Color(0.29, 0.34, 0.23)
	gmat.roughness = 0.94
	plane.material = gmat
	ground.mesh = plane
	add_child(ground)


func _setup_cam_and_hud() -> void:
	_cam = Camera3D.new()
	_cam.fov = 65.0
	_cam.near = 0.3
	_cam.far = 2600.0
	_cam.position = Vector3(0.0, 58.0, 0.0)
	_cam.rotation = Vector3(_pitch, _yaw, 0.0)
	_cam.current = true
	add_child(_cam)

	var canvas := CanvasLayer.new()
	add_child(canvas)

	var panel := PanelContainer.new()
	panel.position = Vector2(16, 16)
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.05, 0.06, 0.08, 0.86)
	sb.border_color = Color(0.84, 0.68, 0.34, 0.95)
	sb.set_border_width_all(1)
	sb.set_corner_radius_all(6)
	sb.set_content_margin_all(12)
	panel.add_theme_stylebox_override("panel", sb)
	canvas.add_child(panel)

	_hud = Label.new()
	_hud.add_theme_font_size_override("font_size", 14)
	_hud.add_theme_color_override("font_color", Color(0.95, 0.94, 0.88))
	panel.add_child(_hud)


func _add_batch(asset_name: String, rows: int, cols: int, spacing: float, base_scale: float, offset: Vector3, seed_val: int) -> void:
	var gm := _load_hq_granite(asset_name)
	var b := GraniteClusterBatch3D.new()
	b.name = "Batch_" + asset_name
	b.position = offset
	b.granite_mesh = gm
	b.pixel_error_threshold = _pixel_error
	b.target_triangle_budget = _tri_budget
	b.max_draw_distance = _draw_dist
	b.cast_shadows = _shadows_on
	b.extra_cull_margin = 0.0
	b.frustum_culling = true
	b.hiz_occlusion_culling = _hiz_on
	add_child(b)
	b.generate_city_grid(rows, cols, spacing, base_scale, seed_val)
	_batches.append(b)


func _build_million_city() -> void:
	var t0 := Time.get_ticks_usec()
	match _mode:
		"house":
			# 1,000 x 1,000 = 1,000,000 high-quality Blender house_timber PBR buildings (5.33B raw tris)
			_add_batch("house_timber", 1000, 1000, 22.0, 0.72, Vector3.ZERO, 2026)
		"basilica":
			# 1,000 x 1,000 = 1,000,000 high-quality Sun Basilica cathedrals (44.45 BILLION raw tris!)
			_add_batch("sun_basilica", 1000, 1000, 28.0, 0.17, Vector3.ZERO, 2026)
		_:
			# 4 interleaved 500x500 grids = 1,000,000 mixed high-quality PBR buildings across 22 km x 22 km!
			_add_batch("house_timber", 500, 500, 44.0, 0.72, Vector3(0.0, 0.0, 0.0), 2026)
			_add_batch("house_stone",  500, 500, 44.0, 0.68, Vector3(22.0, 0.0, 0.0), 2027)
			_add_batch("house_tall",   500, 500, 44.0, 0.86, Vector3(0.0, 0.0, 22.0), 2028)
			_add_batch("bell_tower",   500, 500, 44.0, 0.34, Vector3(22.0, 0.0, 22.0), 2029)
	_gen_ms = (Time.get_ticks_usec() - t0) / 1000.0

	var totals := _collect_totals()
	print("[GRANITE 1M HQ] mode=%s | %d buildings (%.2f BILLION raw tris) | %d batches (%d total PBR surfaces) | BVH: %d macro / %d micro cells | build=%.1f ms (BVH=%.1f ms)" % [
		_mode,
		totals["total_instances"],
		float(totals["raw_triangles"]) / 1_000_000_000.0,
		_batches.size(),
		totals["surface_count"],
		totals["macro_cells"],
		totals["micro_cells"],
		_gen_ms,
		totals["spatial_build_ms"],
	])


func _collect_totals() -> Dictionary:
	var total_inst := 0
	var vis_inst := 0
	var shadow_inst := 0
	var hiz_culled := 0
	var tested_inst := 0
	var tested_micro := 0
	var macro_cells := 0
	var micro_cells := 0
	var raw_tris := 0
	var act_tris := 0
	var batch_draws := 0
	var surf_draws := 0
	var surf_count := 0
	var eval_us := 0.0
	var build_ms := 0.0
	var tier_sums := [0, 0, 0, 0, 0]
	for b in _batches:
		var st: Dictionary = b.get_live_stats()
		var sc: int = b.granite_mesh.get_surface_count() if b.granite_mesh != null else 1
		surf_count += sc
		total_inst += int(st["total_instances"])
		vis_inst += int(st["visible_instances"])
		shadow_inst += int(st.get("shadow_instances", 0))
		hiz_culled += int(st.get("hiz_culled_instances", 0))
		tested_inst += int(st["tested_instances"])
		tested_micro += int(st["tested_micro_cells"])
		macro_cells += int(st["macro_cells"])
		micro_cells += int(st["micro_cells"])
		raw_tris += int(st["raw_triangles"])
		act_tris += int(st["active_triangles"])
		batch_draws += int(st["draw_calls"])
		surf_draws += int(st["draw_calls"]) * sc
		eval_us += float(st["last_eval_us"])
		build_ms += float(st["spatial_build_ms"])
		var tc: Array = st["tier_counts"]
		for t in range(min(5, tc.size())):
			tier_sums[t] += int(tc[t])
	var red: float = (1.0 - float(act_tris) / maxf(float(raw_tris), 1.0)) * 100.0
	return {
		"total_instances": total_inst,
		"visible_instances": vis_inst,
		"shadow_instances": shadow_inst,
		"hiz_culled": hiz_culled,
		"tested_instances": tested_inst,
		"tested_micro_cells": tested_micro,
		"macro_cells": macro_cells,
		"micro_cells": micro_cells,
		"raw_triangles": raw_tris,
		"active_triangles": act_tris,
		"batch_draws": batch_draws,
		"surf_draws": surf_draws,
		"surface_count": surf_count,
		"eval_us": eval_us,
		"spatial_build_ms": build_ms,
		"tier_sums": tier_sums,
		"reduction_pct": red,
	}


func _reset_samples() -> void:
	_sample_idx = 0
	_sample_count = 0


func _record_sample(delta: float) -> void:
	var rid := get_viewport().get_viewport_rid()
	var gpu_ms := RenderingServer.viewport_get_measured_render_time_gpu(rid)
	var cpu_ms := RenderingServer.viewport_get_measured_render_time_cpu(rid)
	_dt_samples[_sample_idx] = delta * 1000.0
	_gpu_samples[_sample_idx] = gpu_ms
	_cpu_samples[_sample_idx] = cpu_ms
	_sample_idx = (_sample_idx + 1) % SAMPLE_WINDOW
	_sample_count = min(_sample_count + 1, SAMPLE_WINDOW)


func _avg_samples() -> Dictionary:
	if _sample_count == 0:
		return {"fps": 0.0, "frame_ms": 0.0, "gpu_ms": 0.0, "cpu_ms": 0.0}
	var sum_dt := 0.0
	var sum_gpu := 0.0
	var sum_cpu := 0.0
	for i in range(_sample_count):
		sum_dt += _dt_samples[i]
		sum_gpu += _gpu_samples[i]
		sum_cpu += _cpu_samples[i]
	var avg_ms := sum_dt / float(_sample_count)
	return {
		"fps": 1000.0 / maxf(avg_ms, 0.001),
		"frame_ms": avg_ms,
		"gpu_ms": sum_gpu / float(_sample_count),
		"cpu_ms": sum_cpu / float(_sample_count),
	}


func _apply_modes() -> void:
	for b in _batches:
		b.pixel_error_threshold = _pixel_error
		b.debug_cluster_colors = _cluster_colors
		b.freeze_lod = _frozen
		b.hiz_occlusion_culling = _hiz_on


func _input(event: InputEvent) -> void:
	if event is InputEventMouseMotion and Input.is_mouse_button_pressed(MOUSE_BUTTON_RIGHT):
		_yaw -= event.relative.x * 0.003
		_pitch = clamp(_pitch - event.relative.y * 0.003, -1.45, 1.45)
		_cam.rotation = Vector3(_pitch, _yaw, 0.0)
	elif event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_C:
				_cluster_colors = not _cluster_colors
				_apply_modes()
			KEY_F:
				_frozen = not _frozen
				_apply_modes()
			KEY_H:
				_hiz_on = not _hiz_on
				if _hiz_provider != null:
					_hiz_provider.set("hiz_enabled", _hiz_on)
				_apply_modes()
			KEY_EQUAL, KEY_KP_ADD:
				_pixel_error = clamp(_pixel_error * 1.4, 0.5, 16.0)
				_apply_modes()
			KEY_MINUS, KEY_KP_SUBTRACT:
				_pixel_error = clamp(_pixel_error / 1.4, 0.5, 16.0)
				_apply_modes()
			KEY_ESCAPE:
				get_tree().quit()


func _process(delta: float) -> void:
	_record_sample(delta)
	if _shot_dir != "":
		if _fly_mode:
			_fly_t += delta
			_cam.position += Vector3(0.0, 0.0, -45.0 * delta)
		_run_shots()
		_update_hud()
		return

	var move := Vector3.ZERO
	if Input.is_key_pressed(KEY_W): move -= _cam.global_transform.basis.z
	if Input.is_key_pressed(KEY_S): move += _cam.global_transform.basis.z
	if Input.is_key_pressed(KEY_A): move -= _cam.global_transform.basis.x
	if Input.is_key_pressed(KEY_D): move += _cam.global_transform.basis.x
	if Input.is_key_pressed(KEY_E): move += Vector3.UP
	if Input.is_key_pressed(KEY_Q): move -= Vector3.UP
	if move.length_squared() > 0.0:
		var spd := 220.0 if Input.is_key_pressed(KEY_SHIFT) else 45.0
		_cam.position += move.normalized() * spd * delta

	_update_hud()


func _update_hud() -> void:
	var st := _collect_totals()
	var tm := _avg_samples()
	var raw_b: float = float(st["raw_triangles"]) / 1_000_000_000.0
	var act_m: float = float(st["active_triangles"]) / 1_000_000.0
	var rs_draws := int(Performance.get_monitor(Performance.RENDER_TOTAL_DRAW_CALLS_IN_FRAME))
	var rs_prims := int(Performance.get_monitor(Performance.RENDER_TOTAL_PRIMITIVES_IN_FRAME))
	_hud.text = (
		"GRANITE v1.2 — 1,000,000 HIGH-QUALITY PBR BUILDINGS (%s)\n" +
		"FPS: %.1f (%.2f ms) | GPU: %.2f ms | CPU Render: %.2f ms | Granite BVH: %.0f us\n" +
		"Visible: %d / %d (Shadows: %d, Hi-Z Culled: %d) | RS Draw Calls: %d | RS Primitives: %.2fM\n" +
		"Raw: %.2f BILLION tris -> Active: %.2fM tris (%.4f%% saved)\n" +
		"Tiers: %s | Mode: %s | Error: %.2f px | Shadows: %s | Hi-Z: %s"
	) % [
		_mode.to_upper(),
		tm["fps"], tm["frame_ms"], tm["gpu_ms"], tm["cpu_ms"], float(st["eval_us"]),
		st["visible_instances"], st["total_instances"], st["shadow_instances"], st["hiz_culled"], rs_draws, float(rs_prims) / 1_000_000.0,
		raw_b, act_m, float(st["reduction_pct"]),
		str(st["tier_sums"]),
		"CLUSTER COLORS" if _cluster_colors else "PBR SHADED",
		_pixel_error,
		"ON" if _shadows_on else "OFF",
		"ON" if _hiz_on else "OFF",
	]


func _run_shots() -> void:
	if _shot_wait > 0:
		_shot_wait -= 1
		return
	var save_shot := func(fname: String) -> void:
		var img := get_viewport().get_texture().get_image()
		img.save_png(ProjectSettings.globalize_path(_shot_dir.path_join(fname)))
		print("[GRANITE 1M SHOT] %s | %s" % [fname, _hud.text.replace("\n", " | ")])

	match _shot_stage:
		1:
			if _street_mode:
				_cam.look_at_from_position(Vector3(11.0, 5.5, 11.0), Vector3(11.0, 5.5, -320.0), Vector3.UP)
			else:
				_cam.look_at_from_position(Vector3(0.0, 56.0, 0.0), Vector3(0.0, 10.0, -320.0), Vector3.UP)
			_cluster_colors = false
			_apply_modes()
			_reset_samples()
			_shot_stage = 2
			_shot_wait = 90
		2:
			save_shot.call("01_million_hq_%s_pbr.png" % _mode)
			_cluster_colors = true
			_apply_modes()
			_reset_samples()
			_shot_stage = 3
			_shot_wait = 60
		3:
			save_shot.call("02_million_hq_%s_clusters.png" % _mode)
			if _street_mode:
				_cam.look_at_from_position(Vector3(-11.0, 7.5, -33.0), Vector3(220.0, 6.0, -420.0), Vector3.UP)
			else:
				_cam.look_at_from_position(Vector3(120.0, 200.0, 120.0), Vector3(-280.0, 0.0, -680.0), Vector3.UP)
			_cluster_colors = false
			_apply_modes()
			_reset_samples()
			_shot_stage = 4
			_shot_wait = 90
		4:
			save_shot.call("03_million_hq_%s_high_pbr.png" % _mode)
			get_tree().quit(0)
