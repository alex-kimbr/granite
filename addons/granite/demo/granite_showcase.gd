extends Node3D

# Interactive & Screenshot-Capable Granite Showcase Scene
# Interactive:
#   godot --path . --resolution 1280x720 res://addons/granite/demo/granite_showcase.tscn
# Automated 4-shot visual verification (PBR + Nanite Cluster Colors, close & city overview):
#   godot --path . --resolution 1280x720 res://addons/granite/demo/granite_showcase.tscn -- --shots=_granite_shots
#
# Controls: WASD + Q/E move, Right-Click drag look, Shift fast, C = Cluster Colors, F = Freeze LOD, +/- = Error px

var _cam: Camera3D
var _hero: GraniteMeshInstance3D
var _batches: Array[GraniteClusterBatch3D] = []
var _hud_label: Label
var _yaw := 0.0
var _pitch := -0.18
var _pixel_error := 1.5
var _debug_mode := 0   # 0 = PBR, 1 = Clusters, 2 = LOD Level Heatmap, 3 = Error Heatmap
var _frozen := false
var _shot_dir := ""
var _shot_stage := 0
var _shot_wait := 0

func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--shots="):
			_shot_dir = arg.substr(8)

	_setup_environment()
	_setup_camera_and_hud()
	_build_granite_city()

	if _shot_dir != "":
		DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(_shot_dir))
		_shot_stage = 1
		_shot_wait = 6

func _setup_environment() -> void:
	var env := Environment.new()
	var sky := Sky.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.28, 0.50, 0.78)
	sky_mat.sky_horizon_color = Color(0.84, 0.80, 0.72)
	sky_mat.ground_bottom_color = Color(0.18, 0.16, 0.14)
	sky_mat.ground_horizon_color = Color(0.62, 0.58, 0.50)
	sky.sky_material = sky_mat
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.ssao_enabled = true
	env.fog_enabled = true
	env.fog_light_color = Color(0.78, 0.76, 0.70)
	env.fog_density = 0.0005

	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-38.0, 32.0, 0.0)
	sun.light_color = Color(1.0, 0.94, 0.84)
	sun.light_energy = 1.65
	sun.shadow_enabled = true
	sun.shadow_bias = 0.05
	sun.shadow_normal_bias = 1.0
	sun.directional_shadow_max_distance = 180.0
	add_child(sun)

	# Ground plane
	var ground := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(2400.0, 2400.0)
	var gmat := StandardMaterial3D.new()
	gmat.albedo_color = Color(0.32, 0.36, 0.24)
	gmat.roughness = 0.92
	plane.material = gmat
	ground.mesh = plane
	add_child(ground)

func _setup_camera_and_hud() -> void:
	_cam = Camera3D.new()
	_cam.fov = 65.0
	_cam.near = 0.25
	_cam.far = 3000.0
	_cam.position = Vector3(0.0, 14.0, 34.0)
	_cam.rotation = Vector3(_pitch, _yaw, 0.0)
	_cam.current = true
	add_child(_cam)

	var canvas := CanvasLayer.new()
	add_child(canvas)

	var panel := PanelContainer.new()
	panel.position = Vector2(16, 16)
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.06, 0.07, 0.09, 0.82)
	sb.border_color = Color(0.78, 0.64, 0.35, 0.9)
	sb.set_border_width_all(1)
	sb.set_corner_radius_all(6)
	sb.set_content_margin_all(12)
	panel.add_theme_stylebox_override("panel", sb)
	canvas.add_child(panel)

	_hud_label = Label.new()
	_hud_label.add_theme_font_size_override("font_size", 15)
	_hud_label.add_theme_color_override("font_color", Color(0.95, 0.93, 0.86))
	panel.add_child(_hud_label)

func _bake_glb(path: String) -> GraniteMesh:
	var packed := load(path) as PackedScene
	var inst := packed.instantiate()
	var gm: GraniteMesh = GraniteBaker.bake_scene_node(inst, 128, 0.5, 0.5, true)
	inst.free()
	# The Blender city kit exports texture-less city_* materials; bind the shared tiling PBR sets by name
	# (same sets as src/Game/World/CityKit.cs, on a StandardMaterial3D here). Solid buildings use CULL_BACK.
	for s in range(gm.get_surface_count()):
		var mat := gm.get_surface_material(s)
		if mat == null:
			continue
		var kit := _kit_material(mat.resource_name)
		if kit != null:
			gm.set_surface_material(s, kit)
		elif mat is BaseMaterial3D:
			var dup := mat.duplicate() as BaseMaterial3D
			dup.cull_mode = BaseMaterial3D.CULL_BACK
			gm.set_surface_material(s, dup)
	return gm


const KIT_SETS := {
	"city_ashlar": "ashlar", "city_trim": "trim", "city_flagstone": "flagstone", "city_plaster": "plaster",
	"city_oak": "oak", "city_door": "boards", "city_shutter": "boards", "city_slate": "slate",
	"city_terracotta": "terracotta", "city_gold": "gold", "city_iron": "iron", "city_glass": "glass",
	"city_water": "water", "city_stream": "stream",
}
const KIT_TINTS := {"city_door": Color(0.62, 0.5, 0.42), "city_shutter": Color(0.55, 0.8, 0.62), "city_plaster": Color(1.0, 0.95, 0.86)}
var _kit_cache := {}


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

func _build_granite_city() -> void:
	# 1. Hero Sun Basilica using GraniteMeshInstance3D (continuous per-cluster LOD!)
	var basilica_gm := _bake_glb("res://assets/models/city/sun_basilica.glb")
	_hero = GraniteMeshInstance3D.new()
	_hero.granite_mesh = basilica_gm
	var hero_s := 0.16   # the kit is authored at real scale (basilica 98 m); keep the demo's ~16 m hero
	_hero.scale = Vector3.ONE * hero_s
	_hero.position = Vector3(0.0, -basilica_gm.get_aabb().position.y * hero_s, 0.0)
	_hero.pixel_error_threshold = _pixel_error
	add_child(_hero)

	# 2. 360-building dense fantasy city behind & around the basilica via GraniteClusterBatch3D (~3.6M raw tris!)
	var kits := [
		["res://assets/models/city/house_timber.glb", 0.66],
		["res://assets/models/city/house_stone.glb", 0.63],
		["res://assets/models/city/house_tall.glb", 0.82],
		["res://assets/models/city/bell_tower.glb", 0.31],
	]
	var kit_gms: Array[GraniteMesh] = []
	for k in kits:
		kit_gms.append(_bake_glb(k[0]))

	var rng := RandomNumberGenerator.new()
	rng.seed = 2026

	var lists: Array = [[], [], [], []]
	for gz in range(-1, 18):
		for gx in range(-10, 11):
			var wx := gx * 22.0 + rng.randf_range(-2.5, 2.5)
			var wz := -34.0 - gz * 22.0 + rng.randf_range(-2.5, 2.5)
			# Leave central avenue & basilica plaza open
			if abs(wx) < 26.0 and wz > -55.0:
				continue
			if abs(wx) < 9.0:
				continue
			var pick := 3 if (gx % 6 == 0 and gz % 5 == 2) else rng.randi_range(0, 2)
			var base_s: float = kits[pick][1]
			var s := base_s * rng.randf_range(0.88, 1.18)
			var wy := -kit_gms[pick].get_aabb().position.y * s
			var yaw := (rng.randi_range(0, 3) * PI * 0.5) + rng.randf_range(-0.12, 0.12)
			var xf := Transform3D(Basis(Vector3.UP, yaw).scaled(Vector3.ONE * s), Vector3(wx, wy, wz))
			lists[pick].append(xf)

	for i in range(kits.size()):
		if lists[i].is_empty():
			continue
		var batch := GraniteClusterBatch3D.new()
		batch.granite_mesh = kit_gms[i]
		batch.pixel_error_threshold = _pixel_error
		batch.max_draw_distance = 2000.0
		var typed_xf: Array[Transform3D] = []
		for t in lists[i]:
			typed_xf.append(t)
		batch.set_instances(typed_xf)
		add_child(batch)
		_batches.append(batch)

func _set_visual_modes() -> void:
	_hero.pixel_error_threshold = _pixel_error
	_hero.debug_mode = _debug_mode
	_hero.freeze_lod = _frozen
	for b in _batches:
		b.pixel_error_threshold = _pixel_error
		b.debug_cluster_colors = (_debug_mode != 0)
		b.freeze_lod = _frozen

func _input(event: InputEvent) -> void:
	if event is InputEventMouseMotion and Input.is_mouse_button_pressed(MOUSE_BUTTON_RIGHT):
		_yaw -= event.relative.x * 0.003
		_pitch = clamp(_pitch - event.relative.y * 0.003, -1.45, 1.45)
		_cam.rotation = Vector3(_pitch, _yaw, 0.0)
	elif event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_C, KEY_V:
				_debug_mode = (_debug_mode + 1) % 4
				_set_visual_modes()
			KEY_F:
				_frozen = not _frozen
				_set_visual_modes()
			KEY_EQUAL, KEY_KP_ADD:
				_pixel_error = clamp(_pixel_error * 1.4, 0.25, 16.0)
				_set_visual_modes()
			KEY_MINUS, KEY_KP_SUBTRACT:
				_pixel_error = clamp(_pixel_error / 1.4, 0.25, 16.0)
				_set_visual_modes()
			KEY_ESCAPE:
				get_tree().quit()

func _process(delta: float) -> void:
	if _shot_dir != "":
		_run_shot_tour()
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
		var spd := 65.0 if Input.is_key_pressed(KEY_SHIFT) else 22.0
		_cam.position += move.normalized() * spd * delta

	_update_hud()

func _update_hud() -> void:
	var hs: Dictionary = _hero.get_live_stats()
	var raw_tris: int = int(hs["total_triangles"])
	var act_tris: int = int(hs["active_triangles"])
	var eval_us: float = float(hs["last_eval_us"])
	var draws := 1
	var total_inst := 1
	var vis_inst := 1
	for b in _batches:
		var bs: Dictionary = b.get_live_stats()
		raw_tris += int(bs["raw_triangles"])
		act_tris += int(bs["active_triangles"])
		eval_us += float(bs["last_eval_us"])
		draws += int(bs["draw_calls"])
		total_inst += int(bs["total_instances"])
		vis_inst += int(bs["visible_instances"])
	var saved: float = (1.0 - float(act_tris) / max(float(raw_tris), 1.0)) * 100.0
	var mode_names := ["PBR SHADED", "CLUSTER COLORS", "LOD LEVEL HEATMAP", "ERROR HEATMAP"]
	_hud_label.text = (
		"GRANITE v1.0 — Virtualized Cluster LOD (Godot 4.7.2)\n" +
		"FPS: %d  |  Instances: %d/%d visible  |  Draw Calls: %d\n" +
		"Raw Tris: %.2fM  ->  Active Tris: %d  (%.1f%% saved!)\n" +
		"Hero Basilica: %d clusters (%d / %d tris)  |  Eval: %.0f us  |  Slack Skips: %d\n" +
		"Mode: %s  |  LOD: %s  |  Pixel Error: %.2f px   [C/V] View  [F] Freeze  [+/-] Error"
	) % [
		Engine.get_frames_per_second(), vis_inst, total_inst, draws,
		float(raw_tris) / 1_000_000.0, act_tris, saved,
		hs["active_clusters"], hs["active_triangles"], hs["total_triangles"], eval_us, int(hs.get("slack_skips", 0)),
		mode_names[_debug_mode],
		"FROZEN" if _frozen else "LIVE",
		_pixel_error
	]

func _run_shot_tour() -> void:
	if _shot_wait > 0:
		_shot_wait -= 1
		return
	var save_shot := func(fname: String) -> void:
		var img := get_viewport().get_texture().get_image()
		var p := ProjectSettings.globalize_path(_shot_dir.path_join(fname))
		img.save_png(p)
		print("[GRANITE SHOT] %s (%s)" % [fname, _hud_label.text.replace("\n", " | ")])

	match _shot_stage:
		1:
			_cam.position = Vector3(18.0, 13.0, 28.0)
			_cam.look_at(Vector3(0.0, 10.0, 0.0), Vector3.UP)
			_debug_mode = 0
			_set_visual_modes()
			_shot_stage = 2
			_shot_wait = 65
		2:
			save_shot.call("01_basilica_pbr.png")
			_debug_mode = 1
			_set_visual_modes()
			_shot_stage = 3
			_shot_wait = 10
		3:
			save_shot.call("02_basilica_clusters.png")
			_debug_mode = 2
			_set_visual_modes()
			_shot_stage = 4
			_shot_wait = 10
		4:
			save_shot.call("02b_basilica_lod_heatmap.png")
			_debug_mode = 3
			_set_visual_modes()
			_shot_stage = 5
			_shot_wait = 10
		5:
			save_shot.call("02c_basilica_error_heatmap.png")
			_cam.position = Vector3(0.0, 62.0, 68.0)
			_cam.look_at(Vector3(0.0, 12.0, -140.0), Vector3.UP)
			_debug_mode = 0
			_set_visual_modes()
			_shot_stage = 6
			_shot_wait = 65
		6:
			save_shot.call("03_city_field_pbr.png")
			_debug_mode = 1
			_set_visual_modes()
			_shot_stage = 7
			_shot_wait = 10
		7:
			save_shot.call("04_city_field_clusters.png")
			get_tree().quit(0)
