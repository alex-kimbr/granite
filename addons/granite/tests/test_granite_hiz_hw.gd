extends Node3D

# Hardware Vulkan verification of GraniteHiZProvider + GraniteClusterBatch3D Hi-Z Culling:
# Proves exact Y-axis orientation on Godot 4.7 Forward+ Vulkan using an ASYMMETRIC TOP-HALF-ONLY wall:
#   - Sphere behind top wall MUST be occluded (true)
#   - Symmetric sphere in open bottom half MUST NOT be occluded (false)
#   - Sphere in front of top wall MUST NOT be occluded (false)
#   - GraniteClusterBatch3D culls occluded behind-wall buildings while preserving 100% of shadow casters!
#
# Run: godot --path . --resolution 1280x720 res://addons/granite/tests/test_granite_hiz_hw.tscn

var _cam: Camera3D
var _hiz: CompositorEffect
var _batch: GraniteClusterBatch3D
var _frames := 0


func _ready() -> void:
	print("=== Granite v1.2 Hardware Vulkan Hi-Z Orientation & Shadow Safety Test ===")
	assert(ClassDB.class_exists("GraniteHiZProvider"), "GraniteHiZProvider not registered!")

	var env := Environment.new()
	var sky := Sky.new()
	sky.sky_material = ProceduralSkyMaterial.new()
	env.background_mode = Environment.BG_SKY
	env.sky = sky

	_hiz = ClassDB.instantiate("GraniteHiZProvider") as CompositorEffect
	assert(_hiz != null, "Failed to instantiate GraniteHiZProvider!")
	var comp := Compositor.new()
	var fx: Array[CompositorEffect] = [_hiz]
	comp.compositor_effects = fx

	var we := WorldEnvironment.new()
	we.environment = env
	we.compositor = comp
	add_child(we)

	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-40.0, 25.0, 0.0)
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 200.0
	add_child(sun)

	_cam = Camera3D.new()
	_cam.fov = 65.0
	_cam.near = 0.2
	_cam.far = 1000.0
	_cam.position = Vector3(0.0, 0.0, 0.0)
	_cam.look_at_from_position(Vector3(0.0, 0.0, 0.0), Vector3(0.0, 0.0, -50.0), Vector3.UP)
	_cam.current = true
	add_child(_cam)

	# ASYMMETRIC TOP-HALF-ONLY solid opaque wall at z = -20, y in [+1 .. +25], x in [-30 .. +30]!
	# Bottom half (y < 0) is 100% open sky!
	var wall := MeshInstance3D.new()
	var box := BoxMesh.new()
	box.size = Vector3(60.0, 24.0, 2.0)
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.55, 0.52, 0.48)
	box.material = mat
	wall.mesh = box
	wall.position = Vector3(0.0, 13.0, -20.0)
	add_child(wall)

	# Also place a GraniteClusterBatch3D with 10 cubes behind the top wall and 10 cubes in open bottom half!
	var cube := BoxMesh.new()
	cube.size = Vector3(2.0, 2.0, 2.0)
	cube.material = mat
	var gm: GraniteMesh = GraniteBaker.bake_mesh(cube, 128, 0.5, 0.5, true)

	_batch = GraniteClusterBatch3D.new()
	_batch.granite_mesh = gm
	_batch.cast_shadows = true
	_batch.shadow_distance = 160.0
	_batch.max_draw_distance = 500.0
	_batch.frustum_culling = true
	_batch.hiz_occlusion_culling = true
	var xfs: Array[Transform3D] = []
	for i in range(10):
		var x := -12.0 + float(i) * 2.6
		# Top row: strictly behind the top wall at z = -60, y = +18
		xfs.append(Transform3D(Basis.IDENTITY, Vector3(x, 18.0, -60.0)))
		# Bottom row: strictly in open bottom sky at z = -60, y = -18
		xfs.append(Transform3D(Basis.IDENTITY, Vector3(x, -18.0, -60.0)))
	add_child(_batch)
	_batch.set_instances(xfs)


func _process(_delta: float) -> void:
	_frames += 1
	if _frames < 15:
		return

	var hst: Dictionary = _hiz.call("get_hiz_stats")
	print("[HIZ HW] stats=%s" % str(hst))
	if not bool(hst.get("has_valid_pyramid", false)):
		push_error("GraniteHiZProvider did not complete async readback within 15 frames!")
		get_tree().quit(1)
		return

	var behind_top: bool = _hiz.call("is_world_sphere_occluded", Vector3(0.0, 18.0, -60.0), 2.0, 0.0)
	var open_bot: bool = _hiz.call("is_world_sphere_occluded", Vector3(0.0, -18.0, -60.0), 2.0, 0.0)
	var front_top: bool = _hiz.call("is_world_sphere_occluded", Vector3(0.0, 6.0, -12.0), 1.5, 0.0)
	var bst: Dictionary = _batch.get_live_stats()
	print("[HIZ HW] behind_top=%s (expect true) | open_bot=%s (expect false) | front_top=%s (expect false)" % [
		str(behind_top), str(open_bot), str(front_top)
	])
	print("[HIZ HW] batch: vis=%d (expect 10), hiz_culled=%d (expect 10), shadows=%d (expect 20), hiz_active=%s" % [
		int(bst["visible_instances"]), int(bst["hiz_culled_instances"]), int(bst["shadow_instances"]), str(bst["hiz_active"])
	])

	var ok := true
	if not behind_top:
		push_error("FAIL: sphere behind top wall was NOT occluded (check Vulkan Y-orientation!)")
		ok = false
	if open_bot:
		push_error("FAIL: sphere in open bottom half WAS occluded (Y-axis flipped!)")
		ok = false
	if front_top:
		push_error("FAIL: sphere in front of top wall WAS occluded (Reverse-Z comparison inverted!)")
		ok = false
	if int(bst["visible_instances"]) != 10 or int(bst["hiz_culled_instances"]) != 10:
		push_error("FAIL: expected 10 visible and 10 Hi-Z culled batch instances!")
		ok = false
	if int(bst["shadow_instances"]) < 20:
		push_error("FAIL: Hi-Z dropped shadow casters (expected 20 shadow instances, got %d)!" % int(bst["shadow_instances"]))
		ok = false

	if ok:
		print("=== ALL HARDWARE VULKAN HI-Z TESTS PASSED! ===")
		get_tree().quit(0)
	else:
		get_tree().quit(1)
