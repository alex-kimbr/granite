extends SceneTree

# Stress-tests Granite v0.2 on RTX 5060 Ti:
# 1. GraniteGpuCuller (GLSL 460 compute): 1,000 Sun Basilicas = 474,000 clusters in ONE GPU dispatch!
# 2. GraniteClusterBatch3D: 1,000 buildings (26.2M raw triangles!) -> 5 hardware-instanced MultiMesh tiers!
#
# Run: godot --path . --resolution 640x360 -s res://addons/granite/tests/test_granite_v2_gpu.gd

func _initialize() -> void:
	print("=== Granite v0.2 Multi-Instance GPU & Batch Stress Test ===")
	assert(ClassDB.class_exists("GraniteClusterBatch3D"), "GraniteClusterBatch3D missing!")

	var packed := load("res://assets/models/city/sun_basilica.glb") as PackedScene
	var inst := packed.instantiate()
	var gm: GraniteMesh = GraniteBaker.bake_scene_node(inst, 128, 0.5, 0.5, true)
	inst.free()
	var st: Dictionary = gm.get_stats()
	print("Hero asset: sun_basilica.glb (%d tris, %d clusters, %d LOD levels)" % [
		st["original_triangles"], st["cluster_count"], st["lod_levels"]
	])

	# Build a 1,000-building city grid (25 x 40 = 1,000 instances -> 26,231,000 raw triangles!)
	var transforms: Array[Transform3D] = []
	var rng := RandomNumberGenerator.new()
	rng.seed = 42
	# Normalize to ~16 m tall buildings so the 42 m city grid has realistic spacing regardless of source asset scale
	var base_s: float = 16.0 / maxf(gm.get_aabb().size.y, 0.1)
	for gz in range(40):
		for gx in range(-12, 13):
			var pos := Vector3(gx * 42.0 + rng.randf_range(-4.0, 4.0), 0.0, -25.0 - gz * 42.0 + rng.randf_range(-4.0, 4.0))
			var yaw := rng.randf() * TAU
			var scl := base_s * rng.randf_range(0.85, 1.25)
			var b := Basis(Vector3.UP, yaw).scaled(Vector3.ONE * scl)
			transforms.append(Transform3D(b, pos))

	print("Generated %d city instances (%.2f MILLION raw triangles!)" % [
		transforms.size(), float(transforms.size() * int(st["original_triangles"])) / 1_000_000.0
	])

	# 1. Test GraniteClusterBatch3D (C++ multi-instance 5-tier DAG MultiMesh)
	var batch := GraniteClusterBatch3D.new()
	batch.granite_mesh = gm
	batch.pixel_error_threshold = 2.0
	batch.max_draw_distance = 2500.0
	batch.frustum_culling = false # test full 360-degree distance binning first
	batch.set_instances(transforms)
	root.add_child(batch)

	var cam := Camera3D.new()
	cam.fov = 70.0
	cam.position = Vector3(0.0, 28.0, 20.0)
	root.add_child(cam)

	batch.update_for_camera(cam)
	var bs: Dictionary = batch.get_live_stats()
	print("\n[GraniteClusterBatch3D] 1,000 buildings (no frustum cull):")
	print("  Raw Tris    : %d (%.2fM)" % [bs["raw_triangles"], float(bs["raw_triangles"]) / 1_000_000.0])
	print("  Active Tris : %d (%.1f%% reduction!)" % [bs["active_triangles"], bs["reduction_pct"]])
	print("  Draw Calls  : %d hardware-instanced MultiMeshes" % bs["draw_calls"])
	print("  Tier counts : %s (tris/tier: %s)" % [str(bs["tier_counts"]), str(bs["tier_tris"])])
	print("  Eval time   : %.1f us" % bs["last_eval_us"])
	if int(bs["active_triangles"]) <= 0 or float(bs["reduction_pct"]) <= 75.0:
		push_error("Expected >75% reduction on 1,000-building city!")
		quit(1)
		return

	# 2. Test GraniteGpuCuller (GLSL 460 compute on RTX 5060 Ti: 474,000 clusters in ONE dispatch!)
	var culler := GraniteGpuCuller.new()
	var ierr := culler.initialize("res://addons/granite/shaders/granite_cull.glsl")
	assert(ierr == OK, "GraniteGpuCuller.initialize failed!")
	var uerr := culler.upload_surface_instances(gm, 0, transforms)
	assert(uerr == OK, "GraniteGpuCuller.upload_surface_instances failed!")

	print("\n[GraniteGpuCuller] 1,000 buildings x %d clusters = %d GPU cluster jobs in ONE dispatch:" % [
		st["cluster_count"], culler.get_total_job_count()
	])
	# Warmup + 3 timed dispatches
	var _warm: Dictionary = culler.dispatch_and_readback(cam.position, 70.0, 1080.0, 2.0, true)
	for run_idx in range(3):
		var g: Dictionary = culler.dispatch_and_readback(cam.position, 70.0, 1080.0, 2.0, true)
		var red_pct: float = (1.0 - float(g["active_triangles"]) / float(bs["raw_triangles"])) * 100.0
		print("  Run %d: jobs=%d -> active_clusters=%d, active_tris=%d (%.1f%% cut), cone_culled=%d, GPU roundtrip=%.1f us" % [
			run_idx + 1,
			g["total_jobs"],
			g["active_clusters"],
			g["active_triangles"],
			red_pct,
			g["cone_culled"],
			g["gpu_roundtrip_us"]
		])
		assert(int(g["active_clusters"]) > 0 and int(g["active_triangles"]) > 0, "GPU culler emitted 0 triangles!")

	culler.release()
	batch.queue_free()
	cam.queue_free()
	print("\n=== ALL GRANITE v0.2 STRESS TESTS PASSED! ===")
	quit(0)
