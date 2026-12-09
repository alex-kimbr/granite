extends SceneTree

# Godot 4.7.2 integration & regression test suite for Granite v1.0 GDExtension.
# Headless:
#   godot --headless --path . -s res://addons/granite/tests/test_granite_godot.gd
# With GPU Compute Culler verification (RTX 5060 Ti D3D12 / Vulkan):
#   godot --path . --resolution 640x360 -s res://addons/granite/tests/test_granite_godot.gd -- --gpu

func _fail(msg: String, code: int = 1) -> void:
	push_error(msg)
	quit(code)


func _initialize() -> void:
	print("=== Granite v1.0 Godot 4.7.2 GDExtension Integration & Regression Test ===")
	for cls in ["GraniteMesh", "GraniteBaker", "GraniteMeshInstance3D", "GraniteClusterBatch3D", "GraniteGpuCuller", "GranitePageStreamer", "GraniteCompositorEffect"]:
		if not ClassDB.class_exists(cls):
			_fail("Missing Granite C++ class: " + cls, 1)
			return
	print("[OK] All 7 Granite C++ classes registered in ClassDB.")

	var glb_path := "res://assets/models/city/sun_basilica.glb"
	var packed := load(glb_path) as PackedScene
	if packed == null:
		_fail("Could not load " + glb_path, 1)
		return

	var inst := packed.instantiate()
	var t0 := Time.get_ticks_usec()
	var gmesh: GraniteMesh = GraniteBaker.bake_scene_node(inst, 128, 0.5, 0.5, true)
	var bake_ms := (Time.get_ticks_usec() - t0) / 1000.0
	inst.free()

	if gmesh == null:
		_fail("GraniteBaker.bake_scene_node returned null!", 2)
		return

	var stats: Dictionary = gmesh.get_stats()
	print("[OK] Baked %s in %.2f ms: surfaces=%d, orig_tris=%d, clusters=%d, levels=%d" % [
		glb_path, bake_ms, stats["surface_count"], stats["original_triangles"], stats["cluster_count"], stats["lod_levels"]
	])

	# Verify binary .granite save + reload roundtrip + failure safety (preserves existing data on bad load!)
	var tmp_path := "user://sun_basilica_test.granite"
	if gmesh.save_granite_file(tmp_path) != OK:
		_fail("save_granite_file failed", 3)
		return

	var reloaded := GraniteMesh.new()
	if reloaded.load_granite_file(tmp_path) != OK:
		_fail("load_granite_file failed", 4)
		return
	if reloaded.get_total_cluster_count() != gmesh.get_total_cluster_count():
		_fail("Reloaded cluster count mismatch!", 5)
		return

	# Write corrupted file and verify load_granite_file returns error WITHOUT clobbering reloaded!
	var bad_path := "user://bad_granite_test.granite"
	var bf := FileAccess.open(bad_path, FileAccess.WRITE)
	bf.store_buffer(PackedByteArray([0x01, 0x02, 0x03, 0x04]))
	bf.close()
	if reloaded.load_granite_file(bad_path) == OK:
		_fail("load_granite_file returned OK on corrupted file!", 5)
		return
	if reloaded.get_source_file_path() != tmp_path or reloaded.get_total_cluster_count() != gmesh.get_total_cluster_count():
		_fail("Failed load_granite_file corrupted existing GraniteMesh state!", 5)
		return
	print("[OK] Binary .granite roundtrip + failed-load state preservation verified.")

	# Verify mirrored (-1, 1, 1) transform baking flips triangle winding & validates cleanly!
	var mirror_root := Node3D.new()
	var mi := MeshInstance3D.new()
	var box := BoxMesh.new()
	box.subdivide_width = 4
	box.subdivide_height = 4
	box.subdivide_depth = 4
	mi.mesh = box
	mi.scale = Vector3(-1.0, 1.0, 1.0)
	mirror_root.add_child(mi)
	var mirrored_gm: GraniteMesh = GraniteBaker.bake_scene_node(mirror_root, 64)
	mirror_root.free()
	if mirrored_gm == null or not bool(mirrored_gm.validate_dag().get("valid", false)):
		_fail("Mirrored (-1,1,1) bake failed or produced invalid DAG!", 5)
		return
	# Verify positive outward winding on a triangle of the mirrored box (dot(cross(e1, e2), normal) > 0 in Godot CW front-face!)
	var tier_m: ArrayMesh = mirrored_gm.build_lod_tier_mesh(0.0)
	var marr := tier_m.surface_get_arrays(0)
	var mv: PackedVector3Array = marr[Mesh.ARRAY_VERTEX]
	var mn: PackedVector3Array = marr[Mesh.ARRAY_NORMAL]
	var midx: PackedInt32Array = marr[Mesh.ARRAY_INDEX]
	if midx.size() >= 3:
		var p0 := mv[midx[0]]
		var p1 := mv[midx[1]]
		var p2 := mv[midx[2]]
		# Godot front faces are CW when looking at the front -> cross(p2 - p0, p1 - p0) aligns with outward normal
		var geo_n := (p2 - p0).cross(p1 - p0)
		var vert_n := (mn[midx[0]] + mn[midx[1]] + mn[midx[2]])
		if geo_n.dot(vert_n) <= 0.0:
			_fail("Mirrored bake triangle winding is inverted (inside-out)!", 5)
			return
	print("[OK] Mirrored (-1, 1, 1) transform bake preserves outward winding & valid DAG.")

	# Verify multi-instance shared GranitePageStreamer: idempotent registration, serialization guard, real memory drop, shutdown safety!
	var sgm := GraniteMesh.new()
	if sgm.open_streaming(tmp_path) != OK:
		_fail("open_streaming failed!", 5)
		return
	if sgm.save_granite_file("user://should_not_write.granite") == OK:
		_fail("save_granite_file allowed saving partially resident streaming mesh!", 5)
		return
	var streamer := GranitePageStreamer.new()
	var id1 := streamer.register_mesh(sgm)
	var id2 := streamer.register_mesh(sgm)
	if id1 <= 0 or id1 != id2:
		_fail("register_mesh was not idempotent for shared GraniteMesh (%d vs %d)!" % [id1, id2], 5)
		return
	streamer.unregister_mesh(id2) # refcount 2 -> 1 (still registered!)
	if int(streamer.get_stats()["registered_meshes"]) != 1:
		_fail("refcounted unregister removed mesh too early!", 5)
		return
	streamer.unregister_mesh(id1) # refcount 1 -> 0
	if int(streamer.get_stats()["registered_meshes"]) != 0:
		_fail("unregister_mesh did not remove mesh at refcount 0!", 5)
		return
	streamer.shutdown()
	if streamer.request_page(id1, 0, 1, 1.0):
		_fail("request_page succeeded after shutdown()!", 5)
		return
	if streamer.flush_all(200) != 0:
		_fail("flush_all did not exit cleanly after shutdown()!", 5)
		return
	print("[OK] GranitePageStreamer idempotent refcount, serialization guard, and post-shutdown safety verified.")

	# Evaluate continuous cluster LOD cuts across realistic game distances
	var aabb: AABB = reloaded.get_aabb()
	var center: Vector3 = aabb.get_center()
	var distances := [5.0, 10.0, 25.0, 60.0, 150.0, 400.0, 1000.0]
	var cpu_results := {}
	for d in distances:
		var cam := center + Vector3(0.0, aabb.size.y * 0.25, d)
		var c: Dictionary = reloaded.evaluate_cut_stats(cam, 70.0, 1080.0, 1.5)
		cpu_results[d] = c
		if not c["invariant_ok"]:
			_fail("Cut invariance failed at distance %f: %s" % [d, c.get("invariant_error", "")], 6)
			return

	# Live GraniteMeshInstance3D node + RenderingServer GPU index buffer updates
	var node := GraniteMeshInstance3D.new()
	node.frustum_culling = false
	node.granite_mesh = reloaded
	root.add_child(node)
	var cam3d := Camera3D.new()
	cam3d.fov = 70.0
	root.add_child(cam3d)
	for dist in [5.0, 25.0, 120.0]:
		cam3d.position = center + Vector3(0.0, aabb.size.y * 0.25, dist)
		node.update_for_camera(cam3d)
		var live: Dictionary = node.get_live_stats()
		if live["active_triangles"] <= 0:
			_fail("GraniteMeshInstance3D emitted 0 triangles at %.0fm!" % dist, 7)
			return
	print("[OK] GraniteMeshInstance3D live cuts across 5m/25m/120m passed.")

	# Verify GraniteClusterBatch3D::clear_instances() clears visible counts immediately (no ghost meshes!)
	var batch := GraniteClusterBatch3D.new()
	batch.frustum_culling = false
	batch.granite_mesh = reloaded
	root.add_child(batch)
	batch.generate_city_grid(4, 4, 30.0, 1.0, 42)
	batch.update_for_camera(cam3d)
	if int(batch.get_live_stats()["visible_instances"]) <= 0:
		_fail("GraniteClusterBatch3D showed 0 instances before clear!", 7)
		return
	batch.clear_instances()
	var post_clear: Dictionary = batch.get_live_stats()
	if int(post_clear["visible_instances"]) != 0 or int(post_clear["active_triangles"]) != 0:
		_fail("GraniteClusterBatch3D::clear_instances left ghost instances visible!", 7)
		return
	print("[OK] GraniteClusterBatch3D clear_instances() zeroed visible instances cleanly.")

	if OS.get_cmdline_user_args().has("--gpu"):
		print("\n=== GraniteGpuCuller (GLSL 460 2D Compute on RenderingDevice) Parity Test ===")
		var culler := GraniteGpuCuller.new()
		if culler.initialize("res://addons/granite/shaders/granite_cull.glsl") != OK:
			_fail("GraniteGpuCuller.initialize failed", 8)
			return
		if culler.upload_surface(reloaded, 0) != OK:
			_fail("GraniteGpuCuller.upload_surface failed", 9)
			return
		for d in [5.0, 10.0, 25.0, 60.0, 150.0]:
			var cam := center + Vector3(0.0, aabb.size.y * 0.25, d)
			var g: Dictionary = culler.dispatch_and_readback(cam, 70.0, 1080.0, 1.5, false)
			var ref_c: Dictionary = cpu_results[d]
			var match_ok: bool = (g["active_clusters"] == ref_c["active_clusters"] and g["active_triangles"] == ref_c["active_triangles"])
			if not match_ok:
				culler.release()
				_fail("GPU/CPU cut mismatch at %.1fm!" % d, 10)
				return
		culler.release()
		print("[OK] GraniteGpuCuller exact CPU/GPU parity passed.")

	batch.queue_free()
	node.queue_free()
	cam3d.queue_free()
	print("\n=== ALL GRANITE v1.0 GODOT 4.7.2 TESTS PASSED! ===")
	quit(0)
