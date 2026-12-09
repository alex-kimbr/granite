@tool
extends EditorScenePostImportPlugin

# One-click Granite Virtualized LOD in Godot's 3D Scene Import Dock (.glb / .gltf / .fbx / .blend).
# Check "Granite > Enable Virtualized LOD" on any imported 3D model and hit Reimport:
# Granite bakes a meshopt-compressed Cluster DAG, validates it, and replaces static MeshInstance3D
# geometry with a live GraniteMeshInstance3D while preserving colliders, sockets, and skinned meshes.


func _get_import_options(path: String) -> void:
	# Attach Granite options for Project Import Defaults (path == "") and 3D scene files (.glb/.gltf/.fbx/.blend/.dae/.escn).
	# Sub-nodes/materials/animations use _get_internal_import_options, not _get_import_options.
	if path != "" and not path.get_extension().to_lower() in ["glb", "gltf", "fbx", "blend", "dae", "escn", "obj"]:
		return
	add_import_option_advanced(
		TYPE_BOOL,
		"granite/enable_virtualized_lod",
		false
	)
	add_import_option_advanced(
		TYPE_INT,
		"granite/max_cluster_triangles",
		int(ProjectSettings.get_setting("granite/baking/max_cluster_triangles", 128)),
		PROPERTY_HINT_RANGE,
		"32,256,8"
	)
	add_import_option_advanced(
		TYPE_FLOAT,
		"granite/pixel_error_threshold",
		float(ProjectSettings.get_setting("granite/rendering/default_pixel_error", 1.5)),
		PROPERTY_HINT_RANGE,
		"0.25,16.0,0.05"
	)
	add_import_option_advanced(
		TYPE_STRING,
		"granite/sidecar_output_path",
		"",
		PROPERTY_HINT_SAVE_FILE,
		"*.granite"
	)
	add_import_option_advanced(
		TYPE_BOOL,
		"granite/compress_meshopt",
		bool(ProjectSettings.get_setting("granite/baking/compress_meshopt", true))
	)


func _post_process(scene: Node) -> void:
	if not bool(get_option_value("granite/enable_virtualized_lod")):
		return

	var max_tris := int(get_option_value("granite/max_cluster_triangles"))
	var px_err := float(get_option_value("granite/pixel_error_threshold"))
	var sidecar_path := str(get_option_value("granite/sidecar_output_path")).strip_edges()
	var compress := bool(get_option_value("granite/compress_meshopt"))

	var t0 := Time.get_ticks_usec()
	var gm: GraniteMesh = GraniteBaker.bake_scene_node(scene, max_tris, 0.5, 0.5, true)
	var dt_ms := (Time.get_ticks_usec() - t0) / 1000.0
	if gm == null:
		push_warning("[GraniteImport] Could not bake GraniteMesh from imported scene '%s'." % scene.name)
		return

	var rep: Dictionary = gm.validate_dag()
	if not bool(rep.get("valid", false)):
		push_warning("[GraniteImport] DAG validation failed for '%s': %s" % [scene.name, str(rep.get("errors", []))])

	if sidecar_path != "":
		var err := gm.save_granite_file(sidecar_path, compress)
		if err != OK:
			push_warning("[GraniteImport] Failed saving %s (err=%d)" % [sidecar_path, err])

	# Strip static MeshInstance3D visuals while preserving colliders, sockets, hierarchy, and skinned meshes
	_strip_static_meshes(scene, scene)

	var inst := GraniteMeshInstance3D.new()
	inst.name = "GraniteMeshInstance3D"
	inst.pixel_error_threshold = px_err
	inst.granite_mesh = gm
	scene.add_child(inst)
	inst.owner = scene

	var st: Dictionary = gm.get_stats()
	print("[GraniteImport] Baked '%s': %d tris -> %d clusters (%d levels) in %.1f ms" % [
		scene.name,
		int(st["original_triangles"]),
		int(st["cluster_count"]),
		int(st["lod_levels"]),
		dt_ms,
	])


func _is_static_mesh_instance(mi: MeshInstance3D) -> bool:
	if mi.mesh == null or mi.skin != null:
		return false
	if mi.get_blend_shape_count() > 0:
		return false
	if mi.mesh is ArrayMesh:
		var am := mi.mesh as ArrayMesh
		var has_tris := false
		for s in range(am.get_surface_count()):
			if am.surface_get_primitive_type(s) == Mesh.PRIMITIVE_TRIANGLES:
				has_tris = true
				break
		if not has_tris:
			return false
	return true


func _strip_static_meshes(node: Node, root_owner: Node) -> void:
	# Handle root-is-MeshInstance3D cleanly without duplicating geometry
	if node == root_owner and node is MeshInstance3D:
		var root_mi := node as MeshInstance3D
		if _is_static_mesh_instance(root_mi):
			root_mi.mesh = null

	var children := node.get_children()
	for child in children:
		if child is MeshInstance3D and _is_static_mesh_instance(child as MeshInstance3D):
			var mi := child as MeshInstance3D
			# Recurse into children first so nested static meshes are also stripped
			_strip_static_meshes(mi, root_owner)
			var idx := mi.get_index()
			var orig_name := mi.name
			var orig_xf := mi.transform
			var grand_children := mi.get_children()
			for grand in grand_children:
				mi.remove_child(grand)
			# Remove and free mi BEFORE adding holder so holder keeps the exact original name & NodePath
			node.remove_child(mi)
			mi.free()
			if not grand_children.is_empty():
				var holder := Node3D.new()
				holder.name = orig_name
				holder.transform = orig_xf
				node.add_child(holder)
				node.move_child(holder, idx)
				holder.owner = root_owner
				for grand in grand_children:
					holder.add_child(grand)
					_set_owner_recursive(grand, root_owner)
		else:
			_strip_static_meshes(child, root_owner)


func _set_owner_recursive(node: Node, new_owner: Node) -> void:
	node.owner = new_owner
	for ch in node.get_children():
		_set_owner_recursive(ch, new_owner)
