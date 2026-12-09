extends SceneTree

# Batch-bakes all .glb assets in a folder into compact Format v3 .granite Cluster-DAG files.
# Exits with code 1 if any asset fails to load, bake, validate, or save.
# Usage:
#   godot --headless --path . -s res://addons/granite/tools/bake_granite.gd -- --src=res://assets/models/city --dst=res://assets/models/city/granite

func _initialize() -> void:
	var src_dir := "res://assets/models/city"
	var dst_dir := "res://assets/models/city/granite"
	var max_tris := int(ProjectSettings.get_setting("granite/baking/max_cluster_triangles", 128))
	var compress := bool(ProjectSettings.get_setting("granite/baking/compress_meshopt", true))

	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--src="):
			src_dir = arg.substr(6)
		elif arg.begins_with("--dst="):
			dst_dir = arg.substr(6)
		elif arg.begins_with("--max_tris="):
			max_tris = int(arg.substr(11))
		elif arg == "--uncompressed":
			compress = false

	var dir := DirAccess.open(src_dir)
	if dir == null:
		push_error("Cannot open source dir: " + src_dir)
		quit(1)
		return

	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(dst_dir))

	print("=== Granite Batch Baker: %s -> %s (max %d tris/cluster) ===" % [src_dir, dst_dir, max_tris])
	print("%-20s | %7s | %8s | %6s | %9s | %8s" % ["Asset", "Tris", "Clusters", "Levels", "Bake (ms)", "Size KB"])
	print("---------------------+---------+----------+--------+-----------+---------")

	var files: PackedStringArray = []
	dir.list_dir_begin()
	var name := dir.get_next()
	while name != "":
		if not dir.current_is_dir() and name.ends_with(".glb"):
			files.append(name)
		name = dir.get_next()
	dir.list_dir_end()
	files.sort()

	var total_tris := 0
	var total_clusters := 0
	var total_ms := 0.0
	var count := 0
	var failed := 0

	for fname in files:
		var glb_path := src_dir.path_join(fname)
		var packed := load(glb_path) as PackedScene
		if packed == null:
			push_error("Skipping unreadable scene: " + glb_path)
			failed += 1
			continue
		var inst := packed.instantiate()
		var t0 := Time.get_ticks_usec()
		var gm: GraniteMesh = GraniteBaker.bake_scene_node(inst, max_tris, 0.5, 0.5, true)
		var dt_ms := (Time.get_ticks_usec() - t0) / 1000.0
		inst.free()
		if gm == null:
			push_error("Bake failed for: " + glb_path)
			failed += 1
			continue

		var out_path := dst_dir.path_join(fname.get_basename() + ".granite")
		var rep: Dictionary = gm.validate_dag()
		if not bool(rep.get("valid", false)):
			push_error("DAG validation failed for %s: %s" % [fname, str(rep.get("errors", []))])
			failed += 1
			continue
		var err := gm.save_granite_file(out_path, compress)
		if err != OK:
			push_error("Failed saving %s (err=%d)" % [out_path, err])
			failed += 1
			continue

		var f := FileAccess.open(out_path, FileAccess.READ)
		var kb := float(f.get_length()) / 1024.0 if f != null else 0.0
		if f != null:
			f.close()

		var st: Dictionary = gm.get_stats()
		total_tris += int(st["original_triangles"])
		total_clusters += int(st["cluster_count"])
		total_ms += dt_ms
		count += 1

		print("%-20s | %7d | %8d | %6d | %9.2f | %7.1f" % [
			fname.get_basename(),
			st["original_triangles"],
			st["cluster_count"],
			st["lod_levels"],
			dt_ms,
			kb
		])

	print("---------------------+---------+----------+--------+-----------+---------")
	print("Baked %d assets (%d failed): %d raw tris -> %d clusters in %.1f ms total." % [count, failed, total_tris, total_clusters, total_ms])
	quit(1 if failed > 0 else 0)
