@tool
extends EditorExportPlugin

# Automatically bundles all .granite binary Cluster-DAG files into exported builds
# (respecting .gdignore folders so temp/backup folders are never shipped).


func _get_name() -> String:
	return "GraniteExportPlugin"


func _export_begin(features: PackedStringArray, is_debug: bool, path: String, flags: int) -> void:
	var files: PackedStringArray = []
	_collect_granite_files("res://", files)
	for gpath in files:
		var f := FileAccess.open(gpath, FileAccess.READ)
		if f == null:
			continue
		var data := f.get_buffer(f.get_length())
		f.close()
		add_file(gpath, data, false)
	if not files.is_empty():
		print("[GraniteExport] Bundled %d .granite Cluster-DAG asset(s)." % files.size())


func _collect_granite_files(dir_path: String, out: PackedStringArray) -> void:
	var d := DirAccess.open(dir_path)
	if d == null:
		return
	d.list_dir_begin()
	var item := d.get_next()
	while item != "":
		if item.begins_with(".") or item == "thirdparty":
			item = d.get_next()
			continue
		var full := dir_path.path_join(item)
		if d.current_is_dir():
			if not FileAccess.file_exists(full.path_join(".gdignore")):
				_collect_granite_files(full, out)
		elif item.ends_with(".granite"):
			out.append(full)
		item = d.get_next()
	d.list_dir_end()
