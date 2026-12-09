@tool
extends EditorPlugin

const ImportPluginScript = preload("res://addons/granite/editor/granite_import_plugin.gd")
const ExportPluginScript = preload("res://addons/granite/editor/granite_export_plugin.gd")

const MENU_VALIDATE := "Granite: Validate All .granite DAGs"

var _import_plugin: EditorScenePostImportPlugin
var _export_plugin: EditorExportPlugin


func _enter_tree() -> void:
	_register_project_settings()

	_import_plugin = ImportPluginScript.new()
	add_scene_post_import_plugin(_import_plugin)

	_export_plugin = ExportPluginScript.new()
	add_export_plugin(_export_plugin)

	add_tool_menu_item(MENU_VALIDATE, Callable(self, "_on_validate_all_dags"))


func _exit_tree() -> void:
	remove_tool_menu_item(MENU_VALIDATE)

	if _import_plugin != null:
		remove_scene_post_import_plugin(_import_plugin)
		_import_plugin = null

	if _export_plugin != null:
		remove_export_plugin(_export_plugin)
		_export_plugin = null


func _register_project_settings() -> void:
	_ensure_setting(
		"granite/rendering/pixel_error_scale",
		1.0,
		TYPE_FLOAT,
		PROPERTY_HINT_RANGE,
		"0.1,8.0,0.05"
	)
	_ensure_setting(
		"granite/rendering/default_pixel_error",
		1.5,
		TYPE_FLOAT,
		PROPERTY_HINT_RANGE,
		"0.25,16.0,0.05"
	)
	_ensure_setting(
		"granite/baking/max_cluster_triangles",
		128,
		TYPE_INT,
		PROPERTY_HINT_RANGE,
		"32,256,8"
	)
	_ensure_setting(
		"granite/baking/compress_meshopt",
		true,
		TYPE_BOOL,
		PROPERTY_HINT_NONE,
		""
	)


func _ensure_setting(key: String, default_value: Variant, type: int, hint: int, hint_string: String) -> void:
	if not ProjectSettings.has_setting(key):
		ProjectSettings.set_setting(key, default_value)
	ProjectSettings.set_initial_value(key, default_value)
	ProjectSettings.add_property_info({
		"name": key,
		"type": type,
		"hint": hint,
		"hint_string": hint_string,
	})


func _on_validate_all_dags() -> void:
	var files: PackedStringArray = []
	_scan_granite_files("res://", files)
	var passed := 0
	var failed := 0
	print("=== Granite DAG Validator: scanning %d .granite files ===" % files.size())
	for path in files:
		var gm := GraniteMesh.new()
		var err := gm.load_granite_file(path)
		if err != OK:
			push_error("[Granite] Failed to load %s (err=%d)" % [path, err])
			failed += 1
			continue
		var rep: Dictionary = gm.validate_dag()
		if bool(rep.get("valid", false)):
			passed += 1
			print("  [OK]   %s (%d clusters, %d levels)" % [path, int(rep["total_clusters"]), int(rep["max_levels"])])
		else:
			failed += 1
			push_error("  [FAIL] %s: %s" % [path, str(rep.get("errors", []))])
	print("=== Granite DAG Validator complete: %d passed, %d failed ===" % [passed, failed])


func _scan_granite_files(dir_path: String, out: PackedStringArray) -> void:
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
				_scan_granite_files(full, out)
		elif item.ends_with(".granite"):
			out.append(full)
		item = d.get_next()
	d.list_dir_end()
