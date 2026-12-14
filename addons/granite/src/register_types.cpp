#include "register_types.h"

#include "granite_baker.h"
#include "granite_batch.h"
#include "granite_compositor.h"
#include "granite_gpu_culler.h"
#include "granite_hiz_culler.h"
#include "granite_hiz_provider.h"
#include "granite_instance.h"
#include "granite_mesh.h"
#include "granite_streamer.h"

#include <gdextension_interface.h>
#include <godot_cpp/core/defs.hpp>
#include <godot_cpp/godot.hpp>

namespace godot {

void initialize_granite_module(ModuleInitializationLevel p_level) {
    if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
        return;
    }
    GDREGISTER_CLASS(GraniteMesh);
    GDREGISTER_CLASS(GraniteBaker);
    GDREGISTER_CLASS(GraniteMeshInstance3D);
    GDREGISTER_CLASS(GraniteClusterBatch3D);
    GDREGISTER_CLASS(GraniteGpuCuller);
    GDREGISTER_CLASS(GranitePageStreamer);
    GDREGISTER_CLASS(GraniteCompositorEffect);
    GDREGISTER_CLASS(GraniteHiZProvider);
    GDREGISTER_CLASS(GraniteHiZCuller3D);
}

void uninitialize_granite_module(ModuleInitializationLevel p_level) {
    if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
        return;
    }
    GranitePageStreamer::shutdown_all_active();
    GraniteCompositorEffect::clear_pending_rd_frees_on_shutdown();
    GraniteHiZProvider::clear_pending_rd_frees_on_shutdown();
}

} // namespace godot

extern "C" {

GDExtensionBool GDE_EXPORT granite_library_init(
    GDExtensionInterfaceGetProcAddress p_get_proc_address,
    const GDExtensionClassLibraryPtr p_library,
    GDExtensionInitialization* r_initialization
) {
    godot::GDExtensionBinding::InitObject init_obj(p_get_proc_address, p_library, r_initialization);
    init_obj.register_initializer(godot::initialize_granite_module);
    init_obj.register_terminator(godot::uninitialize_granite_module);
    init_obj.set_minimum_library_initialization_level(godot::MODULE_INITIALIZATION_LEVEL_SCENE);
    return init_obj.init();
}

} // extern "C"
