using System;
using System.Collections.Generic;
using Godot;

namespace Granite.Interop;

/// <summary>
/// Strongly-typed C# interop bridge to the native C++20 Granite v1.4 GDExtension (`addons/granite/`).
/// Lets Godot .NET (C#) projects bake meshes into crack-free Cluster LOD DAGs, optimize static MultiMesh
/// LODs with seam-locked attribute simplification, stream Format v3 pages asynchronously via
/// `GranitePageStreamer`, run hardware reverse-Z Hi-Z occlusion culling via `GraniteHiZProvider` +
/// `GraniteHiZCuller3D`, and spawn `GraniteMeshInstance3D`, `GraniteClusterBatch3D`, or
/// `GraniteCompositorEffect` with zero manual LOD authoring.
/// </summary>
public static class GraniteBridge
{
    public enum DebugMode
    {
        Off = 0,
        Clusters = 1,
        LodLevel = 2,
        ErrorHeatmap = 3,
    }

    public static bool IsAvailable =>
        ClassDB.ClassExists("GraniteMesh") &&
        ClassDB.ClassExists("GraniteBaker") &&
        ClassDB.ClassExists("GraniteMeshInstance3D") &&
        ClassDB.ClassExists("GraniteClusterBatch3D");

    public static Resource? BakeMesh(Mesh mesh, int maxTriangles = 128, float uvWeight = 0.5f, float normalWeight = 0.5f, bool protectUvSeams = true)
    {
        if (!IsAvailable) return null;
        var res = ClassDB.ClassCallStatic("GraniteBaker", "bake_mesh", mesh, maxTriangles, uvWeight, normalWeight, protectUvSeams);
        return res.As<Resource>();
    }

    public static Resource? BakeSceneNode(Node root, int maxTriangles = 128, float uvWeight = 0.5f, float normalWeight = 0.5f, bool protectUvSeams = true)
    {
        if (!IsAvailable) return null;
        var res = ClassDB.ClassCallStatic("GraniteBaker", "bake_scene_node", root, maxTriangles, uvWeight, normalWeight, protectUvSeams);
        return res.As<Resource>();
    }

    /// <summary>
    /// Optimizes vertex/index cache locality and generates attribute-weighted, UV/dye/piece-seam-locked
    /// meshoptimizer LODs on a Godot ArrayMesh.
    /// </summary>
    public static ArrayMesh OptimizeMeshLods(ArrayMesh mesh, bool generateLods = true, float lodErrorSafety = 2.0f)
    {
        if (!IsAvailable || mesh is null) return mesh!;
        var res = ClassDB.ClassCallStatic("GraniteBaker", "optimize_mesh_lods", mesh, generateLods, lodErrorSafety).As<ArrayMesh>();
        return res ?? mesh;
    }

    public static Resource? LoadGraniteFile(string path)
    {
        if (!IsAvailable) return null;
        var gm = ClassDB.Instantiate("GraniteMesh").As<Resource>();
        if (gm is null) return null;
        var err = (Error)gm.Call("load_granite_file", path).AsInt64();
        return err == Error.Ok ? gm : null;
    }

    public static Resource? LoadGraniteFileWithMaterials(string path, Func<string, Material?> resolveMaterial)
    {
        var gm = LoadGraniteFile(path);
        if (gm is null) return null;
        int count = gm.Call("get_surface_count").AsInt32();
        for (int s = 0; s < count; s++)
        {
            string matName = gm.Call("get_surface_material_name", s).AsString();
            if (string.IsNullOrEmpty(matName)) continue;
            var mat = resolveMaterial(matName);
            if (mat is not null) gm.Call("set_surface_material", s, mat);
        }
        return gm;
    }

    public static Resource? OpenStreaming(string path)
    {
        if (!IsAvailable) return null;
        var gm = ClassDB.Instantiate("GraniteMesh").As<Resource>();
        if (gm is null) return null;
        var err = (Error)gm.Call("open_streaming", path).AsInt64();
        return err == Error.Ok ? gm : null;
    }

    public static Godot.Collections.Dictionary ValidateDag(Resource graniteMesh)
    {
        if (!IsAvailable || graniteMesh is null) return new Godot.Collections.Dictionary();
        return graniteMesh.Call("validate_dag").AsGodotDictionary();
    }

    public static RefCounted? CreatePageStreamer(float memoryBudgetMb = 128f)
    {
        if (!ClassDB.ClassExists("GranitePageStreamer")) return null;
        var streamer = ClassDB.Instantiate("GranitePageStreamer").As<RefCounted>();
        streamer?.Set("memory_budget_mb", memoryBudgetMb);
        return streamer;
    }

    public static CompositorEffect? CreateHiZProvider()
    {
        if (!ClassDB.ClassExists("GraniteHiZProvider")) return null;
        return ClassDB.Instantiate("GraniteHiZProvider").As<CompositorEffect>();
    }

    public static Node3D? CreateHiZCuller(string name = "GraniteHiZCuller")
    {
        if (!ClassDB.ClassExists("GraniteHiZCuller3D")) return null;
        var node = ClassDB.Instantiate("GraniteHiZCuller3D").As<Node3D>();
        if (node is not null)
        {
            node.Name = name;
            node.PhysicsInterpolationMode = Node.PhysicsInterpolationModeEnum.Off;
        }
        return node;
    }

    public static CompositorEffect? CreateCompositorEffect(
        Resource graniteMesh,
        IReadOnlyList<Transform3D> transforms,
        float pixelError = 1.5f,
        bool hizOcclusion = true)
    {
        if (!ClassDB.ClassExists("GraniteCompositorEffect")) return null;
        var effect = ClassDB.Instantiate("GraniteCompositorEffect").As<CompositorEffect>();
        if (effect is null) return null;
        effect.Set("pixel_error_threshold", pixelError);
        effect.Set("hiz_occlusion_culling", hizOcclusion);
        var arr = new Godot.Collections.Array<Transform3D>();
        foreach (var xf in transforms) arr.Add(xf);
        var err = (Error)effect.Call("set_granite_scene", graniteMesh, arr).AsInt64();
        return err == Error.Ok ? effect : null;
    }

    public static Node3D? CreateHeroInstance(
        string name,
        Resource graniteMesh,
        Material? materialOverride = null,
        float pixelError = 1.5f,
        bool castShadows = true,
        float extraCullMargin = 200f,
        RefCounted? pageStreamer = null,
        bool frustumCulling = true)
    {
        if (!IsAvailable) return null;
        var node = ClassDB.Instantiate("GraniteMeshInstance3D").As<Node3D>();
        if (node is null) return null;
        node.Name = name;
        node.PhysicsInterpolationMode = Node.PhysicsInterpolationModeEnum.Off;
        if (materialOverride is not null) node.Set("material_override", materialOverride);
        node.Set("pixel_error_threshold", pixelError);
        node.Set("cast_shadows", castShadows);
        node.Set("extra_cull_margin", extraCullMargin);
        node.Set("frustum_culling", frustumCulling);
        if (pageStreamer is not null) node.Set("page_streamer", pageStreamer);
        node.Set("granite_mesh", graniteMesh);
        return node;
    }

    public static void SetDebugMode(Node3D heroInstance, DebugMode mode)
    {
        heroInstance?.Set("debug_mode", (int)mode);
    }

    public static Node3D? CreateClusterBatch(
        string name,
        Resource graniteMesh,
        IReadOnlyList<Transform3D> transforms,
        Material? materialOverride = null,
        float pixelError = 2.0f,
        float maxDrawDistance = 3200f,
        bool castShadows = true,
        float extraCullMargin = 200f,
        float shadowDistance = 160f,
        int shadowLodTier = 3,
        bool frustumCulling = true,
        uint renderLayers = 1u)
    {
        if (!IsAvailable || graniteMesh is null) return null;
        if (!graniteMesh.Call("is_fully_resident").AsBool())
        {
            GD.PushWarning($"[GraniteBridge] CreateClusterBatch('{name}') requires a fully-resident GraniteMesh (use LoadGraniteFile, not OpenStreaming).");
            return null;
        }
        var batch = ClassDB.Instantiate("GraniteClusterBatch3D").As<Node3D>();
        if (batch is null) return null;
        batch.Name = name;
        batch.PhysicsInterpolationMode = Node.PhysicsInterpolationModeEnum.Off;
        if (materialOverride is not null) batch.Set("material_override", materialOverride);
        batch.Set("pixel_error_threshold", pixelError);
        batch.Set("max_draw_distance", maxDrawDistance);
        batch.Set("shadow_distance", shadowDistance);
        batch.Set("shadow_lod_tier", shadowLodTier);
        batch.Set("cast_shadows", castShadows);
        batch.Set("extra_cull_margin", extraCullMargin);
        batch.Set("frustum_culling", frustumCulling);
        if (renderLayers != 1u) batch.Set("render_layers", renderLayers);
        batch.Set("granite_mesh", graniteMesh);

        // Bulk 12-float packed upload (zero per-Transform3D Variant boxing!)
        var packed = new float[transforms.Count * 12];
        for (int i = 0; i < transforms.Count; i++)
        {
            var xf = transforms[i];
            var b = xf.Basis;
            var o = xf.Origin;
            int off = i * 12;
            packed[off + 0] = b.Row0.X; packed[off + 1] = b.Row0.Y; packed[off + 2]  = b.Row0.Z; packed[off + 3]  = o.X;
            packed[off + 4] = b.Row1.X; packed[off + 5] = b.Row1.Y; packed[off + 6]  = b.Row1.Z; packed[off + 7]  = o.Y;
            packed[off + 8] = b.Row2.X; packed[off + 9] = b.Row2.Y; packed[off + 10] = b.Row2.Z; packed[off + 11] = o.Z;
        }
        batch.Call("set_instances_packed", packed);
        return batch;
    }
}
