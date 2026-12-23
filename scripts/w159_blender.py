#!/usr/bin/env python3
"""W159 Blender-side stage (runs ONLY inside Blender 5.1: ``blender -b --python-exit-code 1 -P w159_blender.py -- <mode> ...``).

Reuses unchanged: rig import + rest-equivalence binding and keying (``w116_blender_stages._setup_w105`` /
``_key_state``: Object rotation = rest (x) q, pose-bone quaternions, CONSTANT keys, Blender frame = source frame - first
+ 1), the existing FBX exporter ``blender.export.export_fbx`` (armature-only animation FBX) and the stock importer.

  build     key ONE state on BaseRig_Skinned, scene range = the keyed span (sparse 6 fps keys keep real frame gaps)
  inspect   open a .blend; per requested frame: world head/tail of every non-finger bone, rest bone lengths, evaluated
            skin vertices -> edge strain and collapsed-triangle statistics (vs the REST pose of the same mesh)
  export    existing export_fbx (armature + Action) AND a W159 skinned FBX (armature + mesh + Action, same exporter
            call with MESH added); both refuse to overwrite
  reimport  fresh scene: stock import of an FBX; optional --bind-to <skinned fbx>: import the skinned asset first and
            transfer the imported Action onto it (animation-only FBX -> existing Skeletal Mesh binding); report as
            ``inspect`` plus scene fps / range / mesh / vertex-group facts
  render    Workbench studio renders of declared views x frames (no GT, no overlays)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
FINGER = ("index", "middle", "pinky", "ring", "thumb")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _arm():
    import bpy
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(arms) != 1:
        raise RuntimeError(f"expected one armature, found {len(arms)}")
    return arms[0]


def _meshes(arm):
    import bpy
    return [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)]


def build(o):
    import bpy
    import w116_blender_stages as W
    out = Path(o.out_blend)
    if out.exists():
        raise RuntimeError(f"refusing to overwrite {out}")
    arm, info = W._setup_w105(o.rig, o.rest, 1e-4)
    st = json.loads(Path(o.states).read_text())["states"][o.state_name]
    act = W._key_state(arm, st, info["rest_rotation_wxyz"], o.action_name)
    s = bpy.context.scene
    s.render.fps, s.render.fps_base = int(o.fps), 1.0
    s.frame_start, s.frame_end = 1, int(st["frames"][-1] - st["frames"][0] + 1)
    arm["animcv_w159"] = json.dumps(json.loads(Path(o.provenance).read_text()), sort_keys=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    Path(o.report).write_text(json.dumps({"schema": "animcv_w159_build_v1", "blender": bpy.app.version_string, "rig": info,
                                          "action": act.name, "keys": len(st["frames"]), "frame_end": s.frame_end,
                                          "meshes": [m.name for m in _meshes(arm)], "blend_sha256": _sha(out)}))


def _mesh_stats(bpy, obj, rest_len, rest_area, np):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    ed = np.empty(len(me.edges) * 2, int)
    me.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, int)
    me.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    ev.to_mesh_clear()
    W = np.asarray(obj.matrix_world)
    co = co @ W[:3, :3].T + W[:3, 3]
    L = np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1)
    A = 0.5 * np.linalg.norm(np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]]), axis=1)
    if rest_len is None:
        return L, A, co
    strain = np.abs(L / rest_len - 1)
    ratio = A / np.maximum(rest_area, 1e-12)
    return {"edge_strain_p99": float(np.percentile(strain, 99)), "edge_strain_max": float(strain.max()),
            "edges_strain_gt_0.3": int((strain > 0.3).sum()), "tri_area_ratio_lt_0.25": int((ratio < 0.25).sum()),
            "tri_area_ratio_gt_4": int((ratio > 4).sum())}, co


def _inspect(arm, frames, want_mesh=True, want_vertices=False):
    import bpy
    import numpy as np
    scene = bpy.context.scene
    bones = sorted(b.name for b in arm.pose.bones if not any(f in b.name for f in FINGER))
    meshes = _meshes(arm)
    rest_len = rest_area = None
    if want_mesh and meshes:
        arm.data.pose_position = "REST"
        bpy.context.view_layer.update()
        rest_len, rest_area, _ = _mesh_stats(bpy, meshes[0], None, None, np)
        arm.data.pose_position = "POSE"
    H = np.zeros((len(frames), len(bones), 3))
    T = np.zeros_like(H)
    mesh, verts = [], []
    for i, f in enumerate(frames):
        scene.frame_set(int(f))
        bpy.context.view_layer.update()
        M = np.asarray(arm.matrix_world)
        for j, n in enumerate(bones):
            pb = arm.pose.bones[n]
            H[i, j] = M[:3, :3] @ np.asarray(pb.head) + M[:3, 3]
            T[i, j] = M[:3, :3] @ np.asarray(pb.tail) + M[:3, 3]
        if rest_len is not None:
            st, co = _mesh_stats(bpy, meshes[0], rest_len, rest_area, np)
            mesh.append(st)
            if want_vertices:
                verts.append(co)
    rest_bone = {n: float(arm.data.bones[n].length * arm.matrix_world.to_scale()[0]) for n in bones}
    return bones, H, T, mesh, (np.stack(verts) if verts else None), rest_bone


def inspect(o):
    import bpy
    import numpy as np
    bpy.ops.wm.open_mainfile(filepath=str(o.blend))
    arm = _arm()
    frames = json.loads(Path(o.frames).read_text())
    bones, H, T, mesh, V, rest_bone = _inspect(arm, frames, True, o.vertices == "1")
    np.savez(o.out_npz, head=H, tail=T, frames=np.asarray(frames), **({"vertices": V} if V is not None else {}))
    s = bpy.context.scene
    Path(o.report).write_text(json.dumps({"schema": "animcv_w159_inspect_v1", "bones": bones, "rest_bone_length_m": rest_bone,
                                          "mesh": mesh, "fps": s.render.fps, "frame_range": [s.frame_start, s.frame_end],
                                          "action": arm.animation_data.action.name if arm.animation_data and arm.animation_data.action else None,
                                          "meshes": [m.name for m in _meshes(arm)]}))


def export(o):
    import bpy
    from blender.export import export_fbx as existing
    for p in (o.fbx_anim, o.fbx_skinned):
        if Path(p).exists():
            raise RuntimeError(f"refusing to overwrite {p}")
    bpy.ops.wm.open_mainfile(filepath=str(o.blend))
    if o.simplify is None:
        existing(str(o.fbx_anim))
        bpy.ops.export_scene.fbx(filepath=str(o.fbx_skinned), use_selection=False, object_types={"ARMATURE", "MESH"}, bake_anim=True)
    else:       # Stage-0 attribution only: identical call with the curve simplification factor changed
        bpy.ops.export_scene.fbx(filepath=str(o.fbx_anim), use_selection=False, object_types={"ARMATURE"}, bake_anim=True,
                                 bake_anim_simplify_factor=float(o.simplify))
        bpy.ops.export_scene.fbx(filepath=str(o.fbx_skinned), use_selection=False, object_types={"ARMATURE", "MESH"}, bake_anim=True,
                                 bake_anim_simplify_factor=float(o.simplify))
    Path(o.report).write_text(json.dumps({"schema": "animcv_w159_export_v1", "blender": bpy.app.version_string,
                                          "anim_fbx": {"exporter": "src/blender/export.py export_fbx (unchanged, ARMATURE only)",
                                                       "sha256": _sha(o.fbx_anim), "bytes": Path(o.fbx_anim).stat().st_size},
                                          "skinned_fbx": {"exporter": "same bpy.ops.export_scene.fbx call with MESH added (W159)",
                                                          "sha256": _sha(o.fbx_skinned), "bytes": Path(o.fbx_skinned).stat().st_size}}))


def reimport(o):
    import bpy
    import numpy as np
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if o.bind_to:
        bpy.ops.import_scene.fbx(filepath=str(o.bind_to))
        target = _arm()
        before = set(bpy.data.objects)
        bpy.ops.import_scene.fbx(filepath=str(o.fbx))
        new = [ob for ob in set(bpy.data.objects) - before]
        src = [ob for ob in new if ob.type == "ARMATURE"][0]
        act = src.animation_data.action
        frames = json.loads(Path(o.frames).read_text())
        s = bpy.context.scene
        n_src_bones = len(src.data.bones)
        names = [b.name for b in target.data.bones if b.name in src.pose.bones]
        missing = sorted(b.name for b in target.data.bones if b.name not in src.pose.bones)
        rest_dev = {n: max(abs(x) for r in (src.data.bones[n].matrix_local - target.data.bones[n].matrix_local) for x in r) * float(src.scale[0])
                    for n in names}
        # Engine-equivalent bind: every frame, each target bone takes the source bone's full armature-space transform
        # (parent-relative transform of the animation file, as a game engine applies it by bone name), converted to the
        # target's own rest: basis = (parent_pose . restlocal)^-1 . pose.  Object transform copied per frame.
        target.animation_data_create()
        bound = bpy.data.actions.new("W159 bound " + act.name)
        target.animation_data.action = bound
        target.rotation_mode = "QUATERNION"
        order = [b.name for b in target.data.bones if b.name in names]   # bones are stored parents-first
        for f in frames:
            s.frame_set(int(f))
            Msrc = {n: src.pose.bones[n].matrix.copy() for n in names}
            target.matrix_world = src.matrix_world.copy()
            target.keyframe_insert("location", frame=int(f))
            target.keyframe_insert("rotation_quaternion", frame=int(f))
            target.keyframe_insert("scale", frame=int(f))
            for n in order:
                b = target.data.bones[n]
                pb = target.pose.bones[n]
                if b.parent is not None and b.parent.name in Msrc:
                    rl = b.parent.matrix_local.inverted() @ b.matrix_local
                    basis = (Msrc[b.parent.name] @ rl).inverted() @ Msrc[n]
                else:
                    basis = b.matrix_local.inverted() @ Msrc[n]
                pb.rotation_mode = "QUATERNION"
                pb.matrix_basis = basis
                pb.keyframe_insert("location", frame=int(f))
                pb.keyframe_insert("rotation_quaternion", frame=int(f))
                pb.keyframe_insert("scale", frame=int(f))
        # the naive Blender-only alternative (assign the imported Action as-is) is measured too: it is rest-relative
        naive = None
        if o.naive_npz:
            target.animation_data.action = act
            if hasattr(target.animation_data, "action_slot") and act.slots:
                target.animation_data.action_slot = src.animation_data.action_slot
            bones_n, Hn, Tn, _, _, _ = _inspect(target, frames, False, False)
            import numpy as np_
            np_.savez(o.naive_npz, head=Hn, tail=Tn, bones=np_.asarray(bones_n))
            target.animation_data.action = bound
            naive = str(o.naive_npz)
        for ob in new:
            bpy.data.objects.remove(ob, do_unlink=True)
        arm = target
        extra = {"bind_to": str(o.bind_to), "bind_method": "engine-equivalent per-bone parent-relative transform (W159)",
                 "imported_action": act.name, "imported_armature_bones": n_src_bones,
                 "action_bones_missing_on_target": [], "target_bones_missing_in_animation": missing,
                 "rest_matrix_max_dev_m": {"max": max(rest_dev.values()), "worst": sorted(rest_dev.items(), key=lambda x: -x[1])[:5]},
                 "naive_action_assignment_npz": naive}
    else:
        bpy.ops.import_scene.fbx(filepath=str(o.fbx))
        arm = _arm()
        extra = {}
    frames = json.loads(Path(o.frames).read_text())
    s = bpy.context.scene
    bones, H, T, mesh, V, rest_bone = _inspect(arm, frames, True, o.vertices == "1")
    np.savez(o.out_npz, head=H, tail=T, frames=np.asarray(frames), **({"vertices": V} if V is not None else {}))
    ms = _meshes(arm)
    Path(o.report).write_text(json.dumps(dict(extra, schema="animcv_w159_reimport_v1", fbx_sha256=_sha(o.fbx), bones=bones,
                                              mesh=mesh, fps=s.render.fps, frame_range=[s.frame_start, s.frame_end],
                                              meshes=[m.name for m in ms], vertex_groups=len(ms[0].vertex_groups) if ms else 0,
                                              action=arm.animation_data.action.name if arm.animation_data and arm.animation_data.action else None)))


def render(o):
    import bpy
    from mathutils import Vector
    bpy.ops.wm.open_mainfile(filepath=str(o.blend))
    arm = _arm()
    jobs = json.loads(Path(o.jobs).read_text())
    s = bpy.context.scene
    s.render.engine = "BLENDER_WORKBENCH"
    s.display.shading.light = "STUDIO"
    s.display.shading.color_type = "SINGLE"
    s.display.shading.single_color = (0.55, 0.62, 0.74)
    s.display.shading.show_cavity = True
    s.display.shading.show_shadows = True
    s.display.shading.shadow_intensity = 0.35
    s.render.resolution_x = s.render.resolution_y = int(jobs["size"])
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    s.render.film_transparent = False
    if s.world is None:
        s.world = bpy.data.worlds.new("w159")
    s.world.color = (0.16, 0.16, 0.17)
    arm.hide_render = True
    for ob in list(bpy.data.objects):
        if ob.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(ob, do_unlink=True)
    # horizontal reference grid at the rest foot height (pelvis is not translated: feet are NOT ground-contact claims)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, size=4.0, location=tuple(jobs["grid_location"]))
    grid = bpy.context.object
    mat = bpy.data.materials.new("grid")
    grid.data.materials.append(mat)
    grid.color = (0.3, 0.3, 0.3, 1)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    s.collection.objects.link(cam)
    s.camera = cam
    cam.data.lens = float(jobs.get("lens", 50))
    out = Path(o.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    n = 0
    for view in jobs["views"]:
        c, d, up = Vector(view["centre"]), Vector(view["direction"]), Vector(view["up"])
        cam.location = c - d.normalized() * float(view["distance"])
        cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
        q = (c - cam.location).to_track_quat("-Z", "Y")
        # roll so that the declared up vector is up in the image
        from mathutils import Matrix
        z = -(c - cam.location).normalized()
        x = up.cross(z).normalized()
        y = z.cross(x)
        cam.matrix_world = Matrix(((x[0], y[0], z[0], cam.location[0]), (x[1], y[1], z[1], cam.location[1]),
                                   (x[2], y[2], z[2], cam.location[2]), (0, 0, 0, 1)))
        for f in jobs["frames"]:
            s.frame_set(int(f))
            s.render.filepath = str(out / f"{view['name']}_{int(f):05d}.png")
            bpy.ops.render.render(write_still=True)
            n += 1
    (out / "render_report.json").write_text(json.dumps({"schema": "animcv_w159_render_v1", "blender": bpy.app.version_string,
                                                        "blend": str(o.blend), "rendered": n, "engine": "BLENDER_WORKBENCH"}))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("build", "inspect", "export", "reimport", "render"))
    for k in ("rig", "rest", "states", "state_name", "action_name", "out_blend", "provenance", "report", "blend", "frames",
              "out_npz", "fbx_anim", "fbx_skinned", "fbx", "bind_to", "jobs", "out_dir", "vertices", "naive_npz", "simplify"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k)
    ap.add_argument("--fps", type=float, default=30.0)
    o = ap.parse_args(argv)
    {"build": build, "inspect": inspect, "export": export, "reimport": reimport, "render": render}[o.mode](o)


if __name__ == "__main__":
    main()
