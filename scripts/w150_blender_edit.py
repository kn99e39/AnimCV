"""W150 Phase 7 editability check (runs INSIDE Blender on a disposable copy; never on an original Action file).

    blender -b --python-exit-code 1 -P scripts/w150_blender_edit.py -- --blend <disposable copy> --report <json>
            --bone lowerarm_l --frame 100 --degrees 20

1. snapshot: Action F-curve digest (data path, index, key co, interpolation) + world head/tail of every bone, all frames
2. edit:     rotate the pose bone at one frame with standard keyframe_insert (supported Blender functionality)
3. verify:   digest changed; FK changed at the edited frame only (CONSTANT keys); key count / interpolation census
4. undo:     try bpy.ops.ed.undo() (recorded; background mode may not provide an undo context)
5. restore:  write the recorded original key values back into the same F-curve keys; digest and FK must equal the snapshot
6. save the restored disposable copy (save_as to a new path)
"""

import hashlib
import json
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector


def args():
    argv = sys.argv[sys.argv.index("--") + 1:]
    d = {}
    for k, v in zip(argv[::2], argv[1::2]):
        d[k.lstrip("-").replace("-", "_")] = v
    return d


def armature():
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    assert len(arms) == 1
    return arms[0]


def fcurves(act):
    try:
        return list(act.fcurves)
    except AttributeError:  # Blender 5 layered actions
        out = []
        for layer in act.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    out.extend(bag.fcurves)
        return out


def digest(act):
    h = hashlib.sha256()
    census = {}
    for fc in sorted(fcurves(act), key=lambda f: (f.data_path, f.array_index)):
        h.update(f"{fc.data_path}[{fc.array_index}]".encode())
        for kp in fc.keyframe_points:
            h.update(f"{kp.co[0]:.6f}:{kp.co[1]:.9f}:{kp.interpolation};".encode())
            census[kp.interpolation] = census.get(kp.interpolation, 0) + 1
    return h.hexdigest(), census, sum(len(fc.keyframe_points) for fc in fcurves(act))


def fk(arm, frames):
    out = {}
    for f in frames:
        bpy.context.scene.frame_set(f)
        bpy.context.view_layer.update()
        mw = arm.matrix_world
        out[f] = {b.name: [list(mw @ b.head), list(mw @ b.tail)] for b in arm.pose.bones}
    return out


def max_diff(a, b):
    return max(float((Vector(a[f][n][i]) - Vector(b[f][n][i])).length) for f in a for n in a[f] for i in (0, 1))


def main():
    o = args()
    bpy.ops.wm.open_mainfile(filepath=o["blend"])
    arm = armature()
    act = arm.animation_data.action
    s = bpy.context.scene
    frames = list(range(s.frame_start, s.frame_end + 1))
    bone, F, deg = o["bone"], int(o["frame"]), float(o["degrees"])
    d0, c0, n0 = digest(act)
    fk0 = fk(arm, frames)
    path = f'pose.bones["{bone}"].rotation_quaternion'
    curves = [fc for fc in fcurves(act) if fc.data_path == path]
    original = {fc.array_index: [(kp.co[0], kp.co[1]) for kp in fc.keyframe_points] for fc in curves}
    # ---- edit
    s.frame_set(F)
    pb = arm.pose.bones[bone]
    q0 = pb.rotation_quaternion.copy()
    pb.rotation_quaternion = q0 @ Quaternion((1.0, 0.0, 0.0), __import__("math").radians(deg))
    ok_insert = pb.keyframe_insert("rotation_quaternion", frame=F)
    d1, c1, n1 = digest(act)
    fk1 = fk(arm, frames)
    changed = sorted(f for f in frames if max_diff({f: fk0[f]}, {f: fk1[f]}) > 1e-7)
    edited_bones = sorted(n for n in fk1[F] if max(float((Vector(fk1[F][n][i]) - Vector(fk0[F][n][i])).length) for i in (0, 1)) > 1e-7)
    # ---- undo attempt
    undo = {"attempted": True}
    try:
        r = bpy.ops.ed.undo()
        undo["result"] = sorted(r)
        undo["digest_after_undo_equals_original"] = digest(act)[0] == d0
    except Exception as e:  # noqa: BLE001
        undo["result"] = f"{type(e).__name__}: {e}"
    act = arm.animation_data.action
    curves = [fc for fc in fcurves(act) if fc.data_path == path]
    # ---- restore from the recorded key values
    for fc in curves:
        keys = original[fc.array_index]
        for kp, (x, y) in zip(fc.keyframe_points, keys):
            kp.co = (x, y)
            kp.handle_left = (x, y)
            kp.handle_right = (x, y)
            kp.interpolation = "CONSTANT"
        fc.update()
    d2, c2, n2 = digest(act)
    fk2 = fk(arm, frames)
    out_blend = Path(o["blend"]).with_name(Path(o["blend"]).stem + "_restored.blend")
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=True)
    rep = {"schema": "animcv_w150_editability_v1", "blender": bpy.app.version_string, "blend": o["blend"], "bone": bone, "frame": F, "degrees": deg,
           "original": {"digest": d0, "keys": n0, "interpolation": c0},
           "edited": {"keyframe_insert": bool(ok_insert), "digest": d1, "digest_changed": d1 != d0, "keys": n1, "interpolation": c1,
                      "frames_with_fk_change": changed, "bones_changed_at_edit_frame": edited_bones,
                      "max_fk_change_m": max_diff({F: fk0[F]}, {F: fk1[F]})},
           "undo": undo,
           "restored": {"digest": d2, "digest_equals_original": d2 == d0, "keys": n2, "interpolation": c2,
                        "fk_max_diff_vs_original_m": max_diff(fk0, fk2)},
           "restored_copy": str(out_blend)}
    Path(o["report"]).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("edited", "restored")}))


main()
