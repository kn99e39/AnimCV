#!/usr/bin/env python3
"""W160 Blender-side helper (runs ONLY inside Blender 5.1: ``blender -b --python-exit-code 1 -P w160_blender.py -- <mode> ...``).

  riginfo   import BaseRig_Skinned.fbx (stock importer, as every W159/W160 build does) and dump, in ARMATURE space
            (the space of the rest JSON, cm): every skin vertex rest position, its normalised weights per vertex group,
            every bone's rest head / tail / matrix_local, the armature object transform, the mesh topology size and
            the sha256 of the FBX.  Read-only: nothing is saved back to the asset.

Building, inspecting, exporting, re-importing and rendering Actions reuse ``w159_blender.py`` unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def riginfo(o):
    import bpy
    import numpy as np
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(o.fbx))
    arms = [x for x in bpy.data.objects if x.type == "ARMATURE"]
    meshes = [x for x in bpy.data.objects if x.type == "MESH"]
    assert len(arms) == 1 and len(meshes) == 1, (arms, meshes)
    arm, me = arms[0], meshes[0]
    Ainv = np.asarray(arm.matrix_world.inverted())
    Mw = np.asarray(me.matrix_world)
    n = len(me.data.vertices)
    co = np.empty(n * 3)
    me.data.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    world = co @ Mw[:3, :3].T + Mw[:3, 3]
    arm_space = world @ Ainv[:3, :3].T + Ainv[:3, 3]
    groups = [g.name for g in me.vertex_groups]
    W = np.zeros((n, len(groups)))
    for v in me.data.vertices:
        for g in v.groups:
            W[v.index, g.group] = g.weight
    s = W.sum(1, keepdims=True)
    Wn = np.where(s > 0, W / np.maximum(s, 1e-12), 0.0)
    bones = {b.name: {"parent": b.parent.name if b.parent else None, "head": list(b.head_local), "tail": list(b.tail_local),
                      "matrix_local": [list(r) for r in b.matrix_local]} for b in arm.data.bones}
    np.savez(o.out_npz, vertices_armature=arm_space, weights=Wn, raw_weight_sum=s[:, 0])
    Path(o.report).write_text(json.dumps({
        "schema": "animcv_w160_riginfo_v1", "blender": bpy.app.version_string,
        "fbx_sha256": hashlib.sha256(Path(o.fbx).read_bytes()).hexdigest(), "armature": arm.name, "mesh": me.name,
        "armature_matrix_world": [list(r) for r in arm.matrix_world], "mesh_matrix_world": [list(r) for r in me.matrix_world],
        "mesh_parent": me.parent.name if me.parent else None,
        "modifiers": [[m.type, getattr(m, "object", None).name if getattr(m, "object", None) else None] for m in me.modifiers],
        "vertices": n, "edges": len(me.data.edges), "polygons": len(me.data.polygons), "vertex_groups": groups,
        "vertices_without_weight": int((s[:, 0] <= 0).sum()), "bones": bones}))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("riginfo",))
    for k in ("fbx", "out_npz", "report"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k)
    o = ap.parse_args(argv)
    {"riginfo": riginfo}[o.mode](o)


if __name__ == "__main__":
    main()
