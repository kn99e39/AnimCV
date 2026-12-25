"""MFB-162, the W162 motion fidelity benchmark (declaration "task4_benchmark").  CPU only, wham-env or the W162 image.

    python w162_bench.py clips  --split test|validation|train     -> W2/bench/<split>/clips.json      labels of the video items
    python w162_bench.py cands  --split test|validation|train     -> W2/bench/<split>/cands/<clip>.npz + cands.json

Clips and labels use ground truth only.  Candidates are real reconstructions (WHAM, W161) and motions edited from ground
truth; an edit is kept only if its measured displacement passes the margin of its type, so every "wrong" label is a fact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402
import w162_common as W  # noqa: E402

GT, STORE, PGT = W.W1 / "gt/3dpw", W.W1 / "store", W.W1 / "perception/gt"
BENCH = W.W2 / "bench"
MAX_CLIPS = 8
UP_W = np.array([0.0, 1.0, 0.0])                                              # 3DPW world vertical

ACTIVITY = {                                                                  # sequence metadata -> text, group
    "downtown_arguing_00": ("arguing with another person", "talk"), "downtown_bar_00": ("spending time at a bar with a friend", "talk"),
    "downtown_bus_00": ("waiting for and boarding a bus", "bus"), "downtown_cafe_00": ("sitting at a cafe table", "sit"),
    "downtown_car_00": ("getting into or out of a car", "car"), "downtown_crossStreets_00": ("crossing streets on foot", "walk"),
    "downtown_downstairs_00": ("walking down a staircase", "stairs"), "downtown_enterShop_00": ("entering a shop", "shop"),
    "downtown_rampAndStairs_00": ("walking over a ramp and stairs", "stairs"), "downtown_runForBus_00": ("running to catch a bus", "run"),
    "downtown_runForBus_01": ("running to catch a bus", "run"), "downtown_sitOnStairs_00": ("sitting down on stairs", "sit"),
    "downtown_stairs_00": ("walking on stairs", "stairs"), "downtown_upstairs_00": ("walking up a staircase", "stairs"),
    "downtown_walkBridge_01": ("walking across a bridge", "walk"), "downtown_walkUphill_00": ("walking up a sloped street", "walk"),
    "downtown_walking_00": ("walking through the city", "walk"), "downtown_warmWelcome_00": ("greeting someone with a hug", "talk"),
    "downtown_weeklyMarket_00": ("shopping at a street market", "shop"), "downtown_windowShopping_00": ("looking at shop windows", "shop"),
    "flat_guitar_01": ("playing the guitar", "guitar"), "flat_packBags_00": ("packing bags", "pack"),
    "office_phoneCall_00": ("making a phone call", "phone"), "outdoors_fencing_01": ("fencing", "fence"),
    # TRAIN / VAL sequences
    "courtyard_arguing_00": ("arguing with another person", "talk"), "courtyard_backpack_00": ("putting on or taking off a backpack", "pack"),
    "courtyard_basketball_00": ("playing with a basketball", "ball"), "courtyard_basketball_01": ("playing with a basketball", "ball"),
    "courtyard_bodyScannerMotions_00": ("performing body scanner poses", "pose"), "courtyard_box_00": ("carrying a box", "pack"),
    "courtyard_capoeira_00": ("doing capoeira", "dance"), "courtyard_captureSelfies_00": ("taking selfies", "phone"),
    "courtyard_dancing_00": ("dancing", "dance"), "courtyard_dancing_01": ("dancing", "dance"), "courtyard_drinking_00": ("drinking", "sit"),
    "courtyard_giveDirections_00": ("giving directions to someone", "talk"), "courtyard_golf_00": ("playing golf", "golf"),
    "courtyard_goodNews_00": ("celebrating good news", "talk"), "courtyard_hug_00": ("hugging someone", "talk"),
    "courtyard_jacket_00": ("putting on or taking off a jacket", "jacket"), "courtyard_jumpBench_01": ("jumping onto a bench", "jump"),
    "courtyard_laceShoe_00": ("tying shoelaces", "lace"), "courtyard_rangeOfMotions_00": ("moving every joint through its range", "pose"),
    "courtyard_rangeOfMotions_01": ("moving every joint through its range", "pose"), "courtyard_relaxOnBench_00": ("relaxing on a bench", "sit"),
    "courtyard_relaxOnBench_01": ("relaxing on a bench", "sit"), "courtyard_shakeHands_00": ("shaking hands", "talk"),
    "courtyard_warmWelcome_00": ("greeting someone with a hug", "talk"), "downtown_walkDownhill_00": ("walking down a sloped street", "walk"),
    "outdoors_climbing_00": ("climbing", "climb"), "outdoors_climbing_01": ("climbing", "climb"), "outdoors_climbing_02": ("climbing", "climb"),
    "outdoors_crosscountry_00": ("cross-country walking with poles", "walk"), "outdoors_freestyle_00": ("doing freestyle movements", "dance"),
    "outdoors_freestyle_01": ("doing freestyle movements", "dance"), "outdoors_golf_00": ("playing golf", "golf"),
    "outdoors_parcours_00": ("doing parkour", "jump"), "outdoors_parcours_01": ("doing parkour", "jump"), "outdoors_slalom_00": ("running a slalom", "run"),
    "outdoors_slalom_01": ("running a slalom", "run")}


def seqs_of(split):
    return sorted({f.stem.rsplit("__a", 1)[0] for f in (GT / split).glob("*__a*.npz")} - set(C.GT_CORRUPT))


def actors_of(split, seq):
    return sorted(int(f.stem.rsplit("__a", 1)[1]) for f in (GT / split).glob(f"{seq}__a*.npz"))


_REC = {}


def rec(split, seq, k):
    """GT record of one actor with the camera rotation (world vertical in the camera frame, world root path)."""
    key = (split, seq, k)
    if key not in _REC:
        z = dict(np.load(GT / split / f"{seq}__a{k}.npz"))
        s = C.load_3dpw(split, seq)
        cam = np.asarray(s["cam_poses"], float)
        z["cam_R"] = cam[:, :3, :3]
        z["up"] = W.unit(z["cam_R"] @ UP_W)
        body = C.Body(str(z["gender"]))
        z["Jrest"] = body.rest(z["betas"])[1]
        z["root"] = z["Jrest"][0] + z["trans_c"]                               # pelvis in the camera frame
        z["root_w"] = np.asarray(s["trans"][k], float) + z["Jrest"][0]
        p = np.load(PGT / split / f"{seq}__a{k}.npz")
        z["box_mesh"], z["uv"], z["wh"] = p["box_mesh"], p["joints_uv"], p["image_wh"]
        X, G9 = W.fk_camera(z["R"].astype(float), z["Jrest"], z["root"])
        z["X"], z["G9"] = X, G9[:, 9]
        _REC[key] = z
    return _REC[key]


def store(split, seq, k):
    return np.load(STORE / split / f"{seq}__a{k}.npz")


def h01(*a):
    return int(hashlib.sha256("|".join(map(str, a)).encode()).hexdigest()[:8], 16)


# --------------------------------------------------------------------------------------------- clips --------------
def speed_h(z):
    p = z["root_w"] - (z["root_w"] @ UP_W)[:, None] * UP_W
    v = np.linalg.norm(np.gradient(W.smooth(p, 15), axis=0), axis=1) * W.FPS
    return v


def clip_starts(valid):
    T = len(valid)
    st = [s for s in range(0, T - W.CLIP + 1, W.CLIP) if valid[s:s + W.CLIP].mean() >= 0.8 and valid[s + W.CLIP - 1]]
    if len(st) > MAX_CLIPS:
        st = [st[i] for i in np.unique(np.linspace(0, len(st) - 1, MAX_CLIPS).round().astype(int))]
    return st


def visibility(split, seq, k, f, hand):
    """0 visible, 1 hidden, None unclear: GT geometry and the detector score must agree."""
    z = rec(split, seq, k)
    Xh = np.repeat(z["X"][f:f + 1, W.HAND[hand]][:, None], C.K, 1)             # test point repeated over the keypoint axis
    kp = 31 if hand == "L" else 34                                            # hand-tips entry: excludes the hand capsule only
    hid = bool(G.occluded(Xh, z["X"][f:f + 1])[0, kp])
    uv = z["uv"][f, W.HAND[hand]]
    w, h = z["wh"]
    if not (0 <= uv[0] < w and 0 <= uv[1] < h):
        hid = True
    for k2 in actors_of(split, seq):
        if k2 != k:
            z2 = rec(split, seq, k2)
            if z2["valid"][f]:
                hid = hid or bool(occluded_by(z["X"][f, W.HAND[hand]], z2["X"][f]))
    s = store(split, seq, k)
    sc = float(s["sc"][f][[29, 30, 31] if hand == "L" else [32, 33, 34]].mean())
    if hid and sc < 0.4:
        return 1
    if not hid and sc > 0.6:
        return 0
    return None


def occluded_by(p, X):
    """Point p behind a capsule of another body X (24,3)."""
    d = p / np.linalg.norm(p)
    for a, b, r in G.CAPSULES:
        Q = X[a] + np.linspace(0, 1, 9)[:, None] * (X[b] - X[a])
        t = Q @ d
        if ((np.linalg.norm(Q - t[:, None] * d, axis=1) < r) & (t > 0) & (t < np.linalg.norm(p) - r - 0.02)).any():
            return True
    return False


def clip_items(split, seq, k, s0, idx):
    z = rec(split, seq, k)
    sl = slice(s0, s0 + W.CLIP)
    hand = "LR"[(idx + h01(seq, k)) % 2]
    m = W.measures(z["X"][sl], z["G9"][sl], z["up"][sl], hand)
    lab = W.strict_labels(m)
    v = speed_h(z)[sl]
    med = float(np.median(v))
    lab["B2_gait"] = 0 if v.max() < 0.25 and med < 0.15 else (1 if 0.7 <= med <= 1.8 and v.min() > 0.4 else (2 if med > 2.3 else None))
    a, b = v[:15].mean(), v[-15:].mean()
    lab["D4_move_state"] = (0 if a < 0.2 and b > 0.6 else 1 if a > 0.6 and b < 0.2 else 2 if v.min() > 0.5 else 3 if v.max() < 0.25 else None)
    lab["D3_playback"] = 0 if v.min() > 0.6 else None                         # asked twice: as filmed (0) and reversed (1)
    f = s0 + W.CLIP - 1
    lab["E5_visibility"] = visibility(split, seq, k, f, hand)
    lab["B3_person_contact"] = lab["A1_identity"] = None
    extra = {}
    others = [q for q in actors_of(split, seq) if q != k]
    if others:
        z2 = rec(split, seq, others[0])
        if z2["valid"][sl].mean() >= 0.8 and z2["valid"][f]:
            d = np.linalg.norm(z["X"][f][:, None] - z2["X"][f][None], axis=-1).min()          # joint to joint, camera frame
            lab["B3_person_contact"] = 0 if d < 0.12 else (1 if d > 0.60 else None)
            lab["A1_identity"] = h01(seq, k, s0, "id") % 2                                   # 0 = the target carries number 1
            o0 = np.sign(z["uv"][s0, 0, 0] - z2["uv"][s0, 0, 0])
            o1 = np.sign(z["uv"][f, 0, 0] - z2["uv"][f, 0, 0])
            extra = {"other_actor": others[0], "order_swapped": bool(o0 != o1), "min_joint_distance_m": float(d)}
    if seq in ACTIVITY:
        txt, grp = ACTIVITY[seq]
        pool = sorted({t for t, g in ACTIVITY.values() if g != grp})
        rng = np.random.default_rng(h01(seq, k, s0, "act"))
        opts = [txt] + [pool[i] for i in rng.choice(len(pool), 3, replace=False)]
        order = rng.permutation(4)
        extra["activity_options"] = [opts[i] for i in order]
        lab["B1_activity"] = int(np.flatnonzero(order == 0)[0])
    st = store(split, seq, k)
    sc, bx = st["sc"][sl], st["box"][sl]
    ok = np.isfinite(bx).all(1)
    side = np.median((bx[:, 3] - bx[:, 1])[ok]) if ok.any() else np.nan
    return {"id": f"{split}-{seq}-a{k}-{s0:05d}", "split": split, "seq": seq, "actor": k, "start": s0, "hand": hand, "labels": lab,
            "measures": {q: (np.round(np.asarray(x, float), 4).tolist()) for q, x in m.items()}, "gait_speed": med,
            "valid": float(z["valid"][sl].mean()), "n_people_annotated": 1 + len(others), "box_side_px": float(side),
            "low_score_share": float((sc[:, [9, 10, 29, 30, 31, 32, 33, 34]] < 0.4).mean()), "near_other_share": float(st["nearother"][sl].mean()),
            "stratum": "TEST_U" if seq in C.TEST_U else ("TEST_I" if seq in C.TEST_I else split), **extra}


def cmd_clips(a):
    out = BENCH / a.split
    out.mkdir(parents=True, exist_ok=True)
    rows, idx = [], 0
    for seq in seqs_of(a.split):
        for k in actors_of(a.split, seq):
            for s0 in clip_starts(rec(a.split, seq, k)["valid"]):
                rows.append(clip_items(a.split, seq, k, s0, idx))
                idx += 1
        _REC.clear()
    (out / "clips.json").write_text(json.dumps(rows, indent=1))
    cnt = {}
    for r in rows:
        for q, v in r["labels"].items():
            if v is not None:
                cnt.setdefault(q, {}).setdefault(v, []).append(r["seq"])
    print(len(rows), "clips", len({r["seq"] for r in rows}), "sequences")
    for q in sorted(cnt):
        print(q, {v: len(s) for v, s in sorted(cnt[q].items())}, "sequences", len({x for s in cnt[q].values() for x in s}))


# --------------------------------------------------------------------------------------------- edits ---------------
MIRROR = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22]


def two_bone(S, E, Wr, target):
    """Elbow and wrist positions for the wrist target (T,3), bone lengths kept, elbow kept on its side.  -> E', W', reached."""
    a, b = np.linalg.norm(E - S, axis=1), np.linalg.norm(Wr - E, axis=1)
    d = target - S
    L = np.linalg.norm(d, axis=1)
    lim = np.clip(L, np.abs(a - b) + 1e-3, (a + b) * 0.999)
    u = d / np.maximum(L, 1e-9)[:, None]
    x = (a ** 2 - b ** 2 + lim ** 2) / (2 * lim)
    r = np.sqrt(np.clip(a ** 2 - x ** 2, 0, None))
    e = E - S
    n = e - (e * u).sum(1, keepdims=True) * u
    n = W.unit(np.where(np.linalg.norm(n, axis=1, keepdims=True) < 1e-4, np.cross(u, np.array([[0.0, 0, 1.0]])), n))
    return S + x[:, None] * u + r[:, None] * n, S + lim[:, None] * u, np.abs(L - lim) < 0.02


def align(u, v):
    """Smallest rotation taking directions u (T,3) to v (T,3)."""
    u, v = W.unit(u), W.unit(v)
    ax = np.cross(u, v)
    s, c = np.linalg.norm(ax, axis=1), np.clip((u * v).sum(1), -1, 1)
    return C.rodrigues(W.unit(ax) * np.arctan2(s, c)[:, None])


def set_arm(R, z, sl, hand, wrist_target):
    """Local rotations with the wrist of `hand` moved to camera-frame targets (T,3)."""
    X, Gg = W.fk_camera(R, z["Jrest"], z["root"][sl])
    sh, el, wr = W.SHOULDER[hand], W.ELBOW[hand], W.WRIST[hand]
    E2, W2_, ok = two_bone(X[:, sh], X[:, el], X[:, wr], wrist_target)
    A1 = align(X[:, el] - X[:, sh], E2 - X[:, sh])
    G_sh = A1 @ Gg[:, sh]
    A2 = align(np.einsum("tab,tb->ta", A1, X[:, wr] - X[:, el]), W2_ - E2)
    G_el = A2 @ A1 @ Gg[:, el]
    G_wr = A2 @ A1 @ Gg[:, wr]
    out = R.copy()
    par = C.PARENTS[sh]
    out[:, sh] = np.swapaxes(Gg[:, par], 1, 2) @ G_sh
    out[:, el] = np.swapaxes(G_sh, 1, 2) @ G_el
    out[:, wr] = np.swapaxes(G_el, 1, 2) @ G_wr
    return out, ok


def yaw(R, up, deg):
    """Rotate the root about the world vertical."""
    o = R.copy()
    o[:, 0] = C.rodrigues(up * np.radians(deg)) @ R[:, 0]
    return o


def mirror_pose(R):
    """Swap left and right about the body's own sagittal plane; the root orientation is kept."""
    F = np.diag([-1.0, 1.0, 1.0])
    M = F @ R[:, MIRROR] @ F
    M[:, 0] = R[:, 0]
    return M


def jerk(X):
    """Mean norm of the third difference of root-relative joints, m/s^3."""
    Y = X - X[:, :1]
    return float(np.linalg.norm(np.diff(Y, 3, axis=0), axis=-1).mean() * W.FPS ** 3)


def band_noise(T, shape, rng, lo=5.0, hi=12.0):
    n = rng.normal(size=(T,) + shape)
    F = np.fft.rfft(n, axis=0)
    fr = np.fft.rfftfreq(T, 1 / W.FPS)
    F[(fr < lo) | (fr > hi)] = 0
    x = np.fft.irfft(F, T, axis=0)
    return x / x.std()


def add_jitter(R, z, sl, target, rng):
    """Band-limited rotation noise on all body joints and the root, amplitude found by bisection on the jerk."""
    n = band_noise(len(R), (22, 3), rng)
    f = lambda a: np.concatenate([R[:, :22] @ C.rodrigues(n * a), R[:, 22:]], 1)          # noqa: E731
    lo, hi = 0.0, 0.3
    for _ in range(18):
        mid = (lo + hi) / 2
        if jerk(W.fk_camera(f(mid), z["Jrest"], z["root"][sl])[0]) < target:
            lo = mid
        else:
            hi = mid
    return f(hi), hi


def clip_error(R, z, sl):
    """Error of a candidate against GT on the clip (cm): hands in the chest frame, all joints pelvis-relative, legs, root angle."""
    X, Gg = W.fk_camera(R, z["Jrest"], z["root"][sl])
    Y = z["X"][sl]
    v = z["valid"][sl]
    hand = {}
    for s in "LR":
        p = np.einsum("tba,tb->ta", Gg[:, 9], X[:, W.HAND[s]] - X[:, 9])
        q = np.einsum("tba,tb->ta", z["G9"][sl], Y[:, W.HAND[s]] - Y[:, 9])
        hand[s] = np.linalg.norm(p - q, axis=1) * 100
    allj = np.linalg.norm((X - X[:, :1]) - (Y - Y[:, :1]), axis=-1) * 100
    P, _ = G.fk_local(R, z["Jrest"])
    Q, _ = G.fk_local(z["R"][sl].astype(float), z["Jrest"])
    loc = np.linalg.norm(P - Q, axis=-1) * 100
    root = np.degrees(G.geodesic(R[:, 0], z["R"][sl][:, 0].astype(float)))
    half = np.arange(W.CLIP) >= W.CLIP // 2
    e = lambda x, m=v: float(np.mean(x[m])) if m.any() else np.nan             # noqa: E731
    return {"hand_L": e(hand["L"]), "hand_R": e(hand["R"]), "legs": e(loc[:, [4, 5, 7, 8]].mean(1)), "body": e(loc[:, [3, 6, 9, 12, 15, 16, 17]].mean(1)),
            "joints": e(allj.mean(1)), "root_deg": e(root), "hand_L_h1": e(hand["L"], v & ~half), "hand_L_h2": e(hand["L"], v & half),
            "hand_R_h1": e(hand["R"], v & ~half), "hand_R_h2": e(hand["R"], v & half), "jerk": jerk(X)}


ARM = {"L": [13, 16, 18, 20, 22], "R": [14, 17, 19, 21, 23]}
LEGS = [1, 2, 4, 5, 7, 8, 10, 11]


def edits(c, clips, jerk_ref):
    """Edited motions of clip c -> {name: (type, R, truth)}; truth holds the wrong part / half when defined."""
    split, seq, k, s0 = c["split"], c["seq"], c["actor"], c["start"]
    z = rec(split, seq, k)
    sl = slice(s0, s0 + W.CLIP)
    R = z["R"][sl].astype(float)
    rng = np.random.default_rng(h01(c["id"], "edit"))
    X = z["X"][sl]
    out = {"gt": ("1_correct", R, {})}
    hand = c["hand"]
    # 2: hand displaced by 25 cm in a fixed chest-frame direction that stays reachable
    best = None
    for d in W.unit(rng.normal(size=(12, 3))):
        tgt = X[:, W.WRIST[hand]] + 0.25 * np.einsum("tab,b->ta", z["G9"][sl], d)
        R2, ok = set_arm(R, z, sl, hand, tgt)
        if best is None or ok.mean() > best[1]:
            best = (R2, ok.mean())
    out["hand_offset"] = ("2_hand_displaced", best[0], {"part": f"arm_{hand}"})
    # 3: motion of the other actor at the same time
    if c.get("other_actor") is not None:
        z2 = rec(split, seq, c["other_actor"])
        out["other_person"] = ("3_other_person", z2["R"][sl].astype(float), {})
    # 4: orientation and left-right
    deg = [90, -90, 180][h01(c["id"], "yaw") % 3]
    out["yaw"] = ("4_orientation", yaw(R, z["up"][sl], deg), {"part": "orientation", "deg": deg})
    out["mirror"] = ("4_orientation", mirror_pose(R), {})
    # 5: the arm stops for the half in which it moves most (what a held gap does)
    P = np.einsum("tba,tb->ta", z["G9"][sl], X[:, W.HAND[hand]] - X[:, 9])
    H = W.CLIP // 2
    dev = [np.linalg.norm(P[i * H:(i + 1) * H] - P[max(i * H - 1, 0)], axis=1).mean() for i in (0, 1)]
    i = int(np.argmax(dev))
    R5 = R.copy()
    R5[i * H:(i + 1) * H, ARM[hand]] = R[max(i * H - 1, 0), ARM[hand]]
    out["arm_frozen"] = ("5_occlusion", R5, {"part": f"arm_{hand}", "half": i})
    # 6: jitter
    tgt = 3 * max(jerk(X), jerk_ref)
    R6, amp = add_jitter(R, z, sl, tgt, rng)
    out["jitter"] = ("6_jitter", R6, {"amp_rad": round(float(amp), 4), "target_jerk": round(tgt, 1)})
    # 7: natural but different: another clip with the same gait label, facing aligned on the first frame; time shift
    same = [q for q in clips if q["labels"].get("B2_gait") == c["labels"].get("B2_gait") and q["seq"] != seq]
    if same:
        q = same[h01(c["id"], "nat") % len(same)]
        zq = rec(split, q["seq"], q["actor"])
        sq = slice(q["start"], q["start"] + W.CLIP)
        up_q, up_c = zq["up"][sq], z["up"][sl]
        Rq = zq["R"][sq].astype(float)
        Rq[:, 0] = align(up_q, up_c) @ Rq[:, 0]                                 # same vertical
        Xq, _ = W.fk_camera(Rq, z["Jrest"], z["root"][sl])
        d0 = W.facing_angle(X[:1], up_c[:1])[0] - W.facing_angle(Xq[:1], up_c[:1])[0]
        out["other_clip"] = ("7_natural_different", yaw(Rq, up_c, d0), {"from": q["id"]})
    for sh in (21, -21):
        if s0 + sh >= 0 and s0 + sh + W.CLIP <= len(z["R"]) and z["valid"][s0 + sh:s0 + sh + W.CLIP].mean() > 0.8:
            out["time_shift"] = ("7_natural_different", z["R"][s0 + sh:s0 + sh + W.CLIP].astype(float), {"shift_frames": sh})
            break
    # 8: one part from another clip
    q = clips[h01(c["id"], "part") % len(clips)]
    zq = rec(split, q["seq"], q["actor"])
    Rq = zq["R"][q["start"]:q["start"] + W.CLIP].astype(float)
    o = "R" if hand == "L" else "L"
    R8 = R.copy()
    R8[:, ARM[o]] = Rq[:, ARM[o]]
    out["arm_swap"] = ("8_part_wrong", R8, {"part": f"arm_{o}", "from": q["id"]})
    R9 = R.copy()
    R9[:, LEGS] = Rq[:, LEGS]
    out["legs_swap"] = ("8_part_wrong", R9, {"part": "legs", "from": q["id"]})
    return out


def passes(name, e):
    """Margin of each edit type: the declared mistake is really present."""
    h = max(e["hand_L"], e["hand_R"])
    return {"gt": True, "hand_offset": h >= 15, "other_person": e["joints"] >= 10, "yaw": e["root_deg"] >= 60, "mirror": h >= 15 or e["legs"] >= 12,
            "arm_frozen": max(e["hand_L_h1"], e["hand_L_h2"], e["hand_R_h1"], e["hand_R_h2"]) >= 12, "jitter": True, "other_clip": e["joints"] >= 10,
            "time_shift": h >= 8 or e["legs"] >= 8, "arm_swap": h >= 20, "legs_swap": e["legs"] >= 15}[name]


W161_ARMS = ("M0", "NOR", "FULL")


def real_candidates(c):
    split, seq, k, s0 = c["split"], c["seq"], c["actor"], c["start"]
    sl = slice(s0, s0 + W.CLIP)
    out = {}
    z = store(split, seq, k)
    from w161_data import rot6d_np
    if f"init_stitched_6d" in z.files:
        for nm, key in (("wham", "stitched"), ("wham_longest", "longest")):
            av = z[f"init_{key}_avail"]
            if av[sl].mean() >= 0.8:
                out[nm] = G.slerp_fill(rot6d_np(z[f"init_{key}_6d"]), av)[sl]
    for arm in W161_ARMS:
        f = W.W1 / "preds" / split / "main" / f"{arm}_s0" / f"{seq}__a{k}.npz"
        if f.exists():
            out[f"w161_{arm}"] = rot6d_np(np.load(f)["R6"][sl])
    return out


def cmd_cands(a):
    out = BENCH / a.split
    (out / "cands").mkdir(parents=True, exist_ok=True)
    clips = json.loads((out / "clips.json").read_text())
    by_actor = {}
    for c in clips:
        by_actor.setdefault((c["seq"], c["actor"]), []).append(c)
    sel = [c for v in by_actor.values() for c in ([v[i] for i in np.unique(np.linspace(0, len(v) - 1, min(a.per_actor, len(v))).round().astype(int))])]
    jf = W.W2 / "bench/jerk_ref.json"
    if not jf.exists():                                                           # median GT jerk of TRAIN clips
        tr = json.loads((BENCH / "train/clips.json").read_text())
        js = [jerk(rec("train", c["seq"], c["actor"])["X"][c["start"]:c["start"] + W.CLIP]) for c in tr]
        jf.write_text(json.dumps({"median_gt_jerk_train": float(np.median(js)), "n": len(js)}))
        _REC.clear()
    jr = json.loads(jf.read_text())["median_gt_jerk_train"]
    rows = []
    for c in sel:
        z = rec(c["split"], c["seq"], c["actor"])
        sl = slice(c["start"], c["start"] + W.CLIP)
        arrs = {}
        for name, (typ, R, truth) in edits(c, clips, jr).items():
            e = clip_error(R, z, sl)
            if not passes(name, e):
                continue
            arrs[name] = G.rot_to_6d(R).astype(np.float32)
            rows.append({"clip": c["id"], "cand": name, "type": typ, "source": "gt" if name == "gt" else "edited", "truth": truth, "err": {q: round(x, 2) for q, x in e.items()}})
        for name, R in real_candidates(c).items():
            e = clip_error(R, z, sl)
            arrs[name] = G.rot_to_6d(R).astype(np.float32)
            rows.append({"clip": c["id"], "cand": name, "type": "real", "source": "real", "truth": {}, "err": {q: round(x, 2) for q, x in e.items()}})
        np.savez_compressed(out / "cands" / f"{c['id']}.npz", root=z["root"][sl].astype(np.float32), Jrest=z["Jrest"], K=z["K"], **arrs)
        print(c["id"], len(arrs), flush=True)
    (out / "cands.json").write_text(json.dumps(rows, indent=0))
    cnt = {}
    for r in rows:
        cnt[(r["type"], r["cand"])] = cnt.get((r["type"], r["cand"]), 0) + 1
    print(len(sel), "clips"); [print(q, n) for q, n in sorted(cnt.items())]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("clips", "cands"):
        p = sub.add_parser(n)
        p.add_argument("--split", required=True, choices=("train", "validation", "test"))
        if n == "cands":
            p.add_argument("--per-actor", type=int, default=2)
    a = ap.parse_args()
    {"clips": cmd_clips, "cands": cmd_cands}[a.cmd](a)


if __name__ == "__main__":
    main()
