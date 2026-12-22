"""W156 focused tests: semantic / error contract, oracle flags, observability, detection arithmetic, split / declaration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
import w156_semantics as SEM  # noqa: E402

DECL0 = ROOT / "examples/experimental_body_frame/w156_declaration_stage0.json"


def skeleton():
    """Standing person facing the camera (OpenCV camera: x right, y down, z forward); subject-left = image right = +x."""
    P = np.zeros((24, 3))
    P[1], P[2] = [0.1, 0.05, 0], [-0.1, 0.05, 0]               # hips
    P[4], P[5] = [0.1, 0.5, 0], [-0.1, 0.5, 0]                  # knees
    P[7], P[8] = [0.1, 0.9, 0], [-0.1, 0.9, 0]                  # ankles
    P[3], P[6], P[9] = [0, -0.1, 0], [0, -0.25, 0], [0, -0.35, 0]
    P[12], P[15] = [0, -0.5, 0], [0, -0.65, 0]
    P[13], P[14] = [0.08, -0.45, 0], [-0.08, -0.45, 0]
    P[16], P[17] = [0.2, -0.45, 0], [-0.2, -0.45, 0]            # shoulders
    P[18], P[19] = [0.2, -0.17, 0], [-0.2, -0.17, 0]            # elbows (arms hanging)
    P[20], P[21] = [0.2, 0.08, 0], [-0.2, 0.08, 0]              # wrists
    P[10], P[11], P[22], P[23] = P[7] + [0, 0, -0.1], P[8] + [0, 0, -0.1], P[20] + [0, 0.05, 0], P[21] + [0, 0.05, 0]
    return P


def roty(P, deg):
    a = np.deg2rad(deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return P @ R.T


def test_body_frame_facing_and_yaw():
    P = skeleton()
    R = SEM.body_frame(P)
    assert np.allclose(R[:, 2], [0, 0, -1], atol=1e-9)          # front points to the camera
    assert abs(SEM.yaw_deg(R)) < 1e-6 and abs(SEM.pitch_deg(R)) < 1e-6
    y = SEM.yaw_deg(SEM.body_frame(roty(P, 90)))
    assert abs(abs(y) - 90) < 1e-6
    assert SEM.torso_error(P, roty(P, 40)) == pytest.approx(40, abs=1e-6)


def test_limb_error_status_and_bend():
    P = skeleton()
    assert np.allclose(SEM.limb_error(P, P), 0) and np.allclose(SEM.bend(P), 0, atol=1e-6)
    Q = P.copy()
    Q[20] = Q[18] + [0, 0, -0.25]                               # left forearm forward: 90 deg elbow bend
    assert SEM.bend(Q)[0] == pytest.approx(90, abs=1e-6)
    e = SEM.limb_error(Q, P)
    assert e[0] == pytest.approx(45, abs=1e-6) and np.allclose(e[1:], 0)
    assert list(SEM.status(np.array([10.0, 20.0, 30.0]))) == [0, -1, 1]
    f3, swap = SEM.f3_flag(Q, P)
    assert f3[0] and not f3[1:].any() and not swap.any()


def test_rotation_invariant_body_frame_families():
    P = skeleton()
    Q = roty(P, 35)
    assert not SEM.f1_flag(Q, P).any() and not SEM.f3_flag(Q, P)[0].any()   # placement / articulation are body-relative
    assert not SEM.f2_flag(roty(P, 20), P)                                   # < 45 deg facing change: no flag
    assert SEM.f2_flag(roty(P, 100), P)


def test_f1_placement_flip_and_lr_swap():
    P = skeleton()
    Q = P.copy()
    Q[20] = Q[18] + [0, 0, -0.25]                                # forearm forward (body front = -z camera)
    R_ = P.copy()
    R_[20] = R_[18] + [0, 0, 0.25]                               # forearm backward
    assert SEM.f1_flag(Q, R_)[0] and not SEM.f1_flag(Q, R_)[1:].any()
    A = P.copy()
    A[18], A[20] = P[18] + [0, 0, -0.2], P[20] + [0, -0.1, -0.4]   # left arm raised forward
    B = A.copy()                                                    # WHAM: same arm configuration on the other side
    B[[18, 20]], B[[19, 21]] = A[[19, 21]] * [-1, 1, 1], A[[18, 20]] * [-1, 1, 1]
    _, swap = SEM.f3_flag(B, A)
    assert swap[:2].all() and not swap[2:].any()


def test_f5_motion_flags():
    P = skeleton()
    Pa, Pb = P.copy(), P.copy()
    Pb[20] += [0.1, 0, 0]
    W1 = P.copy()
    W1[20] -= [0.1, 0, 0]
    assert SEM.f5_flag(P, W1, Pa, Pb)[0]                          # opposite directions
    assert not SEM.f5_flag(P, Pb, Pa, Pb).any()
    assert SEM.f5_flag(P, P, Pa, Pb)[0]                           # WHAM static, reference moved 10 cm


def test_visibility_and_gt_agreement():
    kp = np.zeros((17, 3))
    kp[:, 2] = 0.9
    vis = SEM.limb_visible(kp, 1.0)
    assert vis.all()
    kp[9, 2] = 0.2                                                # left wrist unconfident
    assert not SEM.limb_visible(kp, 1.0)[0] and SEM.limb_visible(kp, 1.0)[1]
    assert not SEM.limb_visible(kp, 0.5).any()
    uv = np.zeros((24, 2))
    kp[9, 2] = 0.9
    kp[7, :2] = [0.3, 0]                                          # left elbow 0.3 away from the projection
    ag = SEM.gt_obs_agree(uv, kp)
    assert not ag[0] and ag[1:].all()


def test_detection_arithmetic():
    flag = np.array([1, 1, 0, 0, 1, 0], bool)
    st = np.array([1, 0, 1, 0, -1, 0])
    obs = np.array([1, 1, 0, 1, 1, 1], bool)
    d = SEM.detection(flag, st, obs)
    assert d["precision"] == pytest.approx(1 / 3) and d["recall"] == pytest.approx(1 / 2)
    assert d["fp_rate"] == pytest.approx(1 / 3) and d["observable_catch"] == pytest.approx(1 / 2)
    assert d["precision_vs_normal"] == pytest.approx(1 / 2)


def test_stage0_declaration():
    d = json.loads(DECL0.read_text(encoding="utf-8"))
    assert d["data"]["selection_roles"] == ["TRAIN_ADAPT", "VAL_SELECT"]
    assert "F4_support_contact" in d["families"] and "NOT EVALUATED" in d["families"]["F4_support_contact"]
    import w156_census as C
    assert C.RULE == {"max_fp": 0.05, "min_precision": 0.5, "min_S": 0.15, "min_val_S": 0.10}
    assert SEM.ERR_DEG == 30.0 and SEM.NORMAL_DEG == 15.0


def test_synthetic_rotation_and_flag_rules():
    import w156_analyze as AN
    P = np.stack([skeleton(), roty(skeleton(), 30)])
    R = AN.rotate_about_up(P, 180)
    o0, o1 = SEM.orientation(P), SEM.orientation(R)
    assert np.allclose(np.abs(SEM.wrap(o1["yaw_upper"] - o0["yaw_upper"])), 180, atol=1e-6)
    assert np.allclose(o1["pitch"], o0["pitch"], atol=1e-6)
    assert np.allclose(SEM.limb_error(R, R), 0)

    class Fk:
        n = 2
        wh = o0
    oracle = {k: o0[k] for k in o0} | {"has": np.ones(2, bool)}
    assert not AN.flags(Fk, oracle).any()                              # reference == WHAM -> never flagged
    assert AN.flags(Fk, oracle, wh=o1).all()                           # 180 deg synthetic error -> flagged
    nat = {"yaw_upper": o0["yaw_upper"] + 40, "has": np.array([True, False]), "upper_only": True}
    assert not AN.flags(Fk, nat).any()                                 # < 45 deg: not flagged; no item: never flagged


def test_native_option_order_mapping_and_episodes():
    import w156_analyze as AN

    class Fk:
        n = 3
        key = {("p", 0): 0, ("p", 2): 1, ("p", 4): 2}
    items = [{"id": 0, "pair": "p", "frames": [2], "order": [3, 4, 5, 6, 7, 0, 1, 2]}]
    scores = [{"id": 0, "lp": [-5, -0.1, -5, -5, -5, -5, -5, -5]}]       # letter B -> option 1 -> facing bin 4 (back)
    r = AN.native_pred(Fk, scores, items)
    assert r["has"].tolist() == [False, True, False] and abs(abs(r["yaw_upper"][1]) - 180) < 1e-9

    class Fe:
        pair = np.array(["a", "a", "a", "a", "b"])
        t = np.array([0, 2, 20, 21, 0])
        st = np.array([1, 1, 1, 0, 1])
    assert AN.episodes(Fe, np.ones(5, bool)) == 3


def test_bootstrap_rate_and_diff():
    import w156_analyze as AN
    seqs = np.array(["a", "a", "b", "b"])
    B = AN.Boot(seqs, n=200, seed=0)
    r = B.rate(seqs, np.array([1, 0, 1, 1.0]), np.ones(4, bool))
    assert r["value"] == pytest.approx(0.75) and r["lo"] <= 0.75 <= r["hi"]
    d = B.diff(seqs, np.array([1, 1, 1, 1.0]), np.array([1, 0, 1, 1.0]), np.ones(4, bool))
    assert d["value"] == pytest.approx(0.25)


def test_orientation_head_gradient_and_contracts():
    torch = pytest.importorskip("torch")
    import ast
    import w156_latent as L
    net = L.Orient("B24")
    x = torch.randn(3, 24, 4096)
    o = net(x)
    assert o["lu"].shape == (3, 8) and o["reg"].shape == (3, 6)
    y = {"bu": torch.tensor([0, 4, 7]), "bl": torch.tensor([0, 4, 7]), "reg": torch.zeros(3, 6)}
    loss, _ = L.orient_loss(o, y)
    loss.backward()
    assert all(p.grad is not None for p in net.parameters() if p.requires_grad)
    assert L.Orient("A512p").enc.vision and not L.Orient("B24_512").enc.vision
    src = (ROOT / "scripts/w156_latent.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fns = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert '("TRAIN_ADAPT",)' in fns["cmd_train"] and '("VAL_SELECT",)' in fns["cmd_train"]
    assert "rows_tr" in fns["cmd_train"] and "EVAL_FRESH" not in fns["fit"] and "HIST_DEV" not in fns["fit"]
    for f in ("fit", "predict", "load_source"):
        assert "VLM(" not in fns[f]                                     # decoders never touch the backbone
    assert "ref_" not in fns["load_source"] and "wham" not in fns["load_source"].lower()   # source-only inputs
    an = (ROOT / "scripts/w156_analyze.py").read_text(encoding="utf-8")
    v = an.split("def verdicts")[1]
    assert "stage2_condition2_deficiency" in v and '["VAL"]' in v.split("stage2_condition2")[0].split("# Stage-2")[1]


def test_stage1_declaration():
    d = json.loads((ROOT / "examples/experimental_body_frame/w156_declaration_stage1.json").read_text(encoding="utf-8"))
    assert d["amendments"] == []
    assert "INCONCLUSIVE" in d["criteria"]["Q6_real_error_utility"] and ">= 20" in d["criteria"]["Q6_real_error_utility"]
    assert "human is asked" in d["stage2"]["conditions"]["1_oracle_utility"]
    assert "VAL only" in d["stage2"]["conditions"]["2_deficiency"]


def test_predict_runs_head_in_eval_mode():
    """Regression: the first Stage-1 run predicted with head dropout active (bin_acc() left the net in train mode)."""
    torch = pytest.importorskip("torch")
    import w156_latent as L
    torch.manual_seed(0)
    net = L.Orient("B24")
    net.train()
    arr = np.random.default_rng(0).standard_normal((5, 24, 4096)).astype(np.float32)
    Fe = {"p": ({t: t for t in range(5)}, arr)}
    orig = L.torch.as_tensor
    L.torch.as_tensor = lambda a, device=None, **k: orig(a)          # CPU
    try:
        a1, a2 = L.predict(net, Fe, [{"pair": "p"}]), L.predict(net, Fe, [{"pair": "p"}])
    finally:
        L.torch.as_tensor = orig
    assert not net.training
    assert np.array_equal(a1["yaw_upper"], a2["yaw_upper"]) and list(a1["t"]) == list(range(5))
    src = (ROOT / "scripts/w156_latent.py").read_text(encoding="utf-8")
    fit = src.split("def fit(")[1].split("\ndef ")[0]
    assert fit.rindex("net.eval()") > fit.rindex("bin_acc(net")      # eval mode restored after the train-accuracy call


def test_stage2_lora_contract_and_gate():
    torch = pytest.importorskip("torch")
    import ast
    import w153_model as M153
    import w156_latent as L
    # declared plan values
    d = json.loads((ROOT / "examples/experimental_body_frame/w156_declaration_stage1.json").read_text(encoding="utf-8"))
    plan = d["stage2"]["plan_if_run"]
    assert "q/v r16" in plan and "layers 1-24" in plan and "pilot 300" in plan and "+ 0.03" in plan and "<= 1,000" in plan
    assert (L.LORA_LAYERS, L.PILOT, L.MAX_STEPS, L.GATE_MARGIN) == (24, 300, 1000, 0.03) and L.RUN_DEPTH == L.LORA_LAYERS + 1
    assert L.gate(0.4483, 0.4183) and not L.gate(0.4482, 0.4183)
    # LoRA: zero-initialised B -> identical output; gradient reaches only A / B; base weight frozen
    base = torch.nn.Linear(16, 8)
    base.requires_grad_(False)
    m = M153.LoRA(base, 4, 8, 0.0)
    x = torch.randn(3, 16)
    assert torch.equal(m(x), base(x))
    m(x).sum().backward()
    assert base.weight.grad is None and m.B.grad is not None and float(m.B.grad.abs().sum()) > 0
    # the Stage-2 training loop: TRAIN_ADAPT for gradients, VAL_SELECT for the gate / checkpoint, never TEST
    src = (ROOT / "scripts/w156_latent.py").read_text(encoding="utf-8")
    fns = {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
    tl = fns["cmd_train_lora"]
    loop = tl.split("for step in range(1, a.steps + 1):")[1].split('rep.update({"checkpoint_val"')[0]
    assert "rows_tr" in loop and "Btr" in loop and "EVAL_FRESH" not in loop and "HIST_DEV" not in loop
    assert "val_acc()" in loop and "rows_va" not in loop.split("val_acc()")[0]
    pre = tl.split("for step in range(1, a.steps + 1):")[0]
    assert '("TRAIN_ADAPT",)' in pre and '("VAL_SELECT",)' in pre and "EVAL_FRESH" not in pre
    assert 'targets=("q_proj", "v_proj")' in tl and "M153.add_lora(vlm, LORA_LAYERS" in tl
    assert "base_digest" in tl and "a.init" in tl and 'Orient("B24")' in tl
    an = (ROOT / "scripts/w156_analyze.py").read_text(encoding="utf-8")
    assert 'diffs["O_LoRA-O_B24"]' in an and 'diffs["O_LoRA-O_A"]' in an


def test_result_evidence_contract():
    res = ROOT / "examples/experimental_body_frame/w156_result.json"
    if not res.exists():
        pytest.skip("w156_result.json not produced")
    r = json.loads(res.read_text(encoding="utf-8"))
    assert all(d["sha256"] == d["frozen_sha256"] for d in r["declarations"]) and len(r["declarations"]) == 2
    assert r["gpu"]["total_seconds"] <= r["gpu"]["ceiling_seconds"] == 7200
    assert all(j["rc"] == 0 for j in r["gpu"]["jobs"])
    s2_jobs = sum(j["seconds"] for j in r["gpu"]["jobs"] if j["label"].startswith("stage2"))
    assert s2_jobs <= 2500                                                         # declared Stage-2 budget
    s2 = r["stage2"]
    assert s2["base_unchanged"] and s2["base_params_requiring_grad"] == 0 and s2["lora_grad_nonzero_step1"]
    assert s2["declared"]["frozen_O_B24_val_upper"] == pytest.approx(r["stage1"]["extraction"]["O_B24"]["VAL"]["yaw_upper_bin"], abs=1e-4)
    if not s2["gate_pass"]:                                                        # declared stop: no TEST predictions, no step past the pilot
        assert list(s2["checkpoint_val"]) == ["300"] and "O_LoRA" not in r["stage1"]["extraction"]
        assert s2["checkpoint_val"]["300"]["upper"] < s2["declared"]["frozen_O_B24_val_upper"] + 0.03
    v = r["stage1"]["verdicts"]
    assert v["Q6_real_error_utility"].startswith("INCONCLUSIVE") or r["stage1"]["torso_units_test"]["erroneous"] >= 20
    assert r["stage0"]["trainval"]["selection"]["selected"] == "F2_orientation"
    assert r["correction_stage1_head_dropout"]["train_mode_verdicts"] is not None
    txt = res.read_text(encoding="utf-8")
    for k in ('"pair"', '"pu"', '"hid"', '"vis"', '"order"', '"answer_letter"', '"crop"'):
        assert k not in txt                                                        # aggregate only
    assert all("log" not in t for t in r["training"].values())
