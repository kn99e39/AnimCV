"""W154 tests: motion-QA label contract (numerical accuracy, reversal, duplicate, identity, conventions), prompt / option
leakage, native-response parsing, analysis arithmetic, trainable-parameter contract and train / eval separation.

Synthetic only; no dataset, crop, checkpoint or prediction is read.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import w152_geometry as GEO  # noqa: E402
import w153_relations as REL  # noqa: E402
import w154_analyze as AN  # noqa: E402
import w154_qa as QA  # noqa: E402

DECL = ROOT / "examples/experimental_body_frame/w154_declaration.json"


def pose(rng):
    rest = rng.normal(scale=0.12, size=(24, 3))
    rest[0] = 0
    return GEO.fk_rr(GEO.axis_angle(rng.normal(size=(24, 3)), rng.uniform(5, 40, size=24)), rest)


def standing():
    P = np.zeros((24, 3))
    P[1], P[2], P[12], P[15] = [0.1, 0, 0], [-0.1, 0, 0], [0, -0.5, 0], [0, -0.7, 0]
    P[4], P[5], P[7], P[8] = [0.1, 0.45, 0], [-0.1, 0.45, 0], [0.1, 0.9, 0], [-0.1, 0.9, 0]
    P[16], P[17], P[18], P[19], P[20], P[21] = [0.18, -0.45, 0], [-0.18, -0.45, 0], [0.2, -0.2, 0], [-0.2, -0.2, 0], [0.2, 0.05, 0], [-0.2, 0.05, 0]
    for k in range(24):
        if not P[k].any() and k:
            P[k] = P[REL.PARENTS[k]] + [0, 0.01, 0]
    P[3], P[6], P[9] = [0, -0.1, 0], [0, -0.25, 0], [0, -0.38, 0]
    return P


def uv_of(P):
    return P[:, :2] * 2.0                                                        # metres -> crop units [-1, 1] (x PX = px)


# --------------------------------------------------------------------------------------------- label contract ---
def test_temporal_labels_match_w153_contract():
    rng = np.random.default_rng(0)
    for _ in range(5):
        Pa, Pb = pose(rng), pose(rng)
        lab = QA.temporal_labels(Pa, Pb, uv_of(Pa), uv_of(Pb))
        t = REL.temporal(Pa, Pb)
        for (i, j), k in zip(QA.PAIRS, QA.PAIR_IDX):
            v = t["dchange"][k]
            c = lab["C_dist"][(i, j)]
            assert c == (0 if v >= 0.03 else 1 if v <= -0.03 else 2 if abs(v) < 0.01 else QA.AMBIG)
        for j in QA.MOT_J:
            c = lab["C_motion"][j]
            if c not in (QA.AMBIG, 6):
                assert c == t["motion"][j - 1]


def test_reversal_flips_and_duplicate_is_none():
    rng = np.random.default_rng(1)
    for _ in range(5):
        Pa, Pb = pose(rng), pose(rng)
        f = QA.temporal_labels(Pa, Pb, uv_of(Pa), uv_of(Pb))
        r = QA.temporal_labels(Pb, Pa, uv_of(Pb), uv_of(Pa))
        for fam in QA.TEMPORAL:
            for s, c in f[fam].items():
                assert r[fam][s] == QA.reverse_class(fam, c)
        d = QA.temporal_labels(Pa, Pa, uv_of(Pa), uv_of(Pa))
        for fam in QA.TEMPORAL:
            assert all(c == QA.NONE_CLASS[fam] for c in d[fam].values())


def test_semantics_flexion_motion_depth_and_2d():
    P = standing()
    Q = P.copy()
    Q[20] = P[18] + (P[18] - P[16]) * 0.0 + np.array([0.15, -0.1, 0.0])      # left wrist folds up: elbow bends
    lab = QA.temporal_labels(P, Q, uv_of(P), uv_of(Q))
    assert lab["C_flex"]["left elbow"] == 0                                      # more bent
    Q = P.copy()
    Q[20] = P[20] + [0, 0, -0.06]                                                # toward the camera (subject faces camera: front)
    lab = QA.temporal_labels(P, Q, uv_of(P), uv_of(Q))
    assert lab["C_motion"][20] == 4                                              # forward, in front of the body
    assert lab["C_depth"][(20, 21)] == 0                                         # left wrist moved closer vs right wrist
    Q = P.copy()
    Q[20] = P[20] + [0.05, 0, 0]
    lab = QA.temporal_labels(P, Q, uv_of(P), uv_of(Q))
    assert lab["B_mot2"][20] == 0 and lab["C_motion"][20] == 0                  # image-right; subject-left (faces camera)


def test_static_labels_and_identity():
    P = standing()
    st = QA.static_labels(P, uv_of(P))
    assert st["A_lr"][(20, 21)] == 1                                             # left wrist is image-right when facing camera
    assert st["A_flex"]["left knee"] == 1                                        # straight
    for a, b in QA.PAIRS:
        assert tuple(sorted((a, b))) not in QA.BONE
    assert all(REL.NAMES[j].split()[0] in ("left", "right", "head") for j in QA.J13)


def test_camera_rotation_not_body_motion():
    rng = np.random.default_rng(2)
    P = pose(rng)
    Q = P @ GEO.axis_angle(np.array([0, 1.0, 0]), 30.0).T
    lab = QA.temporal_labels(P, Q, uv_of(P), uv_of(Q))
    assert all(c == 6 for c in lab["C_motion"].values())
    assert all(c == 2 for c in lab["C_dist"].values()) and all(c == 2 for c in lab["C_flex"].values())


# ------------------------------------------------------------------------------------------------ prompts ---
def test_option_order_and_no_leakage():
    for fam in QA.FAMILIES:
        n = QA.n_classes(fam)
        orders = {tuple(QA.option_order(QA.item_key("x", fam, k), n)) for k in range(60)}
        assert len(orders) == 2 if n == 2 else len(orders) > 5                   # letters not tied to classes
        sub = "left knee" if fam in ("C_flex", "A_flex") else (20, 21) if fam in ("A_lr", "A_depth", "B_dist2", "C_dist", "C_depth") else 20 if fam in ("B_mot2", "C_motion") else "whole"
        for tm in (0, 1, "h"):
            text, letters = QA.prompt(fam, sub, tm, list(range(n)))
            assert letters == QA.LETTERS[:n]
            body = text.split("\n")[0]
            assert not re.search(r"\d", re.sub(r"(?i)picture [12]|\b[23]D\b", "", text)), text   # no numbers / ids / metadata
            assert "npz" not in text and "downtown" not in text
            if fam in QA.TEMPORAL:
                assert ("first" in body) or ("picture 1" in body.lower())
    t0 = QA.prompt("C_dist", (20, 21), 0, [0, 1, 2])[0]
    th = QA.prompt("C_dist", (20, 21), "h", [0, 1, 2])[0]
    assert t0.split("\n")[0] != th.split("\n")[0]


def test_class_balanced_choice():
    rng = np.random.default_rng(3)
    labels = {"C_dist": {("a", k): (0 if k < 50 else 1 if k < 52 else 2) for k in range(60)}}
    got = [QA.choose(labels, rng, "C_dist")[1] for _ in range(3000)]
    frac = np.bincount(got, minlength=3) / len(got)
    assert np.all(np.abs(frac - 1 / 3) < 0.04)


def test_native_parse_regex():
    torch = pytest.importorskip("torch")  # noqa: F841
    import w154_model as M
    ok = {"B": "B", "B.": "B", "(C)": "C", " D) forward": "D", "A\n": "A"}
    for s, v in ok.items():
        assert M.PARSE.match(s).group(1) == v
    for s in ("The answer is B", "b", "", "BB"):
        m = M.PARSE.match(s)
        assert m is None, s


# ------------------------------------------------------------------------------------------------ analysis ---
class FakeT:
    pass


def test_paired_metric_defeats_reverse_rule():
    """An order-blind or 'always reverse the answer' policy cannot exceed forward accuracy on paired correctness."""
    rng = np.random.default_rng(4)
    n = 400
    lab_f = rng.integers(0, 3, n)
    lab_r = np.array([QA.reverse_class("C_dist", c) for c in lab_f])
    blind = rng.integers(0, 3, n)
    paired_blind = ((blind == lab_f) & (blind == lab_r)).mean()
    assert paired_blind <= ((lab_f == 2) & (blind == 2)).mean() + 1e-12
    flip_rule = np.array([QA.reverse_class("C_dist", c) for c in blind])
    paired_flip = ((blind == lab_f) & (flip_rule == lab_r)).mean()
    assert np.isclose(paired_flip, (blind == lab_f).mean())


def test_balanced_accuracy_and_ci():
    y = np.array([0] * 10 + [1] * 30)
    p = np.array([0] * 10 + [0] * 30)
    assert np.isclose(AN.ba(y, p), 0.5)
    r = AN.ci(0.5, np.array([0.4, 0.5, 0.6, np.nan]))
    assert r["lo"] < 0.5 < r["hi"]


def test_eval_job_never_reads_answers():
    src = (ROOT / "scripts/w154_model.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "answers" not in fn["cmd_eval"]
    assert "VAL_SELECT.answers.json" in fn["cmd_train"] and "EVAL" not in fn["cmd_train"]
    enc = ast.get_source_segment(src, [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Native"][0])
    assert "ref_rr" not in enc and "label" not in enc and '"text"' in enc
    sampler = ast.get_source_segment(src, [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TrainSampler"][0])
    assert '"TRAIN_ADAPT"' in sampler and "EVAL" not in sampler and "VAL" not in sampler.replace("TRAIN_ADAPT", "")


def test_items_split_fields():
    src = (ROOT / "scripts/w154_data.py").read_text(encoding="utf-8")
    seg = src.split("def add(")[1].split("def battery")[0]
    item_line = [l for l in seg.splitlines() if "items.append" in l][0] + seg.split("items.append")[1].split("answers.append")[0]
    assert '"label"' not in item_line and '"subject"' not in item_line and '"family"' not in item_line


def test_lora_targets_and_trainable_contract():
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import w154_model as M

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(8, 8) for _ in range(4))

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()

    class Fake(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([Layer() for _ in range(3)])

    f = Fake()
    f.requires_grad_(False)
    params = M.add_lora(f)
    assert len(params) == 3 * 2 * 2
    names = [n for n, p in f.named_parameters() if p.requires_grad]
    assert all(n.endswith(".A") or n.endswith(".B") for n in names)
    assert all(("q_proj" in n) or ("v_proj" in n) for n in names)
    x = torch.randn(2, 8)
    y = f.model.language_model.layers[0].self_attn.q_proj(x)
    y.sum().backward()
    assert params[0].grad is not None


def test_declaration_frozen_fields():
    d = json.loads(DECL.read_text(encoding="utf-8"))
    assert d["budget"]["gpu_seconds_ceiling"] == 7200
    assert "q_proj and v_proj" in d["candidate"]["trainable"]
    assert "EVAL_UNUSED" in d["populations"]
    for k in ("S1_3d_paired_gain", "S2_family_breadth", "S3a_unseen_interval", "S3b_needs_source", "verdict"):
        assert k in d["criteria"]
