"""W160 per-event numbers (GT-selected events): closest approach and relation deviation, source vs A0 vs A1 per path.
Writes result/w160/events.json (private run directory; aggregates also copied into w160_result.json by `evidence`)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result/w160"
LM = ("wrist_l", "wrist_r", "ankle_l", "ankle_r", "head_c", "face", "shoulder_l", "shoulder_r", "thorax", "pelvis_mid", "hand_c_l", "hand_c_r")


def main():
    cases = json.loads((OUT / "cases.json").read_text())["clips"]
    out = {}
    for cid, c in cases.items():
        for e in c["events"]:
            if not e["event"]:
                continue
            w = f"wrist_{e['side']}"
            refs = ("head_c", "face") if e["type"] == "hand_head" else ("shoulder_l", "shoulder_r")
            key = f"{cid}/{e['type']}_{e['side']}"
            rec = {"frame": e["frame"], "window": e["window"], "gt_min_norm_dist": e["min_norm_dist"], "ref": e["ref"], "paths": {}}
            for g in ("G30", "Ai", "Bi", "C30"):
                p = OUT / "runs" / cid / g / "metrics_arrays.npz"
                if not p.exists():
                    continue
                Z = np.load(p)
                f = Z["frames"]
                sel = (f >= e["window"][0]) & (f <= e["window"][1])
                if not sel.any():
                    rec["paths"][g] = "NO DATA in window"
                    continue
                r = {"rows": int(sel.sum())}
                for var in ("A0", "A1", "A1c"):
                    best = None
                    for ref in refs:
                        k = f"{w}|{ref}"
                        a = Z[f"{var}/{k}"][sel]          # offset_dev, dist_dev, src_norm_dist, tgt_norm_dist
                        cand = {"ref": ref, "src_closest": float(a[:, 2].min()), "tgt_closest": float(a[:, 3].min()),
                                "offset_dev_at_src_closest": float(a[a[:, 2].argmin(), 0]),
                                "offset_dev_mean_window": float(a[:, 0].mean())}
                        if best is None or cand["src_closest"] < best["src_closest"]:
                            best = cand
                    r[var] = best
                st = Z["A1/status"][sel][:, 0 if e["side"] == "l" else 1]
                r["A1_wrist_status_nonsolved_rows"] = int((st != 0).sum())
                rec["paths"][g] = r
            out[key] = rec
            print(key, {g: (v if isinstance(v, str) else (round(v["A0"]["src_closest"], 3), round(v["A0"]["tgt_closest"], 3), round(v["A1"]["tgt_closest"], 3),
                                                          round(100 * v["A0"]["offset_dev_at_src_closest"], 1), round(100 * v["A1"]["offset_dev_at_src_closest"], 1)))
                        for g, v in rec["paths"].items()})
    (OUT / "events.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
