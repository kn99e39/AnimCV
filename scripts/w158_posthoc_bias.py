"""W158 post-hoc diagnostic (added after results; never used for verdicts): signed elbow/knee hinge bias and bone-length ratio of A0 / B / D. Runs on vislab70 (WHAM env) against /ssd/nd/animcv-w158."""
import sys, json, pickle, numpy as np
sys.path[:0]=["/ssd/nd/animcv-w158/repo/scripts"]
import w158_eval as E, w158_core as C
tr=E.load_tracks()
P={n:pickle.load(open(f"/ssd/nd/animcv-w158/preds/{n}.pkl","rb"))["outputs"]["normal"] for n in ("B","D")}
out={}
for pop,role in (("P_H","VAL_FIT"),("P_H","TEST"),("P_W","TEST")):
    ids=[i for i,d in enumerate(tr) if d["pop"]==pop and d["role"]==role]
    G=np.concatenate([tr[i]["G"] for i in ids]); X=np.concatenate([tr[i]["X"] for i in ids])
    r={"A0_signed_hinge_bias_deg":(C.hinge_angle(X)-C.hinge_angle(G)).mean(0).round(2).tolist(),
       "A0_bone_len_ratio_median":float(np.median(C.bone_lengths(X).sum(-1)/C.bone_lengths(G).sum(-1)))}
    if role=="TEST" and pop=="P_H":
        for n,Y in P.items():
            Yc=np.concatenate([Y[i] for i in ids])
            r[n+"_signed_hinge_bias_deg"]=(C.hinge_angle(Yc)-C.hinge_angle(G)).mean(0).round(2).tolist()
            r[n+"_bone_len_ratio_median"]=float(np.median(C.bone_lengths(Yc).sum(-1)/C.bone_lengths(G).sum(-1)))
    if pop=="P_W":
        Yc=np.concatenate([pickle.load(open("/ssd/nd/animcv-w158/preds/B.pkl","rb"))["outputs"]["normal"][i] for i in ids])
        r["B_signed_hinge_bias_deg"]=(C.hinge_angle(Yc)-C.hinge_angle(G)).mean(0).round(2).tolist()
    out[f"{pop}/{role}"]=r
out["hinge_order"]="L elbow, R elbow, L knee, R knee (interior angle; + = straighter than GT)"
print(json.dumps(out,indent=1)); open("/ssd/nd/animcv-w158/bias_diagnostic.json","w").write(json.dumps(out,indent=1))
