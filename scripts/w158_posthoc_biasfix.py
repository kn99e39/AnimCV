"""W158 post-hoc diagnostic (added after results; never used for verdicts): constant hinge-bias correction fitted on P_H/VAL_FIT, evaluated on VAL_SELECT and TEST. Runs on vislab70 (WHAM env) against /ssd/nd/animcv-w158."""
import sys, json, numpy as np
sys.path[:0]=["/ssd/nd/animcv-w158/repo/scripts"]
import w158_eval as E, w158_core as C, w158_data as D, w157_semantics as S
tr=E.load_tracks()
fit=[i for i,d in enumerate(tr) if d["pop"]=="P_H" and d["role"]=="VAL_FIT"]
G=np.concatenate([tr[i]["G"] for i in fit]); X=np.concatenate([tr[i]["X"] for i in fit])
bias=(C.hinge_angle(X)-C.hinge_angle(G)).mean(0)          # VAL_FIT only
def fix(P, delta):
    P=P.copy()
    for (a,b,c),dl in zip(C.HINGE, delta):
        u=P[:,a]-P[:,b]; v=P[:,c]-P[:,b]
        n=np.cross(u,v); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)
        R=D._rodrigues(n*np.deg2rad(dl))
        P[:,c]=P[:,b]+np.einsum("nij,nj->ni",R,v)
    return P
res={"bias_from_VAL_FIT_deg":bias.round(2).tolist()}
uidx=E.unit_index()
for pop,role in (("P_H","VAL_SELECT"),("P_H","TEST")):
    ids=[i for i,d in enumerate(tr) if d["pop"]==pop and d["role"]==role]
    Y={i:fix(tr[i]["X"],-bias) for i in ids}
    c0=E.collect(tr,ids,{i:tr[i]["X"] for i in ids},uidx); c1=E.collect(tr,ids,Y,uidx)
    lim0=c0["limb"]; e=lim0>=S.ERR_DEG; n=lim0<S.NORMAL_DEG
    res[f"{pop}/{role}"]={"A0_mpjpe":1000*c0["mpjpe"].mean(),"A0bias_mpjpe":1000*c1["mpjpe"].mean(),"A0_pa":1000*c0["pa"].mean(),"A0bias_pa":1000*c1["pa"].mean(),
      "A0_artic":float(np.nanmean(c0["artic"])),"A0bias_artic":float(np.nanmean(c1["artic"])),"A0bias_limb":float(np.nanmean(c1["limb"])),
      "A0bias_minus_A0":E.boot_diff(c0["seq"],1000*c1["mpjpe"],1000*c0["mpjpe"]),
      "erroneous_fixed_lt30":float((c1["limb"][e]<30).mean()),"normal_new_major":float((c1["limb"][n]>=30).mean())}
print(json.dumps(res,indent=1)); open("/ssd/nd/animcv-w158/biasfix_diagnostic.json","w").write(json.dumps(res,indent=1))
