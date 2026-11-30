"""Summarize the locked evaluation sites and pair each model and density contrast."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2]/"results/ushcn_density/evaluation"
panels = [(name,17) for name in ("IDW","Poly2","Poly4","Heat","Matern2")]
panels += [(name,seed) for name in ("GRF256","GRF1024") for seed in (101,127)]
case = ["year","month","regime"]
points, times = [], []
locked_targets, training = {}, {}
for budget in (48,150,300):
    for name,seed in panels:
        base = root/str(budget)
        arm = json.loads((base/"runs"/f"{name}-{seed}.json").read_text())
        assert (arm["name"],arm["seed"]) == (name,seed)
        log = (base/"logs"/f"{name}-{seed}.log").read_text().splitlines()
        wall, = [float(line.split()[1]) for line in log if line.startswith("real ")]
        seen = set()
        peak = max(row["peak_rss_bytes"] for row in arm["rows"])/2**20
        for row in arm["rows"]:
            key = tuple(row[c] for c in case)
            assert key not in seen and row["budget"]==budget
            seen.add(key)
            test,train = row["test"],row["train"]
            assert len(set(test))==32 and len(set(train))==budget and set(test).isdisjoint(train)
            assert locked_targets.setdefault(key,test)==test
            assert training.setdefault((budget,key),train)==train
            if budget>48:
                lower = 48 if budget==150 else 150
                assert train[:lower] == training[lower,key]
            tags = dict(zip(case,key),model=name,budget=budget,seed=seed)
            fit = row["train_s"]+row["predict_s"]
            setup = arm["common_s"]+arm["setup_s"]
            times.append(dict(**tags,common=arm["common_s"],setup=arm["setup_s"],train=row["train_s"],
                              predict=row["predict_s"],standalone=setup+fit,amortized=setup/8+fit,
                              process=wall,peak_mib=peak,converged=row["selected_success"]))
            for vertex,sq,nlpd,km,hops in zip(test,row["sq"],row["nlpd"],row["km"],row["hops"],strict=True):
                points.append(dict(**tags,vertex=vertex,sq=sq,nlpd=nlpd,km=km,hops=hops))
        assert seen=={(y,m,g) for y in (2012,2014) for m in (1,7) for g in ("random","cluster")}
df = pd.DataFrame(points)
assert np.isfinite(df[["sq","nlpd","km","hops"]]).all().all()
def scores(frame, keys, observed=True):
    grouped = frame.groupby(keys,observed=observed)
    out = grouped.agg(mse=("sq","mean"),nlpd=("nlpd","mean"),targets=("sq","size"))
    out["rmse"] = np.sqrt(out.mse)
    return out

scores(df,["budget","regime","model","seed"]).to_csv(root/"seed_scores.csv")
# Average squared loss and log score at each identical site before any root or binning.
sites = df.groupby(["budget",*case,"model","vertex"],as_index=False).agg(
    sq=("sq","mean"),nlpd=("nlpd","mean"),km=("km","first"),hops=("hops","first"))
scores(sites,["budget","regime","model"]).to_csv(root/"pooled.csv")
split = scores(sites,["budget",*case,"model"]).reset_index()
for ref,keys,label in [(split[split.model=="IDW"],["budget",*case],"idw"),
                       (split[split.budget==48],[*case,"model"],"48")]:
    cols = ["rmse","nlpd"]
    split = split.merge(ref[keys+cols],on=keys,validate="many_to_one",suffixes=("",f"_{label}"))
    for c in cols:
        split[f"delta_{c}_{label}"] = split[c]-split.pop(f"{c}_{label}")
split.to_csv(root/"paired.csv",index=False)
# Regimes share a snapshot but may hold out different vertices.
mask_scores = split.set_index(["budget","year","month","model","regime"])[["rmse","nlpd"]]
(mask_scores.xs("cluster",level="regime")-mask_scores.xs("random",level="regime")).to_csv(root/"mask_contrasts.csv")
for variable,edges,labels in [("km",[0,100,200,np.inf],["<100","100–<200","≥200"]),
                             ("hops",[0,5,9,np.inf],["1–4","5–8",">8"])]:
    sites["bin"] = pd.cut(sites[variable],edges,right=False,labels=labels)
    scores(sites,["budget","regime","model","bin"],observed=False).to_csv(root/f"by_{variable}.csv")
geometry = sites[sites.model=="IDW"].copy()
for degree in (2,4):
    geometry[f"outside_poly{degree}"] = geometry.hops>2*degree
geometry.groupby(["budget",*case]).agg(targets=("vertex","size"),beyond4=("outside_poly2","sum"),
    beyond8=("outside_poly4","sum"),fraction_poly2=("outside_poly2","mean"),
    fraction_poly4=("outside_poly4","mean")).to_csv(root/"coverage.csv")
cost = pd.DataFrame(times)
cost.to_csv(root/"case_costs.csv",index=False)
groups = cost.groupby(["budget","regime","model"])
out = groups[["common","setup","train","predict","standalone","amortized","process"]].mean()
out["peak_mib"] = groups.peak_mib.max()
out["failed_selected"] = groups.converged.apply(lambda ok: (~ok).sum())
out.to_csv(root/"costs.csv")
