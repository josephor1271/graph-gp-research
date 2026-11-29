"""Tabulate full-graph development costs and apply the frozen GRF gate per mask."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / "results/ushcn_full"
seeds = (17, 39, 61, 83)
walks = (64, 256, 1024)
expected = {(model, 17) for model in ("IDW", "Heat", "Poly2", "Poly4", "Matern2")}
expected.update((f"GRF{w}", s) for w in walks for s in seeds)
rows = []
process_times = []
for path in sorted((root / "runs").glob("*.json")):
    arm = json.loads(path.read_text())
    model, seed = arm["name"], arm["seed"]
    expected.remove((model, seed))
    log = (root / "logs" / f"{model}-{seed}.log").read_text().splitlines()
    wall, = [float(line.split()[1]) for line in log if line.startswith("real ")]
    process_times.append(dict(model=model,seed=seed,process_s=wall))
    cases = {(m, g) for m in (1, 7) for g in ("random", "cluster")}
    for row in arm["rows"]:
        cases.remove((row["month"], row["regime"]))
        assert len(row["sq"]) == len(row["nlpd"]) == 32
        fit = row["train_s"] + row["predict_s"]
        setup = arm["common_s"] + arm["setup_s"]
        rows.append(dict(model=model, seed=seed, regime=row["regime"],
                         mse=np.mean(row["sq"]), nlpd=np.mean(row["nlpd"]),
                         converged=row["selected_success"], common=arm["common_s"],
                         setup=arm["setup_s"], train=row["train_s"], predict=row["predict_s"],
                         standalone=setup+fit, amortized=setup/4+fit,
                         peak_MiB=row["peak_rss_bytes"]/2**20))
    assert not cases
assert not expected
pd.DataFrame(process_times).to_csv(root / "process_times.csv", index=False)
data = pd.DataFrame(rows)
per_seed = data.groupby(["regime", "model", "seed"])[["mse", "nlpd"]].mean()
per_seed["rmse"] = np.sqrt(per_seed["mse"])
per_seed.to_csv(root / "per_seed.csv")
means = data.groupby(["regime", "model"]).mean(numeric_only=True)
means["rmse"] = np.sqrt(means["mse"])
means["peak_MiB"] = data.groupby(["regime", "model"]).peak_MiB.max()
means.drop(columns=["seed"]).to_csv(root / "scores_costs.csv")
gates = []
for regime in ("random", "cluster"):
    reference = means.loc[(regime, "GRF1024")]
    selected = None
    for w in walks:
        model = f"GRF{w}"
        values = per_seed.loc[(regime, model)]
        row = means.loc[(regime, model)]
        delta = (row-reference)[["rmse", "nlpd"]]
        spread = (values.max()-values.min())[["rmse", "nlpd"]]
        passed = (row.converged == reference.converged == 1 and
                  abs(delta.rmse) <= .10 and abs(delta.nlpd) <= .05 and
                  spread.rmse <= .10 and spread.nlpd <= .05)
        if passed and selected is None:
            selected = w
        gates.append(dict(regime=regime, walks=w, delta_rmse=delta.rmse, delta_nlpd=delta.nlpd,
                          range_rmse=spread.rmse, range_nlpd=spread.nlpd, passed=passed))
    print(regime, "qualified walks:", selected)
table = pd.DataFrame(gates)
table.to_csv(root / "gates.csv", index=False)
print(table.to_string(index=False))
