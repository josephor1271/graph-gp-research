"""Replay pinned PR17/22 controls from an external ignored results archive."""
import json
import os
import subprocess
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import experiment_learned_kernel_numerical_learning as learning

prior = learning.prior
OUT = Path(__file__).resolve().parent / "results/scalable_road"
HIGH_SHA = "122cd943a96ceb1472fe8e0312227614d61eca56e5c123c75074959e0b243a70"
assert prior.sha((OUT / "experiment_higher_degree_scaling.py").read_bytes()) == HIGH_SHA
sys.path.insert(0, str(OUT))
import experiment_higher_degree_scaling as high


def archive():
    return Path(os.environ["ROAD_ARCHIVE"])


def replay():
    old = archive() / "learned_kernel_scaling_final"
    higher = archive() / "higher_degree_scaling"
    protocol = json.loads((old / "protocol.json").read_text())
    sources = protocol["sources"]
    for directory, expected in zip((prior.CORE, prior.UPSTREAM), protocol["upstream"], strict=True):
        assert subprocess.check_output(["git","-C",str(directory),"rev-parse","HEAD"], text=True).strip() == expected
    assert protocol["settings"] == dict(probes=32, lanczos=16, cg=.0001, maxCG=1000, degree=6,
                                        J=3, halt=.5, lr=.05, decay=.01, threads=4, workers=4)
    selection = json.loads((higher / "selection.json").read_text())
    assert selection["W"] == 4096 and selection["budget"] == [128,24]
    checks = {}
    for label, entries in [("17", sources), ("22", {name: digest for digest, name in
            (line.split() for line in (higher / "freeze.sha").read_text().splitlines())})]:
        checks[label] = {}
        for name, expected in entries.items():
            path = OUT / name if name == "experiment_higher_degree_scaling.py" else Path(name)
            if name.startswith("results/"):
                path = archive() / Path(name).relative_to("results")
            checks[label][name] = dict(expected=expected, current=prior.sha(path.read_bytes()))
    assert all(v["current"] == v["expected"] for entries in checks.values() for v in entries.values())
    assert (higher / "n5000_r0_J5_W4096.json").is_file()
    with patch.object(prior, "OUT", OUT):
        graph, ys, train, test, scales, directory, fingerprint, _ = prior.inputs(5000, 0)
    reference = json.loads((old / "n5000_r0_0_Poly_W0_100.json").read_text())
    assert reference["fingerprint"] == fingerprint
    rows = []
    for name, path, budget in [
        ("Poly2", old / "n5000_r0_0_Poly_W0_100", (32, 16)),
        ("Poly4", higher / "final_5000_0_0_0", (128, 24)),
        ("J5", higher / "final_5000_0_0_4096", (128, 24)),
    ]:
        saved = json.loads(path.with_suffix(".json").read_text())
        checkpoint = path.with_suffix(".pt")
        digest = prior.sha(checkpoint.read_bytes())
        if "checkpoint_sha" in saved:
            assert saved["checkpoint_sha"] == digest
        state = torch.load(checkpoint, weights_only=True)
        if name == "Poly2":
            model, _ = prior.construct(graph, train, ys[0], "Poly", 0, directory, 0)
        else:
            with patch.object(high, "OUT", higher):
                matrices, _ = high.walks(graph, 0, 4096 if name == "J5" else 0)
            model = high.model4(graph, train, ys[0], matrices)
        model.load_state_dict(state["model"])
        with learning.inference(*budget):
            mean, residual = learning.prediction(model, train, test, ys[0])
        rmse = float(scales[0] * (mean - ys[0, test]).square().mean().sqrt())
        torch.testing.assert_close(mean, state["mean"], atol=2e-3, rtol=1e-8)
        assert abs(rmse - saved["rmse"]) < 2e-4 and residual <= 2e-4
        rows.append(dict(arm=name, checkpoint_sha=digest, archived=saved["rmse"], rmse=rmse,
                         residual=residual, max_mean_error=(mean-state["mean"]).abs().max().item()))
    (OUT / "continuity.json").write_text(json.dumps(dict(sources=checks, endpoints=rows), indent=2))
    print(rows)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    replay()
