"""Cross-check the audited core in the existing PR traffic environment."""
import subprocess
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from grf_gp import sampler

from verify_moments import paths


def verify():
    checkout = Path(sampler.__file__).resolve().parents[2]
    pin = "268fff9a3724cdd480dce4b2946068d8211b4f30"
    assert subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"],
                                   text=True).strip() == pin
    subprocess.run(["git", "-C", checkout, "diff", "--quiet", pin, "--", "src/grf_gp"],
                   check=True)
    rows = [[(0, 1), (1, -1)], [(0, -2), (1, 0), (2, 1)], []]
    crow = np.array([0, 2, 5, 5])
    cols = np.array([j for slots in rows for j, _ in slots])
    values = np.array([a for slots in rows for _, a in slots], dtype=float)
    sampler._init_worker(crow, cols, values)
    checked = 0
    for start in range(len(rows)):
        for _, choices, deposits in paths(rows, start, 2, Fraction(1, 2)):
            # A final .75 / slot 0 permits the unused transition after the last deposit.
            rng = Mock()
            rng.random.side_effect = [0. if slot < 0 else .75 for slot in choices] + [.75]
            rng.integers.side_effect = [slot for slot in choices if slot >= 0] + [0]
            with patch.object(sampler.np.random, "default_rng", return_value=rng):
                actual = sampler._run_walks(np.array([start]), 1, .5, 3, 42, False)
            for entries, (vertex, load) in zip(actual, deposits, strict=True):
                expected = {} if vertex == -1 else {(start, vertex): load}
                assert entries == expected, (choices, entries, expected)
            checked += 1
    # Verify the public call's averaging, effective base seed, and chunk offsets.
    matrix = torch.sparse_csr_tensor(crow, cols, values, size=(3, 3))
    walks = 7
    actual = sampler.GRFSampler(matrix, walks, .5, 3, seed=0, n_processes=2, use_tqdm=False)()
    expected = np.zeros((3, 3, 3))
    for chunk, nodes in enumerate(np.array_split(np.arange(3), 2)):
        steps = sampler._run_walks(nodes, walks, .5, 3, 42 + chunk, False)
        for length, entries in enumerate(steps):
            for (i, j), total in entries.items():
                expected[length, i, j] = total / walks
    for operator, step in zip(actual, expected, strict=True):
        np.testing.assert_allclose(operator.sparse_csr_tensor.to_dense().numpy(), step,
                                   rtol=1e-14, atol=0.)
    print(f"pinned core: {checked} retained path outcomes and public W=7 aggregation passed")


if __name__ == "__main__":
    verify()

