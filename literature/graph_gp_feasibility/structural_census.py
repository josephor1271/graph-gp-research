"""Reproduce the structural census without fitting, teacher draws, or traffic flows."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra

BASE = Path(__file__).resolve().parent
EXPECTED_ADJ = "4ff444b34f2280c9c9be22c5cc2bc62ec16cc13c09b24b3c9b02975a38805fbe"
EXPECTED_META = "57c5edb5e6f1d1802440426f2bd07f54d812859135989c740ab96b1448b087ee"
SHAPES = {5000: (50, 100), 10000: (100, 100), 25000: (125, 200), 50000: (200, 250)}
DATES = ("2019-01-15 08:00", "2019-04-17 02:00", "2019-07-21 13:00")
INVALID_COUNTS = (189, 129, 118)
EXACT_BLIND_4 = {"random": [52, 59, 58], "regional": [567, 636, 657]}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def graph_from_edges(n, first, second):
    n_edges = len(first)
    coordinates = np.r_[first, second], np.r_[second, first]
    return sp.csr_matrix((np.ones(2 * n_edges, dtype=bool), coordinates), shape=(n, n))


def graph_and_mask(n, replicate, regional):
    # Structural operations from experiment_grf_large_synthetic.graph_data and
    # experiment_learned_kernel_scaling.inputs at 669253b. The coordinate draw
    # is necessary to advance the RNG to the same optional diagonal-edge draw.
    height, width = SHAPES[n]
    rng = np.random.default_rng(731000 + n + 100000 * replicate)
    rng.uniform(-.15, .15, (n, 2))
    nodes = np.arange(n).reshape(height, width)
    first = np.concatenate([nodes[:, :-1].ravel(), nodes[:-1, :].ravel()])
    second = np.concatenate([nodes[:, 1:].ravel(), nodes[1:, :].ravel()])
    diagonal = rng.random((height - 1) * (width - 1)) < .1
    first = np.concatenate([first, nodes[:-1, :-1].ravel()[diagonal]])
    second = np.concatenate([second, nodes[1:, 1:].ravel()[diagonal]])
    order = np.random.default_rng(751000 + n + 100000 * replicate).permutation(n)
    if regional:
        # experiment_confirmatory_road.score; 5K R1 only.
        band = (np.arange(n) % 100 >= 44) & (np.arange(n) % 100 < 56)
        return graph_from_edges(n, first, second), order[~band[order]][:n//4], np.flatnonzero(band)
    return graph_from_edges(n, first, second), order[:n//4], order[n//4:n//2]


def root_support(graph, observed, degree):
    n = graph.shape[0]
    padded = graph + sp.eye(n, dtype=bool, format="csr")
    frontier = sp.eye(n, dtype=bool, format="csr")[observed]
    for _ in range(degree):
        frontier = (frontier @ padded).tocsr()
    return frontier


def support_volume(graph, flags):
    induced = graph[flags][:, flags].nnz // 2
    incident = int(graph[flags].nnz) - induced
    return int(flags.sum()), induced, incident


def measure(graph, observed, query, depth):
    n = graph.shape[0]
    root = root_support(graph, observed, depth)
    structural = (root @ root.T).tocsr()
    support2d = dijkstra(graph, directed=False, indices=observed, min_only=True,
                         unweighted=True, limit=2 * depth) <= 2 * depth
    support_d = np.asarray(root.getnnz(axis=0)).ravel() > 0
    n_active, e_active, e_incident = support_volume(graph, support_d)
    n_active_2d, e_active_2d, _ = support_volume(graph, support2d)
    n_obs_comps, obs_labels = connected_components(structural, directed=False)
    obs_counts = np.bincount(obs_labels)
    n_g, labels = connected_components(graph, directed=False)
    unreachable = ~np.isin(labels[query], np.unique(labels[observed]))
    return dict(
        n=n, e=graph.nnz//2, m=len(observed), u=len(query), d=depth,
        n_components_graph=n_g, n_isolates=int((graph.getnnz(axis=1)==0).sum()),
        largest_graph_component=int(np.bincount(labels).max()),
        n_active=n_active, e_active=e_active, e_incident=e_incident,
        n_active_2d=n_active_2d, e_active_2d=e_active_2d,
        n_active_fraction=n_active/n, e_active_fraction=e_active/(graph.nnz/2),
        covariance_action_sparse_size_fraction=(n_active+2*e_active)/(n+graph.nnz),
        n_components_observations=n_obs_comps, largest_component_observations=int(obs_counts.max()),
        singleton_observation_components=int(np.count_nonzero(obs_counts == 1)),
        observations_in_non_singleton_components=int(obs_counts[obs_counts > 1].sum()),
        sum_cubed_component_sizes=int((obs_counts.astype(np.int64) ** 3).sum()),
        observed_component_sizes=",".join(map(str, sorted(obs_counts, reverse=True))),
        structural_root_nnz=root.nnz, structural_B_nnz=structural.nnz,
        structural_B_density=structural.nnz/len(observed)**2,
        targets_in_range=int(support2d[query].sum()), targets_out_of_range=int((~support2d[query]).sum()),
        targets_disconnected=int(unreachable.sum()),
        observed_id_sha256=hashlib.sha256(np.asarray(observed,dtype="<i8").tobytes()).hexdigest(),
        query_id_sha256=hashlib.sha256(np.asarray(query,dtype="<i8").tobytes()).hexdigest(),
    )


def largest_input(adj_path, meta_path):
    assert digest(adj_path) == EXPECTED_ADJ and digest(meta_path) == EXPECTED_META
    coords = pd.read_csv(meta_path)
    assert np.array_equal(coords.ID2, np.arange(8600)) and coords.ID.is_unique
    adjacency = np.load(adj_path, mmap_mode="r")
    assert adjacency.shape == (8600, 8600)
    graph = sp.csr_matrix(adjacency, dtype=bool)
    graph.setdiag(False)
    graph.eliminate_zeros()
    graph = (graph + graph.T).tocsr()
    assert graph.nnz == 243518
    lat, lon = np.deg2rad([coords.Lat.to_numpy(), coords.Lng.to_numpy()])
    points = np.column_stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    lat, lon = np.deg2rad([34.0522, -118.2437])
    center = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    disk = np.linalg.norm(points - center, axis=1) <= 2 * np.sin(28/(2*6371))
    return graph, disk


def lower_upper_vertices(graph, candidate_s, budget, degree, m):
    support = root_support(graph, candidate_s, degree).tocsc()
    centers_per_vertex = support.getnnz(axis=0)
    # At most budget candidates are omitted from the selected train mask.
    # Charge one unit of each lost vertex to each absent source reaching it.
    # The total loss charges are bounded by the largest budget support sizes.
    possible = centers_per_vertex > 0
    certain = centers_per_vertex > budget
    omitted_support_sizes = np.sort(np.asarray(support.getnnz(axis=1)))[-budget:]
    total_charge = int(omitted_support_sizes.sum())
    loss_cost = np.cumsum(np.sort(centers_per_vertex[possible & ~certain]))
    worst_lost = int(np.searchsorted(loss_cost, total_charge, side="right"))
    return max(m, int(possible.sum()) - worst_lost), possible, certain


def bounds(graph, ordered_observed, candidate_query, invalid, degree, n_query):
    n_train = 512
    candidates = ordered_observed[:n_train+invalid]
    lower, possible_active, certain_active = lower_upper_vertices(graph, candidates, invalid, degree, n_train)
    _, e_hi, _ = support_volume(graph, possible_active)
    _, e_lo, _ = support_volume(graph, certain_active)
    inner_lower, inner_possible, _ = lower_upper_vertices(graph, candidates, invalid, degree-1, n_train)
    # All edges incident to the actual (degree-1)-hop neighborhood are
    # internal to the degree-hop neighborhood, and each has two ends.
    inner_degrees = np.sort(graph.getnnz(axis=1)[inner_possible])
    e_lo = max(e_lo, (int(inner_degrees[:inner_lower].sum())+1)//2)
    _, possible_cov, certain_cov = lower_upper_vertices(graph, candidates, invalid, 2 * degree, n_train)
    return dict(
        possible_training_candidates=len(candidates), possible_query_candidates=len(candidate_query),
        historic_n_active_lower=lower, historic_n_active_upper=int(possible_active.sum()),
        historic_e_active_lower=e_lo, historic_e_active_upper=e_hi,
        historic_covered_targets_lower=max(0, n_query-int((~certain_cov[candidate_query]).sum())),
        historic_covered_targets_upper=min(n_query, int(possible_cov[candidate_query].sum())),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adjacency", type=Path, default=BASE/"ca_rn_adj.npy")
    parser.add_argument("--metadata", type=Path, default=BASE/"ca_meta.csv")
    parser.add_argument("--out", type=Path, default=BASE/"structural_census.csv")
    args = parser.parse_args()
    rows = []
    for n in SHAPES:
        for replicate in range(3):
            for regional in [False, True] if (n, replicate) == (5000, 1) else [False]:
                graph, observed, query = graph_and_mask(n, replicate, regional)
                for degree in (2, 4):
                    rows.append(dict(dataset="synthetic_road", status="exact", replicate=replicate,
                                     mask="regional" if regional else "random", date="",
                                     **measure(graph, observed, query, degree)))

    regional_d2, = [row for row in rows if row["mask"] == "regional" and row["d"] == 2]
    assert regional_d2["targets_out_of_range"] == 271
    assert regional_d2["u"] == 600

    graph, disk = largest_input(args.adjacency, args.metadata)
    for replicate, (date, invalid) in enumerate(zip(DATES, INVALID_COUNTS)):
        order = np.random.default_rng(918001 + replicate).permutation(graph.shape[0])
        for mask in ("random", "regional"):
            if mask == "random":
                observed_order = order
                query_order = order[512:]
                candidate_query = order[512:1536+invalid]
            else:
                observed_order = order[~disk[order]]
                query_order = order[disk[order]]
                candidate_query = query_order[:1024+invalid]
            observed = observed_order[:512]
            query = query_order[:1024]
            for degree in (2, 4):
                row = dict(dataset="LargeST", status="exact_graph_proxy_mask", replicate=replicate,
                           mask=mask, date=date, unavailable_invalid_ids=invalid,
                           geo_disk_count=int(disk.sum()), **measure(graph, observed, query, degree),
                           **bounds(graph, observed_order, candidate_query, invalid, degree, len(query)))
                exact = 1024 - EXACT_BLIND_4[mask][replicate]
                if degree == 2:
                    assert row["historic_covered_targets_lower"] <= exact <= row["historic_covered_targets_upper"]
                    row["historic_exact_covered_targets_2d"] = exact
                    row["historic_covered_targets_lower"] = exact
                    row["historic_covered_targets_upper"] = exact
                else:
                    # Coverage increases with radius. The historical report
                    # also says at least 43 random queries are disconnected.
                    row["historic_covered_targets_lower"] = max(row["historic_covered_targets_lower"], exact)
                    if mask == "random":
                        row["historic_covered_targets_upper"] = min(row["historic_covered_targets_upper"], 1024-43)
                rows.append(row)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} graph-mask-degree rows to {args.out}")


if __name__ == "__main__":
    main()
