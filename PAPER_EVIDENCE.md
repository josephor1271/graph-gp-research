# Paper evidence ledger

Exploratory research frozen on December 2, 2026, at the integration of PR #32. This is a claim ledger and figure plan for manuscript preparation. The proofs and original experiment records remain in their source locations. Reproduction commands here replay saved evidence or check formulas in a scratch copy. They were not used to launch fits in this consolidation.

## Strongest defensible contributions

1. **An accuracy-matched runtime comparison against shifted GRF.** On the two LargeST development dates and both original masks, deterministic Poly2 was 28–55% quicker standalone and 26–53% quicker amortized than the fastest tested shifted GRF with median RMSE within the prespecified 1% margin. A single archived 5K low-degree H road case also met the criterion. Treat this as matched-coordinate evidence for the tested budgets and implementation. The two-bank April random median conceals opposite deviations outside the margin. [E1](#evidence-and-replay)
2. **An explanation and control for representation-induced walk error.** Shifting from the normalized Laplacian $L$ to $A=I-L$ preserves the exact polynomial root. For the pinned uniform-slot sampler with fixed coefficients, regular-graph variance can grow quadratically in degree for $L$ while remaining bounded for $A$. The fixed-coordinate LargeST comparisons show a large corresponding reduction in sampled Gram error. With matched learning coordinates, shifted GRF comes close to Poly2 in held-out RMSE. Adjacency-based GRFs are prior work, and the contribution here is the exact mechanism and the controlled comparison. [T1](#exact-statements-and-assumptions) · [E2](#evidence-and-replay)
3. **A design-uniform prediction degree bound under a specified teacher.** The cycle theorem quantifies when a low-degree polynomial cannot preserve relative latent prediction risk, for a fixed Gaussian teacher with known parameters and measurement noise. Its arithmetic consequence compares particular representations with parameters fixed. Under the last independent review, the narrow combination of the loss, quantifiers and degree bounds is the best candidate theoretical contribution. Priority and transfer beyond the theorem remain open. [T3–T4](#exact-statements-and-assumptions) · [E3](#evidence-and-replay)
4. **A benchmark with a negative result against stronger alternatives.** The GRF runtime comparison is compatible with both exact sparse-precision Matérn powers beating Poly2 in RMSE and total runtime on all six original LargeST development splits. Geographic IDW had lower RMSE on all six and led the regional masks. Include this evidence near the favorable matched-GRF result. [E4](#evidence-and-replay)

Use **Laplacian-GRF** for historical PR #17 and PR #29 J3 and the pinned PR #23 operator comparison. Use **shifted GRF** for the $I-L$ arm in PR #31 and the training-only budget comparison in PR #32. PR #31's same-budget shifted learning used one date and one bank per mask. PR #32 supplies the accuracy-matched runtime evidence with two dates and two fresh banks. The historical runs through 50K establish runtime versus Laplacian-GRF on those synthetic graphs only. The shifted comparison has no 50K evidence. [E1–E2 and E5](#evidence-and-replay)

## Exact statements and assumptions

### T1. Walk moments, Gram bias and representation

Let $M$ be a finite real symmetric matrix, represented by stored weighted slots with off-diagonal support on a graph, and let $f_i$ be the transpose of row $i$ of $F=\sum_{t=0}^m\alpha_t M^t$ with fixed real coefficients. For each start, average $W\ge1$ iid capped, importance-corrected prefix walks, and assume independent draws at different starts. Write $\widehat f_i$ for the average row and $C_i$ for the covariance of the complete one-walk feature. In exact arithmetic, $\mathbb E\widehat f_i=f_i$, $\operatorname{Cov}(\widehat f_i)=C_i/W$ and
$$
\mathbb E[\widehat F\widehat F^\top]=FF^\top+\frac{\operatorname{diag}_i(\operatorname{tr}C_i)}{W}.
$$
The proposal must give positive probability to the weighted slots whose contribution it estimates. The moments account for shared prefixes within a walk. All degree and variance assertions below refer to this sampler and fixed coefficients. [Task A, §§1–4](theory/task_a/DERIVATIONS.md) · [Independent review](theory/task_a/REVIEW.md)

For a unique-slot CSR matrix, cap two and uniform-slot choice with survival $q\in(0,1)$, put $H_{ij}=m_i M_{ij}^2/q$, where $m_i$ counts stored slots in the row. A zero row gives zero propagated moments. With all vectors below indexed by start $i$, the trace is
$$
\begin{aligned}
D_i={}&\alpha_1^2\big[(H\mathbf1)_i-\|M_{i,:}\|^2\big]\\
&+2\alpha_1\alpha_2\big[(H\operatorname{diag}M)_i-\langle M_{i,:},(M^2)_{i,:}\rangle\big]\\
&+\alpha_2^2\big[(H^2\mathbf1)_i-\|(M^2)_{i,:}\|^2\big].
\end{aligned}
$$
On a simple unweighted $d$-regular graph with $d\ge1$, take normalized adjacency $A$, $L=I-A$, $\tau_i=(A^3)_{ii}$, $\kappa_i=(A^4)_{ii}$ and $t=(d+1)^2/(dq)$. These are the three entries $V_1,V_{12},V_2$ contracted with $(\alpha_1^2,2\alpha_1\alpha_2,\alpha_2^2)$.

| Sampled matrix | $V_1$ | $V_{12}$ | $V_2$ |
|---|---|---|---|
| $A$ | $1/q-1/d$ | $-\tau_i$ | $1/q^2-\kappa_i$ |
| $L$ | $t-1-1/d$ | $t-1-3/d+\tau_i$ | $t^2-1-6/d+4\tau_i-\kappa_i$ |

Use $b=(b_0,b_1,b_2)$ for $L$ and $\alpha=(b_0+b_1+b_2,-b_1-2b_2,b_2)$ for $A$. As $d\to\infty$ with $b,q$ fixed, the trace under $L$ is $\Theta(d^2)$ if $b_2\ne0$, $\Theta(d)$ if $b_2=0,b_1\ne0$, and zero for a constant root. Under $A$ the trace tends to $\alpha_1^2/q+\alpha_2^2/q^2$. Weighted irregular cases use $H$ directly. At an isolated LargeST vertex, $L$ has a zero row and $A_{ii}=1$, both exact roots equal $b_0e_i$, and at $q=1/2$ the $A$ trace is $\alpha_1^2+2\alpha_1\alpha_2+3\alpha_2^2$. The ideal variance law does not assert that a finite seeded Gram or learned predictor realizes its expectation. [Representation proof and enumerations](GRF_REPRESENTATION.md) · [E2](#evidence-and-replay)

### T2. Conditional predictive risk from sampled rows

Let $X=F_{S,:}$, $Z=\widehat F_{S,:}$, $B=XX^\top+\nu I$, $G=X^\top B^{-1}$ and $\widehat G=Z^\top(ZZ^\top+\nu I)^{-1}$. Assume $\nu>0$, a fixed graph and polynomial, distinct training indices, and a test vertex $i\notin S$ with fresh walks independent of $(Z,y)$. The true model for this result uses independent $u\sim N(0,I)$, $\epsilon\sim N(0,\nu I)$, $y=Xu+\epsilon$, $g_i=f_i^\top u$, and walk banks independent of the Gaussian draws. Put $m_i=f_i^\top Gy$ and $\widehat m_i=\widehat f_i^\top\widehat G y$. Then
$$
\mathbb E_{\rm test}\left[(\widehat m_i-m_i)^2\mid Z,y\right]
  =\left[f_i^\top(\widehat G-G)y\right]^2+
    \frac{(\widehat G y)^\top C_i(\widehat G y)}{W}.
$$
Integrating over $y\mid Z$ gives $\|B^{1/2}(\widehat G-G)^\top f_i\|^2+W^{-1}\operatorname{tr}(C_i\widehat G B\widehat G^\top)$. Add the true posterior latent variance to obtain latent MSE. Exact test rows with sampled training use $F_{U,:}Z^\top$ and remove the conditional test term. The mean-kernel GP with $FF^\top+\operatorname{diag}(D)/W$ has a different training solve. Data-dependent fitted weights, test/training couplings, and reused observations do not satisfy this unconditional averaging argument without further conditions. [Proof and four estimands](theory/task_a/PREDICTIVE_RISK.md) · [Independent review](theory/task_a/PREDICTIVE_RISK_REVIEW.md) · [E6](#evidence-and-replay)

### T3. Locality, explained information and relative certificate

Take an undirected weighted graph and a real symmetric one-hop Laplacian $L$. Let $g\sim N(0,K)$ with known zero mean and observe $y_S=g_S+\epsilon_S$ with independent centered $\epsilon_S\sim N(0,\nu I)$, $\nu>0$. For disjoint $i,S$, write $B=K_{SS}+\nu I$, $k_i=K_{Si}$, $w_i=B^{-1}k_i$, $I_i=k_i^\top B^{-1}k_i$ and $s_i^2=K_{ii}-I_i$. For any fixed working PSD covariance $P$ using the same noise, let $\tilde w_i=(P_{SS}+\nu I)^{-1}P_{Si}$. Its latent risk is $s_i^2+E_i$, where $E_i=\|B^{1/2}(\tilde w_i-w_i)\|^2$. The best-linear comparison requires only centered independent errors with covariance $\nu I$. The Bayes oracle used here requires the Gaussian or linear-conditional-mean assumption.

If $P$ is a polynomial of degree $r$ in $L$ and $d(i,S)>r$, its cross row is zero and $E_i=I_i$. For $P=q_m(L)^2$ the radius is at most $2m$. A cap-$m$ walk Gram also has zero cross rows beyond $2m$ for every $W$. For a target set $U$, let $\Pi_r$ project onto the column span of all $(L^j)_{US}$, $0\le j\le r$. The mean integrated excess of a polynomial posterior, even with data-dependent coefficients, is at least $|U|^{-1}\|(I-\Pi_r)K_{US}B^{-1/2}\|_F^2$. The achievable projection can still violate a shared coefficient or PSD constraint. [Proof and residual identity](theory/task_b/DERIVATIONS.md) · [Counterexamples](theory/task_b/COUNTEREXAMPLES.md)

For joint true and working covariances $J,\widetilde J$ of $(g_i,y_S)$, assume $s_i^2>0$ and $lJ\preceq\widetilde J\preceq uJ$ with $0<l\le u$. Then $E_i/s_i^2\le(u-l)^2/(4ul)$. For a strictly positive spectral teacher $K=h(L)$, the relative root error $|q_m/\sqrt h-1|\le\varepsilon<1$ on the graph spectrum, with the same observation noise, gives $E_i/s_i^2\le(2\varepsilon/(1-\varepsilon^2))^2$ on every design. The constant belongs to the Kantorovich/Wielandt family. [Proof, §3](theory/task_b/DERIVATIONS.md) · [E3/E7](#evidence-and-replay)

### T4. Finite-cycle degree theorem and arithmetic consequence

For $C_n$, $n\ge3$, take $L=I-(S+S^\top)/2$ for cyclic shift $S$. Let the Gaussian teacher be $K=c(aI+L)^{-2}$ with $a>0$ and $K_{ii}=1$, with the known mean and common independent Gaussian noise variance $\nu>0$ of T3. Let $m_*$ be the least degree of a single root $q$ with working covariance $q(L)^2$ for which $E_i/s_i^2\le\eta$ for **every** observation set and disjoint target, $\eta>0$. Put
$$
\ell=1/\operatorname{arcosh}(1+a),\quad D=\lfloor n/2\rfloor,\quad
H=\tfrac{\ell}{2}\log\frac{1+\eta}{(1+\nu)\eta},\quad
\varepsilon_\eta=\frac{\sqrt{\eta}}{\sqrt{1+\eta}+1}.
$$
Then
$$
\max\{0,\min(\lceil D/2\rceil,\lceil (H-1)/2\rceil)\}
\le m_*\le
\min\{D,\lceil\ell\,\operatorname{arcosh}(1/\varepsilon_\eta)\rceil-1\}.
$$
The necessity argument allows a different polynomial per split. When $2m+1\le D$, the observation at distance $2m+1$ forces relative excess at least $\exp[-2(2m+1)/\ell]/(1+\nu-\exp[-2(2m+1)/\ell])$. The sufficiency construction uses the same reciprocal Chebyshev polynomial for all designs, with relative root error at most $\operatorname{sech}((m+1)/\ell)$. Finite spectral interpolation caps the upper bound at $D$. At fixed $\nu$ and small $\eta$, the order before diameter saturation is $\ell\log(1/\eta)$ up to integer terms. Use the finite bracket when the lower logarithm is small.

For $\ell=n/12$ and fixed $\nu=\eta=0.1$, the uniform order is $\Theta(n)$ in root degree. A standard full-vector one-hop recurrence has order $n^2$ real arithmetic per generic covariance action in that regime. The exact teacher precision $c^{-1}(aI+L)^2$ is cyclic pentadiagonal and the noisy posterior-mean system admits bounded-width elimination, with $O(n)$ real arithmetic and storage at fixed parameters. This is representation-specific arithmetic. It excludes optimization, arbitrary fast filtering algorithms, numerically stable runtime, and general graphs with fill. [Proof, §§5–7](theory/task_b/DERIVATIONS.md) · [Independent finite-cycle review](theory/task_b/REVIEW.md) · [E3](#evidence-and-replay)

## Recommended paper exhibits

| Placement | Exhibit | Evidence |
|---|---|---|
| Main figure 1 | Paired accuracy–runtime scatter with individual runs and medians on each LargeST mask/date. Lead with shifted GRF W512/W128 at the observed accuracy matches. Keep lower W256 random as a distinct learning result. Mark the practical 1% margin in the caption and include amortized ratios in the table. | E1 |
| Main figure 2 | Matched physical coordinates, observed-Gram error and held-out RMSE under exact, Laplacian and shifted features. Plot the three saved banks per endpoint with no pooled pseudo-replication. Put same-budget learning on a separate panel. | E2 and E6 |
| Main figure 3 | Finite-cycle necessary and sufficient degree brackets versus correlation scale or cycle size, with the exact singleton refinement visibly labeled as a lower bound. Identify when degree meets the diameter cap. An inset can contrast blind coverage with explained information. | E3 and E7 |
| Main table 1 | Per-split RMSE excess, fastest accuracy-matched walk count, paired standalone and amortized time ratios, and both bank scores. Include the 5K road transfer as a separate row. | E1 |
| Main table 2 | Negative comparisons with strong alternatives on the original LargeST design and the confirmed H/M/L road study. Show matched RMSE and time in separate panels and give the regional IDW comparison equal visibility. | E4 and E8 |
| Appendix | Historical Laplacian-GRF scaling through 50K, numerical qualification, alternative heat/degree fits, exact-versus-iterative endpoint replay, finite-bank effects per seed, station data, and hybrid failure. Use the prespecified regimes and preserve excluded or unqualified arms. | E2, E4–E10 |

For a theory appendix, retain the blocked-prediction residual and PSD feasibility distinction, the Chebyshev heat and Matérn constructions, and the conditional-information result for regional holdouts. For a methods appendix, retain the finite-walk and exact-test-row estimands, the diagonal API audit, and the LargeST versus road sparsity and factor-fill comparison. [Task B derivations](theory/task_b/DERIVATIONS.md) · [Task A risk](theory/task_a/PREDICTIVE_RISK.md) · [Diagonal audit](theory/task_a/DIAGONAL_AUDIT.md) · [Factor fill](LARGEST_MECHANISM.md)

## Evidence and replay

The IDs below exhaust the proposed numerical comparisons above. Use repository-root paths in a scratch checkout of merge commit `5221199` and the traffic environment in [REPRODUCTION.md](REPRODUCTION.md). Restore inputs from the checksum-verified archive. Set `A` to its absolute path and `PY` to the pinned traffic Python. Set `scratch=$(mktemp -d)` and copy the named reporter and its input files into the corresponding subdirectory. Reporters read and write beside the script. Run commands from the scratch Git root. Use the pinned Python wherever NumPy, SciPy, Torch or Matplotlib is needed. The theorem commands are the existing finite verification checks. Runtime comparisons use saved process times.

| ID | Quantitative claim or supporting exhibit | Archived source and verification |
|---|---|---|
| E1 | PR #32 used 294 fixed-state screen comparisons and 28 sparse fits. Four LargeST paired medians matched within 1%, at W512 random and W128 regional. Poly2 used 0.451–0.724 of standalone and 0.473–0.741 of amortized time. The 5K H W16 check gave 0.61507 vs 0.61635 RMSE and 5.01 vs 8.58 standalone seconds. Show both April W512 banks and the Pareto points. | `$A/active/results/grf_budget/{screen_*.json,fit_*.json,n*_s*/,frontiers.png,tables.py,handoff.tar.gz}` and `GRF_BUDGET_SELECTION.json`. Run `"$PY" -B "$scratch/grf_budget/tables.py"`. [Report and numeric gates](GRF_BUDGET_RESULTS.md) |
| E2 | PR #31 fixed-coordinate Poly2-root median relative observed-Gram error fell by about 740× random and 2,040× regional, with all 36 paired Gram comparisons improved across roots. The January shifted learning scores were within 0.41% of Poly2 on the two masks. Keep standalone and amortized measured curves distinct from fixed-coordinate costs. | `$A/active/results/grf_representation/{fixed.json,fit_*.json,tables.py,bundle.py}`. Run `python3 "$scratch/grf_representation/tables.py"` and `python3 "$scratch/grf_representation/bundle.py"` in the scratch copy. The latter checks all 36 pairs and writes a new scratch bundle. The reduction factors are ratios of the pooled within-mask medians for the two representations in `fixed.json`. Formula check `"$PY" -B -c 'import torch; from experiment_grf_representation import check_enumeration; torch.set_default_dtype(torch.float64); check_enumeration()'`. [Report](GRF_REPRESENTATION.md) |
| E3 | At $n=256,\ell=n/12,\nu=\eta=.1$, the exact singleton refinement rules out degree below 25 and the global certificate gives degree 54. The oracle correction with 15 exact modes certifies local degree 12 at the same tolerance. Neither endpoint is an estimate of the minimum degree. The cost statement is arithmetic. | `theory/task_b/{DERIVATIONS,REVIEW}.md` and `theory/hybrid_pilot/reproduce.py`. Restore the PR #23 road input from the exploration handoff under `results/operator_pilot/final/n36_r12`. Run `"$PY" -B theory/task_b/verify_bounds.py`, `"$PY" -B theory/task_b/verify_review.py`, and `"$PY" -B theory/hybrid_pilot/reproduce.py`. |
| E4 | PR #29 retained the full 8,600-node weighted California graph. Both Matérn powers beat Poly2 on RMSE and total cost in all six splits. IDW beat Poly2 on all six and won all three regional splits. Outside-four-hop counts span 52–59 random and 567–657 regional out of 1,024. | `$A/active/results/largest/{provenance.json,qualification.json,laplacian.npz,development.npz,case_*.json,tables.py,verify.py}`. Run `python3 "$scratch/largest/tables.py"` and `PYTHONPATH=. "$PY" -B "$scratch/largest/verify.py"`. [Results](LARGEST_PILOT.md) |
| E5 | Historical Laplacian-J3 W1024, PR #17. Poly2 had lower standalone time in every matched synthetic H/M case through 50K. Preserve the pairwise RMSE variation and Heat6 comparison. These times cannot stand in for shifted GRF or post-profile wide heat. | `$A/historical_checkout/results/learned_kernel_scaling_final/{final_rows.csv,manifest.json,audit_outcomes.json}`. Use the read-only CSV command below to reproduce time ratios and RMSE differences. [Report](LEARNED_KERNEL_SCALING_FINAL.md) |
| E6 | Twelve saved LargeST Poly2/Laplacian-J3 covariance blocks. Exact reference RMSE differs by at most 0.00045 flow units. At Poly2 coordinates all 18 realized Laplacian banks degraded RMSE relative to the exact root. The bounded January continuation lowered exact NLL while retaining the ranking. Include both MSE substitution paths. | `$A/active/results/largest_mechanism/{endpoint_*,continuation_*,tables.py,reference_audit.py}`. Run `python3 "$scratch/largest_mechanism/tables.py"`. Reference checks `"$PY" -B theory/task_a/verify_moments.py`, `"$PY" -B theory/task_a/verify_risk.py`, and `"$PY" -B theory/task_a/verify_diagonal.py .`. [Report](LARGEST_MECHANISM.md) · [Original GRF proof and audit replay](REPRODUCTION.md) |
| E7 | Task B coverage and design examples. The fully covered six-node tree has summed floor $2/255$ for the equilibrium teacher. On the saved 36-node road design the teacher-oracle passing degree lies between two and five. Oracle-informed feasibility is distinct from learning a passing root from labels. | `theory/task_b/{COUNTEREXAMPLES,NUMERICS,REVIEW}.md` and archived PR #23 Laplacian. Run `"$PY" -B theory/task_b/verify_bounds.py`, `"$PY" -B theory/task_b/verify_locality.py results/operator_pilot/final/n36_r12/laplacian_36.npz`, and `"$PY" -B theory/task_b/verify_review.py`. |
| E8 | PR #28's practical decision passed only synthetic teacher H. At long range, the worst Poly2 relative RMSE excess was 2.044%, outside 1%. In the fixed 5K band, 271 of 600 targets were beyond the Poly2 radius. Include this with the earlier PR #27 and heat baseline qualifications. | `$A/active/results/confirmatory_road/{report.py,physical.json,[0-9]*.json}`. Run `python3 "$scratch/confirmatory_road/report.py"` to regenerate `paired_tables.md` and `physical_table.md`. Read `$A/historical_checkout/results/heat_baseline_profile` alongside [wider-heat profile](HEAT_BASELINE_PROFILE.md). [Confirmed results](CONFIRMATORY_ROAD_RESULTS.md) |
| E9 | The learned additive hybrid had pooled noisy RMSE 0.6479 versus 0.6412 for Poly4 and worsened performance on the six blind targets. Its empirical comparison is separate from the certified oracle rank correction. | `$A/active/theory/hybrid_pilot/results.json`. Restore that record and the PR #23 1,000-node road inputs under `results/operator_pilot/final/n1000_r12`, then run `"$PY" -B theory/hybrid_pilot/check.py` using `GRAPH_GP_REPO` as in the report if running outside the restored root. [Result](theory/hybrid_pilot/REPORT.md) |
| E10 | Fresh full-USHCN at 300 observations. Matérn power two had the lowest pooled RMSE and NLPD in each mask regime. At 300 the result was 1.779 °C and 2.001 nats random and 4.357 °C and 2.450 nats clustered. W256 and W1024 GRF remain unqualified comparators. Keep the development failures and the selected nonconverged 150-observation Matérn endpoint. | `$A/active/results/ushcn_density/ushcn-fresh-density-replay.tar.gz`. Extract into a scratch checkout, verify `shasum -a 256 -c theory/station_fresh/ARTIFACTS.sha256`, then run the saved replay commands below. The summarizer writes `results/ushcn_density/evaluation/pooled.csv` and the paired, distance, cost and coverage CSVs. [Report and tables](theory/station_fresh/RESULTS.md) · [Qualification](theory/station_full/RESULTS.md) |

Read-only replay for E5. At each original graph size and teacher, report ratios of arm means, individual standalone ratios, and paired RMSE differences.

~~~sh
python3 - "$A/historical_checkout/results/learned_kernel_scaling_final/final_rows.csv" <<'PYCODE'
import csv, sys
from collections import defaultdict
from statistics import mean
pairs = defaultdict(dict)
with open(sys.argv[1], newline="") as f:
    for r in csv.DictReader(f):
        if r["status"] == "complete" and (r["arm"], r["W"]) in (
            ("Heat", "0"), ("Poly", "0"), ("General", "1024")
        ):
            pairs[int(r["n"]), r["regime"]].setdefault(r["r"], {})[r["arm"]] = r
for key, replicates in sorted(pairs.items()):
    for comparator in ("General", "Heat"):
        matched = [(d["Poly"], d[comparator]) for d in replicates.values()]
        p, g = zip(*matched)
        def total(a):
            return mean(float(r["total_s"]) for r in a)
        def amortized(a):
            return mean(float(r["total_s"]) - float(r["walk_s"]) for r in a)
        print(key, comparator, total(p) / total(g), amortized(p) / amortized(g),
              [float(a["total_s"]) / float(b["total_s"]) for a, b in matched],
              [float(a["rmse"]) - float(b["rmse"]) for a, b in matched])
PYCODE
~~~

Saved-fit replay for E10, after restoring the campaign archive and copying the three pinned NOAA files from `$A/active/theory/station_pilot/data/` into `theory/station_pilot/data/` in the scratch checkout.

~~~sh
for n in 48 150 300; do
  "$PY" -B theory/station_pilot/verify.py --full --phase evaluation --budget "$n"
done
"$PY" -B theory/station_fresh/summarize.py
~~~

## Prior work and novelty questions

- Polynomial spectral GP learning and sparse Chebyshev evaluation are established. Describe the explicit sparse ExactGP comparison and controls as an implementation and evidence contribution. [Zhi, Ng and Dong](https://arxiv.org/abs/2006.07361) · [Hammond, Vandergheynst and Gribonval](https://arxiv.org/abs/0912.3848)
- Adjacency-based GRFs, independent-copy features, same-feature diagonal bias, and variance-reducing walk couplings predate the project. The mixed-time weighted-walk identity also has a classical antecedent in Curtiss. Priority for the exact signed-slot fourth-order assembly and the explicit regular-graph representation contrast is open. The learned shifted comparator is an experimental control grounded in this prior work. [Task A literature audit](theory/task_a/LITERATURE.md) · [Choromanski](https://proceedings.mlr.press/v202/choromanski23a.html) · [Reid et al.](https://proceedings.iclr.cc/paper_files/paper/2024/hash/7ae9589ff1a691d09ef0528e4e309b2f-Abstract-Conference.html) · [Zhang et al.](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4adebeea163491039fe24b7af30c981e-Abstract-Conference.html)
- Conditioning a random-feature predictor on its training features has precedent. Task A gives the exact vertexwise contraction with the complete prefix-walk covariance. Avoid a broad novelty claim about the law of total variance or random-feature implicit regularization. [Jacot et al.](https://proceedings.mlr.press/v119/jacot20a.html) · [Independent review](theory/task_a/PREDICTIVE_RISK_REVIEW.md)
- Misspecified GP quadratic risk, spatial covariance tapering, graph Matérn precision, circular Matérn covariance and the Kantorovich/Wielandt constant have direct antecedents. The possible distinction is the two-sided finite-cycle degree requirement for design-uniform relative latent risk. A priority check for that exact combination remains open. [Sollich](https://proceedings.neurips.cc/paper_files/paper/2001/file/d68a18275455ae3eaa2c291eebb46e6d-Paper.pdf) · [Furrer, Genton and Nychka](https://www.image.ucar.edu/pub/nychka/manuscripts/taperkrig.pdf) · [Borovitskiy et al.](https://proceedings.mlr.press/v130/borovitskiy21a.html) · [Huang and Li](https://arxiv.org/abs/2201.12856) · [Lin and Sinnamon](https://www.math.uwo.ca/faculty/sinnamon/pdf/wielandt.pdf)

## Negative results and manuscript limits

Retain the matched shift's removal of most of the old accuracy gap, the failed W256 random outer margin, the April per-bank variability, the sparse Matérn and IDW wins on LargeST, the H-only strong-baseline road result, the limited higher-degree campaign, the negative learned hybrid, and the unqualified full-station GRF budgets. The old heat cap favored narrow comparisons on traffic. The pinned GRF diagonal-query defect was found on public diagonal paths, while the audited historical mean scores used forms that bypassed it. ERA5 remains an acquisition and geometry check with the original wind NetCDF unavailable during preparation. [E1–E10](#evidence-and-replay) · [Degree-four historical PR](https://github.com/josephor1271/graph-gp-research/pull/22) · [Diagonal audit](theory/task_a/DIAGONAL_AUDIT.md) · [ERA5 status](ERA5_WIND_PREPARATION.md)

The shifted comparison supports a scoped CPU runtime statement under a descriptive median gate. It does not establish statistical equivalence, a universal crossover, general accuracy superiority, a prospective degree selector, or behavior on reserved LargeST assessment snapshots. Relative latent risk with a fixed known teacher is distinct from measured noisy RMSE and from an adaptive fit. Remaining publication gaps are priority for the narrow mathematical claims, uncertainty across independent masks/banks and runtime hosts, and the scope of transfer across graph structures and stronger baselines. Record these as limitations at the freeze.


## Local archive verification

The ignored archive snapshot at `results/paper_evidence_archive/` contains the active evidence directories, the historical research checkout, the original theory staging directory, and four verified Git bundles. `LAYOUT.json` records the root mapping, preserved link targets, and exclusions for virtual environments, caches and Git metadata captured in the bundles. The snapshot preserves the originals and lives on the same local volume.

`SHA256SUMS` covers 6,491 files. Its SHA-256 is `17d5f0b32b4e6cde623486e41a24788535968755ac49f67e950f4fafd41c8d59`. All entries passed and all nine archived handoffs matched their original file manifests. The pinned NOAA inputs also matched their original checksums. Verify in the snapshot root.

~~~sh
(cd "$A" && shasum -a 256 SHA256SUMS && shasum -a 256 -c SHA256SUMS)
~~~
