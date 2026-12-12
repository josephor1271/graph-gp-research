# Topology-Dependent Scalability of Polynomial Graph Gaussian Processes

## Abstract

Learning a polynomial graph Gaussian process requires repeated likelihood and gradient evaluations. The covariance has finite range, which permits both sparse factorization on observed vertices and iterative inference by filtering on the original graph. We compare these routes for the same squared quadratic spectral root at one parameter state. We characterize the structural covariance graph under partial observation, relate its elimination fill to the cost of exact gradients, and evaluate iterative errors against a sparse direct reference. With 2,500 observations on 10,000 vertices, direct evaluation took 0.80–4.62 ms on a path, a grid and a generated road network, versus 257–285 ms with 32 probes. On a random 4-regular graph, direct evaluation took 9.40 seconds, mostly in selected inversion and gradient computation, versus 0.26 seconds with 32 probes. At an intermediate size the ranking depended on the gradient accuracy required. These measurements motivate treating observed factor fill and gradient error as joint diagnostics when comparing solvers. Their value for predicting complete training time remains open.

## 1. Introduction

Consider two graphs with the same number of sensors and the same fraction of labels. Both permit a cheap covariance product. Should one run conjugate gradients on both? A polynomial graph covariance also gives an explicit sparse matrix among the labels. Factoring that matrix can deliver the log determinant and all likelihood derivatives without stochastic estimation. Yet the factor can occupy almost the entire lower triangle, even when each observation has only a few dozen structural neighbors.

We study the work an optimizer requests at one parameter vector. First we identify the graph that controls sparse elimination and explain why its structure must survive numerical cancellations. Second we compare two implementations on identical likelihoods, charging each for derivatives. Third we examine how the ranking changes when gradient discrepancies enter the decision. The aim is to locate where time goes in these implementations and establish a reference for subsequent numerical comparisons.

## 2. Closest work

[Zhi, Ng and Dong](https://doi.org/10.1109/TSIPN.2023.3265160) already learn squared polynomial graph covariances by Gaussian marginal likelihood in a multi-output setting. [Opolka et al.](https://proceedings.mlr.press/v151/opolka22a/opolka22a.pdf) learn unrestricted Chebyshev roots in ChebGP and report synthetic single-signal node holdouts in Appendix B.2. With a scalar identity base, any root with nonzero response at zero can be rescaled to our normalization by adjusting the variance. Their released full-graph implementation builds dense matrices. The exact Figure 12 execution remains unresolved. The [release audit](../literature/chebgp_audit/SUMMARY.md) found timing instrumentation but no published quantitative runtime sweep.

[Sparse covariance likelihoods](https://doi.org/10.1198/016214508000000959), [selected inversion](https://doi.org/10.1145/1916461.1916464), [BBMM](https://arxiv.org/abs/1809.11165) and [Lanczos log determinants](https://arxiv.org/abs/1711.03481) provide established approaches to this problem. Here the finite model itself supplies compact support. This lets us hold the statistical target fixed while changing both its representation and the numerical method.

## 3. Two routes to the same likelihood

Let $L$ be a symmetric graph Laplacian with spectrum in $[0,2]$, $S$ select $m$ distinct observations among $n$ vertices, and $T_j$ denote Chebyshev polynomials of the first kind. For root degree at most $d$, let

$$
q(\lambda)=1+\sum_{j=1}^d a_j[T_j(\lambda-1)-T_j(-1)],
\qquad B=sS q(L)^2 S^\top+\nu I_m.
$$

Signal variance $s$ and independent noise variance $\nu$ are positive. For centered data $y$, write $\alpha=B^{-1}y$. We time the per-label negative Gaussian log likelihood and its gradient in the physical coordinates $(a_1,\ldots,a_d,s,\nu)$,

$$
\ell=\frac{y^\top\alpha+\log\det B+m\log(2\pi)}{2m},
\qquad \partial_\theta\ell=\frac{\langle B^{-1}-\alpha\alpha^\top,\partial_\theta B\rangle_F}{2m}.
$$

**Structural support.** Let $G$ encode the off-diagonal support of $L$ and $O$ the observed vertices. The graph $H=G^{2d}[O]$ joins observations at original distance at most $2d$, including paths through unobserved vertices. This order of operations matters even when two labels share just one unobserved neighbor. Every term of $B$ and its derivatives is supported on the diagonal and edges of $H$ by the walk expansion of matrix powers.

For nonpositive off-diagonals, generic root coefficients attain this envelope. For vertices at distance $j\le 2d$, try $q_t(\lambda)=(1+t\lambda)^d$. The coefficient of $t^j$ in the corresponding squared-root entry is $\binom{2d}{j}(L^j)_{uv}\ne0$ because all shortest paths have the same sign. Each missing structural entry thus requires a polynomial equality on the parameters. Even at such a cancellation a derivative may survive.

**Sparse direct.** Cache the selected bases $S T_j(L-I)S^\top$ through degree $2d$ via products of selected root rows, retaining the entire structural envelope. Reuse CHOLMOD symbolic analysis. At each state assemble $B$, refactor numerically, solve for $\alpha$ and obtain the log determinant from the pivots. In factor order write $PBP^\top=U D U^\top$ with unit lower triangular $U$. The Takahashi recurrence for $Z=(PBP^\top)^{-1}$ gives

$$
Z_{ij}=\delta_{ij}/D_{ii}-\sum_{k>i}U_{ki}Z_{kj},\qquad j\ge i.
$$

Later neighbors form a clique in the filled graph, so reverse traversal with symmetry suffices on the factor pattern. Check every permuted derivative slot, contract this subset and the corresponding products of $\alpha$ with the bases, then differentiate the scalar coefficients. One subset serves all parameters.

**Matrix-free.** Scatter a block of $b$ vectors to all vertices, apply the degree-at-most-$2d$ Chebyshev expansion of $s q^2$ by recurrence, gather and add noise. This exact finite action costs $O(b[(2d+1)(n+|E(G)|)+m])$ given coefficients. Fused conjugate gradients (CG) and stochastic Lanczos quadrature estimate the quadratic form and log determinant. The backward pass uses approximate solves and stochastic trace gradients. Conditioning, tolerance, probe count and quadrature depth all affect cost. A small data residual alone cannot validate the gradient.

### Why topology can change the ranking

With $w_i$ later neighbors in filled column $i$, conventional simplicial elimination stores $\sum_i(1+w_i)$ entries. Factor and selected inverse work are each bounded by order $\sum_i(1+w_i)^2$. At fixed degree, path ordering gives linear work. On bounded-range two-dimensional meshes, thicken each geometric separator by the fixed interaction radius. For a square region of $N$ vertices, fronts of order $\sqrt N$ cost $O(N^{3/2})$ work and $O(N)$ storage per such region. Summing recursive levels gives $O(n^{3/2})$ work and $O(n\log n)$ storage by [nested dissection](https://doi.org/10.1137/0710032). Restricting the ordering to observations can only remove fill. This envelope includes our generated roads.

Conversely, suppose every set of at most $m/2$ vertices in **$H$** has at least a fixed positive fraction of its size in external neighbors. Any balanced separator then has linear size. Indeed, if fewer than $m/4$ vertices are removed leaving components of size at most $m/2$, group components to obtain between $m/4$ and $m/2$ vertices. Their external neighbors all lie in the separator. The treewidth separator bound forces a linear clique in any chordal completion, costing $\Omega(m^2)$ slots and $\Omega(m^3)$ classical symbolic elimination work. The observation fraction alone gives no such guarantee. We did not establish expansion for the sampled regular cases. Other exact representations can evade this argument.

## 4. Measurements

We use CPU float64 on an AMD EPYC 9V74 with a two-CPU quota and two threads. Each size and topology has one graph and quarter mask, with standardized seeded normal labels. The unweighted path, grid and simple random 4-regular graph use $(D_G-A)/\max_i(D_G)_{ii}$ for adjacency $A$ and degree matrix $D_G$. The generated road uses symmetric normalized weighted adjacency subtracted from identity. At $d=2$, take $\beta=2/(1+e^{-1})$, $a_1=-\beta/2+\beta^2/4$, $a_2=\beta^2/16$, $s=\log^2(1+e)$ and $\nu=\log 2+10^{-4}$. No heat kernel is fitted.

MF32 and MF128 use 32 probes with 16 Lanczos steps and 128 probes with 32 steps, respectively. Both use unpreconditioned CG with tolerance $10^{-4}$ and cap 128. Table 1 reports median milliseconds per state over three evaluations, excluding setup. Each case runs in separate direct and iterative processes. The first Torch forward includes lazy initialization. Errors are the worst over seeds 81–83 of $\|\hat g-g\|_2/\max(0.01,\|g\|_2)$ for direct gradient $g$.

| Vertices | Graph | Factor entries | Direct | MF32 | MF128 | Gradient error, MF32 / MF128 |
|---:|---|---:|---:|---:|---:|---:|
|1,000|Path|486|0.87|23.71|115.15|9.28% / 3.70%|
|1,000|Grid|2,485|0.61|24.67|143.80|11.11% / 4.29%|
|1,000|Road|2,569|0.53|26.05|165.47|11.72% / 4.45%|
|1,000|Regular|27,706|7.61|25.92|185.25|12.66% / 5.13%|
|5,000|Path|2,508|0.66|88.47|863.19|3.90% / 1.05%|
|5,000|Grid|18,090|1.80|160.04|692.77|4.12% / 0.92%|
|5,000|Road|20,463|2.31|151.43|965.34|4.34% / 0.92%|
|5,000|Regular|636,595|846.09|198.16|984.98|4.19% / 1.03%|
|10,000|Path|4,987|0.80|257.27|1609.24|2.13% / 1.06%|
|10,000|Grid|43,909|4.57|268.39|1055.22|2.81% / 1.50%|
|10,000|Road|47,220|4.62|285.31|1865.08|2.75% / 1.48%|
|10,000|Regular|2,427,256|9396.82|255.77|2161.99|2.96% / 1.38%|

Small direct checks against independent dense spectral construction and Cholesky, including finite-difference validation, passed on cancellation, weighted disconnected and low-noise cases. Maximum absolute selected-inverse gradient discrepancies were $8.88\times10^{-16}$, $6.77\times10^{-16}$ and $1.27\times10^{-5}$ respectively, the last with a coordinate near $-4.59\times10^6$.

**Where the time went.** At 10,000 vertices, structural covariance slots grew from 28,638 on the road to 101,676 on the regular graph, while factor entries grew about 51-fold. Basis and symbolic setup took 15.21 and 65.39 ms respectively. Inversion plus gradient took 2.92 versus 8,707.82 ms. The latter alone exceeded either iterative total. Direct peak process RSS remained lower even there, 355.2 versus 535.7 MiB. RSS includes imports and workspaces, with both iterative budgets sharing a process. No memory crossover was observed.

**Accuracy changes the answer.** Consider diagnostic limits of 0.002 absolute loss error per label and 3% relative gradient error. All measured iterative loss discrepancies passed, yet neither budget passed the gradient criterion at 1,000 vertices. At 5,000 on the regular graph only MF128 passed among iterative budgets, making direct the fastest qualifying route. At 10,000 both passed there. These judgments depend on the chosen thresholds and three probe draws. The maximum iterative data residual was only $6.94\times10^{-6}$ across the timed configurations in separate solve checks. Preliminary stricter CG trials hit an iteration cap and were excluded.

## 5. Discussion and conclusion

The sharpest contrast is between two 2,500-label problems with sparse observed covariances. An exact sparse gradient is inexpensive on the generated road and dominates runtime on the regular graph. Better parallel selected inversion could move the crossover. So could CG and quadrature on an **assembled sparse observed covariance**, a missing comparison that would separate the effect of avoiding factorization from the effect of avoiding assembly.

One initialization and one mask per case cannot establish a solver selection rule. Conditioning can change during optimization, and obtaining symbolic fill estimates itself costs time. We recommend the direct implementation as a numerical reference on these road-like problems. The regular graph establishes a case for retaining iteration. Neither finding establishes complete fit speed, predictive quality or large-scale uncertainty accuracy.

## References and figure sources

Primary references are linked in the text following the [prior-art record](../literature/scalability_audit/SOURCES.md). The [measurement tables](../literature/graph_gp_solver_comparison/REPORT.md) supply Table 1 and a proposed figure pairing factor entries with inverse-plus-gradient time, marking iterative points by gradient tolerance. Per-repeat timing logs are absent from the tracked comparison directory. See the [proofs](../literature/graph_gp_solver_comparison/THEORY.md), [numerical checks](../literature/graph_gp_solver_comparison/REVIEW.md), [direct implementation](../sparse_polynomial_gp.py) and [benchmark driver](../experiment_polynomial_solver_topology.py).

## Internal author note (not manuscript text)

The algorithms are established and priority for their combination is unresolved. The strongest current product is a numerical case study. A focused addition would run the missing assembled iterative comparison on the existing 5K and 10K regular cases at the same gradient gates. Even a positive result would leave representative heavy-fill workloads and validation of an automatic selector open.
