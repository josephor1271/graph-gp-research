# Observation Design, Identifiability and Computational Cost in Polynomial Graph Gaussian Processes

## Abstract

Can one partially observed graph signal identify a spectral covariance when the likelihood splits into tiny independent blocks? For a Gaussian process with a normalized polynomial root and unknown signal and noise variances, the answer depends on which local relationships are sampled. We relate exact likelihood decomposition to the rank and growth of the Fisher information. On a cycle, isolated observations identify only a common variance. Separated pairs spanning all covariance lags identify every nonconstant root and both variances, even with full structural target coverage. Repeating this design gives consistent global likelihood estimation on a compact regular family as the cycle grows. Independent thinning on homogeneous bounded-degree graphs can instead reduce expected shape information quadratically in the sampling fraction. On a generated road graph, clustering improved the weakest local shape information while reducing target coverage. Across twelve historical synthetic quarter masks, degree-two training already touched at least 97.38% of vertices. These findings explain why a mathematically exact decomposition offers little opportunity for cropping on those workloads.

## 1. Introduction

A sensor network designer may wish to spread observations evenly to reach many targets. A statistician estimating a correlation function needs observations at informative separations. A numerical analyst might prefer small disconnected covariance blocks. For a graph Gaussian process (GP) with a finite spectral polynomial, all three objectives depend on the same distances. Can one mask serve all three?

We study one centered field on a known graph. First, we characterize how the observation mask acts on covariance derivatives and bound the loss of information under sparse random sampling. Second, we construct an increasing sequence of connected cycles where blocks of size two suffice for joint identification and consistent estimation. Third, we examine whether this opportunity survives in existing road-like workloads. The distinction between computational locality and statistical replication explains both the positive construction and the negative practical result.

## 2. Related work

[Opolka et al.](https://proceedings.mlr.press/v151/opolka22a/opolka22a.pdf) report single-signal synthetic node holdouts with ChebGP. Their unrestricted Chebyshev root under an identity base gives the same family wherever the root is nonzero at zero, after rescaling. The released dense path leaves the exact Figure 12 execution unresolved. [Zhi et al.](https://doi.org/10.1109/TSIPN.2023.3265160) already fit squared polynomial covariances by marginal likelihood in a multi-output setting.

[Marques et al.](https://arxiv.org/abs/1603.04667v2) establish decorrelation of separated windows for finite graph filters. [Chepuri and Leus](https://arxiv.org/abs/1603.03697) study rank and conditioning of subsampled polynomial covariance bases. Complete lag coverage is central to sparse rulers and structured covariance estimation [in linear sampling theory](https://arxiv.org/abs/1311.0737) and [Gaussian Toeplitz estimation](https://arxiv.org/abs/1905.05643). We specialize these ideas to a nonlinear root with unknown white noise and track the weakest direction of information alongside block cost. Priority for this combination remains open.

## 3. What a mask preserves

Let $L$ be a fixed symmetric one-hop Laplacian with spectrum in $[0,2]$. A selection matrix $S$ extracts $m$ distinct sites $O$ among $n$ vertices. For fixed degree cap $d\ge1$, define

$$
q_a(\lambda)=1+\sum_{j=1}^d a_j[T_j(\lambda-1)-(-1)^j],
\qquad B=sS q_a(L)^2 S^\top+\nu I_m.
$$

Here $T_j$ denotes the Chebyshev polynomial of the first kind, $q_a(0)=1$, $s>0$ scales the latent covariance, and $\nu>0$ is independent Gaussian noise variance. Assume $y\sim N(0,B)$ with known centering and scale units.

**Proposition 1 (exact blocks).** Join observed vertices within $2d$ hops in the original graph. For each resulting component $C$, write $U_C=N_d(C)$ for its closed radius-$d$ neighborhood and $S_C$ for selection within that neighborhood. Then $B$ permutes into blocks

$$
B_C=s F_C^\top F_C+\nu I,\qquad F_C=q_a(L_{U_C,U_C})S_C^\top .
$$

Every walk of length at most $d$ from a component stays within its neighborhood. The principal submatrix preserves all original weights and normalization. Different neighborhoods cannot overlap, since a shared vertex would join their observations. Taking inner products proves the claim. Log determinants, data quadratics and their derivatives add across blocks with shared parameters. Dense block factorization costs $O(\sum_C |C|^3)$ after assembly. Sparse solvers can exploit these same blocks and additional zeros within them.

A target beyond $2d$ from all sensors has zero centered posterior mean. Inside the envelope, cancellation or weak covariance can still defeat prediction. Moreover, $N_{2d}(O)=N_d(N_d(O))$. For fixed $d$ and bounded graph degree each active vertex reaches only a bounded number of targets. Covering a positive fraction of all vertices requires a linear-sized training footprint.

**Proposition 2 (information).** Write $B_i=\partial_i B$ for coordinates of $(s,a,\nu)$. Gaussian fourth moments give

$$
\mathcal I_{ij}=\tfrac12\operatorname{tr}(B^{-1}B_iB^{-1}B_j),\qquad
v^\top\mathcal I v=\tfrac12\left\|B^{-1/2}\left(\sum_i v_iB_i\right)B^{-1/2}\right\|_F^2.
$$

Invertible whitening preserves linear independence. Full Fisher rank is equivalent to independence of the selected derivatives. Eigenvalues depend on parameter units. On a vertex-transitive graph with symmetry-preserving $L$ and pairwise distances above $2d$, $B=bI$, giving rank one. For instance on a normalized cycle of length above four with $q=1+a\lambda$, the observed variance is $s[(1+a)^2+a^2/2]+\nu$. Adjusting positive noise locally can keep this fixed while changing the neighbor covariance $-sa(1+a)$. Identical observed laws can give different predictions. Irregular graphs may have heterogeneous singleton variances.

For a fixed shape direction let $H$ denote the full latent covariance derivative. On the same homogeneous graph its diagonal is constant. Profiling out noise and amplitude minimizes the squared whitened derivative norm over their score directions. Canceling just the diagonal by varying noise gives an upper bound. With independent Bernoulli retention probability $\pi$,

$$
\mathbb E\,\mathcal I_{\mathrm{profile}}(v)
\le \frac{\pi^2}{2\nu^2}\|H_{\mathrm{off}}\|_F^2
=O(n\pi^2).
$$

Each off-diagonal pair survives with probability $\pi^2$. The order assumes bounded degree, fixed $d$, uniformly bounded derivative entries and noise bounded below. Uniform sampling without replacement on a cycle gives $O(m^2/n)$ expected in-range pairs. For $m=o(\sqrt n)$ the probability of even one tends to zero.

## 4. A single realization with informative pairs

**Theorem.** On a unit cycle with $L=I-A/2$ and $n>4d$, place one pair at each lag $1,\ldots,2d$ per motif. Leave $4d+1$ edges between successive pairs, including across the wrap. Repeat this motif $R$ times, growing $n$ accordingly. Every vertex is within $2d$ of a sensor. Every observed component has size two. For nonconstant roots, parameters are globally identifiable and information is $R$ times a positive definite motif matrix. On a compact parameter family excluding constant roots with $s,\nu$ bounded away from zero and containing the truth, global likelihood estimates are consistent as $R$ grows.

**Proof sketch.** For cyclic shift $P$, $T_j(L-I)=(-1)^j(P^j+P^{-j})/2$ for positive $j$. The diagonal and sampled lags recover the coefficients of $s q_a^2+\nu$ from the observed population covariance without aliasing. Write $p=\sqrt{s}q_a$. If two noisy polynomials coincide, $(p_1-p_2)(p_1+p_2)=\nu_2-\nu_1$. A nonzero constant product would force constant roots. Equality of noise and positivity at zero then select identical roots and scales. Likewise $2p\,\delta p+\delta\nu=0$ forces $\delta\nu=0$ by nonconstancy, then $\delta p=0$, giving full rank. If the recovered polynomial is constant, the normalization forces $q_a=1$. Of the two variances, only their sum $s+\nu$ is identifiable.

The gaps ensure both coverage and independence. Translated motifs give iid Gaussian vectors. Their sample second moment converges to the motif covariance, and uniformly bounded inverses give uniform convergence of the average negative log likelihood. The population gap is Gaussian KL divergence, strictly positive away from the truth by identification and compactness. This proves consistency with linear total block factor work at fixed degree. A banded direct method already has linear scaling here.

By contrast, retaining one informative motif while adding isolated singletons preserves rank but leaves information bounded orthogonally to the singleton variance gradient. Two parameters sharing that variance can be distinguished only through one finite Gaussian vector. Its two nonsingular laws overlap, precluding consistency at both points.

## 5. Structural and fixed-state evidence

The float64 checks use $s=\log^2(1+e)$, $\nu=\log 2+10^{-4}$, $\beta=2/(1+e^{-1})$, and initial coefficients $(-\beta/2+\beta^2/4,\beta^2/16)$ padded with zeros. Cycle checks with full structural coverage gave numerical ranks 1, 2 and 4 for isolated sites, equal-lag pairs and diverse pairs respectively at $(d,n,m)=(2,368,64)$. At $(4,1376,128)$ the ranks were 1, 2 and 6.

On one 1,000-vertex weighted road-like graph with symmetric normalized Laplacian, we compare 64 uniformly selected observations with four separated $4\times4$ tiles. The last column gives the minimum shape Fisher eigenvalue per observation after projecting out log signal and log noise variance scores. Entries count the structural observed covariance including its diagonal.

| Degree | Mask | Active vertices | Largest block | Entries | Covered of 250 common targets | Weakest information |
|---:|---|---:|---:|---:|---:|---:|
| 2 | Uniform | 581 | 25 | 220 | 231 | $3.76\times10^{-4}$ |
| 2 | Tiles | 209 | 16 | 970 | 87 | $1.94\times10^{-3}$ |
| 4 | Uniform | 936 | 64 | 592 | 250 | $6.05\times10^{-6}$ |
| 4 | Tiles | 398 | 16 | 1,024 | 191 | $1.36\times10^{-5}$ |

Clustering improved local sensitivity while losing coverage and increasing structural entries. Both degree-four masks have full numerical rank but weak information. Their geometry describes the allowed degree cap even though the initialized root is quadratic.

The regenerated synthetic quarter masks across 5K–50K vertices tell a different story. At degree two, 97.38–98.14% of vertices were active and at most two observations lay outside the largest component. At degree four, 99.96–100% were active with a single component. The 5K regional mask split into blocks of 647 and 603 at both degrees. Coverage rose from 329/600 to 600/600 while active vertices rose from 4,468 to 4,729. LargeST timestamp-specific validity vectors were unavailable. All-eligible proxy masks on its verified graph cannot establish historical component sizes.

A useful figure would pair footprint versus largest-block fraction from the census with coverage versus weakest information from the four road rows, keeping these distinct designs in separate panels.

## 6. Discussion and conclusion

The census gives little reason to build a dedicated cropping framework for the historical quarter masks. A large connected block may still factor cheaply. No mask comparison here measures speed or fitted recovery. Empirical standardization across one signal can couple separated blocks, and misspecification can invalidate independence. Global consistency on an expanding graph gives no assurance that a finite optimizer reaches the solution. The practical lesson is to check which covariance directions accumulate information alongside the structural cost and the desired prediction region.

## References and evidence

Primary references are linked in Section 2 following the [ChebGP audit](../literature/chebgp_audit/SUMMARY.md) and [statistical review, §4](../literature/graph_gp_feasibility/AGENT_B.md). Repository evidence at b160cb05 includes the [root implementation](../learned_polynomial.py), [component proof, Candidate 1](../literature/scalability_audit/THEOREM_CANDIDATES.md), [identification and consistency arguments, §§1–3](../literature/graph_gp_feasibility/AGENT_B.md), [pair construction and sparse bound](../literature/graph_gp_feasibility/AGENT_D.md), [cycle results](../literature/graph_gp_feasibility/review_cycle_pairs.jsonl), [road calculation](../literature/graph_gp_feasibility/check_fisher.py), [road results](../literature/graph_gp_feasibility/fisher.jsonl), [census](../literature/graph_gp_feasibility/structural_census.csv) and [mask provenance](../literature/graph_gp_feasibility/AGENT_A.md).

---

**Internal author note (outside manuscript).** The closest spectral sampling papers already supply much of the machinery. A focused extension would characterize which incomplete lag sets still identify the nonlinear root with unknown noise, potentially reducing the pair budget. There is no implemented placement algorithm or evidence of fitted recovery on practical masks. Current fit is a theory workshop or technical report.
