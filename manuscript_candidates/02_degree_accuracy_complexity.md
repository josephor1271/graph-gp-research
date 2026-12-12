# Polynomial Degree Requirements for Prediction with Graph Gaussian Processes

## Abstract

A sparse graph permits cheap polynomial covariance products at fixed degree. How much degree does accurate prediction require? We consider a Gaussian field with known covariance observed with independent Gaussian noise. We seek one squared polynomial filter whose posterior mean incurs at most a prescribed relative increase in latent mean squared error for every target and observation set. For a unit-variance order-two graph Matérn field on a normalized cycle, a distant informative observation forces a minimum degree, while a Chebyshev approximation to the covariance root gives a sufficient degree. At fixed positive noise these bounds agree in order for small tolerances, growing as the correlation length in hops times the logarithm of inverse tolerance until limited by graph size. On a 256-cycle at a particular ten-percent budget, the required root degree lies between 25 and 54. An exact sparse precision solve remains linear in cycle size even where standard polynomial propagation requires quadratic work. We also quantify why counting targets near observations can misrepresent predictive accuracy.

## 1. Introduction

Consider a sensor network in which one measurement can inform a distant prediction. Squaring a degree-$m$ graph filter gives a positive semidefinite covariance, but it also cuts off every covariance beyond $2m$ hops. If the sensor is alone, no choice of coefficients can restore its influence outside that radius. With several sensors, the geometry becomes subtler. Inverting their noisy covariance can give a distant sensor substantial influence through nearer ones.

We ask how many local passes suffice to preserve the predictive value of observations. First, we lower-bound loss on a given design by the distance of the oracle prediction from a space reachable by graph filtering. Second, we bracket the minimum root degree under a guarantee over all designs for one explicit family of graph fields. Third, we compare the resulting arithmetic with exact inference for the same generating field. Together these calculations isolate the price of insisting on a polynomial covariance.

## 2. Related work

Opolka et al. learn unrestricted Chebyshev coefficients in ChebGP and report single-signal synthetic node holdouts. With an identity base their covariance is a squared polynomial. Normalizing the root at frequency zero and fitting an amplitude recovers the portion with nonzero response there. Their released full-graph code forms dense matrices, and the precise Figure 12 execution remains unresolved. Zhi, Ng and Dong learn squared polynomial graph covariances by marginal likelihood in a multi-output setting. We take this model class as given.

Hammond et al. establish finite propagation. Target controllability in Li et al. supplies the restricted Krylov space used below. Sollich analyzes risk under GP misspecification, and Furrer et al. establish prediction efficiency for covariance tapering under spatial infill. Here a design can leave a persistent hole. We combine finite-design loss with a known circular covariance from Huang and Li and a classical spectral distortion inequality. The question specific to this combination is whether the degree needed to avoid losing information and the degree sufficient to control every prediction have the same order.

## 3. What an observation contributes

Let $L$ be a symmetric graph Laplacian with spectrum in $[0,2]$. Let $g\sim N(0,K)$ and $y=g_S+\epsilon$ for a fixed sensor set $S$, with independent $\epsilon\sim N(0,\nu I)$, $\nu>0$. The working model shares the known zero mean and noise variance and uses $P=q_m(L)^2$ on the full graph before selecting rows. For $i\notin S$, define

$$
B=K_{SS}+\nu I,\quad k_i=K_{Si},\quad w_i=B^{-1}k_i,\quad
I_i=k_i^\top w_i,\quad s_i^2=K_{ii}-I_i.
$$

Tildes indicate replacing $K$ by $P$. The oracle conditional mean $w_i^\top y$ explains variance $I_i$ and leaves latent mean squared error $s_i^2$. Conditional orthogonality gives the exact excess for a fixed root,

$$
E_i=\mathbb E[(g_i-\tilde w_i^\top y)^2]-s_i^2
=\|B^{1/2}(\tilde w_i-w_i)\|^2.
$$

If every sensor is farther than $r=2m$, then $P_{Si}=0$ by propagation, and $E_i=I_i$. For a single sensor $j$ this costs exactly $K_{ij}^2/(K_{jj}+\nu)$. A weak connection can make the cost tiny.

**Proposition 1 (joint prediction floor).** For targets $U$ disjoint from $S$, let $\Pi_r$ project onto the combined column span of $(L^j)_{US}$ for $0\le j\le r$. Then

$$
\sum_{i\in U}E_i\ \ge\ \|(I-\Pi_r)K_{US}B^{-1/2}\|_F^2
\ \ge\ \sum_{i\in U:\,\mathrm{dist}(i,S)>r}I_i.
$$

*Proof sketch.* Every working prediction lies in that span, even when coefficients depend on $y$. Project the conditional mean onto the orthogonal complement and integrate its squared length using $\mathbb E[yy^\top]=B$. Unreachable rows vanish throughout the span. For adaptive roots, $E_i$ here denotes actual integrated excess, since substituting fitted weights into the fixed-weight formula need not give the risk.

For example, take the symmetric normalized Laplacian of the tree with edges $01,02,13,24,25$. Observe vertex zero with $\nu=0.1$. At $r=2$ all leaves are covered, yet their predictions lie along $(3,2,2)$ from the two-step normalized path weights. The equilibrium heat covariance has entries $\sqrt{d_i d_j}/10$ for vertex degrees $d_i$. Its leaf cross vector is constant, giving a **summed** excess floor $(2/100)(3-49/17)/(3/10)=2/255$. Conversely, a vanishing floor leaves the shared-coefficient and positivity constraints unresolved.

## 4. A degree bracket for the cycle

**Lemma 2 (sufficient accuracy).** For a fixed positive spectral teacher $K=h(L)$, suppose $|q_m(\lambda)/\sqrt{h(\lambda)}-1|\le e<1$ on the spectrum. For every design,

$$
E_i/s_i^2\le [2e/(1-e^2)]^2.
$$

*Proof sketch.* The working joint covariance of $(g_i,y)$ lies between $l=(1-e)^2$ and $u=(1+e)^2$ times the true covariance in quadratic-form order. Common noise preserves this since $l\le1\le u$. Transform to the standardized true innovation and whitened observations. True covariance becomes identity. The working regression coefficient of the innovation on these observations has squared norm $E_i/s_i^2$. If nonzero, compress the working covariance to the innovation and this coefficient's direction. The resulting matrix $M$ has observation variance $z$ and off-diagonal $z\sqrt{E_i/s_i^2}$. The observation diagonal of $(M-lI)(uI-M)\succeq0$ bounds the ratio by $(z-l)(u-z)/z^2$, at most $(u-l)^2/(4ul)$ by maximization. This is a Kantorovich/Wielandt bound.

**Theorem 3 (uniform degree).** On the $n$-cycle, $n\ge3$, take $L=I-(R+R^\top)/2$ for cyclic shift $R$, and $K=c(aI+L)^{-2}$ with $a>0$ and $K_{ii}=1$. For $\eta>0$, let $m_*$ be the least degree permitting one fixed root with $E_i/s_i^2\le\eta$ for every $S$ and $i\notin S$. Set

$$
D=\lfloor n/2\rfloor,\quad \ell=1/\operatorname{arcosh}(1+a),\quad
H=\frac{\ell}{2}\log\frac{1+\eta}{(1+\nu)\eta},\quad
e_\eta=\frac{\sqrt\eta}{\sqrt{1+\eta}+1}.
$$

Then

$$
\max\{0,\min(\lceil D/2\rceil,\lceil(H-1)/2\rceil)\}
\le m_*\le
\min\{D,\lceil\ell\operatorname{arcosh}(1/e_\eta)\rceil-1\}.
$$

*Necessity.* The line resolvent has entries proportional to $\rho^{|j|}$, where $\rho=\exp(-1/\ell)$ solves $\rho+\rho^{-1}=2(1+a)$. Periodizing yields the cycle resolvent. Moving $h$ steps decreases each image term by at most a factor $\rho^{-h}$, so positive circular convolution with the same resolvent gives $K_{i,i+h}\ge\rho^h$. If $h=2m+1\le D$, put the sole sensor there. Relative excess is at least $\rho^{2h}/(1+\nu-\rho^{2h})$, forcing $h\ge H$. Otherwise $2m\ge D$. Even split-specific roots face this obstruction.

*Sufficiency.* For $x=a+\lambda$ and Chebyshev polynomial $T_{m+1}$ choose

$$
q_m(\lambda)=\frac{\sqrt c}{x}
\left(1-\frac{T_{m+1}(1+a-x)}{T_{m+1}(1+a)}\right).
$$

The parentheses vanish at $x=0$, so division leaves a polynomial. On $[a,a+2]$ the relative root error is bounded by $\operatorname{sech}((m+1)/\ell)$. Requiring this to be at most $e_\eta$ invokes Lemma 2. Alternatively, interpolate the root at the $D+1$ distinct eigenvalues.

At fixed positive noise and small $\eta$, the degree grows as $\Theta(\ell\log(1/\eta))$ up to integer effects before saturation, reaching order $n$ when this scale reaches order $n$ or higher. The lower bound can vanish at loose tolerances.

## 5. Numerical checks and consequences

With $\ell=n/12$ and $\nu=\eta=0.1$, archived float64 checks used a direct shifted solve for the teacher and Fourier evaluation for the polynomial. A tighter necessary degree uses the actual correlation $c_h$ at each distance, requiring $2m\ge h$ whenever $c_h^2/(1+\nu-c_h^2)>\eta$.

| Cycle size | Theorem lower | Refined lower | First explicit root passing singleton tests | All-design upper |
|---:|---:|---:|---:|---:|
| 32 | 2 | 3 | 4 | 6 |
| 64 | 3 | 6 | 9 | 13 |
| 128 | 6 | 13 | 18 | 27 |
| 256 | 12 | 25 | 37 | 54 |

A figure could plot the refined-to-sufficient intervals with the singleton results as separate points using [cycle checks](../theory/task_b/NUMERICS.md) and [independent refinements](../theory/task_b/REVIEW.md). Passing singletons cannot certify all designs. For example, on a cycle with $K=0.9I+0.1\mathbf1\mathbf1^\top$ and the same noise, a constant root loses relative risk about 0.00917 with one sensor and 0.10 with 100. Weak observations accumulate.

In the theorem's growing-length regime above, a standard full-vector recurrence through degree $2m_*$ costs $\Theta(n^2)$ real arithmetic per generic covariance action. For observation selector $A$, the exact teacher mean solves

$$
[c^{-1}(aI+L)^2+A^\top A/\nu]\hat g=A^\top y/\nu.
$$

Retaining wraparound vertices until last gives bounded elimination width in this cyclic pentadiagonal system and linear work and storage. This compares specific computations at fixed parameters. It excludes fitting, floating-point conditioning, Fourier alternatives and wall-clock crossover.

## 6. Discussion and conclusion

On the 256-cycle, correcting the lowest 15 real modes exactly and approximating the remaining root at degree 12 certifies relative excess at most 0.08603. Global information breaks the pure polynomial obstruction. Eigenvector setup and projection have costs. In a separate 144-vertex synthetic pilot, a learned additive hybrid improved upon degree two but lost to degree four in pooled error and cost. That fit had no access to oracle mode values.

The result identifies when local covariance propagation can be expensive even for a field admitting cheap exact prediction. Its force comes from requiring protection against every observation pattern. Neither the minimum for a typical mask nor a reliable degree learned from one realization follows from this criterion.

## References and evidence

- Models and propagation — [Opolka et al.](https://proceedings.mlr.press/v151/opolka22a/opolka22a.pdf), [Zhi et al.](https://doi.org/10.1109/TSIPN.2023.3265160), [Hammond et al.](https://arxiv.org/abs/0912.3848), [Li et al.](https://georgejpappas.org/papers/J128.pdf).
- Prediction and approximation — [Sollich](https://proceedings.neurips.cc/paper/2001/file/d68a18275455ae3eaa2c291eebb46e6d-Paper.pdf), [Furrer et al.](https://www.image.ucar.edu/pub/nychka/manuscripts/taperkrig.pdf), [Lin and Sinnamon](https://www.math.uwo.ca/faculty/sinnamon/pdf/wielandt.pdf).
- Graph Matérn and circular covariance — [Borovitskiy et al.](https://proceedings.mlr.press/v130/borovitskiy21a.html), [Huang and Li](https://arxiv.org/abs/2201.12856).
- Repository — [proofs §§1–3, 5, 7](../theory/task_b/DERIVATIONS.md), [tree witness](../theory/task_b/COUNTEREXAMPLES.md), [cycle verification](../theory/task_b/verify_bounds.py), [hybrid certificate and pilot](../theory/hybrid_pilot/REPORT.md), [prior-art notes](../theory/task_b/LITERATURE.md), [ChebGP audit](../literature/chebgp_audit/SUMMARY.md).

## Internal author note (not manuscript text)

The two-sided risk result supports a focused theory note. Its ingredients have close precedents, priority for the combination remains open, and one cycle family with adversarial masks is a narrow foundation for a general ML paper. A focused extension would seek matching degree bounds for **mean** risk under periodic sensors with spacing proportional to $\ell$, starting from the existing one-sided gap count in §5 of the derivations. That would test how much of the obstruction survives a specified deployment design.
