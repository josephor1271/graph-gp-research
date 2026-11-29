# Degree, prediction risk and the cost of a local covariance

Use the notation of [QUESTION.md](QUESTION.md). The covariance polynomial acts on the entire graph. All norms below are Euclidean or induced spectral norms unless marked $F$ for Frobenius. Write $B=K_{SS}+\nu I$, $\widetilde B=P_{SS}+\nu I$, $k_i=K_{Si}$, $\tilde k_i=P_{Si}$, $w_i=B^{-1}k_i$, $\tilde w_i=\widetilde B^{-1}\tilde k_i$.

## 1. What needs to be approximated on a given split?

Assume $g\sim\mathcal N(0,K)$ and $\epsilon\sim\mathcal N(0,\nu I)$ independently. Then $(g_i,y_S)$ is jointly Gaussian. The oracle conditional mean is $w_i^\top y$ and its latent risk is $s_i^2=K_{ii}-I_i$, where $I_i=k_i^\top B^{-1}k_i$ is the reduction in prior variance from observing $S$. By conditional-mean orthogonality and $\mathbb E[yy^\top]=B$, the working predictor has risk
$$
s_i^2+E_i,\qquad E_i=\|B^{1/2}(\tilde w_i-w_i)\|^2.
$$
This is the matched-versus-misspecified risk identity used in Task A. With only centered errors independent of the field and covariance $\nu I$, the same identity compares fixed linear predictors to the best linear predictor. Identifying that predictor with the Bayes conditional mean requires linear conditional expectation, supplied here by joint Gaussianity. [Sollich, derivation of Eq. 5](https://proceedings.neurips.cc/paper/2001/file/d68a18275455ae3eaa2c291eebb46e6d-Paper.pdf)

Subtracting the normal equations gives the exact residual
$$
d_i=(\tilde k_i-k_i)-(P_{SS}-K_{SS})w_i,\qquad
E_i=d_i^\top\widetilde B^{-1}B\widetilde B^{-1}d_i.
$$
In particular **zero excess is equivalent to $d_i=0$**. Training and cross-covariance errors can cancel. With the same fixed noise and direct polynomial $P=\sum_{j=0}^r c_jL^j$, $d_i=0$ is linear in $c$. For zero excess on a given split, stack those equalities and impose $\sum_j c_j\lambda^j\ge0$ at every graph eigenvalue. This is a necessary and sufficient feasibility test for the direct PSD class. For the squared-root class one must additionally require that the spectral values come from a squared degree-$m$ polynomial. Direct PSD feasibility alone is a relaxation. These tests require a specified teacher; they do not infer one from observations.

If $\|P-K\|\le e$, then $\|w_i\|\le\sqrt{K_{ii}/\nu}$ since $w_i^\top B w_i=I_i\le K_{ii}$. Consequently
$$
E_i\le \frac{\|B\|}{\nu^2} e^2(1+\sqrt{K_{ii}/\nu})^2 .
$$
This absolute bound applies even if $K$ is singular. It may be loose for small noise. The residual expression remains exact.

## 2. Which absent or reachable observations carry information?

A factor of $L$ moves support at most one hop. For $P$ of covariance degree $r$, if $h_i=d(i,S)>r$, $\tilde k_i=0$ and **$E_i=I_i$ exactly**, for every choice of coefficients. For covered vertices the inverse training block can convey influence from more distant observations. Dropping individual entries of $k_i$ outside the ball would not give a lower bound on the posterior error.

For specified $S,U$, the mean information on unreachable targets,
$$
b_r=|U|^{-1}\sum_{i\in U:\,h_i>r} I_i ,
$$
is an unavoidable excess. It is possible to bound it without solving the full training system: $I_i\ge \max_{j\in S} K_{ij}^2/(K_{jj}+\nu)$ by conditioning on a single observation, and $I_i\le\min(K_{ii},\|k_i\|^2/\nu)$. If a lower bound on a target's information exceeds its error budget while it is unreachable, every admissible root must have $2m\ge h_i$. Conversely, $I_i$ itself is the exact cost of predicting the prior mean. A large unobserved region can have little recoverable signal.

**A stronger lower bound under full coverage.** Define $\mathcal V_r$ as the column span of all $(L^j)_{US}$, $0\le j\le r$, and let $\Pi_r$ project orthogonally onto it. Every polynomial posterior mean vector belongs to $\mathcal V_r$, even with coefficients chosen from the training values. Project the true posterior mean $K_{US}B^{-1}y$ onto its orthogonal complement. Averaging the resulting squared norm gives
$$
|U|^{-1}\sum_{i\in U} E_i\ \ge\
|U|^{-1}\|(I-\Pi_r)K_{US}B^{-1/2}\|_F^2\ \ge\ b_r .
$$
For a data-dependent model the left side denotes its actual integrated excess, obtained before taking the expectation over $y$. The last inequality holds because every unreachable row vanishes in the whole span. A nonzero residual rules out that degree. A zero residual permits the projection but may violate the common polynomial coefficients or PSD constraint. On a six-node tree all test vertices are covered at $r=2$, yet the equilibrium heat teacher gives a strictly positive summed floor $2/255$ on three leaves. [Explicit witness](COUNTEREXAMPLES.md)

**Observation density and geometry.** For iid Bernoulli observations with probability $p$, condition on $i$ being unobserved. Let $b_i(h)=|\mathcal B_h(i)|$ and $u_h=(1-p)^{b_i(h)-1}$. Then $\Pr(h_i>h)=u_h$. For $m_S$ uniformly chosen observations without replacement from the other $n-1$ vertices, replace $u_h$ by $\binom{n-b_i(h)}{m_S}/\binom{n-1}{m_S}$. Taking $u_{h-1}-u_h$ as the probability of nearest distance $h$ gives the lower bound
$$
\mathbb E E_i\ \ge\ \sum_{h>r}(u_{h-1}-u_h)
\min_{j:d(i,j)=h}\frac{K_{ij}^2}{K_{jj}+\nu},
$$
summing nonempty finite shells. An empty observation set contributes zero information. Before wraparound, cycle balls have $1+2h$ vertices; an interior square-grid ball has $1+2h(h+1)$. Grid boundaries reduce this count, and a weighted road can have very different covariances across equally distant vertices. These formulas separate the chance of missing a ball from the statistical cost of missing it.

## 3. A sufficient relative-risk certificate for any observation design

Assume $s_i^2>0$ and write $J,\widetilde J$ for the joint covariance matrices of $(g_i,y_S)$ under the true and working models. Suppose $lJ\preceq\widetilde J\preceq uJ$ with $0<l\le u$. Then
$$
\boxed{\frac{E_i}{s_i^2}\le\frac{(u-l)^2}{4ul}.}
$$
To prove it, transform to the true standardized innovation $(g_i-w_i^\top y)/s_i$ and the whitened observations $B^{-1/2}y$. Their true joint covariance is the identity. Write the transformed working covariance as $(a,b^\top;b,H)$. The working linear regression of the innovation on the whitened data has coefficient $d=H^{-1}b$, so $\|d\|^2=E_i/s_i^2$. For $d\ne0$ take $v=d/\|d\|$ and compress to the innovation and $v$ directions. The resulting two-by-two matrix $M$ has spectrum in $[l,u]$, observation variance $z=v^\top Hv$ and off-diagonal $z\|d\|$. The observation diagonal of $(M-lI)(uI-M)\succeq0$ gives $z^2\|d\|^2\le(z-l)(u-z)$. Maximizing the ratio gives $z=2lu/(l+u)$ and the claimed constant. Two-dimensional extreme-eigenvalue matrices attain it as a joint-covariance inequality. Sharpness in every polynomial class is not needed. This is a form of the classical Kantorovich/Wielandt bound. [Literature and antecedents](LITERATURE.md)

If $lK\preceq P\preceq uK$ with $l\le1\le u$, selection and addition of the common measurement noise preserve these inequalities for $J$. For a spectral teacher $K=h(L)$, a relative root approximation $|q_m(\lambda)/\sqrt{h(\lambda)}-1|\le\epsilon<1$ on the graph spectrum gives $l=(1-\epsilon)^2$, $u=(1+\epsilon)^2$. Thus the relative excess at every target of every split is at most
$$
\left(\frac{2\epsilon}{1-\epsilon^2}\right)^2 .
$$
For a desired relative budget $\eta$, it suffices to have $\epsilon\le\epsilon_\eta=\sqrt\eta/(\sqrt{1+\eta}+1)$. Global uniform approximation can be expensive when high-frequency teacher eigenvalues are extremely small. The split-specific residual and the absolute certificate provide alternatives.

## 4. Constructing polynomials for heat and Matérn teachers

Let the spectrum lie in $[0,\Lambda]$. For the unscaled heat root $e^{-t\lambda/2}$ set $x=1-2\lambda/\Lambda$, $z=t\Lambda/4$. Its Chebyshev coefficients are $e^{-z}I_0(z)$ at degree zero and $2e^{-z}I_j(z)$ at degree $j>0$, where $I_j$ is the modified Bessel function. This follows by setting $x=\cos\theta$ in the Fourier expansion of $e^{z\cos\theta}$. Truncation at degree $m$ has absolute error at most $e_m=2e^{-z}\sum_{j>m} I_j(z)$, attained at $\lambda=0$. Equivalently $e_m=\Pr(|N_1-N_2|>m)$ for independent $\operatorname{Pois}(z/2)$ counts, by their characteristic function. For $\gamma e^{-tL}$, squaring the truncated root and applying the amplitude gives covariance error at most $\gamma e_m(2+e_m)$. Insert this into §1. For a relative certificate one can use $e_m e^{t\Lambda/2}$ or evaluate the relative error on the actual spectrum. At fixed absolute tail tolerance $\delta$, Chebyshev's probability inequality gives the simple sufficient $m+1\ge\sqrt{z/\delta}$. This is a root approximation bound; the conversion into a risk budget also involves amplitude and noise.

For an arbitrary Matérn exponent $\alpha>0$, rescale the teacher to $\gamma[a/(a+\lambda)]^\alpha$. Its unscaled root is $\mathbb E e^{-Z\lambda}$ for $Z\sim\operatorname{Gamma}(\alpha/2,\text{rate }a)$ by the gamma Laplace transform. Average the preceding degree-$m$ polynomials with $t=2Z$. The averaged tail $e_m=\mathbb E_Z[2e^{-Z\Lambda/2}\sum_{j>m}I_j(Z\Lambda/2)]$ gives the same absolute covariance and risk certificates. The mixed Poisson difference has variance $\alpha\Lambda/(4a)$. Thus $m+1\ge\sqrt{\alpha\Lambda/(4a\delta)}$ suffices for absolute root error $\delta$. Spectral normalization and finite geometry can change the risk dramatically at fixed shape error.

## 5. Matching degree bounds on cycles

Take $C_n$ with normalized Laplacian $L=I-(S+S^\top)/2$, $S$ a cyclic shift. Let $K=c(aI+L)^{-2}$, $a>0$, with $c$ chosen so $K_{ii}=1$. Fix $\nu>0$. Write $\theta=\operatorname{arcosh}(1+a)$, $\rho=e^{-\theta}$ and $\ell=1/\theta$. Here $\ell$ measures the exponential tail scale in **hops**; the squared resolvent also has a polynomial prefactor on the infinite line. For small $a$, $\ell\sim1/\sqrt{2a}$. Define $m_*$ as the smallest root degree for which one polynomial achieves $E_i/s_i^2\le\eta$ on every disjoint target and observation set. The lower bound even allows choosing a different polynomial for each split.

**Necessity.** The line Green function of $aI+L$ is proportional to $\rho^{|j|}$: substitution in the tridiagonal difference equation gives $\rho+\rho^{-1}=2(1+a)$ and the source fixes its positive amplitude. Periodizing the convergent series gives the cycle Green function $g(j)\propto\sum_{k\in\mathbb Z}\rho^{|j+kn|}$. For any displacement of $h$ hops, $g(z+h)\ge\rho^h g(z)$ by the triangle inequality. The squared resolvent is a circular convolution of two nonnegative Green functions. Hence $K_{i,i+h}\ge\rho^h K_{ii}=\rho^h$. [Finite-cycle Green functions and covariance precedents](LITERATURE.md)

If $2m+1\le\lfloor n/2\rfloor$, put one observation $h=2m+1$ hops away. The polynomial predictor is zero there, while $I_i=K_{ij}^2/(1+\nu)$. Thus
$$
\frac{E_i}{s_i^2}\ge\frac{\rho^{\,2(2m+1)}}{1+\nu-\rho^{\,2(2m+1)}} .
$$
A uniform guarantee requires $2m+1\ge(\ell/2)\log[(1+\eta)/((1+\nu)\eta)]$, or the radius must already reach the cycle diameter. Additional observations all beyond range only increase $I_i$ relative to this singleton bound.

**Sufficiency.** Approximate $1/x$ on $x\in[a,a+2]$, the square root up to scale. Set $k=m+1$ and
$$
r_k(x)=T_k(1+a-x)/T_k(1+a),\qquad q_m(x)=(1-r_k(x))/x .
$$
Because $r_k(0)=1$, the quotient is a polynomial of degree $m$. Its relative root error is bounded by $\operatorname{sech}((m+1)\theta)$. Use $\sqrt c\,q_m(a+\lambda)$ as the root in §3. It suffices that
$$
m+1\ge\ell\,\operatorname{arcosh}(1/\epsilon_\eta).
$$
This polynomial works for every observation design at once. Exact interpolation of the square root at all distinct eigenvalues supplies a second upper bound $m\le\lfloor n/2\rfloor$ on a cycle. The constructor has a nonzero value at zero frequency and can be written as an anchored unit root times a free amplitude as in the research model.

For an explicit finite-size bracket, put $D=\lfloor n/2\rfloor$ and $H=(\ell/2)\log[(1+\eta)/((1+\nu)\eta)]$. Then
$$
\max\{0,\min(\lceil D/2\rceil,\lceil(H-1)/2\rceil)\}
\le m_*\le
\min\{D,\lceil\ell\operatorname{arcosh}(1/\epsilon_\eta)\rceil-1\}.
$$
At fixed positive noise and small $\eta$ the degree is therefore **of order $\ell\log(1/\eta)$ before finite-size saturation**, allowing additive integer constants. If $\ell\log(1/\eta)$ reaches or exceeds a constant multiple of $n$, the clipped bounds are of order $n$. For finite parameters use the displayed inequalities, especially when the lower-bound logarithm is small or negative. The two-sided order is for a uniform relative latent-risk guarantee.

**Average-risk counterpart.** Put observations every $b\ge2$ sites with $b\mid n$, and test on the other vertices. A fraction $(b-1-4m)_+/(b-1)$ of each gap lies beyond the $2m$ radius. Every point of the gap is within $\lfloor b/2\rfloor$ of an observation. By the same singleton information bound, mean absolute excess is at least
$$
\frac{(b-1-4m)_+}{b-1}\frac{\exp[-2\lfloor b/2\rfloor/\ell]}{1+\nu}.
$$
If sensor spacing grows proportionally to $\ell$, a positive fraction of blind predictions can each miss a constant amount of information. This gives a degree obstruction for mean risk as well as for a singled-out worst vertex.

**Heat obstruction on diffusive scales.** Independently normalize $K=\gamma e^{-tL}$ on the cycle to diagonal one. Let $t\to\infty$, $n/\sqrt t\to\infty$ and $h/\sqrt t\to x<\infty$. Then $K_{0h}\to e^{-x^2/2}$. To see this, the normalized entry is the ratio of two sums over Fourier angles $\omega=2\pi j/n$ in $[-\pi,\pi)$, with weight $e^{-t(1-\cos\omega)}$ and numerator multiplier $\cos(h\omega)$. On the rescaled mesh $u=\sqrt t\,\omega$ the spacing tends to zero. The weights tend uniformly on compact sets to $e^{-u^2/2}$; the inequality $1-\cos\omega\ge 2\omega^2/\pi^2$ controls the tails by Gaussian integrals. The ratio tends to the characteristic function of a standard normal at $x$. This agrees with the known discrete-circle heat kernel. [Dowker, §2](https://arxiv.org/abs/1207.2096)

Place a single observation at $h=2m+1$. Along any subsequence with bounded $h/\sqrt t$, this observation exists on the cycle eventually. The same blind-risk calculation forces
$$
\liminf \frac{2m+1}{\sqrt t}\ \ge\
\sqrt{\log\frac{1+\eta}{(1+\nu)\eta}}
\qquad (\eta\nu<1)
$$
for a uniform relative guarantee with fixed $\eta,\nu$. Thus even a heat teacher can force degree proportional to its diffusion length in hops. The absolute Chebyshev tail in §4 controls approximation in a different loss; it does not prove a matching upper bound in relative prediction risk for this heat limit.

## 6. Regional holdouts can reverse a coverage-based conclusion

On the same cycle take an order-one Matérn, $K\propto(aI+L)^{-1}$, again with diagonal one. Take $1\le g\le n-2$. Missing vertices form the arc $1,\ldots,g$ bounded by distinct observed vertices $0,g+1$. Its correlation at displacement $h\in[0,n]$ is $c(h)=(\rho^h+\rho^{n-h})/(1+\rho^n)$. Exact boundary values separate the interior from the remaining exterior because the precision is nearest-neighbor. Thus for noiseless exterior observations,
$$
I_j=\frac{c(j)^2-2c(g+1)c(j)c(g+1-j)+c(g+1-j)^2}{1-c(g+1)^2}.
$$
If only one exterior vertex remains ($g=n-1$), its noiseless information is simply $c(j)^2$. Noisy exterior observations explain at most the corresponding noiseless amount by conditional variance monotonicity under added independent noise. If $n\ge2(g+1)$ and $g+1\ge\ell\log4$, then $c(g+1)\le1/2$. The boundary inverse has norm at most two. Also $c(j)\le2\rho^j$ and $c(g+1-j)\le2\rho^{g+1-j}$. Summing the geometric series gives
$$
\frac1g\sum_{j=1}^g I_j\le\frac{16}{g(e^{2/\ell}-1)} .
$$
The degree-zero predictor has mean excess equal to the mean $I_j$ and total latent MSE exactly one. When $g\gg\ell$, it can therefore be near oracle *because neither model predicts most of the interior accurately*. Under short-range heat, the singleton information and the full $I_i$ likewise become tiny across a wide gap; §4 or direct evaluations quantify the particular case. When correlations reach across the gap, §5 illustrates the opposite behavior.

## 7. Consequences for computation

A standard full-vector one-hop recurrence for a polynomial of covariance degree $2m$ uses $2m$ sparse graph multiplications per action, of order $m\,\mathrm{nnz}(L)$ arithmetic for one dense right-hand side. Selecting observation rows after the full action does not remove these passes in this implementation. It is not a bound on arbitrary algorithms. Choose $\ell=n/12$ on growing cycles and a fixed relative budget, for example $\eta=.1$, $\nu=.1$. The uniform-risk obstruction forces $m=\Omega(n)$; the explicit polynomial works at $m=O(n)$. The usual full-graph recurrence then takes order $n^2$ work per generic covariance action. The same precision-model teacher has $Q=c^{-1}(aI+L)^2$, and its exact fixed-parameter posterior mean solves
$$
(Q+H_S^\top H_S/\nu)\hat g=H_S^\top y/\nu .
$$
Here $H_S$ selects observed vertices. The matrix is cyclic pentadiagonal, with bounded elimination width (retain the wraparound separator until last). A sparse direct solve for the full mean takes $O(n)$ real arithmetic and storage. The normalized variance factor can be obtained from the cycle Green function or the $n$ explicit eigenvalues in linear work. This comparison exhibits an actual loss of the low-degree recurrence's cost advantage in a stated regime. It does not price hyperparameter search, numerical precision as $a\downarrow0$, FFT methods, or arbitrary selected predictions. On two-dimensional grids and irregular roads, sparse precision factorization can introduce substantial fill, and iterative work depends on preconditioning, noise and the split. There is no universal degree at which wall-clock rankings switch. [Repository evidence and checks](NUMERICS.md) · [Sparse-precision literature](LITERATURE.md)

For the official truncated GRF comparison, every retained walk of length at most $m$ also deposits within $m$ hops of its start. Rows for two vertices more than $2m$ apart have disjoint feature support, so their realized Gram entry is zero at every walk budget. The same blind-target lower bound applies. Raising the walk count alone cannot repair a missing radius. This argument does not imply that increasing degree makes GRF faster than direct computation. That comparison depends on walk storage, realized support and inference costs.

