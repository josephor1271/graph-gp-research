# Where geometric degree rules fail

Here $L=I-P$ is the symmetric normalized Laplacian of a loop-free undirected graph, $P=D^{-1/2}AD^{-1/2}$. The covariance degree is $r$; a root polynomial of degree $m$ squared gives $r\le 2m$. Throughout, the teacher and predictor have known zero mean. A fitted global trend can predict across an arbitrarily wide gap using its own model.

## A fully covered region that every quadratic covariance mispredicts

Take the six-vertex tree with edges $01,02,13,24,25$. Observe only vertex 0 with noise variance $v=1/10$. Every vertex is at most two hops from it. For the three leaves $U=(3,4,5)$, any covariance polynomial $p(L)$ of degree at most two has
$$
p(L)_{U0}=p_2(L^2)_{U0}
=\frac{p_2}{6\sqrt 2}(3,2,2)^\top.
$$
The two-step walk to a leaf goes through a parent of degree two or three. Its product of normalized edge weights is $1/(d_{\rm parent}\sqrt2)$. The posterior mean across the leaves is therefore proportional to $(3,2,2)$ for every observed value, every admissible polynomial and every positive working noise. The restriction holds for every squared linear root.

For a heat teacher $K_t=e^{-tL}$, the limit at large $t$ is $uu^\top$, $u_j=\sqrt{d_j/10}$. In this limit $K_{00}=1/5$ and every leaf has the *same* covariance $\sqrt2/10$ with vertex 0. Write $k=K_{U0}$ and let $\Pi$ be the Euclidean projector onto $(3,2,2)$. The teacher mean is $k y_0/(K_{00}+v)$. Any student confined to the line incurs summed excess leaf MSE at least
$$
\frac{\|(I-\Pi)k\|^2}{K_{00}+v}
\;\longrightarrow\;
\frac{(2/100)(3-49/17)}{3/10}
=\frac{2}{255}.
$$
The bound per leaf is one third of this. The limiting teacher's summed information gain is $1/5$, so at least $2/51$ of it is missed. The finite-time summed bound at $t=8$ is $0.00427849$ with summed information gain $0.195858$ (six-by-six symmetric eigendecomposition). Since projection is pointwise in $y_0$, selection of the polynomial from that observation still obeys the bound. A normalized Matérn teacher $(I+L/\tau)^{-\alpha}$ with fixed $\alpha>0$ tends to the same projector as $\tau\downarrow0$.

More generally, all posterior mean vectors on $U$ from degree-$r$ covariance polynomials lie in the joint column space of $(L^j)_{US}$, $0\le j\le r$. Multiplying by the inverse noisy training block changes their coefficients within that space. A weighted least-squares distance of the teacher's predictions from this space supplies a necessary degree test even when every vertex is covered. The space relaxes both the positive-semidefinite constraint and the common-coefficient constraint. A zero projection residual alone does not construct an admissible polynomial.

## Partial coverage allows observations to act beyond the covariance radius

On the four-node path $0,1,2,3$ let $K=(I+P)^2$, observe $S=(2,3)$, and use noise variance $1/4$. The model has a one-degree root, a covariance radius of two, and $K_{03}=0$. Yet
$$
K_{S0}=(1/(2\sqrt2),0)^\top,\qquad
K_{SS}+\tfrac14I=
\begin{pmatrix}2&\sqrt2\\ \sqrt2&7/4\end{pmatrix}.
$$
Solving gives the posterior mean $7y_2/(12\sqrt2)-y_3/3$ at vertex 0. Observation 3 helps through its relation to the reachable observation 2. Scaling $K$ and the noise by $1/4$ gives the same predictor with anchored root $q(z)=1-z/2$. Thus requiring every used observation to be within $r$ hops would give an incorrect lower bound. If **all** observations are farther away, the full cross row is zero and the zero-mean predictor returns zero. A separate sufficient screening condition is disconnection in the working training covariance block from every directly reachable observation.

## Hop distance and signal variance can both overstate predictive information

- **A one-hop weak bridge.** On the same four-node path assign edge weights $(1,\varepsilon,1)$. Train at 1 and predict at 2. For every $\varepsilon>0$ these are nearest neighbors. At $\varepsilon=0$, the normalized Laplacian splits into two disjoint edges with positive degrees. By continuity $[e^{-tL}]_{21}\to0$ and $[(\tau I+L)^{-\alpha}]_{21}\to0$ as $\varepsilon\downarrow0$ at any fixed $t,\tau,\alpha>0$. Both teachers have positive limiting marginal variances. The information from the training value is $K_{21}^2/(K_{11}+v)$ and tends to zero. Observed-vertex density and hop coverage are identical for all positive $\varepsilon$.
- **Long range with little absolute signal.** On an $n$-cycle, the unscaled heat kernel at equilibrium is $\mathbf1\mathbf1^\top/n$, giving pairwise correlation one. A predictor that always returns zero has total per-vertex latent MSE $1/n$ and excess at most $1/n$. Scaling the kernel by $n$ gives unit signal variance with the same correlations. In that case $s$ equally noisy observations carry information $s/(s+v)$ about each unobserved vertex. Thus an asymptotic necessity claim based on *absolute* excess must specify amplitude and noise normalization. At finite heat time the same contrasts can be approached by continuity.
- **Large graph diameter with simple teacher.** Independent vertex values give $K=I$. No collection of observations from other vertices carries information. An arbitrarily wide geographic gap forces no excess relative to the Bayes predictor. At fixed positive noise this example is approached continuously by heat teachers as $t\downarrow0$ or normalized Matérn teachers as $\tau\to\infty$.

## A recurrence cost obstruction is specific to the computation model

The one-power graph Matérn on a connected normalized path has precision $Q=\tau I+L$, $\tau>0$. Its covariance has positive entries at all distances: the convergent series $Q^{-1}=(1+\tau)^{-1}\sum_{j\ge0}(P/(1+\tau))^j$ has a positive contribution from every connecting path. With noisy observations the posterior precision remains tridiagonal, $Q+H_S^\top H_S/v$, where $H_S$ selects the training vertices. The posterior mean solves this tridiagonal system with right-hand side $H_S^\top y/v$, which takes linear arithmetic and storage by tridiagonal elimination. Increasing the covariance correlation length leaves this sparsity pattern intact. A degree lower bound for a full-graph sequence of one-hop covariance multiplications gives no comparable lower bound for this exact precision solver. Fill on other graphs, the chosen output, and conditioning affect a computational comparison. [Borovitskiy et al., graph Matérn precision](https://proceedings.mlr.press/v130/borovitskiy21a/borovitskiy21a.pdf)

Even when approximating the teacher spectrally on the *whole graph*, degree depends on the realized spectrum. On $K_n$, the normalized Laplacian has just two eigenvalues, $0$ and $n/(n-1)$. Interpolating the two values of $\sqrt{h(\lambda)}$ gives a linear root with exact covariance $h(L)$ for any nonnegative spectral teacher, at every correlation length. Bounds based on uniform approximation over an entire spectral interval can therefore overestimate the degree needed on a fixed graph.
