# Moments of the stopped, weighted walk

All expectations in sections 1–6 use the ideal random draws and fixed inputs specified in [QUESTION.md](QUESTION.md). Vectors of deposits are columns. Row $i$ of a feature matrix is the transpose of its feature vector.

## 1. Distribution of the retained path and estimator

For each stored slot $e$ out of $x$, let $y(e)$ be its destination, $a_e$ its signed weight, $d_x$ the number of slots at $x$, and $r_e=s/d_x$ the probability of both surviving and selecting it. Set $A_{xy}=\sum_{e:x\to y}a_e$. At an empty row there are no outgoing $r_e$. The following formula also works for a specified nonuniform proposal or state-dependent survival by using its actual per-slot probability $r_e>0$ and inverse-probability load $a_e/r_e$. The pin uses constant $s$ and uniform slots.

A retained path $\gamma=(i=x_0,e_1,x_1,\ldots,e_h,x_h)$ has $0\le h\le T$. Let $\tau_x=1-\sum_{e:x\to\cdot}r_e$ (thus $\tau_x=p$ at nonempty rows and $\tau_x=1$ at empty rows). Then

$$
\Pr_i(\gamma)=\left(\prod_{j=1}^h r_{e_j}\right)
\begin{cases}\tau_{x_h},&h<T,\\1,&h=T.\end{cases}
$$

This follows by multiplying conditional probabilities through the last retained step and marginalizing all subsequent draws. On a graph with no reachable empty row, $\Pr(h=k)=p s^k$ for $k<T$ and $\Pr(h=T)=s^T$. Define $Y_t=0$ for $t>h$ and otherwise

$$
Y_t=\left(\prod_{j=1}^t a_{e_j}/r_{e_j}\right)\mathbf e_{x_t},
\qquad U_i=\sum_{t=0}^T c_t Y_t,\qquad Y_0=\mathbf e_i .
$$

This specifies a finite discrete law, including coincidences where different paths give identical deposits. Equivalently, draw counts $(N_{i,\gamma})_\gamma$ from a multinomial with $W$ trials and the path probabilities above. Set $\hat f_i=W^{-1}\sum_\gamma N_{i,\gamma}U_i(\gamma)$ independently across $i$. The law of $\widehat K_{ij}=\hat f_i^\top\hat f_j$ is the pushforward of this product of multinomials. This construction specifies its full joint distribution without assigning independent draws to different lengths.

## 2. First and second moments of all length matrices

Define the nonnegative matrix $H$ by $H_{xy}=\sum_{e:x\to y} a_e^2/r_e$. For a canonical CSR with one slot per stored pair, $H_{xy}=d_x A_{xy}^2/s$ on those pairs. Use $H^0=A^0=I$, including at sinks. Let $m_{it}=(A^t)_{i,:}^\top$. Then

$$
\mathbb E_i Y_t=m_{it},\qquad
M_{i,tr}(u,v):=\mathbb E_i[Y_t(u)Y_r(v)]
=(H^t)_{iu}(A^{r-t})_{uv}\quad (t\le r).
$$

**Proof.** Sum over surviving prefixes ending at $u$ at time $t$. For a first moment every traversed slot contributes $r_e(a_e/r_e)=a_e$, whose path sum is $(A^t)_{iu}$. For a product of two coordinates, the initial $t$ steps must be the **same** path ending at $u$. Each contributes $r_e(a_e/r_e)^2$, whose path sum is $(H^t)_{iu}$. The surviving suffix from $u$ to $v$ has one copy of the load, giving $(A^{r-t})_{uv}$. Stopping after the final required time is unrestricted. For $t=r$ the endpoint Kronecker delta forces a diagonal raw moment. For $r<t$ transpose $M_{i,rt}$. This proof covers self-transitions, revisits, signed weights and empty rows.

For averaged deposits $\bar Y_{it}$ combine the shared-walk term with $W(W-1)$ distinct-walk products:

$$
\mathbb E[\bar Y_{it}\bar Y_{jr}^\top]
=m_{it}m_{jr}^\top+
\frac{\mathbf1_{\{i=j\}}}{W}\left(M_{i,tr}-m_{it}m_{ir}^\top\right).
$$

Write $\mu_i=\sum_t c_t m_{it}$ and $C_i=\sum_{t,r}c_tc_r M_{i,tr}-\mu_i\mu_i^\top$. Thus $\mathbb E\hat f_i=\mu_i$, $\operatorname{Cov}(\hat f_i)=C_i/W$, and $\mathbb E\widehat F=F$. In particular a diagonal raw moment at one length does not imply a diagonal coordinate covariance inside a feature row.

## 3. Bias of the same-feature Gram

Expanding $\widehat F=F+E$ with $\mathbb E E=0$ gives $\mathbb E\widehat K-K=\mathbb E[EE^\top]\succeq0$. For independent starts the expected inner product between two different row errors is zero. For a row paired with itself the inner product is its squared error. Consequently

$$
\boxed{\quad\mathbb E\widehat K=K+D/W,\qquad
D=\operatorname{diag}(D_1,\ldots,D_n),\quad D_i=\operatorname{tr} C_i.\quad}
$$

For the exact weaker condition, off-diagonal bias vanishes **if and only if** $\mathbb E[(\hat f_i-\mu_i)^\top(\hat f_j-\mu_j)]=0$ for $i\ne j$. Full coordinatewise independence is sufficient. Within a row with identical marginal walk laws the stated $D_i/W$ holds if the sum of expected centered inner products over distinct walks vanishes. Without that assumption the sum divided by $W^2$ must be added. Conditional on coefficients independent of the walks the result also holds. If coefficients were fitted on these walks, conditioning on the fit generally changes the walk law.

Taking the trace of the moment in section 2 requires that both deposits land at the **same** vertex. With $\operatorname{diagvec}(B)$ denoting the vector of diagonal entries,

$$
D_i=\sum_{t=0}^T c_t^2 (H^t\mathbf1)_i
+2\sum_{0\le t<r\le T}c_tc_r[H^t\operatorname{diagvec}(A^{r-t})]_i
-\|\mu_i\|^2 .
$$

The cross terms count signed weighted returns over the suffix. The $c_0$ terms cancel because $Y_0$ is deterministic. Define $v_{it}=(H^t\mathbf1)_i-\|m_{it}\|^2$. A useful local bound follows by the triangle inequality for the centered random vector in $L^2$:

$$
0\le D_i\le\left(\sum_{t=1}^T |c_t|\sqrt{v_{it}}\right)^2
\le \left(\sum_{t=1}^T |c_t|\|H\|_\infty^{t/2}\right)^2.
$$

Here $\|H\|_\infty=\max_{x:d_x>0}(d_x/s)\sum_{e:x\to\cdot}a_e^2$ (zero for an empty graph of edges). $D_i=0$ exactly when $U_i$ is constant almost surely. The local formula can be much sharper when coefficients of opposite signs cancel. For the finite cap all these moments exist.

**Degree two.** Write $b=c_1$ and $g=c_2$ with amplitude already absorbed. The diagonal traces of the length-covariance blocks are
$$
v_{i1}=(H\mathbf1)_i-\|A_{i,:}\|^2,\qquad
v_{i2}=(H^2\mathbf1)_i-\|(A^2)_{i,:}\|^2,\qquad
u_{i12}=[H\operatorname{diagvec}(A)]_i-\langle A_{i,:},(A^2)_{i,:}\rangle.
$$
Then $D_i=b^2v_{i1}+2bg\,u_{i12}+g^2v_{i2}$. This uses the actual signed Laplacian in both deterministic terms.

## 4. Second moments of the Gram entries themselves

The covariance of a feature row gives the mean Gram but does not determine its diagonal variance. For distinct $i,j$, condition on one row and use independence to get

$$
\operatorname{Var}(\widehat K_{ij})=
\frac{\mu_i^\top C_j\mu_i+\mu_j^\top C_i\mu_j}{W}
+\frac{\operatorname{tr}(C_i C_j)}{W^2}.
$$

Indeed $\mathbb E(\hat f_i^\top\hat f_j)^2=\operatorname{tr}[(\mu_i\mu_i^\top+C_i/W)(\mu_j\mu_j^\top+C_j/W)]$. A realized off-diagonal entry can therefore have standard deviation of order $W^{-1/2}$ even when its bias is zero.

Here is an exact construction for **every** joint second moment $\mathbb E[\widehat K_{ij}\widehat K_{kl}]$, including variances of diagonal entries and covariances for intersecting pairs. For $m=1,\ldots,4$ define
$$
(H_m)_{xy}=\sum_{e:x\to y} a_e^m/r_e^{\,m-1}.
$$
Thus $H_1=A,\ H_2=H$. For a list of $m$ coordinates and times, sort the labeled pairs by time so that $t_1\le\cdots\le t_m$. Let $P_v=\mathbf e_v\mathbf e_v^\top$. The single-walk raw moment of the corresponding $Y$ coordinates is
$$
\mathbf e_i^\top H_m^{t_1}P_{v_1}H_{m-1}^{t_2-t_1}P_{v_2}
\cdots H_1^{t_m-t_{m-1}}P_{v_m}\mathbf1
$$
(with just $H_1^{t_1}P_{v_1}$ between the outer vectors for $m=1$). The product through the first required time has $m$ copies of the load on each traversed slot. Each recorded endpoint fixes the current vertex and consumes one copy. Zero powers enforce identical positions at tied times. This proves the construction by the same path sum as in section 2.

Define $S_i(v_1,\ldots,v_m)=\mathbb E\prod_a U_i(v_a)$ by summing this expression over all $m$ **labeled** times from 0 to $T$, weighting by $\prod_a c_{t_a}$. Then the corresponding row-average moment is
$$
B_i(v_1,\ldots,v_m)=W^{-m}\sum_{\pi}(W)_{|\pi|}\prod_{b\in\pi} S_i((v_a)_{a\in b}).
$$
The sum is over set partitions of the $m$ labels. Each block uses one walk, different blocks use different walks, and $(W)_k=W(W-1)\cdots(W-k+1)$ counts injective assignments (zero for $k>W$). This accounts for all terms in the expansion of the $m$ sample means.

For each $u,v$, form the four labeled factors $(i,u),(j,u),(k,v),(l,v)$. Group them by start vertex and multiply the $B$ values for the resulting coordinate lists. Summing this product over $u,v$ gives $\mathbb E[\widehat K_{ij}\widehat K_{kl}]$ by independence across starts. Subtract the product of the means in section 3 for the covariance. Four distinct starts give zero covariance. All four labels at one start use the fourth row moment.

For an explicit diagonal variance, let $X=U_i-\mu_i$, $h_i=\mathbb E[X\|X\|^2]$, and $g_i=\mathbb E\|X\|^4$. Then
$$
\operatorname{Var}(\widehat K_{ii})
=\frac{4\mu_i^\top C_i\mu_i}{W}
+\frac{4\mu_i^\top h_i+2\operatorname{tr}(C_i^2)}{W^2}
+\frac{g_i-(\operatorname{tr}C_i)^2-2\operatorname{tr}(C_i^2)}{W^3}.
$$
To see this, write $\hat f_i=\mu_i+\bar X$. Centering kills any product where a walk appears just once. Hence $\mathbb E[\bar X\|\bar X\|^2]=h_i/W^2$ and $\mathbb E\|\bar X\|^4=\{g_i+(W-1)[(\operatorname{tr}C_i)^2+2\operatorname{tr}(C_i^2)]\}/W^3$ from the three pairings of four labels. Expanding the squared row norm gives the displayed variance.

## 5. Size of the bias on the PR ring

For a simple cycle on $n\ge5$ vertices, $A=L=I-(S+S^\top)/2$ for cyclic shift $S$. Each CSR row has three slots. For $s=1/2$, each row of $H$ sums to $9$, so $H^2\mathbf1=81\mathbf1$. The nonzero stencil of $L^2$ is $(1/4,-1,3/2,-1,1/4)$. Thus $\|L_{i,:}\|^2=3/2$, $\|(L^2)_{i,:}\|^2=35/8$, and $\langle L_{i,:},(L^2)_{i,:}\rangle=5/2$. With the PR's **unscaled** $b=a_1-4a_2,\ g=2a_2$, every vertex has
$$
D_i=\sigma^2\left(\tfrac{15}{2}b^2+13bg+\tfrac{613}{8}g^2\right).
$$
At initialization $\beta=2/(1+e^{-1})$, $b=-\beta/2$, $g=\beta^2/8$, $\sigma=\log(1+e)$. At the stress state $(b,g,\sigma)=(-2.15,.9,1.5)$. These expressions apply to both large pilot rings through their local stencils. [Initialization](https://github.com/josephor1271/graph-gp-research/blob/8a89675c0306f757c1d284d85d9f97d16accfb2f/learned_polynomial.py#L16-L26) · [Pilot states](https://github.com/josephor1271/graph-gp-research/blob/8a89675c0306f757c1d284d85d9f97d16accfb2f/OPERATOR_PILOT.md)

| Fixed state | $D_i$ | $D_i/100$ | $D_i/256$ | $D_i/1024$ | Observation-noise variance |
|---|---:|---:|---:|---:|---:|
| Initial | 11.969777 | .119698 | .046757 | .011689 | .693247 |
| Stress | 161.055000 | 1.610550 | .629121 | .157280 | .050000 |

## 6. Fixed-parameter GP consequences

Consider distinct train vertices $S$ and disjoint test vertices $U$. Let $B=K_{SS}+\nu I$ with $\nu>0$, $\Delta_S=D_{SS}/W$, $C=K_{US}$, $V=K_{UU}$, and $\Delta_U=D_{UU}/W$. In the GP **defined by the mean kernel**, the training matrix becomes $B+\Delta_S$, the cross block remains $C$, and the latent test block becomes $V+\Delta_U$. Repeated observations of the same vertex instead select the same bias entry, including off-diagonal observation pairs.

Set $H_B=B^{-1/2}\Delta_S B^{-1/2}$, $R=B^{-1}-(B+\Delta_S)^{-1}=B^{-1/2}H_B(I+H_B)^{-1}B^{-1/2}\succeq0$. Then the change in posterior mean at $U$ is $-CRy$ and the change in conditional latent covariance is $\Delta_U+CRC^\top\succeq0$. Direction and magnitude of the mean change depend on $y$ and $C$. If $\eta=\|H_B\|_2$, then $\|B^{1/2}RB^{1/2}\|_2=\eta/(1+\eta)$ and $\eta\le \max_{i\in S}D_i/(W\nu)$. This gives a scale for the change in the solve.

For the total Gaussian log marginal likelihood $\ell$ at centered $y$,
$$
\ell(B+\Delta_S)-\ell(B)
=\tfrac12\left[y^\top R y-\log\det(I+H_B)\right].
$$
The sign can change with the data. The extreme eigenvalues of $B+\Delta_S$ are bounded below by those of $B$ plus $\min_i(\Delta_S)_{ii}$ and above by those of $B$ plus $\max_i(\Delta_S)_{ii}$ (min–max principle on $S$). In particular a uniform shift $\delta I$ gives condition number $(\lambda_{\max}(B)+\delta)/(\lambda_{\min}(B)+\delta)$. A nonuniform shift can worsen conditioning.

**Example at the PR stress coefficients.** On an eight-vertex ring, observe vertex 0 with $y=1$, predict the adjacent vertex, and use $\nu=.05$. Dense polynomial evaluation gives $K_{00}=.455625,\ K_{10}=.3346875$. The last column uses all eight vertices solely to illustrate the condition number of a nonscalar training matrix.

| Kernel used | Posterior mean | Latent variance | One-observation negative log marginal likelihood | $\kappa_2$ with all vertices observed |
|---|---:|---:|---:|---:|
| Direct polynomial | .66193 | .23409 | 1.56683 | 41.7621 |
| Mean Gram, $W=100$ | .15816 | 2.01324 | 1.53002 | 2.3478 |
| Mean Gram, $W=1024$ | .50488 | .44393 | 1.46763 | 11.5716 |

Thus a positive bias can materially reduce conditioning difficulties while changing predictions and uncertainty. For an individual draw both the training and cross blocks fluctuate. Inversion and log determinant are nonlinear. [COUNTEREXAMPLES.md](COUNTEREXAMPLES.md) computes the average of per-draw posterior means and variances and exhibits the difference from conditioning with $\mathbb E\widehat K$. Comparing held-out RMSE after learning in PR #23 does not isolate this bias.

