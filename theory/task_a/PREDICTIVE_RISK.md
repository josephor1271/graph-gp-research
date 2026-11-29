# Predicting at a vertex with sampled training and test features

Let $f_i$ be the deterministic polynomial root row, written as a column. Let $X=F_{S,:}$ be the deterministic training feature matrix for distinct observed vertices $S$, and let $Z=\widehat F_{S,:}$ be the corresponding sampled rows. Take a disjoint test vertex $i$, a fixed noise variance $\nu>0$, and a fixed graph and polynomial. The deterministic data-generating GP can be written as $g_i=f_i^\top u$, $y=Xu+\epsilon$, where $u\sim N(0,I)$ and $\epsilon\sim N(0,\nu I)$ independently. Take the walk banks independent of these draws. The target is the **posterior mean's squared prediction error** for a held-out latent value. Predicting a fresh noisy label adds its noise variance to every risk below.

Use the full feature Gram. A call to a diagonal shortcut in the pinned software can return a different value or raise. The executable issue and the effects on earlier results are documented in the [diagonal audit](DIAGONAL_AUDIT.md). The role of ideal independent streams, finite cutoffs and fixed coefficients is specified in [QUESTION.md](QUESTION.md).

## Conditional risk at a fixed observation vector

Define the training covariance $B=XX^\top+\nu I$ and the two maps from observations to feature weights
$$
G=X^\top B^{-1},\qquad \widehat G=Z^\top(ZZ^\top+\nu I)^{-1}.
$$
The deterministic posterior mean is $m_i=f_i^\top Gy$. The full walk predictor is $\hat m_i=\hat f_i^\top\widehat G y$. The hybrid predictor uses exactly the same trained weights with the exact test feature, $\tilde m_i=f_i^\top\widehat G y$. Its train/test block is $F_{U,:}Z^\top$ for a test set $U$; using $K_{US}$ with the sampled training block would give a different experiment.

Let $\xi_i=\hat f_i-f_i$. Conditional on $(Z,y)$, independent held-out walks give $\mathbb E\xi_i=0$ and $\mathbb E[\xi_i\xi_i^\top]=C_i/W$. In particular, $C_i$ is the covariance of the complete single-walk feature. With the notation of the [mixed-length derivation](DERIVATIONS.md), its entries use
$$
C_i=\sum_{t,r}c_tc_r M_{i,tr}-f_if_i^\top,\quad
M_{i,tr}(u,v)=(H^t)_{iu}(A^{r-t})_{uv}\quad(t\le r),
\qquad M_{i,rt}=M_{i,tr}^\top .
$$
Here $H_{uv}$ sums $a_e^2/r_e$ over stored slots from $u$ to $v$. The prefix walk, including its stopping decisions, is shared across lengths.

Writing $\hat m_i-m_i=(\tilde m_i-m_i)+\xi_i^\top\widehat G y$ and taking the conditional expectation kills the cross term. Hence
$$
\boxed{\mathbb E_{\rm test}[(\hat m_i-m_i)^2\mid Z,y]=
\underbrace{\big[f_i^\top(\widehat G-G)y\big]^2}_{\text{training feature error}}+
\underbrace{\frac{(\widehat G y)^\top C_i(\widehat G y)}{W}}_{\text{test feature variance}}.}
$$
The first term includes all changes to the fitted linear weights caused by the sampled training rows. The second is the variance of a scalar projection of the test feature. Its trace $D_{ii}=\operatorname{tr}C_i$ alone generally cannot recover it. Replacing the test feature by its exact row removes this second term in conditional expectation, although an individual sampled test prediction can be closer.

To obtain **prediction risk** for $g_i$, add $s_i^2=K_{ii}-f_i^\top X^\top B^{-1}Xf_i$, the deterministic GP posterior variance. Indeed, conditional on $y$, $g_i-m_i$ has mean zero, variance $s_i^2$, and is independent of the walks. This proves the Bayes-risk decomposition and explains why errors in estimating a posterior mean can be small relative to the prediction error already present with exact inference.

## Integrating over Gaussian targets

The training features are independent of $y\sim N(0,B)$. Holding $Z$ fixed and using $\mathbb E[yy^\top]=B$ gives exact conditional **excess** risk above $s_i^2$:
$$
\boxed{
\mathcal E_i(Z)=
\underbrace{\|B^{1/2}(\widehat G-G)^\top f_i\|^2}_{T_i(Z)}
+
\underbrace{\frac1W\operatorname{tr}(C_i\widehat G B\widehat G^\top)}_{V_i(Z)}.}
$$
Averaging $T_i+V_i$ over the finite multinomial law of the training walks is the exact unconditional excess. Numerical integration over all training configurations is unnecessary to integrate out $y$ or the test bank. The underlying GP posterior interpretation uses Gaussianity; averaging a fixed linear map's squared output uses only the second moment of $y$.

For distinct disjoint test vertices, the matrix of excess second moments conditional on $Z$ is
$$
F_{U,:}(\widehat G-G)B(\widehat G-G)^\top F_{U,:}^\top+
\operatorname{diag}_{i\in U} V_i(Z).
$$
Averaging its diagonal gives per-vertex excess MSE. Identical query vertices reuse the same sampled row, so their variance terms are copied to the corresponding cross positions. At training vertices the sampled row is already known given $Z$, invalidating the fresh-row calculation. Conditional means or covariances that depend on the training bank must be used for coupled test streams. Finite pseudorandom seed lists give numerical approximations to the ideal law.

## What the four comparison arms measure

| Predictor | Target-integrated excess at vertex $i$ |
|---|---|
| Exact polynomial GP | Zero |
| GP with expected GRF kernel $K+D/W$ | $k_i^\top R B R k_i$, with $k_i=Xf_i$, $R=B^{-1}-(B+D_{SS}/W)^{-1}$ |
| Sampled training rows, exact test rows | $\mathbb E_Z T_i(Z)$ |
| Sampled training and test rows | $\mathbb E_Z[T_i(Z)+V_i(Z)]$ |

The second row follows because $i\notin S$ leaves its cross covariance $k_i$ unchanged. For the full arm with a particular **pair** of realized banks, the Gaussian-integrated excess is $\|B^{1/2}(\widehat G^\top\hat f_i-G^\top f_i)\|^2$. This gives a separate way to check the decomposition without drawing targets.

There is a difference even in the orders of these quantities at large $W$ on a fixed finite graph. The resolvent identity bounds $\|R\|\le\|D_{SS}\|/(W\nu^2)$, giving $O(W^{-2})$ excess for the mean-kernel predictor. For actual rows, write $G(X)=X^\top(XX^\top+\nu I)^{-1}$. In direction $E$ its derivative is
$$
\mathrm dG=(I-GX)E^\top B^{-1}-GEG .
$$
The singular values of $X$ give $\|G\|_2\le1/(2\sqrt\nu)$ and $\|I-GX\|_2\le1$. Thus along any line segment $\|\mathrm dG\|_F\le5\|E\|_F/(4\nu)$. Applying this bound to $Z-X$, whose expected squared Frobenius norm is $\sum_{j\in S}\operatorname{tr}(C_j)/W$, gives
$$
\mathbb E T_i\le
\frac{25\|B\|_2\|f_i\|^2}{16\nu^2W}\sum_{j\in S}\operatorname{tr}(C_j),
\qquad
\mathbb E V_i\le\frac{\|B\|_2\operatorname{tr}(C_i)}{4\nu W}.
$$
For independent walks, $Z\to X$ in probability. The uniform gain bound permits taking expectations, so $W\,\mathbb E V_i\to\operatorname{tr}(C_i G B G^\top)$. Whenever this coefficient is positive the realized-bank excess is of order $1/W$. These are fixed-noise, fixed-graph statements. The conditional formulas are more informative for small $\nu$.

## Exact counterexample to using the expected kernel for prediction risk

Take the two-vertex Laplacian with diagonal $1$, off-diagonal $-1$, root $I-L$, survival $1/2$, $W=1$, one training vertex, and $\nu=1$. The true root exchanges the two vertices. Thus $K=I$, $\mathbb E\widehat K=7I$, and both models predict zero at the other vertex for every training value. Their latent Bayes risk under the true model is one.

In training coordinates the three possible sampled rows are $(1,0),(-3,0),(1,4)$ with probabilities $1/2,1/4,1/4$. The exact test row is $(1,0)$, its covariance is $\bigl(\begin{smallmatrix}3&1\\1&3\end{smallmatrix}\bigr)$, and $\mathbb E y^2=2$. For row $z$ put $d=1+\|z\|^2$. Summing $2z_1^2/d^2$ and $2z^\top C_i z/d^2$ over these three possibilities gives training and test excess $1201/4050$ and $3953/4050$. Independent enumeration of all nine train/test pairs gives the same total, $859/675$. The full predictor therefore has total latent risk $1+859/675$, even though the mean kernel gives the oracle posterior mean. [Rational verification](verify_risk.py)

## Covariance actions and refitting

For any positive definite sampled training system $\hat B$ and its sampled cross vector $\hat k_i$, put $a_i=B^{-1}k_i$ and $\hat a_i=\hat B^{-1}\hat k_i$. Subtracting their normal equations gives
$$
\hat a_i-a_i=\hat B^{-1}\big[(\hat k_i-k_i)-(\hat B-B)a_i\big].
$$
Predictive excess measures $\|B^{1/2}(\hat a_i-a_i)\|^2$. A random probe of the training covariance can see large errors in directions given little weight by $a_i$. Cross-vector errors can reinforce or cancel the training perturbation, and observation noise affects the solve. The [controlled experiment and PR rescoring](RISK_RESULTS.md) quantify these differences.

If a parameter $\hat\theta$ is selected using only $Z$'s underlying training walks and $y$, condition on **those walks and $y$**. Exact test features and $C_i(\hat\theta)$ must use the selected root. The two conditional terms still hold with $\tilde m_i(\hat\theta)-m_i(\theta_{\rm true})$ as the first discrepancy and the selected gain in the second. The first term now also includes parameter-selection error. The weights depend on $y$, so replacing $yy^\top$ by $B$ after conditioning on the fit is generally invalid. Selection that looks at test walks can also change their conditional law. The fixed-parameter experiment integrates $y$ analytically. The separate refit comparison uses common sampled targets and a training-only marginal likelihood.

