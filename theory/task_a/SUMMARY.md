# Graph random features in PR #23: covariance bias and predictive risk

## Predictive risk

At a fresh held-out vertex, the sampled posterior mean has two sources of excess squared error. The first is the error that would persist with an exact test feature. The second is the single-walk test covariance projected onto the learned feature weights, divided by the number of walks. Both terms can be integrated exactly over Gaussian targets at fixed parameters. The mean-kernel predictor can have zero excess while the sampled predictor has positive excess. [Derivation and exact two-vertex example](PREDICTIVE_RISK.md)

In the 16-vertex, 512-bank comparison at the PR stress root, noise .05 and 1,024 walks, the mean kernel gave .01352 excess latent MSE. Sampled training with exact test features gave .02784. Sampling the test features contributed another .03797 in expectation. The fully realized estimate was .06527 ± .00121. At initialization and its higher noise the realized excess was .00161, against an irreducible latent MSE of .79008. A separate training-only refit changed the results materially. [Four-arm experiment and refits](RISK_RESULTS.md)

The existing moments predict a 5K stress-state relative action scale of .713 on the ring and about 1.750 on the road at 1,024 walks. The PR's realized three-seed medians were .720 and 1.711. At 100 walks in the heat regime, rescoring the exact kernel at the Walk fit accounts for .01286 of the observed .01293 RMSE gap. In the mixed regime at the same budget, substituting the realized bank at its fitted parameters reverses the sign of the gap. These endpoint contrasts use the actual road targets. [PR comparisons](RISK_RESULTS.md)

The pinned stack has two failing diagonal-query paths. The inspected historical scores used full covariance actions, dense blocks, mean-only inference or pathwise samples. The audit reproduced an archived traffic fit's scores and found no prior conclusion requiring revision on this account. The independent literature check identifies precedents for GP excess risk, conditional random-feature prediction and empirical mean embeddings. [Diagonal audit](DIAGONAL_AUDIT.md) · [Literature review](LITERATURE.md)

## Covariance bias

For fixed polynomial coefficients, the pinned walk algorithm has an unbiased feature matrix under independent ideal draws. Reusing that matrix on both sides of the Gram product gives the exact identity
$$
\mathbb E\widehat K=K+D/W,\qquad D_{ii}=\mathbb E\|U_i-\mathbb E U_i\|^2,
$$
where $U_i$ is the entire feature vector deposited by **one walk** from vertex $i$. Independence between starts removes off-diagonal bias. Averaging $W$ independent walks at the same start divides the diagonal bias by $W$. A fixed executable seed gives a single realization.

**The dependence between lengths determines the coefficient.** In the product of a length-$t$ and a length-$r$ deposit, $t\le r$, the first $t$ transitions are shared. Their moment matrix propagates with $H_{xy}=\sum_{e:x\to y}a_e^2/r_e$ where $r_e$ is the probability of surviving and taking slot $e$. The remaining transitions propagate with the original signed matrix $A$. This gives every pair of length moments and the exact graph-dependent $D$. On a two-vertex graph, dropping the cross term gives 62 for either sign of the quadratic coefficient. The correct values are 70 and 54. The same prefix argument through fourth order gives second moments for every pair of Gram entries, including those that share a vertex. [Derivations, sections 2–4](DERIVATIONS.md)

**Magnitude in the pilot.** At 1,024 walks per vertex, the expected shift on the PR ring is 0.011689 at initialization (1.69% of the noise variance) and 0.157280 at the stress setting (3.15 times the noise variance). On an eight-vertex ring with the stress parameters, observing a unit target at one vertex gives a direct posterior mean of 0.66193 at its neighbor. Using the mean sampled kernel gives 0.50488 and increases the latent variance from 0.23409 to 0.44393. These are exact fixed-model comparisons up to the displayed rounding. The GP obtained by conditioning separately on each draw has different average predictions, as the enumerated two-vertex example shows. [Ring and GP calculations, sections 5–6](DERIVATIONS.md) · [Counterexamples](COUNTEREXAMPLES.md)

**What was known.** The original GRF theorem uses two independent feature ensembles. Later papers identify the same-feature diagonal bias and explicitly state its $O(1/W)$ rate. The calculation here identifies the vertexwise coefficient for the pinned, signed, finite polynomial and evaluates it at the PR parameters. The reviewed literature does not establish priority for that calculation. [Literature review](LITERATURE.md) · [Zhang et al., section 2, footnote 3](https://openreview.net/pdf?id=89SQfLguNn)

## Verification

An independent derivation and adversarial proof check agreed on the squared-weight prefix and the distinction between ideal and seeded draws. Exhaustive enumeration then checked the formulas using rational arithmetic. Run these commands from the workspace root:

~~~sh
python3 -B theory/task_a/verify_moments.py
results/traffic_env/bin/python -B theory/task_a/verify_pinned.py
~~~

| Check | Result |
|---|---|
| Single-walk moments on a signed, directed three-vertex graph | 9,288 exact coordinate identities of orders one through four passed for survival probabilities 1 and 2/3. Cases include repeated times, a stored zero, repeated destinations and a sink. |
| Two-vertex Gram and GP | Full joint enumeration at $W=1,2,3$ reproduced diagonal and off-diagonal means and variances. At $W=1$ it reproduced the expected conditional mean $-2/17$ for a unit observation and expected latent conditional variance $104/17$. |
| Eight-vertex PR ring | Independent summation over paths reproduced $D_i=11.969777431$ and $161.055000000$ at the two states. Float64 dense solves reproduced the GP table. |
| Pinned executable | All 18 retained path outcomes of the signed test graph matched the actual walk loop under prescribed draws. A two-process public `GRFSampler` call with $W=7$ matched the verified worker deposits after seeding and normalization. Torch emitted its sparse CSR support and invariant-check warnings. |

[Problem, assumptions and source revisions](QUESTION.md) · [Exact enumeration](verify_moments.py) · [Pinned-source check](verify_pinned.py)

## Remaining question

The saved endpoints now separate changes in empirical RMSE from substituting parameters, the mean kernel and the realized kernel in one specified order. The expected train-walk and test-walk contributions across repeated fits on new road data remain unmeasured.

