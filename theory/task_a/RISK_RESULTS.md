# Predictive-risk experiment and PR #23 comparison

## Four predictors at matched parameters

Use a 16-vertex ring and the pilot's signed normalized Laplacian, survival $1/2$, and retained lengths 0, 1 and 2. Observe vertices 0, 1, 6 and 11, and predict the remaining 12 with equal weight. This split includes adjacent training vertices and gaps. The generating GP and all four fixed predictors use exactly the same root and noise. Cross the PR's initial and stress roots with noise variances $.05$ and $\log 2+.0001$. The root coefficients, including signal scale, are given in the [moment derivation](DERIVATIONS.md).

For each $W$, sample 512 independent pseudorandom feature banks using separate NumPy SeedSequence children. For each start, one multinomial draw gives the counts of its 13 possible retained paths. This samples the ideal finite walk law directly. The same counts are used across candidate coefficients and noise levels; different budgets use different streams. This is a theory experiment, separate from the official implementation and its executable seed schedule. The preceding milestone checked path semantics against the pin. All four methods use float64 dense linear algebra, positive observation noise, and no additional jitter.

The **exact** column is per-test-vertex latent Bayes MSE. The other predictor columns give **excess** MSE above it, so the exact predictor has excess zero in every row. “Mean kernel” uses $K+D/W$. “Hybrid” uses sampled training rows and exact test rows. “Test term” integrates out test walks using $C_i/W$. “Realized” uses an actual train and test bank per seed, and reports its mean excess ± one between-seed Monte Carlo standard error. Every fixed-arm loss integrates the Gaussian training targets exactly. Add the “exact” column to an excess to obtain total latent MSE, and add $\nu$ again for noisy labels. [Risk identities](PREDICTIVE_RISK.md) · [Experiment](verify_risk.py)

| Root | Walks | Noise variance | Exact MSE | Mean kernel excess | Hybrid excess | Test term | Realized excess ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|
| initial | 100 | 0.050 | 0.76736 | 0.000761 | 0.02986 | 0.02085 | 0.05045 ± 0.00196 |
| initial | 100 | 0.693 | 0.79008 | 0.000164 | 0.00819 | 0.00953 | 0.01783 ± 0.00040 |
| stress | 100 | 0.050 | 0.22333 | 0.128275 | 0.14746 | 0.16264 | 0.31119 ± 0.00643 |
| stress | 100 | 0.693 | 0.34840 | 0.034226 | 0.06256 | 0.12136 | 0.18379 ± 0.00335 |
| initial | 256 | 0.050 | 0.76736 | 0.000135 | 0.00785 | 0.00722 | 0.01543 ± 0.00045 |
| initial | 256 | 0.693 | 0.79008 | 0.000027 | 0.00289 | 0.00379 | 0.00684 ± 0.00015 |
| stress | 256 | 0.050 | 0.22333 | 0.067730 | 0.09306 | 0.10655 | 0.19872 ± 0.00391 |
| stress | 256 | 0.693 | 0.34840 | 0.012256 | 0.03626 | 0.05967 | 0.09660 ± 0.00174 |
| initial | 1024 | 0.050 | 0.76736 | 0.000009 | 0.00163 | 0.00170 | 0.00327 ± 0.00007 |
| initial | 1024 | 0.693 | 0.79008 | 0.000002 | 0.00069 | 0.00096 | 0.00161 ± 0.00004 |
| stress | 1024 | 0.050 | 0.22333 | 0.013522 | 0.02784 | 0.03797 | 0.06527 ± 0.00121 |
| stress | 1024 | 0.693 | 0.34840 | 0.001392 | 0.00972 | 0.01739 | 0.02677 ± 0.00049 |

The conditional decomposition predicts that “hybrid” plus “test term” equals “realized” **in expectation**. Across all 12 cases the paired estimate of their difference was within 1.3 Monte Carlo standard errors of zero. The code independently checks $C_i$ against all single-walk outcomes on the ring. The two-vertex rational enumeration verifies the risk split exactly, including Gaussian target integration, using every possible train/test bank at $W=1$. [Exact example](PREDICTIVE_RISK.md)

At the initial root and its pilot noise, $W=100$ raises root mean squared latent risk by 1.12%, and $W=1024$ raises it by 0.10%. At stress and low noise these increases are 54.7% and 13.7%. These are square roots of aggregated risks. The weighted test covariance and the training solve matter: at stress, low noise and $W=1024$, excess is .01352 for the mean kernel, .02784 for exact test features with sampled training, and .06527 for the realized Gram. The latter includes about .03797 from sampling the test features. These numbers use a matched synthetic GP and fixed split.

## Training-only refit

For one setting ($W=100$, generating stress root, $\nu=.05$), draw one Gaussian training target vector independently for each of the same 512 banks. For each predictor, select the smallest exact training negative log marginal likelihood over the four root/noise combinations of the sweep. The two root shapes include their associated amplitudes. The full and hybrid arms select identical parameters because they use identical training blocks. Score each posterior mean against the *generating* GP's exact posterior mean for that target. This integrates out the latent test labels and gives an unbiased estimate of excess risk over $y$ and the walks. The fixed and refitted columns use the same targets and banks. The earlier fixed table integrates out targets analytically and therefore need not give the same finite-sample numbers.

| Arm | Fixed excess | Refit excess | Paired change ± SE | Fraction selecting generating parameters |
|---|---:|---:|---:|---:|
| Exact | 0 | .03735 | +.03735 ± .00467 | .807 |
| Mean kernel | .12847 | .12005 | −.00842 ± .00097 | .006 |
| Realized | .30021 | .15940 | −.14081 ± .00907 | .082 |
| Hybrid | .14307 | .13595 | −.00712 ± .00376 | .082 |

Refitting improved the sampled full predictor in this example and worsened the exact predictor that started at the true model. Four observations give limited information about the root and the noise. This grid experiment measures selection effects on one split. The pilot used continuous AdamW fits and a different data generator.

## Does the theory explain the PR's action errors?

For training block $S$, let $E_S=\widehat K_{SS}-K_{SS}$. For an independent standard Gaussian probe matrix $P$ of width $b$, $\mathbb E_P\|E_SP\|_F^2=b\|E_S\|_F^2$. Consequently define the theoretical relative scale
$$
\rho=\sqrt{\frac{\sum_{i,j\in S}[\operatorname{Var}(\widehat K_{ij})+\mathbf1_{i=j}(D_{ii}/W)^2]}{\sum_{i,j\in S}K_{ij}^2}} .
$$
For a random split one can also average numerator and denominator separately over $S$. This ratio of expected squared norms measures a different statistic from the PR's median of three realized relative norms with a fixed split and a fixed 33-column probe. Agreement in scale is an empirical check. All variances here reuse section 4 of the [existing derivation](DERIVATIONS.md).

For the 5,000-vertex ring, rotational symmetry reduces each sum to one vertex. Conditional on its inclusion in the random quarter split, any other vertex appears with probability $1249/4999$. Only offsets up to four have overlapping two-hop walk supports, so the calculation is exact using local stencils on a 16-cycle. For the road graph we read its saved CSR and published split, sampled 32 training vertices uniformly without replacement, and summed each row's contribution over every training vertex within four hops. Only 328 local row laws were needed per coefficient state. The table gives the ratio of sample sums and a leave-one-row-out jackknife SE. This SE measures row selection only. Both graph calculations include off-diagonal fluctuations and the diagonal variance as well as the mean shift. Signed road entries retain the stored roundoff asymmetry; the Gram reference agrees with the pilot's polynomial at its documented numerical precision. [Road check](verify_pilot.py) · [PR report and definitions](https://github.com/josephor1271/graph-gp-research/blob/8a89675c0306f757c1d284d85d9f97d16accfb2f/OPERATOR_PILOT.md)

| State | Walks | Ring theoretical | Ring PR median | Road theoretical ± row SE | Road PR median |
|---|---:|---:|---:|---:|---:|
| Initial | 100 | .616 | .595 | 1.143 ± .023 | 1.151 |
| Initial | 256 | .376 | .380 | .653 ± .011 | .641 |
| Initial | 1024 | .185 | .183 | .311 ± .005 | .311 |
| Stress | 100 | 4.395 | 4.174 | 16.929 ± .567 | 17.292 |
| Stress | 256 | 1.952 | 1.969 | 6.567 ± .204 | 6.248 |
| Stress | 1024 | .713 | .720 | 1.750 ± .046 | 1.711 |

The existing moments account quantitatively for the graph, coefficient and walk-count dependence of the action errors. Interpreting the much smaller fitted RMSE gaps requires the fitted parameters and data.

## What explains the pilot's held-out RMSE?

We rescored the saved 1,000-vertex road split at the exact published matched-arm endpoints. The table uses the PR's training-only normalization and raw observation units. For each published Walk fit, hold its fitted shape, amplitude and noise fixed and use exact polynomial features, then the diagonal-shifted kernel. Compare both with the archived exact-solve RMSE of its realized bank. The two deterministic Cheb fit endpoints reproduced their archived RMSE to relative tolerance $10^{-11}$. Each solve has 250 observations. This is a retrospective comparison using the saved parameters and targets, with no new road fits or walk banks. [Read-only check](verify_pilot.py) · [Archived measurements](https://github.com/josephor1271/graph-gp-research/blob/8a89675c0306f757c1d284d85d9f97d16accfb2f/evidence/operator-pilot/measurements.jsonl)

| Regime | Walks | Exact kernel at Cheb fit | Exact kernel at Walk fit | Mean kernel at Walk fit | Published realized kernel at Walk fit |
|---|---:|---:|---:|---:|---:|
| H | 100 | .624381 | .637240 | .638014 | .637314 |
| H | 1024 | .624381 | .624864 | .625315 | .627732 |
| M | 100 | .619117 | .621350 | .621385 | .618078 |
| M | 1024 | .619117 | .617985 | .618000 | .617417 |

At H/$W=100$, changing the parameters in the exact kernel already produces +.01286 of the observed +.01293 RMSE gap. At H/$W=1024$, changing the parameters produces only +.00048 of the +.00335 gap. At M/$W=100$, the exact kernel with the Walk fit worsens RMSE by .00223, while substituting the realized bank at that endpoint improves it by .00327, reversing the sign. These are arithmetic contrasts along a specified substitution order. The mean-kernel column is a plug-in diagnostic because the Walk parameters were selected on that very bank.

The matched-GP calculation explains how action errors and small prediction changes can coexist. The normal equations weight kernel errors by the data and the test-to-train covariance, and the Bayes residual contributes to total RMSE. The road scores further show that parameter changes and bank-specific deviations can dominate in different regimes. The PR generated H from a heat filter and M by adding a high-frequency component, normalized the targets using the observed training values, scored one bank per fit, and reported root mean squared errors against noisy held-out observations. These facts preclude interpreting those RMSE differences as estimates of the two nonnegative matched-GP excess-risk terms. At a single target a worse expected predictor can win. [Data construction](https://github.com/josephor1271/graph-gp-research/blob/8a89675c0306f757c1d284d85d9f97d16accfb2f/experiment_learned_kernel_scaling.py#L24-L48) · [Pilot learning protocol](https://github.com/josephor1271/graph-gp-research/blob/8a89675c0306f757c1d284d85d9f97d16accfb2f/experiment_operator_pilot.py#L149-L171)

## Reproduction

From the workspace root, with the existing traffic environment and saved pilot inputs:

~~~sh
repo="$(git rev-parse --show-toplevel)"
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$repo/results/traffic_env/bin/python" -B theory/task_a/verify_risk.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$repo/results/traffic_env/bin/python" -B theory/task_a/verify_pilot.py "$repo"
"$repo/results/traffic_env/bin/python" -B theory/task_a/verify_diagonal.py "$repo"
~~~

The tables use NumPy 1.26.4. A repeat under NumPy 2.4.3 reproduced the exact checks, action predictions and scientific comparisons, with small differences in multinomial draws at $W=1024$. The fixed-budget Monte Carlo standard errors describe integration over feature banks for this split. They do not measure generalization to a new graph or dataset.

