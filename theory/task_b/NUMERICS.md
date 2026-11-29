# Small controlled checks

## Graphs, observation masks and loss

The experiment uses a 96-cycle, a nonperiodic $10\times10$ grid, and the saved 36-vertex weighted synthetic road graph from PR #23. The road weights reflect perturbed coordinates and occasional diagonal road edges. We read its Laplacian and symmetrize at roundoff scale. Its saved file SHA-256 is `5df99bb306544d83a4a14c717d79476c35940fcb2e04acf767c3288ea0f9bf65`. This is one irregular graph, not a sample of real road networks. [Road generator](https://github.com/josephor1271/graph-gp-research/blob/8a89675c0306f757c1d284d85d9f97d16accfb2f/experiment_grf_large_synthetic.py#L50-L97)

Each graph has 25% or 50% observed vertices. For random observations we average over 12 uniform fixed-size subsets per graph and density, using identical splits across kernels and degrees. For a regional holdout we withhold a connected ball grown from one vertex (ring 0, grid 44, road 14), breaking distance ties by vertex ID until the prescribed test count is reached. All remaining vertices are observed. The noise variance is .1; each teacher has graph-average prior variance one. On a nonregular graph the mean prior variance on a particular test subset need not equal one.

We construct degree $m\in\{0,1,2,4,8,16\}$ roots using the heat series or the order-two Matérn relative-residual polynomial. The kernels are deterministic; amplitude is inherited from the teacher. No fitted coefficients or target draws enter the results. Dense linear solves integrate over Gaussian data analytically. For every test vertex we verified total MSE two ways, from the joint covariance and from oracle risk plus excess. For every blind vertex we checked both its vanishing polynomial cross row and the equality between excess and the teacher's explained variance. Float64 absolute tolerance was $3\times10^{-12}$. An initial unweighted-distance calculation warned about signed Laplacian entries; using its Boolean off-diagonal adjacency removed the warning and reproduced every output.

## How much degree was enough?

Each cell lists the **first tested root degree** with mean excess at most 10% of mean oracle latent MSE. For random observations both means also average over the 12 masks. This is a ratio of averages, not a per-vertex guarantee. Columns within a cell are heat $t=1$, heat $t=16$, Matérn $\alpha=2,a=.5$, and Matérn $\alpha=2,a=.04$, in that order. These are sufficient degrees for these particular polynomials and sampled designs. A learned or differently constructed polynomial could pass sooner.

| Graph | Observation design | 25% observed, four teachers | 50% observed, four teachers |
|---|---|---|---|
| ring | random | 1, 4, 1, 8 | 1, 4, 1, 8 |
| ring | region | 0, 0, 0, 1 | 0, 2, 0, 4 |
| grid | random | 0, 4, 1, 4 | 1, 8, 1, 4 |
| grid | region | 0, 4, 0, 8 | 0, 4, 1, 8 |
| road | random | 0, 4, 1, 8 | 1, 4, 1, 4 |
| road | region | 0, 4, 1, 8 | 0, 4, 1, 8 |

**Same holes, different information.** On the regional ring with 25% observed, 88.89% of test vertices lie beyond the degree-two root's four-hop radius. With heat time 1, their contribution to unavoidable mean excess is $1.32\times10^{-9}$ and the oracle latent MSE is .99448. With Matérn shift .04 the same holes cost .02860, the chosen root's excess is .06164, and the oracle latent MSE is .89994. Under the short heat scale even the degree-zero predictor meets the relative criterion, with total MSE one.

**Same coverage, different fit.** On the regional road split with 25% observed, every held-out vertex has a sensor within four hops. Degree-two root excess is .00000887 for heat time 1 and .35430 for Matérn shift .04; the latter falls to .00740 at degree eight. The two oracle risks are .96132 and .24097. These values describe our explicit approximants. The [tree counterexample](COUNTEREXAMPLES.md) separately establishes an error floor for *all* degree-two covariance polynomials under full coverage.

**Geometry changes the effect of a regional holdout.** At heat time 16 and 25% observed, the degree-two root's mean excess on the grid increased from .07059 under random sampling to .19469 in the regional holdout. On the ring it decreased from .11168 to .03247, while oracle MSE rose from .24765 to .91325. The average test loss can therefore become less sensitive to degree precisely when observations lose predictive value.

## Independent checks of the cycle degree bounds

Use $\alpha=2$, $\ell=n/12$, noise .1 and a relative-excess budget of .1. The necessary column applies to every root polynomial. The sufficient column guarantees the budget for every design. The singleton column tests every degree in increasing order for the explicit Chebyshev approximant, observing vertex 0 and evaluating the worst target. The last column compares the full posterior mean from the precision equation with a dense covariance solve on an additional split observing every seventh site.

| $n$ | $\ell$ in hops | Necessary $m$ | Sufficient $m$ | First $m$ passing singleton test | Maximum mean discrepancy |
|---:|---:|---:|---:|---:|---:|
| 32 | 2.67 | 2 | 6 | 4 | $3.44\times10^{-15}$ |
| 64 | 5.33 | 3 | 13 | 9 | $2.07\times10^{-14}$ |
| 128 | 10.67 | 6 | 27 | 18 | $1.63\times10^{-13}$ |
| 256 | 21.33 | 12 | 54 | 37 | $2.04\times10^{-13}$ |

The check forms the Matérn teacher from a direct shifted-Laplacian solve and evaluates the polynomial independently in cycle Fourier coordinates. It also checks the entrywise Green-function lower bound at every displacement. For the normalized heat teacher at distance $\sqrt t$, a spectral sum and a periodized Bessel calculation agree: correlations are .56824, .59829 and .60454 at $t=4,16,64$, approaching $e^{-1/2}=.60653$. A fractional Matérn check at $\alpha=1.5,a=.5$ gives degree-four absolute root tail .007493 by gamma quadrature; the largest sampled spectral error occurs at zero frequency.

On a 128-cycle with order-one Matérn and $a=.1$, conditioning on the two noiseless gap boundaries reproduces the explained variance obtained by conditioning on the entire exterior to $10^{-12}$ absolute tolerance. The mean explained variances are .17428, .04376 and .02259 for gaps of 8, 32 and 62 vertices. On the six-node tree, the equilibrium summed leaf lower bound equals $2/255$ and its finite heat-time-8 value is .00427849. A two-dimensional extremal covariance pair saturates the relative-risk inequality to floating-point precision.

## Cost evidence and scope

The cycle comparison is an arithmetic-operation result for the full-vector polynomial recurrence versus an exact precision solve, with fixed hyperparameters. These small experiments verify predictions and operation-model assumptions. They do not time large fits. The repository's higher-degree campaign contains seven completed matched pairs of a degree-four polynomial versus J5 GeneralGRF. The polynomial was faster in all seven. Its standalone time at 5K was 35–47% of J5's, and the single 25K pair gave 45.76%. The campaign ended with 14 of 36 fits; different historical trace, Lanczos and walk budgets confound comparison with degree two. Those observations place no measured crossover at degree four and do not test the growing-correlation cycle regime. [Frozen campaign report](https://github.com/josephor1271/graph-gp-research/blob/ad9f8c7270e4b48d1ee837e039c634b64d1c4e39/HIGHER_DEGREE_SCALING.md)

## Reproduction

From the workspace root with NumPy 2.4.3 and SciPy 1.17.1:

~~~sh
repo="$(git rev-parse --show-toplevel)"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B theory/task_b/verify_bounds.py
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B theory/task_b/verify_locality.py "$repo/results/operator_pilot/final/n36_r12/laplacian_36.npz"
~~~

The first script checks the bounds, precision representation, heat scaling and counterexamples. The second prints all 48 graph/teacher/density/design combinations, including mean oracle risk, six excess risks and the blind information and fraction for root degree two. [Bound checks](verify_bounds.py) · [Design experiment](verify_locality.py)

