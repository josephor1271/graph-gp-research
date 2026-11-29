# When low-degree graph GPs predict well

Assume a centered Gaussian field and independent centered Gaussian measurement noise with covariance $\nu I$. The oracle below is the conditional mean under this model.

**A low-degree covariance is sufficient when it reproduces the teacher's prediction weights on the intended observation design.** It can miss large parts of the covariance and still predict well there. At a vertex farther than $2m$ hops from every observation, any GP with a degree-$m$ squared root and known zero mean predicts zero. Its unavoidable excess MSE is exactly the variance the true model could have explained from the observations. Counting such vertices alone cannot measure that cost. [Risk identity and design bounds](DERIVATIONS.md)

## A statistical requirement that changes the computation

For a unit-variance order-two graph Matérn on a cycle, define $\ell=1/\operatorname{arcosh}(1+a)$ in hops, where the covariance is proportional to $(aI+L)^{-2}$. At fixed positive measurement noise, guaranteeing relative excess latent MSE at most $\eta$ at **every target for every observation design** requires, and up to constants admits, root degree
$$
m=\Theta\!\bigl(\ell\log(1/\eta)\bigr)
$$
for small $\eta$, before saturation at order $n$ on an $n$-vertex cycle and up to integer rounding. A single informative observation just beyond $2m$ gives the necessary bound. A Chebyshev approximation to the root and a sharp covariance-to-risk inequality give the sufficient bound for all splits. Periodically spaced sensors also give a mean-risk obstruction when sensor spacing is comparable to $\ell$. For heat on a cycle before mixing, a separate lower bound forces degree of order at least $\sqrt t$ at fixed informative accuracy. [Degree bounds, sections 5–7](DERIVATIONS.md)

With $\ell=n/12$, noise variance .1 and $\eta=.1$, these conditions force linearly growing degree. The repository-style full-vector sparse recurrence then requires order $n^2$ arithmetic per generic covariance action. The **same Matérn teacher** has cyclic pentadiagonal posterior precision and admits an order-$n$ exact full posterior-mean solve at fixed parameters. At $n=256$, root degree below 12 is ruled out, degree 54 certifies all designs, and the explicit polynomial first passed the singleton-observation test at degree 37. Faster polynomial evaluation, other graphs, and wall-clock cost require their own comparisons. [Cost model and checks](NUMERICS.md)

## What a degree choice should use

1. **Specify the loss and split.** Pointwise accuracy deep inside one holdout, the average over a region, and an average over random sensors can select different degrees. Report the irreducible oracle MSE alongside excess. An almost unpredictable region can make even a zero predictor look efficient.
2. **Rule out degrees that miss information.** For a specified teacher and split, compute the explained variance on vertices beyond $2m$ hops. If its contribution exceeds the error budget, reject that degree. A stronger test projects the true posterior means onto the span of graph powers up to $2m$ applied at observed vertices. On a six-node heat example this test gives positive unavoidable error even with full two-hop coverage. [Counterexamples](COUNTEREXAMPLES.md)
3. **Certify a candidate.** Compare its training and test-to-training covariance blocks using the exact prediction-weight residual. When a guarantee is needed across many splits, use the relative spectral certificate. A root approximation with relative error $\epsilon<1$ gives excess at most $(2\epsilon/(1-\epsilon^2))^2$ times oracle latent MSE. Explicit heat and Matérn approximants also give absolute bounds. If only data are available, these teacher-based tests can compare plausible fitted teachers as a sensitivity analysis. Held-out prediction under deployment-like masks is needed to select among them empirically.

On the 36-vertex weighted road with 25% observed in a regional design, every held-out vertex was within four hops. A degree-two root incurred excess MSE .00000887 for heat time 1 and .35430 for the longer-range Matérn. On the regional ring with short-range heat, 88.89% of test vertices were beyond four hops yet their missed information contributed only $1.32\times10^{-9}$ to mean MSE. These controlled cases show both ways a coverage-only rule can fail. [Design and numerical results](NUMERICS.md)

## Scope of the finding

The result is a cost–risk comparison for a specified model class, not a novel claim about compact support. Polynomial graph GPs, tapering, precision-based graph Matérns, Green-function decay, the projection inequality, and the graph-shift reachability space all have established antecedents. The literature search did not locate this particular design-uniform cycle degree comparison. Priority for combining the ingredients remains open. [Literature review](LITERATURE.md)

The repository's wind preparation found 50 of 9,088 test sites beyond four hops. Those counts identify the affected sites for a degree-two root. Their contribution to average excess would be the sum of their explained variances divided by 9,088; other sites can also incur error. Determining this quantity under a credible teacher and validating degree on a real regional holdout remain open. [Wind design audit](https://github.com/josephor1271/graph-gp-research/blob/b1b129bde5e7a08d62567a8207cf79f1432630ef/ERA5_WIND_PREPARATION.md) · [Problem and assumptions](QUESTION.md)

