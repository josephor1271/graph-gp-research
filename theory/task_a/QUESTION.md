# What does the pinned GRF sampler estimate?

Fix the graph, the root polynomial, and the number of walks before sampling. Compare the direct polynomial covariance with the Gram matrix made by reusing a single sampled feature matrix. Determine the probability law, the joint moments across retained lengths, the systematic covariance error, and its implications for a GP at fixed hyperparameters.

## Model and code under study

| Quantity | Definition |
|---|---|
| $A$ | Real, finite, square matrix represented by the CSR slots the sampler actually receives. For the PR comparison $A=L$, the symmetric graph Laplacian, including its diagonal and signed off-diagonal entries. |
| $J,\ T$ | `max_walk_length` $J\ge1$ gives deposits at $0,\ldots,T=J-1$. |
| $p,\ s$ | Independent halt probability $0\le p<1$ and survival probability $s=1-p$. A structurally empty row terminates on arrival, after its deposit. |
| $W$ | Positive integer number of walks from **each** vertex. |
| $c_0,\ldots,c_T$ | Fixed real coefficients of the **root**, including its amplitude. |
| $F,\ K$ | $F=\sum_{t=0}^T c_t A^t$, $K=FF^\top$. Symmetry of $A$ gives $K=F^2$. |
| $\widehat F,\widehat K$ | Replace each $A^t$ by the average length-$t$ deposit matrix from the same walks, then form $\widehat F\widehat F^\top$. Vertex selection takes rows of the full feature matrix. |

Main and the PR base both resolved to `3ce520d1fd3d8031759518e1372216ff6348935c`. The local working branch had the additional ERA5 preparation commit `b1b129b`. The comparison here uses the verified PR #23 head `8a89675c0306f757c1d284d85d9f97d16accfb2f`. The source was read at these revisions without switching branches. [PR #23](https://github.com/josephor1271/graph-gp-research/pull/23) · [Pilot report](https://github.com/josephor1271/graph-gp-research/blob/8a89675c0306f757c1d284d85d9f97d16accfb2f/OPERATOR_PILOT.md)

PR #23 calls `GRFSampler(L, W, .5, 3, ..., n_processes=4)`. Its matched Walk arm has $(c_0,c_1,c_2)=\sigma(1,a_1-4a_2,2a_2)$, with the outer kernel applying $\sigma^2$ to the unscaled Gram. Powers uses exact $I,L,L^2$ with the same root coefficients. Cheb and Mono apply the exact degree-four covariance. Native has three free, amplitude-inclusive coefficients. The comparisons below always use the same physical coefficients on both sides. [Pilot driver, lines 23–67](https://github.com/josephor1271/graph-gp-research/blob/8a89675c0306f757c1d284d85d9f97d16accfb2f/experiment_operator_pilot.py#L23-L67) · [Model construction](https://github.com/josephor1271/graph-gp-research/blob/8a89675c0306f757c1d284d85d9f97d16accfb2f/experiment_learned_polynomial_traffic.py#L25-L49)

The core checkout is `268fff9a3724cdd480dce4b2946068d8211b4f30`. The experiments checkout is `274b7ee393ee516585552f053e9d4a9c6ad2222f`. The core samples uniform **stored slots** per row. A stored diagonal is a possible self-transition, an explicit zero consumes a proposal, and a negative weight changes the sign of the load. Degrees count slots even when their absolute weights differ. The return value averages deposits separately by length. The base kernel multiplies each matrix by its modulation coefficient and takes inner products between rows of their sum. [Walk loop](https://github.com/MatthewZhang473/Fast-Graph-GP/blob/268fff9a3724cdd480dce4b2946068d8211b4f30/src/grf_gp/sampler.py#L75-L97) · [Averaging](https://github.com/MatthewZhang473/Fast-Graph-GP/blob/268fff9a3724cdd480dce4b2946068d8211b4f30/src/grf_gp/sampler.py#L156-L198) · [Feature and Gram construction](https://github.com/MatthewZhang473/Fast-Graph-GP/blob/268fff9a3724cdd480dce4b2946068d8211b4f30/src/grf_gp/kernels/base.py#L40-L78) · [Experiments pin](https://github.com/MatthewZhang473/Graph-Random-Features-for-Scalable-Gaussian-Processes/tree/274b7ee393ee516585552f053e9d4a9c6ad2222f)

For the ring the stored Laplacian is exactly symmetric. On the saved road matrices the largest entrywise asymmetry was $5.55\times10^{-17}$. At machine precision the measured Gram and squared-polynomial actions agree. As exact real matrices defined by the stored entries their respective targets are $FF^\top$ and $F^2$. The theoretical moments describe the full Gram, and library diagonal shortcuts require a separate check. [Independent review](REVIEW.md) · [Executable audit](DIAGONAL_AUDIT.md)

## Which probability space?

1. **Walk model.** The halt decisions and uniform slot choices use independent ideal draws, walks are iid within a start, and different starts use independent streams. Theorems use exact real arithmetic. We identify weaker conditions sufficient for the mean Gram identity.
2. **Fixed executable run.** The finite-precision implementation uses `default_rng((seed or 42) + chunk_index + start_node)` once per start, then consumes successive draws across its walks. The chunks are consecutive pieces of `np.arange(n)`. The loop can consume an unused halt/neighbor draw after the final retained deposit. This can change the next walk in a seeded replay. Holding the environment, graph, process count and seed fixed gives a point mass at the computed output. Specifying a distribution on base seeds gives its discrete pushforward, including the alias between base inputs 0 and 42. Distinct seeds across rows do not prove statistical independence. [Seeding and chunking](https://github.com/MatthewZhang473/Fast-Graph-GP/blob/268fff9a3724cdd480dce4b2946068d8211b4f30/src/grf_gp/sampler.py#L139-L181)

The first milestone concerns both the single-walk length matrices and the resulting same-feature Gram. Fixed-parameter GP calculations use centered observations and a positive observation-noise variance. Refitting the root or noise to a sampled basis, integrating over hyperparameters, and solver error are outside these moment identities.

The second milestone asks how much excess held-out squared prediction error is due to the training walks and how much comes from sampling a fresh test row. Generate data independently from the deterministic polynomial GP at a fixed graph, root and positive noise. Compare exact, mean-kernel, realized and exact-test predictors on the same split. Evaluate train-only refitting as a separate experiment and trace the PR's actual scoring paths. [Risk analysis](PREDICTIVE_RISK.md) · [Numerical results](RISK_RESULTS.md)

