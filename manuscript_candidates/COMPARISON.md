# Which graph GP paper should we pursue?

*Discussion memo for John and Nicholas*

**Open the meeting with [the solver comparison](01_topology_solver.md). My recommendation for a paper using only the existing record is [the degree theorem](02_degree_accuracy_complexity.md).** The first changes how we should compute with the model in the working manuscript. The second answers a complete mathematical question with a lower bound and a construction. I would circulate it as a focused theory note. None of the four yet makes a compelling general ICML methods claim.

## The result that changes the current manuscript

At 10,000 vertices and 2,500 labels, median time per warmed likelihood and gradient evaluation was **4.62 ms direct versus 285.31 ms iterative** on a generated road. On the random 4-regular graph the same comparison was **9,396.82 versus 255.77 ms**. Both use the same quadratic root at initialization. The iterative arm used 32 probes. Its worst relative gradient error reached 2.96% on the regular graph. At 5,000 vertices on that topology, enforcing the diagnostic 3% limit changed which measured route was fastest. [Timing and error tables](../literature/graph_gp_solver_comparison/REPORT.md)

This undermines a central motivation for leading with matrix-free training on road graphs. The direct solver can exploit sparse observed covariances even when almost every vertex participates in a product. The stress case makes the opposite point, but one synthetic draw cannot validate a rule for choosing a solver. We have no corresponding comparison over optimization.

## Four different decisions

| Candidate and question | What survives scrutiny | Main risk and current fit | Smallest useful follow-up |
|---|---|---|---|
| [1 · Which solver?](01_topology_solver.md) | Same covariance, qualified exact gradients and a measured reversal across topologies. Strong diagnostic evidence at one state. | Standard factorization and iterative machinery. Numerical computing case study or workshop. | On the existing 5K and 10K regular cases add CG/SLQ on the assembled observed covariance, using the same gradient criterion. |
| [2 · How much degree?](02_degree_accuracy_complexity.md) | For a specified cycle Matérn teacher, the necessary and sufficient orders agree for uniform relative latent risk before saturation. | Close approximation and kriging precedents. A focused theory note now, with a possible AISTATS case if the result extends. | Seek a matching mean-risk bound for periodic sensors at spacing proportional to correlation length. |
| [3 · Which observations identify the model?](03_observation_design_learnability.md) | Repeated, separated pairs identify nonconstant roots on cycles. Isolated sensors can lose all shape information. The census argues against cropping. | Sparse-ruler and covariance-sampling precedents. Local Fisher checks leave recovery open. Signal processing workshop. | Determine when incomplete lag sets suffice for the anchored root with unknown noise. |
| [4 · When should we fit it?](04_deterministic_gp_evaluation.md) | The broadest practical evidence. Timed historical fits and stronger baselines identify where the model loses. | ChebGP and Zhi already learn the family. Useful empirical report with limited grounds for a new method. | Compare both Poly2 solvers through one fit on the existing 10K long-range road split with matched initialization and endpoint checks. |

The [independent reviewer](REVIEW.md) ranks 2, 1, 3, 4 today. I agree. Draft 3 could overtake 1 if incomplete lags identify the nonlinear model in cases that defeat general polynomial covariance recovery. For this meeting I would keep the choice between the established theorem and the measured solver result.

## How much of the working PDF to keep

The five-page *Scalable Gaussian Processes on Graphs via Polynomial Spectral Kernels* maps most closely to draft 4. Keep §2's regression setup, §3.3's anchored square and §4.1's scatter–filter–gather derivation. Specify the Laplacian per experiment. Move the Jackson discussion to background if retained. No evaluated Jackson model underwrites the results. The [ChebGP audit](../literature/chebgp_audit/SUMMARY.md) rules out claiming the learning idea itself.

For draft 2, replace the open §4.4 with the design-uniform risk question. Start with §4.3's blind target, then explain how much teacher information is lost. On the [256-cycle](../theory/task_b/REVIEW.md), the minimum root degree lies between **25 and 54** for correlation length $256/12$ hops, 10% relative excess and noise variance 0.1. The explicit root first passes single-sensor tests at 37. This does not certify every design. The sparse precision contrast is specific to that known teacher. The 50K learned fits cannot test this theorem.

**Combine selectively.** A short example from draft 4 gives draft 1 a practical motivation. Preserve §5's 50K table as historical mean-prediction evidence only. Add the [LargeST baseline losses](../LARGEST_PILOT.md) and replace the climate placeholder with the [fresh station results](../theory/station_fresh/RESULTS.md). Combining the full papers would conflate model choice with solver choice. Keep draft 2 independent of both. Draft 3 asks about learning from one field, whereas draft 2 assumes the teacher is known.

[Independent review](REVIEW.md) · [Claim sources and availability](EVIDENCE_MAP.md)
