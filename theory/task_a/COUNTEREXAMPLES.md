# Counterexamples and limits of the covariance identity

All examples use exact arithmetic and the independent-draw model of the pinned walk unless an example explicitly changes the coupling. The signal variance is one. Write $D_i=W(\mathbb E\widehat K_{ii}-K_{ii})$. The examples use a normalized Laplacian with stored diagonal entries, as in the operator pilot. The sampler chooses uniformly among all CSR slots in its current row. [Pinned sampling loop, lines 75–95](https://github.com/MatthewZhang473/Fast-Graph-GP/blob/268fff9a3724cdd480dce4b2946068d8211b4f30/src/grf_gp/sampler.py#L75-L95)

## Different walk lengths can change the bias in either direction

Take the two-vertex normalized Laplacian

$$
L=\begin{pmatrix}1&-1\\-1&1\end{pmatrix},\qquad p_{\rm halt}=1/2.
$$

Let $Y_t$ be the weighted endpoint vector at length $t$ in one walk from vertex 1. A length-one prefix survives with probability $1/2$ and its surviving load has absolute value 4. A length-two prefix survives with probability $1/4$ and its surviving load has absolute value 16. Therefore the raw squared norms have means 8 and 64. In the cross term the endpoints match exactly when length two survives and its final transition is a self-loop. This event has probability $1/8$ and the product of loads is $64$, giving $\mathbb E[Y_1^\top Y_2]=8$. The means are the first rows of $L$ and $L^2=2L$. Subtracting their inner products gives the centered moments

$$
\left[\mathbb E\langle Y_r-\mathbb E Y_r,Y_s-\mathbb E Y_s\rangle\right]_{r,s=1,2}
=\begin{pmatrix}6&4\\4&56\end{pmatrix}.
$$

For coefficients $c_1=c_2=1$, the exact $D_i$ is 70. For $c_1=1,c_2=-1$ it is 54. Treating lengths independently would give 62 in both cases. Adding a deterministic constant coefficient leaves all three variance calculations unchanged.

## Degrees and storage affect the bias

For a linear root $f(z)=z$, survival $s=1-p_{\rm halt}>0$, and distinct stored destinations in row $i$, one draw gives

$$
D_i=(d_i/s-1)\sum_j L_{ij}^2,
$$

where $d_i$ counts CSR slots. On the three-vertex unit-weight path, the normalized Laplacian has diagonal 1 and edge entries $-1/\sqrt{2}$. With $s=1/2$ the leaves have $D_i=9/2$ and the center has $D_i=10$. A common observation-noise variance cannot reproduce this mean training bias at every vertex. The same formula shows why storing a redundant zero can alter $D_i$ without changing $L$. For an empty CSR row all positive-length contributions vanish. An isolated vertex represented by a stored unit diagonal has a possible self-step and follows a different law.

## Which independence assumptions matter?

- **Across vertices.** On the two-vertex example, set $p_{\rm halt}=0$, $f(z)=z$, $W=1$. Give both starts the same uniform endpoint. Each marginal still follows the correct sampler law, yet the sampled rows are opposite signed multiples of the same basis vector. Their inner product is always $-4$, compared with the target $-2$. Independent starts suffice for diagonal bias. The exact requirement on a pair is a zero expected inner product of its centered row errors.
- **Across walks at a vertex.** Copy its first walk $W$ times. Its marginal distribution is correct for every copy and averaging leaves the entire row variance intact. Independence within a row accounts for the $1/W$ factor, or more generally the sum of the cross-walk centered inner products must vanish.
- **Fitted coefficients.** Return to $p_{\rm halt}=1/2$ and independent starts. Set $c_1=1$ if the walk from vertex 1 survives its first step and zero otherwise, with all other coefficients zero. The expected sampled off-diagonal still equals $-2$, since discarded outcomes already had zero product. The expected direct off-diagonal at that same random coefficient is $-2\mathbb E c_1^2=-1$. This selection exhibits the gap in applying the fixed-coefficient identity after optimization on the same features.
- **Seeds.** For a fixed seed, chunk partition and input there is one pseudorandom realization. For the idealized law, independent uniforms supply the probability space. The code sets the effective base to `seed or 42` and uses base plus chunk index plus start index. Two runs with seeds 0 and 42 and identical partition have identical streams. Even distinct adjacent base seeds can reuse a seed across vertices of different runs. An expectation over given seeds requires a specified seed distribution. [Pinned seed construction](https://github.com/MatthewZhang473/Fast-Graph-GP/blob/268fff9a3724cdd480dce4b2946068d8211b4f30/src/grf_gp/sampler.py#L139-L182)

For an observation list containing vertex 1 twice, the kernel block reuses the same row twice. The expected correction appears in both off-diagonal positions of that block. Selection by an index matrix $S$ gives $S\operatorname{diag}(D_i)S^\top/W$.

## GP predictions under the mean covariance and under sampled covariances

Use the same two-vertex $L$, $f(z)=z$, $p_{\rm halt}=1/2$, and $W=1$. Each row is zero with probability $1/2$. Otherwise it has one nonzero coordinate of magnitude 4, with each of the two destinations equally likely and sign given by $L$. Thus $K=L^2$ has diagonal 2 and off-diagonal $-2$. The mean sampled kernel has diagonal 8 and off-diagonal $-2$, so $D=6I$.

Observe a value $y$ at vertex 1 with noise variance 1 and zero prior mean. The following results use exact solves. Each variance in the last column refers to the latent value at vertex 2.

| Covariance calculation | Posterior mean at 2 | Posterior variance at 2 |
|---|---:|---:|
| Direct polynomial kernel | $-2y/3$ | $2/3$ |
| GP with $\mathbb E\widehat K$ | $-2y/9$ | $68/9$ |
| Arithmetic average of fixed-feature GP means and variances | $-2y/17$ | $104/17$ |

Indeed, $\widehat K_{12}=-16$ with probability $1/8$ and is zero otherwise. Whenever this cross term contributes, the noisy training variance is 17. Consequently the average reduction in test variance from observing vertex 1 is $(1/8)16^2/17=32/17$ from an average prior variance of 8. The last row averages the conditional variances themselves. A predictive mixture also includes dispersion of the conditional means, and Bayesian integration over walk draws would require specifying and updating their probabilities given $y$.

For the single training observation the expected fixed-feature negative log marginal likelihood is

$$
\tfrac12\big[\log(2\pi)+\tfrac12\log 17+(9/17)y^2\big].
$$

The direct model gives $[\log(2\pi)+\log3+y^2/3]/2$, and using the mean covariance gives $[\log(2\pi)+\log9+y^2/9]/2$. Both the inverse and the log determinant depend on the realization.

With both vertices observed and unit noise, the direct condition number is 5 and the mean-kernel condition number is $11/7$. For each draw the possible condition numbers are 1, 17 and 33. For instance, both walks can survive and reach the same endpoint, giving a rank-one signal Gram matrix with nonzero eigenvalue 32. Finally, subtracting $6I$ from an individual sample to remove bias produces a negative definite signal estimate when both walks halt immediately, an event of probability $1/4$.

## Diagonal inflation can also worsen conditioning

Adjoin a third vertex with an empty CSR row and column to the two-vertex Laplacian. Take the root $f(z)=1-2z+z^2$. Since $L^2=2L$ on the whole graph, $F=I$ and $K=I$. The centered length moments in the first example give $D_i=4(6)-4(4)+56=64$ on the connected pair, while the empty row has $D_3=0$. With all three vertices observed and noise variance $\nu>0$, the direct training matrix has condition number 1. Under the mean kernel the condition number is $1+64/[W(1+\nu)]$. Thus graph-dependent bias can change the spectrum even when the direct covariance is isotropic.

## Boundary of the claim

At $p_{\rm halt}=1$ only the zeroth deposit is made, so an active positive-length term generally loses unbiasedness. For a nonsymmetric input $A$ the direct feature Gram target is $f(A)f(A)^\top$, which can differ from $f(A)^2$. The spectral squared-polynomial comparison uses symmetry. Finite cutoffs target the retained polynomial. Error against an infinite-series target includes deterministic truncation. Behavior on any particular sampled graph, fitted objective, or fixed seed requires information beyond the mean kernel.
