# distributed-kalman-lean

[![CI](https://github.com/squishytiramisu/distributed-kalman-lean/actions/workflows/ci.yml/badge.svg)](https://github.com/squishytiramisu/distributed-kalman-lean/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25760454.svg)](https://doi.org/10.5281/zenodo.25760454)

Lean 4 proofs of explicit contraction rates for distributed Kalman filters that fuse their estimates by covariance intersection (CI-DKF).

In a sensor network, each node runs a Kalman filter and averages its information matrix with those of its neighbours. Covariance intersection keeps this average consistent when the correlation between the nodes is unknown. Hu, Chen, Sun and Yu [1] proved that the error covariances of such a filter stay bounded and, for periodic systems, converge from any initial value. Their theorems do not give a rate. This repository proves how much closer two runs of the filter with different initial values get, in one step and over a window of steps, and Lean checks every proof.

## Main results

Write $X \preceq Y$ when $Y - X$ is positive semidefinite. Two positive definite matrices are $c$-close, for $c \ge 1$, when

$$c^{-1} X \preceq Y \preceq c X.$$

Equal matrices are 1-close, so $c$ measures how far apart two information matrices are. For $\gamma \ge 0$ let

$$c' = 1 + \frac{\gamma}{\gamma + 1} (c - 1).$$

If $c > 1$, then $c' < c$.

The filter starts from two families of $c$-close positive definite information matrices, one matrix for each node. The fusion weights of each node are nonnegative and add up to 1. $A$ is the state matrix, $Q$ the process noise covariance and $M_i = C_i^\top R_i^{-1} C_i$ the measurement information of node $i$.

| Result | Condition | Theorem |
| --- | --- | --- |
| **One step.** After one step the two families are $c'$-close at every node | $A P_i A^\top \preceq \gamma Q$ for the covariance $P_i$ of every node in the first run | `ciStepN_strict_contract` |
| **A window with inactive steps.** After $T$ steps they are $c_T$-close, with $c_T = 1 + \bigl(\prod_{k<T} \alpha_k\bigr)(c - 1)$. One step with $\alpha_k < 1$ is enough for $c_T < c$ | At each step, either the condition of the first row holds with some $\gamma_k$ and $\alpha_k = \gamma_k/(\gamma_k+1)$, or $\alpha_k = 1$ | `ciIterNTV_contract_mixed`, `ciIterNTV_contract_strict_exists` |
| **No process noise.** After $T$ steps with $Q = 0$ they are $c'$-close at node $i$ | Every $A_k$ is invertible, and the distributed observability Gramian $G_i$ of node $i$ satisfies $\Phi \bigl(\sum_j w_{ij} Y_j\bigr) \Phi^\top \preceq \gamma G_i$ | `ciIterNTV_zero_Q_obs_strict_contract` |

The first two rows also need the predicted covariances $A P_i A^\top + Q$ of the first run to be positive definite. This holds, for example, when $A$ is invertible or $Q$ is positive definite. In the last row, $\Phi$ is the product of the inverse transposed state matrices, $w_{ij}$ are the products of the weights over the window, and $Y_j$ are the initial information matrices of the first run. The proof uses an exact formula for the filter, `ciIterNTV_zero_Q_eq`:

$$Y_i(T) = \Phi \Bigl(\sum_j w_{ij} Y_j\Bigr) \Phi^\top + G_i.$$

The results hold for any finite number of nodes and any finite state dimension. The matrices and the weights may change at every step. A dropped packet is a step at which a node gives a neighbour the weight 0. Single measurement matrices may be singular or zero.

The conditions cannot simply be left out. If $Q = 0$ and nothing that a node hears observes the state, then the two runs need not get closer at that node. The scripts show such cases.

## Example

One fusion step between two sensors, and the bound for it:

```python
import numpy as np
from scipy.linalg import eigvalsh

A = np.array([[0.9, 0.2], [0.0, 0.85]])  # state matrix
Q = 0.2 * np.eye(2)                      # process noise
P = np.array([[1.2, 0.1], [0.1, 0.8]])   # covariance, the same at both sensors
M1 = np.diag([1.0, 0.0])                 # sensor 1 observes the first coordinate
M2 = np.diag([0.0, 1.0])                 # sensor 2 observes the second one

# Predict, add the measurement information, and fuse.
predicted = np.linalg.inv(A @ P @ A.T + Q)
w = 0.5                                  # 1.0 if the packet of sensor 2 is lost
fused = w * (predicted + M1) + (1 - w) * (predicted + M2)

# The smallest gamma with A P A^T <= gamma Q, and the bound for initial values that are 4-close.
gamma = eigvalsh(A @ P @ A.T, Q).max()
c = 4.0
print(f"gamma = {gamma:.3f}, c = {c:.2f}, after one step at most {1 + gamma / (gamma + 1) * (c - 1):.2f}")
# gamma = 5.614, c = 4.00, after one step at most 3.55
```

## Files

| File | Contents |
| --- | --- |
| [`Matek/Basic.lean`](Matek/Basic.lean) | The filter for two nodes. Inversion reverses the order (`posDef_inv_anti`), and a step preserves the order (`ciStep2_mono`) |
| [`Matek/Scalar.lean`](Matek/Scalar.lean) | Contraction in dimension 1 |
| [`Matek/Contraction.lean`](Matek/Contraction.lean) | Closeness of matrices, and contraction for one node and two nodes |
| [`Matek/Window.lean`](Matek/Window.lean) | Windows of steps for two nodes |
| [`Matek/Network.lean`](Matek/Network.lean) | One step for any finite number of nodes |
| [`Matek/NetworkWindow.lean`](Matek/NetworkWindow.lean) | Windows of steps for any finite number of nodes |
| [`Matek/Observability.lean`](Matek/Observability.lean) | One node without process noise, and its observability Gramian |
| [`Matek/CoupledObs.lean`](Matek/CoupledObs.lean) | A network without process noise, and the distributed observability Gramian |
| [`Matek/Axioms.lean`](Matek/Axioms.lean) | Makes the build fail if a theorem uses `sorry` or an axiom other than `propext`, `Classical.choice` and `Quot.sound` |
| [`scripts/`](scripts) | Numerical checks of the bounds on 20,000 random examples and on edge cases |

## Check the proofs

Install [elan](https://github.com/leanprover/elan), the version manager of Lean. Then run:

```sh
lake exe cache get
lake build
```

The numerical checks need Python 3 with `numpy` and `scipy`. A script fails if an example violates a bound.

```sh
python scripts/probe_rate.py
python scripts/probe_window.py
python scripts/probe_coupled.py
```

The theorems are about the covariance recursion of the filter. They say nothing about rounding errors or about a particular implementation.

## Cite and reuse

Use the "Cite this repository" button on GitHub, which reads [CITATION.cff](CITATION.cff). The DOI [10.5281/zenodo.25760454](https://doi.org/10.5281/zenodo.25760454) covers all versions, and Zenodo gives each release its own DOI. The code and the proofs are under the [MIT license](LICENSE).

## Reference

1. Z. Hu, B. Chen, C. Sun and L. Yu, *Covariance-Intersection-based Distributed Kalman Filtering: Stability Problems Revisited*, 2025. [arXiv:2504.05681](https://arxiv.org/abs/2504.05681)
