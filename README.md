# distributed-kalman-lean

Lean 4 proofs for Covariance-Intersection-based distributed Kalman filtering (CI-DKF), based on Hu et al. (2025), [arXiv:2504.05681](https://arxiv.org/abs/2504.05681). It proves that the gap between any two positive-definite initial information matrices strictly contracts toward `1` at an explicit rate per step, across finite `N`-node time-varying windows with packet drops, and even when `Q = 0` via the exact coupled distributed observability Gramian.

If you're building drones, robotics, autonomous vehicles, or IoT sensor networks that fuse noisy state estimates over lossy links (dropped packets, intermittent connectivity, unknown correlation between sensors), this repo verifies the stability and convergence-rate guarantees of Covariance Intersection fusion—it is a proof library plus Python sanity checks, not flight-controller firmware.

## Scope

Hu et al. (2025) analyzes the stability of CI-DKF in distributed sensor networks, where nodes merge estimates by taking a weighted average of information matrices (`ω • Y₁ + (1 - ω) • Y₂`) without knowing cross-correlations. The paper proves boundedness from the observability Gramian and asymptotic periodic convergence via monotonicity.

**Base formalization:**
- Core operators (`kfPredict`, `kfInfoStep`, `ciFuse2`, `ciFuseN`, `ciStep2`, `ciStepN`, `ciStepNTV`)
- Loewner order reversal under matrix inverse (`posDef_inv_anti`)
- Monotonicity and positive-definiteness preservation across single steps and `T`-step windows (`ciStep2_mono`, `ciStepN_mono`, `ciIterNTV_posDef`, `ciIterNTV_mono`)
- Cumulative `T`-step observability Gramian for `Q = 0` (`obsGramian`, `obsGramian_posSemidef`, `infoTraj0_eq`, `distObsGramian`, `ciIterNTV_zero_Q_eq`)

**Extensions:**
- **Explicit contraction rates** instead of only asymptotic convergence (`t → ∞`): if `c⁻¹ • Y₁ ≼ Y₂ ≼ c • Y₁` (`c ≥ 1`) and `A * P₁ * Aᵀ ≼ γ • Q`, one step tightens the ratio to `c' = 1 + (γ / (γ + 1)) * (c - 1) < c`.
- **Packet-drop and mixed-noise `T`-step windows:** dropped links (`ω = 1`) and uninformative ticks never expand the ratio, and even one active bounded-noise step in a `T`-step window contracts the whole window by `1 + (∏ k < T, α k) * (c - 1) < c` (`ciIter2TV_contract_strict_exists`, `ciIterNTV_contract_strict_exists`).
- **Strict contraction from the `Q = 0` Gramian directly:** `infoTraj0_obs_strict_contract` (single-node) and `ciIterNTV_zero_Q_obs_strict_contract` (coupled `N`-node) prove contraction from the cumulative `T`-step distributed observability Gramian even when `Q = 0`, links drop packets, and individual measurements `M k` are singular or zero.
- **Tightened hypotheses:** removed redundant assumptions caught during formalization (`posDef_inv_anti` derives `B.PosDef`, `ciFuseN_posDef` needs no `[Nonempty N]`, and `loewnerClose_add_psd` drops PSD requirements on `X` and `Y`).
- **Machine-checked verification:** all proofs are verified by the Lean 4 kernel with no `sorry`s and only standard axioms.

## Quick Python example

How an engineer computes one safe Covariance Intersection merge between two drones and checks the guaranteed per-step convergence bound (`A * P₁ * Aᵀ ≼ γ • Q`):

```python
import numpy as np
from scipy.linalg import eigvalsh

A = np.array([[0.9, 0.2], [0.0, 0.85]])
Q = 0.2 * np.eye(2)                      # process noise
P1 = np.array([[1.2, 0.1], [0.1, 0.8]])  # drone 1 uncertainty
M1 = np.diag([1.0, 0.0])                 # drone 1 observes x
M2 = np.diag([0.0, 1.0])                 # drone 2 observes y

# Predict, update in information form (Y = P^-1), and fuse with CI
Y1 = np.linalg.inv(A @ P1 @ A.T + Q) + M1
Y2 = np.linalg.inv(A @ P1 @ A.T + Q) + M2
w = 0.5
Y_fused = w * Y1 + (1 - w) * Y2
P_fused = np.linalg.inv(Y_fused)

# Guaranteed worst-case ratio after one step if two initial beliefs differ by c
gamma = float(np.max(eigvalsh(A @ P1 @ A.T, Q)))
c = 4.0
c_next = 1.0 + (gamma / (gamma + 1.0)) * (c - 1.0)
print(f"gamma = {gamma:.3f}, c: {c:.2f} -> <= {c_next:.2f}")
# gamma = 5.614, c: 4.00 -> <= 3.55
```

If a neighbor's packet drops on a step, set `w = 1.0` (keep only your own estimate); the ratio never expands on dropped steps (`ciIterNTV_contract_mixed`).

## Modules

| File | Contents |
| --- | --- |
| `Matek/Basic.lean` | Core operators (`LoewnerLE`, `ciFuse2`, `kfPredict`, `kfInfoStep`, `ciStep2`), `posDef_inv_anti`, `ciStep2_mono`, `ciStep2_posDef` |
| `Matek/Scalar.lean` | 1D version (`scalarPredict_strict_contract`, `scalarInfoStep_contract`) |
| `Matek/Contraction.lean` | Matrix contraction (`loewnerClose_kfPredict_strict`, `loewnerClose_kfInfoStep_strict`, `ciStep2_strict_contract`) |
| `Matek/Window.lean` | Time-varying 2-node `T`-step windows with packet drops (`ciIter2TV_contract_mixed`, `ciIter2TV_contract_strict_exists`) |
| `Matek/Network.lean` | Finite `N`-node directed networks (`ciFuseN`, `ciStepN`, `ciStepN_strict_contract`) |
| `Matek/Observability.lean` | `Q = 0` unrolling and cumulative `T`-step Gramian contraction (`infoTraj0_eq`, `infoTraj0_obs_strict_contract`) |
| `Matek/NetworkWindow.lean` | Finite `N`-node time-varying `T`-step windows (`ciIterNTV_contract_mixed`, `ciIterNTV_contract_strict_exists`) |
| `Matek/CoupledObs.lean` | Coupled `N`-node `Q = 0` distributed observability Gramian unrolling and contraction (`ciIterNTV_zero_Q_eq`, `ciIterNTV_zero_Q_obs_strict_contract`) |
| `scripts/probe_rate.py` | 1D and 2D single-step numerical checks (8,000 trials, 8 edge cases) |
| `scripts/probe_window.py` | Window, singular `Q`, packet-drop, and `N`-node checks (9,000 trials, 6 edge cases) |
| `scripts/probe_coupled.py` | Coupled `N`-node `Q = 0` Gramian identity and ring contraction checks (3,000 trials, 2 edge cases) |

## Build and run

Needs Lean 4 `v4.37.1` (via `elan`) and Python 3 with `numpy` and `scipy`.

```bash
lake build
python scripts/probe_rate.py
python scripts/probe_window.py
python scripts/probe_coupled.py
```

All public theorems compile without `sorry` and depend only on `[propext, Classical.choice, Quot.sound]`.

## License

MIT. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
