"""Empirical probe and stress-test for explicit per-step contraction bounds
of scalar and 2D 2-node CI-DKF (Hu et al., 2025, arXiv:2504.05681).

Matches definitions in Matek/Basic.lean:
  ciFuse2(w, Y1, Y2) = w * Y1 + (1 - w) * Y2
  kfPredict(A, Q, P) = A @ P @ A.T + Q
  kfInfoStep(A, Q, M, Y) = inv(kfPredict(A, Q, inv(Y))) + M
  ciStep2(A, Q, M1, M2, w1, w2, (Y1, Y2)) =
      (ciFuse2(w1, t1, t2), ciFuse2(w2, t2, t1))
where t1 = kfInfoStep(A, Q, M1, Y1), t2 = kfInfoStep(A, Q, M2, Y2).

Loewner sandwich factor between PD matrices X, Y:
  c(X, Y) = max(lambda_max(X^{-1/2} Y X^{-1/2}), 1 / lambda_min(X^{-1/2} Y X^{-1/2}))
so c^{-1} X <= Y <= c X (and d(X, Y) = log c(X, Y) is the Thompson metric).
"""

from __future__ import annotations

import math
import numpy as np
from scipy import linalg


# ---------------------------------------------------------------------------
# Scalar definitions and bounds
# ---------------------------------------------------------------------------

def scalar_predict(a: float, q: float, p: float) -> float:
    return (a * a) * p + q


def scalar_info_step(a: float, q: float, m: float, y: float) -> float:
    return 1.0 / scalar_predict(a, q, 1.0 / y) + m


def scalar_ci_fuse2(w: float, y1: float, y2: float) -> float:
    return w * y1 + (1.0 - w) * y2


def scalar_mul_factor(x: float, y: float) -> float:
    r = y / x
    return max(r, 1.0 / r)


def scalar_c_lin(a: float, q: float, p_max: float, c: float) -> float:
    """Explicit linear-in-(c-1) bound matching Matek/Scalar.lean:
        alpha = (a^2 * p_max) / (a^2 * p_max + q)
        c'    = 1 + alpha * (c - 1) = (a^2 * p_max * c + q) / (a^2 * p_max + q)
    Holds whenever 0 < p1, p2 and p1 <= p_max (even without p2 <= p_max).
    """
    t = (a * a) * p_max
    return (t * c + q) / (t + q)


def scalar_c_tight(a: float, q: float, p_max: float, c: float) -> float:
    """Tighter bound when BOTH p1 <= p_max AND p2 <= p_max:
        c'_tight = c * (a^2 * p_max + q) / (a^2 * p_max + c * q)
    Always satisfies c'_tight <= c_lin <= c, with strict inequality for c > 1, q > 0.
    """
    t = (a * a) * p_max
    return c * (t + q) / (t + c * q)


# ---------------------------------------------------------------------------
# Matrix definitions and bounds
# ---------------------------------------------------------------------------

def loewner_factor(X: np.ndarray, Y: np.ndarray) -> float:
    """Smallest c >= 1 such that c^{-1} X <= Y <= c X (generalized eigenvalues)."""
    evals = linalg.eigvalsh(Y, X)
    lmin = float(evals.min())
    lmax = float(evals.max())
    return max(lmax, 1.0 / lmin)


def loewner_le(A: np.ndarray, B: np.ndarray, tol: float = 1e-10) -> bool:
    """Check A <= B in the Loewner order."""
    evals = linalg.eigvalsh(B - A)
    return float(evals.min()) >= -tol


def ci_fuse2(w: float, Y1: np.ndarray, Y2: np.ndarray) -> np.ndarray:
    return w * Y1 + (1.0 - w) * Y2


def kf_predict(A: np.ndarray, Q: np.ndarray, P: np.ndarray) -> np.ndarray:
    return A @ P @ A.T + Q


def kf_info_step(A: np.ndarray, Q: np.ndarray, M: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return np.linalg.inv(kf_predict(A, Q, np.linalg.inv(Y))) + M


def ci_step2(
    A: np.ndarray,
    Q: np.ndarray,
    M1: np.ndarray,
    M2: np.ndarray,
    w1: float,
    w2: float,
    Y1: np.ndarray,
    Y2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    t1 = kf_info_step(A, Q, M1, Y1)
    t2 = kf_info_step(A, Q, M2, Y2)
    return ci_fuse2(w1, t1, t2), ci_fuse2(w2, t2, t1)


def matrix_c_lin_gamma(gamma: float, c: float) -> float:
    """Exact algebraic Loewner sandwich bound matching Matek/Contraction.lean:
        Given A P1 A^T <= gamma Q and c^{-1} P1 <= P2 <= c P1 (c >= 1):
        c' = 1 + (gamma / (gamma + 1)) * (c - 1) = (gamma * c + 1) / (gamma + 1)
    """
    return 1.0 + (gamma / (gamma + 1.0)) * (c - 1.0)


def random_pd(rng: np.random.Generator, n: int = 2, eig_low: float = 0.2, eig_high: float = 5.0) -> np.ndarray:
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eigs = rng.uniform(eig_low, eig_high, size=n)
    M = U @ np.diag(eigs) @ U.T
    return 0.5 * (M + M.T)


def random_psd(rng: np.random.Generator, n: int = 2, eig_high: float = 5.0, allow_rank_def: bool = True) -> np.ndarray:
    if allow_rank_def and rng.random() < 0.25:
        v = rng.normal(size=(n, 1))
        return rng.uniform(0.0, eig_high) * (v @ v.T)
    return random_pd(rng, n=n, eig_low=0.0, eig_high=eig_high)


def minimal_gamma(A_P_At: np.ndarray, Q: np.ndarray) -> float:
    """Smallest gamma >= 0 such that A P A^T <= gamma Q (for Q > 0)."""
    return max(0.0, float(linalg.eigvalsh(A_P_At, Q).max()))


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------

def probe_scalar(n_trials: int = 5000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    tol = 1e-12

    max_obs_over_c_lin = 0.0
    max_obs_over_c_tight = 0.0
    max_obs_contract_ratio = 0.0  # (c_obs - 1) / (c - 1)
    max_log_contract_ratio = 0.0  # log(c_obs) / log(c)
    max_alpha_lin = 0.0
    viol_lin = 0
    viol_tight = 0
    viol_info_update = 0
    viol_ci_fuse = 0

    for _ in range(n_trials):
        a = rng.uniform(-3.0, 3.0)
        if abs(a) < 1e-4:
            a = 0.5
        q = float(10.0 ** rng.uniform(-3.0, 2.0))
        m = float(10.0 ** rng.uniform(-3.0, 2.0))
        y1 = float(10.0 ** rng.uniform(-2.0, 2.0))
        c = float(10.0 ** rng.uniform(0.01, 2.0))  # c in (~1.02, 100)
        # Draw y2 inside [c^{-1} y1, c y1]
        log_r = rng.uniform(-math.log(c), math.log(c))
        y2 = y1 * math.exp(log_r)

        p1, p2 = 1.0 / y1, 1.0 / y2
        p_max_both = max(p1, p2)

        # 1. Prediction step bounds
        p1_next = scalar_predict(a, q, p1)
        p2_next = scalar_predict(a, q, p2)
        c_pred = scalar_mul_factor(p1_next, p2_next)

        c_lin_p1 = scalar_c_lin(a, q, p1, c)
        c_tight_both = scalar_c_tight(a, q, p_max_both, c)

        if c_pred > c_lin_p1 + tol:
            viol_lin += 1
        if c_pred > c_tight_both + tol:
            viol_tight += 1

        max_obs_over_c_lin = max(max_obs_over_c_lin, c_pred / c_lin_p1)
        max_obs_over_c_tight = max(max_obs_over_c_tight, c_pred / c_tight_both)

        # 2. Info update preserves c
        c_upd = scalar_mul_factor(1.0 / p1_next + m, 1.0 / p2_next + m)
        if c_upd > c_pred + tol:
            viol_info_update += 1

        # 3. Full scalar kfInfoStep vs bound
        f1 = scalar_info_step(a, q, m, y1)
        f2 = scalar_info_step(a, q, m, y2)
        c_step = scalar_mul_factor(f1, f2)
        if c_step > c_lin_p1 + tol:
            viol_lin += 1
        if c_step > c_tight_both + tol:
            viol_tight += 1

        max_obs_contract_ratio = max(max_obs_contract_ratio, (c_step - 1.0) / (c - 1.0))
        max_log_contract_ratio = max(max_log_contract_ratio, math.log(c_step) / math.log(c))
        alpha_lin = ((a * a) * p1) / ((a * a) * p1 + q)
        max_alpha_lin = max(max_alpha_lin, ((c_step - 1.0) / (c - 1.0)) / alpha_lin if alpha_lin > 0 else 0.0)

        # 4. CI fusion preserves c
        w = rng.uniform(0.0, 1.0)
        z1 = y1 * math.exp(rng.uniform(-math.log(c), math.log(c)))
        z2 = y2 * math.exp(rng.uniform(-math.log(c), math.log(c)))
        c_fuse = scalar_mul_factor(scalar_ci_fuse2(w, y1, y2), scalar_ci_fuse2(w, z1, z2))
        if c_fuse > c + tol:
            viol_ci_fuse += 1

    return {
        "trials": n_trials,
        "viol_lin": viol_lin,
        "viol_tight": viol_tight,
        "viol_info_update": viol_info_update,
        "viol_ci_fuse": viol_ci_fuse,
        "max_pred_over_c_lin": max_obs_over_c_lin,
        "max_pred_over_c_tight": max_obs_over_c_tight,
        "max_step_alpha_obs_over_lin": max_alpha_lin,
        "max_obs_contract_ratio": max_obs_contract_ratio,
        "max_log_contract_ratio": max_log_contract_ratio,
    }


def probe_matrix_2d(n_trials: int = 3000, seed: int = 123) -> dict:
    rng = np.random.default_rng(seed)
    tol = 1e-8

    viol_inv = 0
    viol_add_psd = 0
    viol_ci_fuse = 0
    viol_pred_gamma = 0
    viol_pred_eig = 0
    viol_step_gamma = 0
    viol_step_eig = 0
    viol_ciStep2_gamma = 0

    max_pred_over_c_gamma = 0.0
    max_pred_over_c_eig = 0.0
    max_step_over_c_gamma = 0.0
    max_step_over_c_eig = 0.0
    max_ciStep2_over_c_gamma = 0.0
    max_step_obs_contract = 0.0
    max_ciStep2_obs_contract = 0.0

    for _ in range(n_trials):
        n = 2
        A = rng.normal(scale=1.2, size=(n, n))
        Q = random_pd(rng, n=n, eig_low=0.05, eig_high=5.0)
        M1 = random_psd(rng, n=n, eig_high=5.0)
        M2 = random_psd(rng, n=n, eig_high=5.0)
        w1 = float(rng.uniform(0.0, 1.0))
        w2 = float(rng.uniform(0.0, 1.0))

        # Generate Y1, Z1 with known Loewner sandwich factor c >= 1
        Y1 = random_pd(rng, n=n, eig_low=0.2, eig_high=4.0)
        Y2 = random_pd(rng, n=n, eig_low=0.2, eig_high=4.0)
        c = float(10.0 ** rng.uniform(0.02, 1.3))  # ~1.05 to 20

        def perturb_within_c(X: np.ndarray, c_val: float) -> np.ndarray:
            S = linalg.sqrtm(X).real
            D = random_pd(rng, n=n, eig_low=1.0 / c_val, eig_high=c_val)
            Z = S @ D @ S
            return 0.5 * (Z + Z.T)

        Z1 = perturb_within_c(Y1, c)
        Z2 = perturb_within_c(Y2, c)

        # 1. Inverse preserves c
        c_inv = loewner_factor(np.linalg.inv(Y1), np.linalg.inv(Z1))
        if c_inv > c + tol:
            viol_inv += 1

        # 2. Adding PSD M preserves c
        c_add = loewner_factor(Y1 + M1, Z1 + M1)
        if c_add > c + tol:
            viol_add_psd += 1

        # 3. ciFuse2 preserves c
        c_fuse = loewner_factor(ci_fuse2(w1, Y1, Y2), ci_fuse2(w1, Z1, Z2))
        if c_fuse > c + tol:
            viol_ci_fuse += 1

        # 4. kfPredict strict contraction with exact gamma bound & eigenvalue bound
        P1 = np.linalg.inv(Y1)
        P2 = np.linalg.inv(Z1)
        AP1At = A @ P1 @ A.T
        gamma1 = minimal_gamma(AP1At, Q)
        c_gamma1 = matrix_c_lin_gamma(gamma1, c)

        q_min = float(linalg.eigvalsh(Q).min())
        a_max = float(np.linalg.norm(A, ord=2))
        p_max = float(linalg.eigvalsh(P1).max())
        gamma_eig1 = (a_max * a_max * p_max) / q_min
        c_eig1 = matrix_c_lin_gamma(gamma_eig1, c)

        P1n = kf_predict(A, Q, P1)
        P2n = kf_predict(A, Q, P2)
        c_pred = loewner_factor(P1n, P2n)

        if c_pred > c_gamma1 + tol:
            viol_pred_gamma += 1
        if c_pred > c_eig1 + tol:
            viol_pred_eig += 1

        max_pred_over_c_gamma = max(max_pred_over_c_gamma, c_pred / c_gamma1)
        max_pred_over_c_eig = max(max_pred_over_c_eig, c_pred / c_eig1)

        # 5. Single-node kfInfoStep strict contraction
        t1_Y = kf_info_step(A, Q, M1, Y1)
        t1_Z = kf_info_step(A, Q, M1, Z1)
        c_step1 = loewner_factor(t1_Y, t1_Z)

        if c_step1 > c_gamma1 + tol:
            viol_step_gamma += 1
        if c_step1 > c_eig1 + tol:
            viol_step_eig += 1

        max_step_over_c_gamma = max(max_step_over_c_gamma, c_step1 / c_gamma1)
        max_step_over_c_eig = max(max_step_over_c_eig, c_step1 / c_eig1)
        max_step_obs_contract = max(max_step_obs_contract, (c_step1 - 1.0) / (c - 1.0))

        # 6. Full 2-node ciStep2 contraction with gamma = max(gamma1, gamma2)
        P2_node = np.linalg.inv(Y2)
        gamma2 = minimal_gamma(A @ P2_node @ A.T, Q)
        gamma_max = max(gamma1, gamma2)
        c_gamma_max = matrix_c_lin_gamma(gamma_max, c)

        (Y1n, Y2n) = ci_step2(A, Q, M1, M2, w1, w2, Y1, Y2)
        (Z1n, Z2n) = ci_step2(A, Q, M1, M2, w1, w2, Z1, Z2)
        c_ci = max(loewner_factor(Y1n, Z1n), loewner_factor(Y2n, Z2n))

        if c_ci > c_gamma_max + tol:
            viol_ciStep2_gamma += 1

        max_ciStep2_over_c_gamma = max(max_ciStep2_over_c_gamma, c_ci / c_gamma_max)
        max_ciStep2_obs_contract = max(max_ciStep2_obs_contract, (c_ci - 1.0) / (c - 1.0))

    return {
        "trials": n_trials,
        "viol_inv": viol_inv,
        "viol_add_psd": viol_add_psd,
        "viol_ci_fuse": viol_ci_fuse,
        "viol_pred_gamma": viol_pred_gamma,
        "viol_pred_eig": viol_pred_eig,
        "viol_step_gamma": viol_step_gamma,
        "viol_step_eig": viol_step_eig,
        "viol_ciStep2_gamma": viol_ciStep2_gamma,
        "max_pred_over_c_gamma": max_pred_over_c_gamma,
        "max_pred_over_c_eig": max_pred_over_c_eig,
        "max_step_over_c_gamma": max_step_over_c_gamma,
        "max_step_over_c_eig": max_step_over_c_eig,
        "max_ciStep2_over_c_gamma": max_ciStep2_over_c_gamma,
        "max_step_obs_contract": max_step_obs_contract,
        "max_ciStep2_obs_contract": max_ciStep2_obs_contract,
    }


def probe_edge_cases() -> list[tuple[str, str, str]]:
    """Test q = 0, m = 0, w = 0, w = 1, a = 0, c = 1."""
    rows: list[tuple[str, str, str]] = []

    # Edge 1: scalar q = 0, m = 0 -> NO strict contraction (exact isometry in log metric)
    a, q, m, y1, c = 1.5, 0.0, 0.0, 2.0, 4.0
    y2 = y1 * c
    c_out = scalar_mul_factor(scalar_info_step(a, q, m, y1), scalar_info_step(a, q, m, y2))
    rows.append(("scalar q=0, m=0", f"c_in={c:.3f}, c_out={c_out:.6f}", "NO strict contraction (alpha=1, c'=c)"))

    # Edge 2: scalar q = 0, m > 0 -> strict contraction from m > 0 (not captured by Q-only bound)
    m = 0.5
    c_out = scalar_mul_factor(scalar_info_step(a, q, m, y1), scalar_info_step(a, q, m, y2))
    rows.append(("scalar q=0, m=0.5", f"c_in={c:.3f}, c_out={c_out:.6f}", "Contracts strictly via m>0; Q-only bound gives c'=c"))

    # Edge 3: scalar q > 0, m = 0 -> strict contraction STILL holds
    q, m = 0.5, 0.0
    p1 = 1.0 / y1
    c_lin = scalar_c_lin(a, q, p1, c)
    c_out = scalar_mul_factor(scalar_info_step(a, q, m, y1), scalar_info_step(a, q, m, y2))
    ok = c_out <= c_lin + 1e-12
    rows.append(("scalar q=0.5, m=0", f"c_out={c_out:.6f} <= c_lin={c_lin:.6f}", f"PASS ({ok}); m=0 does NOT break bound"))

    # Edge 4: scalar a = 0, q > 0 -> instant collapse to c' = 1
    a, q, m = 0.0, 0.5, 0.0
    c_lin = scalar_c_lin(a, q, p1, c)
    c_out = scalar_mul_factor(scalar_info_step(a, q, m, y1), scalar_info_step(a, q, m, y2))
    rows.append(("scalar a=0, q=0.5", f"c_out={c_out:.6f}, c_lin={c_lin:.6f}", "PASS; exact fixed point in 1 step (alpha=0)"))

    # Edge 5: 2D Q = 0 (singular / zero process noise), M = 0 -> NO strict contraction
    A = np.array([[1.2, 0.3], [0.0, 0.9]])
    Q0 = np.zeros((2, 2))
    M0 = np.zeros((2, 2))
    Y1 = np.array([[2.0, 0.4], [0.4, 1.5]])
    Z1 = 3.0 * Y1
    c_in = loewner_factor(Y1, Z1)
    c_out = loewner_factor(kf_info_step(A, Q0, M0, Y1), kf_info_step(A, Q0, M0, Z1))
    rows.append(("2D Q=0, M=0 (det A!=0)", f"c_in={c_in:.3f}, c_out={c_out:.6f}", "NO strict contraction (c'=c; gamma=+inf)"))

    # Edge 6: 2D w1 = 0, w2 = 0 (degenerate CI fusion, pure neighbor copy) -> bound STILL holds
    Q = np.array([[0.5, 0.0], [0.0, 0.5]])
    Y2 = np.array([[1.0, -0.2], [-0.2, 2.5]])
    Z2 = 3.0 * Y2
    gamma_max = max(
        minimal_gamma(A @ np.linalg.inv(Y1) @ A.T, Q),
        minimal_gamma(A @ np.linalg.inv(Y2) @ A.T, Q),
    )
    c_b = matrix_c_lin_gamma(gamma_max, c_in)
    (Y1n, Y2n) = ci_step2(A, Q, M0, M0, 0.0, 0.0, Y1, Y2)
    (Z1n, Z2n) = ci_step2(A, Q, M0, M0, 0.0, 0.0, Z1, Z2)
    c_out = max(loewner_factor(Y1n, Z1n), loewner_factor(Y2n, Z2n))
    ok = c_out <= c_b + 1e-10
    rows.append(("2D w1=w2=0, M=0", f"c_out={c_out:.6f} <= c_b={c_b:.6f}", f"PASS ({ok}); w=0 preserves bound"))

    # Edge 7: 2D Q rank-1 PSD (q_min = 0) with M = 0 -> NO strict contraction along nullspace of Q
    Q_r1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    A_id = np.eye(2)
    Y_diag = np.eye(2)
    Z_diag = np.diag([1.0, 3.0])
    c_in = loewner_factor(Y_diag, Z_diag)
    c_out = loewner_factor(kf_info_step(A_id, Q_r1, M0, Y_diag), kf_info_step(A_id, Q_r1, M0, Z_diag))
    rows.append(("2D Q rank-1 PSD, M=0", f"c_in={c_in:.3f}, c_out={c_out:.6f}", "NO strict contraction (nullspace of Q keeps c)"))

    # Edge 8: c = 1 (identical states)
    c_out = loewner_factor(kf_info_step(A, Q, M0, Y1), kf_info_step(A, Q, M0, Y1))
    rows.append(("2D c=1 (X=Y)", f"c_out={c_out:.6f}", "PASS; exact fixed point"))

    return rows


def main() -> None:
    s = probe_scalar()
    m = probe_matrix_2d()
    edges = probe_edge_cases()

    print("=== SCALAR PROBE ({} trials) ===".format(s["trials"]))
    print(f"  viol_lin={s['viol_lin']}  viol_tight={s['viol_tight']}  "
          f"viol_info_update={s['viol_info_update']}  viol_ci_fuse={s['viol_ci_fuse']}")
    print(f"  max(c_pred / c_lin)         = {s['max_pred_over_c_lin']:.8f}  (<= 1.0 expected)")
    print(f"  max(c_pred / c_tight)       = {s['max_pred_over_c_tight']:.8f}  (<= 1.0 expected)")
    print(f"  max(alpha_obs / alpha_lin)  = {s['max_step_alpha_obs_over_lin']:.8f}  (<= 1.0 expected)")
    print(f"  max((c_step-1)/(c-1))       = {s['max_obs_contract_ratio']:.8f}")
    print(f"  max(log(c_step)/log(c))     = {s['max_log_contract_ratio']:.8f}")

    print("\n=== 2D MATRIX PROBE ({} trials) ===".format(m["trials"]))
    print(f"  viol_inv={m['viol_inv']}  viol_add_psd={m['viol_add_psd']}  viol_ci_fuse={m['viol_ci_fuse']}")
    print(f"  viol_pred_gamma={m['viol_pred_gamma']}  viol_pred_eig={m['viol_pred_eig']}")
    print(f"  viol_step_gamma={m['viol_step_gamma']}  viol_step_eig={m['viol_step_eig']}")
    print(f"  viol_ciStep2_gamma={m['viol_ciStep2_gamma']}")
    print(f"  max(c_pred / c_gamma)       = {m['max_pred_over_c_gamma']:.8f}  (<= 1.0 expected)")
    print(f"  max(c_pred / c_eig)         = {m['max_pred_over_c_eig']:.8f}  (<= 1.0 expected)")
    print(f"  max(c_step / c_gamma)       = {m['max_step_over_c_gamma']:.8f}  (<= 1.0 expected)")
    print(f"  max(c_step / c_eig)         = {m['max_step_over_c_eig']:.8f}  (<= 1.0 expected)")
    print(f"  max(c_ciStep2 / c_gammaMax) = {m['max_ciStep2_over_c_gamma']:.8f}  (<= 1.0 expected)")
    print(f"  max((c_step-1)/(c-1))       = {m['max_step_obs_contract']:.8f}")
    print(f"  max((c_ciStep2-1)/(c-1))    = {m['max_ciStep2_obs_contract']:.8f}")

    print("\n=== EDGE CASES ===")
    for name, val, note in edges:
        print(f"  {name:24s} | {val:36s} | {note}")

    violations = sum(v for suite in (s, m) for k, v in suite.items() if k.startswith("viol"))
    if violations:
        raise SystemExit(f"{violations} violations")


if __name__ == "__main__":
    main()
