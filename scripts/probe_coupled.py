"""Empirical stress-test for the coupled N-node Q = 0 distributed observability
Gramian decomposition and strict contraction theorem (Matek/CoupledObs.lean).

Suites:
1. Exact numerical agreement (2,000 random trials):
   Iterating `ciStepNTV` with Q = 0 for T steps vs closed-form formula
     Y_i(T) = phiInv(T) @ (sum_j weightProd(T)[i, j] * Y_j(0)) @ phiInv(T).T
              + distObsGramian(T, i)
   across N = 3, 4, 5, random invertible A_k, random row-stochastic time-varying
   W_k (including dropped links), and random PSD M_{k, j}.
   Also verifies weightProd row-stochasticity and distObsGramian PSD.
   Requires max error < 1e-10.
2. Explicit contraction bound (1,000 trials):
   Partial single-node observability (only node 0 has M_{k,0} > 0) on a directed
   ring with intermittent packet drops and Q = 0 everywhere.
   Verifies c'_i = 1 + (gamma_i / (gamma_i + 1)) * (c - 1) < c and
   LoewnerClose(c'_i, Y1_i(T), Y2_i(T)) with 0 violations.
3. Edge cases:
   (a) Disconnected unreachable node (distObsGramian = 0, no contraction).
   (b) Node reachable from the single observer within T steps
       (distObsGramian > 0, strict contraction).
"""

from __future__ import annotations

import numpy as np
from scipy import linalg


# ---------------------------------------------------------------------------
# Core helpers (mirrors Matek/CoupledObs.lean, NetworkWindow.lean, Observability.lean)
# ---------------------------------------------------------------------------

def loewner_factor(X: np.ndarray, Y: np.ndarray) -> float:
    """Smallest c >= 1 such that c^{-1} X <= Y <= c X (generalized eigenvalues)."""
    evals = linalg.eigvalsh(Y, X)
    lmin = float(evals.min())
    lmax = float(evals.max())
    return max(lmax, 1.0 / lmin)


def is_pos_semidef(X: np.ndarray, tol: float = 1e-12) -> bool:
    evals = linalg.eigvalsh(0.5 * (X + X.T))
    return float(evals.min()) >= -tol


def is_pos_def(X: np.ndarray, tol: float = 1e-12) -> bool:
    evals = linalg.eigvalsh(0.5 * (X + X.T))
    return float(evals.min()) > tol


def sym(X: np.ndarray) -> np.ndarray:
    return 0.5 * (X + X.T)


def kf_info_step_zero_q(A: np.ndarray, M: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """(A @ Y^{-1} @ A.T)^{-1} + M  (exact Q = 0 step, without forcing closed-form)."""
    P_pred = A @ np.linalg.inv(Y) @ A.T
    return np.linalg.inv(P_pred) + M


def ci_step_ntv_zero_q(
    A_k: np.ndarray,
    M_k: list[np.ndarray],
    W_k: np.ndarray,
    Ys: list[np.ndarray],
) -> list[np.ndarray]:
    """Single step of ciStepNTV with Q = 0."""
    N = len(Ys)
    ts = [kf_info_step_zero_q(A_k, M_k[j], Ys[j]) for j in range(N)]
    out: list[np.ndarray] = []
    for i in range(N):
        acc = np.zeros_like(Ys[0])
        for j in range(N):
            w = float(W_k[i, j])
            if w != 0.0:
                acc = acc + w * ts[j]
        out.append(acc)
    return out


def ci_iter_ntv_zero_q(
    As: list[np.ndarray],
    Ms: list[list[np.ndarray]],
    Ws: list[np.ndarray],
    Y0: list[np.ndarray],
) -> list[np.ndarray]:
    """Iterate ciStepNTV with Q = 0 for T = len(As) steps."""
    Ys = [Y.copy() for Y in Y0]
    for A_k, M_k, W_k in zip(As, Ms, Ws):
        Ys = ci_step_ntv_zero_q(A_k, M_k, W_k, Ys)
    return Ys


def phi_inv_seq(As: list[np.ndarray]) -> np.ndarray:
    """phiInv A 0 = I; phiInv A (T + 1) = (A T)^{-1}.T @ phiInv A T."""
    n = As[0].shape[0]
    P = np.eye(n)
    for A_k in As:
        P = np.linalg.inv(A_k).T @ P
    return P


def weight_prod_seq(Ws: list[np.ndarray], N: int) -> np.ndarray:
    """weightProd W 0 = I; weightProd W (T + 1) = W T @ weightProd W T."""
    WP = np.eye(N)
    for W_k in Ws:
        WP = W_k @ WP
    return WP


def dist_obs_gramian_seq(
    As: list[np.ndarray],
    Ms: list[list[np.ndarray]],
    Ws: list[np.ndarray],
    N: int,
    n: int,
) -> list[np.ndarray]:
    """Recursive distributed observability Gramian:
    G(0, i) = 0
    G(T+1, i) = (A T)^{-1}.T @ (sum_l W_T[i, l] * G(T, l)) @ (A T)^{-1}
                + sum_l W_T[i, l] * M_T[l]
    """
    Gs = [np.zeros((n, n)) for _ in range(N)]
    for A_k, M_k, W_k in zip(As, Ms, Ws):
        A_inv = np.linalg.inv(A_k)
        A_inv_T = A_inv.T
        next_Gs: list[np.ndarray] = []
        for i in range(N):
            g_mix = np.zeros((n, n))
            m_mix = np.zeros((n, n))
            for l in range(N):
                w = float(W_k[i, l])
                if w != 0.0:
                    g_mix = g_mix + w * Gs[l]
                    m_mix = m_mix + w * M_k[l]
            next_Gs.append(A_inv_T @ g_mix @ A_inv + m_mix)
        Gs = next_Gs
    return Gs


def closed_form_zero_q(
    As: list[np.ndarray],
    Ms: list[list[np.ndarray]],
    Ws: list[np.ndarray],
    Y0: list[np.ndarray],
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, list[np.ndarray]]:
    """Compute closed-form Y_i(T), phiInv(T), weightProd(T), distObsGramian(T)."""
    N = len(Y0)
    n = Y0[0].shape[0]
    P = phi_inv_seq(As)
    WP = weight_prod_seq(Ws, N)
    Gs = dist_obs_gramian_seq(As, Ms, Ws, N, n)
    Ys_cf: list[np.ndarray] = []
    for i in range(N):
        y_mix = np.zeros((n, n))
        for j in range(N):
            w = float(WP[i, j])
            if w != 0.0:
                y_mix = y_mix + w * Y0[j]
        Ys_cf.append(P @ y_mix @ P.T + Gs[i])
    return Ys_cf, P, WP, Gs


# ---------------------------------------------------------------------------
# Random generators
# ---------------------------------------------------------------------------

def random_pd(
    rng: np.random.Generator, n: int, eig_low: float = 0.2, eig_high: float = 4.0
) -> np.ndarray:
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eigs = rng.uniform(eig_low, eig_high, size=n)
    return sym(U @ np.diag(eigs) @ U.T)


def random_rank1_psd(
    rng: np.random.Generator, n: int, scale_low: float = 0.1, scale_high: float = 3.0
) -> np.ndarray:
    v = rng.normal(size=(n, 1))
    v = v / np.linalg.norm(v)
    s = float(rng.uniform(scale_low, scale_high))
    return sym(s * (v @ v.T))


def random_psd(
    rng: np.random.Generator, n: int, eig_high: float = 3.0, p_zero: float = 0.25
) -> np.ndarray:
    r = rng.random()
    if r < p_zero:
        return np.zeros((n, n))
    if r < p_zero + 0.35:
        return random_rank1_psd(rng, n=n, scale_low=0.1, scale_high=eig_high)
    return random_pd(rng, n=n, eig_low=0.1, eig_high=eig_high)


def random_invertible_matrix(
    rng: np.random.Generator, n: int, scale: float = 0.9, min_sv: float = 0.45, max_sv: float = 2.2
) -> np.ndarray:
    for _ in range(100):
        A = rng.normal(scale=scale, size=(n, n))
        sv = np.linalg.svd(A, compute_uv=False)
        if sv.min() >= min_sv and sv.max() <= max_sv:
            return A
    return np.eye(n)


def random_stochastic_with_drops(
    rng: np.random.Generator, N: int, p_drop: float = 0.45
) -> np.ndarray:
    """Random row-stochastic matrix with dropped links (zero off-diagonals)."""
    W = np.zeros((N, N))
    for i in range(N):
        # Always allow self-weight; off-diagonals dropped with probability p_drop
        W[i, i] = float(rng.uniform(0.1, 1.0)) if rng.random() < 0.85 else 0.0
        for j in range(N):
            if j != i and rng.random() > p_drop:
                W[i, j] = float(rng.uniform(0.1, 1.0))
        s = float(W[i].sum())
        if s == 0.0:
            W[i, i] = 1.0
        else:
            W[i] /= s
    return W


def perturb_within_c(rng: np.random.Generator, X: np.ndarray, c_val: float) -> np.ndarray:
    n = X.shape[0]
    S = linalg.sqrtm(X).real
    D = random_pd(rng, n=n, eig_low=1.0 / c_val, eig_high=c_val)
    return sym(S @ D @ S)


# ---------------------------------------------------------------------------
# Suite 1: Exact numerical agreement (2,000 random trials)
# ---------------------------------------------------------------------------

def probe_exact_decomposition(n_trials: int = 2000, seed: int = 501) -> dict:
    rng = np.random.default_rng(seed)
    max_err = 0.0
    viol_err = 0
    viol_stoch = 0
    viol_psd = 0
    max_stoch_err = 0.0

    for trial in range(n_trials):
        N = [3, 4, 5][trial % 3]
        n = 2 if trial % 2 == 0 else 3
        T = int(rng.integers(1, 7))

        As = [random_invertible_matrix(rng, n=n) for _ in range(T)]
        Ws = [random_stochastic_with_drops(rng, N=N, p_drop=0.45) for _ in range(T)]
        Ms = [[random_psd(rng, n=n, eig_high=3.0, p_zero=0.3) for _ in range(N)] for _ in range(T)]
        Y0 = [random_pd(rng, n=n, eig_low=0.3, eig_high=3.0) for _ in range(N)]

        Ys_iter = ci_iter_ntv_zero_q(As, Ms, Ws, Y0)
        Ys_cf, _P, WP, Gs = closed_form_zero_q(As, Ms, Ws, Y0)

        # weightProd row-stochasticity
        row_err = float(np.max(np.abs(WP.sum(axis=1) - 1.0)))
        max_stoch_err = max(max_stoch_err, row_err)
        if np.any(WP < -1e-12) or row_err > 1e-12:
            viol_stoch += 1

        # distObsGramian PSD
        if not all(is_pos_semidef(G) for G in Gs):
            viol_psd += 1

        # Exact matrix equality across all nodes
        trial_err = max(float(np.max(np.abs(a - b))) for a, b in zip(Ys_iter, Ys_cf))
        max_err = max(max_err, trial_err)
        if trial_err >= 1e-10:
            viol_err += 1

    return {
        "trials": n_trials,
        "max_err": max_err,
        "viol_err": viol_err,
        "max_stoch_err": max_stoch_err,
        "viol_stoch": viol_stoch,
        "viol_psd": viol_psd,
    }


# ---------------------------------------------------------------------------
# Suite 2: Explicit contraction bound on directed ring with drops (1,000 trials)
# ---------------------------------------------------------------------------

def probe_ring_contraction(n_trials: int = 1000, seed: int = 602) -> dict:
    rng = np.random.default_rng(seed)
    tol = 1e-8

    viol_posdef_g = 0
    viol_bound = 0
    viol_strict = 0
    max_obs_over_bound = 0.0
    max_ratio = 0.0
    max_gamma = 0.0

    for trial in range(n_trials):
        N = [3, 4, 5][trial % 3]
        n = 2
        # Enough steps for information from node 0 to traverse the ring even with drops
        T = 2 * N + 2
        c0 = float(10.0 ** rng.uniform(0.05, 1.0))

        As = [random_invertible_matrix(rng, n=n, scale=0.85) for _ in range(T)]

        # Directed ring: node i receives from (i - 1) mod N with intermittent drops.
        # Ensure at least N consecutive/periodic deliveries along the ring so node 0
        # reaches every node within T steps.
        Ws: list[np.ndarray] = []
        for k in range(T):
            W = np.zeros((N, N))
            force_deliver = k < N
            for i in range(N):
                if force_deliver or rng.random() > 0.45:
                    w_self = float(rng.uniform(0.2, 0.7))
                    W[i, i] = w_self
                    W[i, (i - 1) % N] = 1.0 - w_self
                else:
                    # Dropped incoming packet on link (i-1) -> i
                    W[i, i] = 1.0
            Ws.append(W)

        # Partial single-node observability: ONLY node 0 observes the state; Q = 0
        Ms = [
            [random_pd(rng, n=n, eig_low=0.5, eig_high=3.0)]
            + [np.zeros((n, n)) for _ in range(N - 1)]
            for _ in range(T)
        ]

        Y1 = [random_pd(rng, n=n, eig_low=0.3, eig_high=3.0) for _ in range(N)]
        Y2 = [perturb_within_c(rng, Y1[i], c0) for i in range(N)]

        Y1_T = ci_iter_ntv_zero_q(As, Ms, Ws, Y1)
        Y2_T = ci_iter_ntv_zero_q(As, Ms, Ws, Y2)
        _cf1, P, WP, Gs = closed_form_zero_q(As, Ms, Ws, Y1)

        if not all(is_pos_def(G) for G in Gs):
            viol_posdef_g += 1
            continue

        for i in range(N):
            y1_mix = sum(float(WP[i, j]) * Y1[j] for j in range(N))
            prop = sym(P @ y1_mix @ P.T)
            G_i = sym(Gs[i])
            gamma_i = max(0.0, float(linalg.eigvalsh(prop, G_i).max()))
            c_bound_i = 1.0 + (gamma_i / (gamma_i + 1.0)) * (c0 - 1.0)
            c_obs_i = loewner_factor(sym(Y1_T[i]), sym(Y2_T[i]))

            max_gamma = max(max_gamma, gamma_i)
            max_obs_over_bound = max(max_obs_over_bound, c_obs_i / c_bound_i)
            max_ratio = max(max_ratio, (c_obs_i - 1.0) / (c0 - 1.0))

            if c_obs_i > c_bound_i + tol:
                viol_bound += 1
            if not (c_bound_i < c0 and c_obs_i < c0 - 1e-10):
                viol_strict += 1

    return {
        "trials": n_trials,
        "viol_posdef_g": viol_posdef_g,
        "viol_bound": viol_bound,
        "viol_strict": viol_strict,
        "max_obs_over_bound": max_obs_over_bound,
        "max_ratio": max_ratio,
        "max_gamma": max_gamma,
    }


# ---------------------------------------------------------------------------
# Suite 3: Edge cases (a) unreachable node, (b) reachable from single observer
# ---------------------------------------------------------------------------

def probe_edge_cases() -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    n = 2
    N = 3
    T = 4
    c0 = 5.0
    A_rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    As = [A_rot for _ in range(T)]
    M0 = np.zeros((n, n))
    M_obs = np.eye(n)
    Ms = [[M_obs, M0, M0] for _ in range(T)]

    Y1 = [np.eye(n), np.array([[2.0, 0.3], [0.3, 1.5]]), np.array([[1.2, -0.2], [-0.2, 2.5]])]
    Y2 = [c0 * Y for Y in Y1]

    # (a) Node 2 disconnected & unreachable from observer node 0
    W_disc = np.array([
        [0.6, 0.4, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.0, 1.0],
    ])
    Ws_a = [W_disc for _ in range(T)]
    Y1_a = ci_iter_ntv_zero_q(As, Ms, Ws_a, Y1)
    Y2_a = ci_iter_ntv_zero_q(As, Ms, Ws_a, Y2)
    _cf_a, _P_a, _WP_a, Gs_a = closed_form_zero_q(As, Ms, Ws_a, Y1)
    g2_norm = float(np.max(np.abs(Gs_a[2])))
    c2_a = loewner_factor(sym(Y1_a[2]), sym(Y2_a[2]))
    rows.append((
        "(a) Disconnected node 2",
        f"||G_2||={g2_norm:.2e}, c_in={c0:.3f}, c_out={c2_a:.4f}",
        "G_2=0, NO contraction (c_out=c_in)",
    ))

    # (b) Node 2 reachable from single observer node 0 via 0 -> 1 -> 2 in T=4 steps
    W_ring = np.array([
        [0.6, 0.0, 0.4],
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.5],
    ])
    Ws_b = [W_ring for _ in range(T)]
    Y1_b = ci_iter_ntv_zero_q(As, Ms, Ws_b, Y1)
    Y2_b = ci_iter_ntv_zero_q(As, Ms, Ws_b, Y2)
    _cf_b, P_b, WP_b, Gs_b = closed_form_zero_q(As, Ms, Ws_b, Y1)
    g2_min_eig = float(linalg.eigvalsh(sym(Gs_b[2])).min())
    y1_mix = sum(float(WP_b[2, j]) * Y1[j] for j in range(N))
    gamma_2 = float(linalg.eigvalsh(sym(P_b @ y1_mix @ P_b.T), sym(Gs_b[2])).max())
    c_bnd_2 = 1.0 + (gamma_2 / (gamma_2 + 1.0)) * (c0 - 1.0)
    c2_b = loewner_factor(sym(Y1_b[2]), sym(Y2_b[2]))
    rows.append((
        "(b) Reachable node 2 (T=4)",
        f"eigmin(G_2)={g2_min_eig:.4f}, c_out={c2_b:.4f} <= c'={c_bnd_2:.4f}",
        f"G_2>0, STRICT contraction (c'<c_in)",
    ))

    return rows


def main() -> None:
    s1 = probe_exact_decomposition()
    s2 = probe_ring_contraction()
    edges = probe_edge_cases()

    print(f"=== 1. EXACT DECOMPOSITION ({s1['trials']} trials, N=3,4,5, Q=0) ===")
    print(f"  max_err       = {s1['max_err']:.3e}  (viol >= 1e-10: {s1['viol_err']})")
    print(f"  max_stoch_err = {s1['max_stoch_err']:.3e}  (viol_stoch: {s1['viol_stoch']})")
    print(f"  viol_psd      = {s1['viol_psd']}")

    print(f"\n=== 2. RING CONTRACTION ({s2['trials']} trials, N=3,4,5, 1 observer, drops, Q=0) ===")
    print(f"  viol_posdef_G      = {s2['viol_posdef_g']}")
    print(f"  viol_bound         = {s2['viol_bound']}")
    print(f"  viol_strict        = {s2['viol_strict']}")
    print(f"  max(c_obs/c_bound) = {s2['max_obs_over_bound']:.8f}  (<= 1.0 expected)")
    print(f"  max((c_obs-1)/(c0-1)) = {s2['max_ratio']:.8f}")
    print(f"  max_gamma          = {s2['max_gamma']:.4f}")

    print("\n=== 3. EDGE CASES ===")
    for name, val, note in edges:
        print(f"  {name:28s} | {val:50s} | {note}")

    violations = sum(v for suite in (s1, s2) for k, v in suite.items() if k.startswith("viol"))
    if violations:
        raise SystemExit(f"{violations} violations")


if __name__ == "__main__":
    main()
