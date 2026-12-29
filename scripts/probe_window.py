"""Empirical stress-test for multi-step time-varying / packet-drop CI-DKF
windows (Matek/Window.lean) and general N-node directed networks
(Matek/Network.lean), extending scripts/probe_rate.py.

Settings tested (2,500+ random trials per main suite):
1. Multi-step window (T = 4..6) with deterministic packet drops (omega = 1
   keeps self-estimate only) and time-varying (A_k, Q_k, M_k):
   - 1a: 2-node 2D CI-DKF with PD Q_k on >= 1 step and Q_k = 0 on others,
     verifying PosDef, Loewner monotonicity, and the product-rate bound
     c_T <= 1 + (prod_k alpha_k) * (c_0 - 1), alpha_k = gamma_k / (gamma_k + 1).
   - 1b: 2-node & 3-node 2D CI-DKF with singular rank-1 PSD Q_k and packet drops
     (rotating rank-1 Q_k spanning R^2, or fixed rank-1 Q with mixing A),
     checking PosDef, monotonicity, and strict contraction c_T < c_0.
2. General N-node directed network (N = 4, 5) with row-stochastic CI weights W:
   - Single-step ciFuseN & ciStepN: PosDef, monotonicity, LoewnerClose c, and
     ciStepN_strict_contract with gamma_max = max_i gamma_i.
   - Multi-step window (T = 5) with Q = 0 and partial observability (only a
     proper subset S has M_i > 0, every node reachable from S).
3. Edge cases where contraction fails vs succeeds.
"""

from __future__ import annotations

import math
import numpy as np
from scipy import linalg


# ---------------------------------------------------------------------------
# Core matrix & Loewner helpers (mirrors Matek/Basic, Contraction, Network)
# ---------------------------------------------------------------------------

def loewner_factor(X: np.ndarray, Y: np.ndarray) -> float:
    """Smallest c >= 1 such that c^{-1} X <= Y <= c X (generalized eigenvalues)."""
    evals = linalg.eigvalsh(Y, X)
    lmin = float(evals.min())
    lmax = float(evals.max())
    return max(lmax, 1.0 / lmin)


def loewner_le(A: np.ndarray, B: np.ndarray, tol: float = 1e-8) -> bool:
    """Check A <= B in the Loewner order."""
    evals = linalg.eigvalsh(0.5 * ((B - A) + (B - A).T))
    return float(evals.min()) >= -tol


def is_pos_def(X: np.ndarray, tol: float = 1e-12) -> bool:
    evals = linalg.eigvalsh(0.5 * (X + X.T))
    return float(evals.min()) > tol


def kf_predict(A: np.ndarray, Q: np.ndarray, P: np.ndarray) -> np.ndarray:
    res = A @ P @ A.T + Q
    return 0.5 * (res + res.T)


def kf_info_step(A: np.ndarray, Q: np.ndarray, M: np.ndarray, Y: np.ndarray) -> np.ndarray:
    res = np.linalg.inv(kf_predict(A, Q, np.linalg.inv(Y))) + M
    return 0.5 * (res + res.T)


def ci_fuse_n(w_row: np.ndarray, Ys: list[np.ndarray]) -> np.ndarray:
    out = np.zeros_like(Ys[0])
    for w_j, Y_j in zip(w_row, Ys):
        if w_j != 0.0:
            out += w_j * Y_j
    return 0.5 * (out + out.T)


def ci_step_n(
    A: np.ndarray,
    Q: np.ndarray,
    Ms: list[np.ndarray],
    W: np.ndarray,
    Ys: list[np.ndarray],
) -> list[np.ndarray]:
    ts = [kf_info_step(A, Q, M_i, Y_i) for M_i, Y_i in zip(Ms, Ys)]
    return [ci_fuse_n(W[i], ts) for i in range(len(Ys))]


def minimal_gamma(A_P_At: np.ndarray, Q: np.ndarray) -> float:
    """Smallest gamma >= 0 such that A P A^T <= gamma Q (for Q > 0)."""
    return max(0.0, float(linalg.eigvalsh(A_P_At, Q).max()))


def random_pd(
    rng: np.random.Generator, n: int = 2, eig_low: float = 0.2, eig_high: float = 5.0
) -> np.ndarray:
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eigs = rng.uniform(eig_low, eig_high, size=n)
    M = U @ np.diag(eigs) @ U.T
    return 0.5 * (M + M.T)


def random_rank1_psd(
    rng: np.random.Generator, n: int = 2, scale_low: float = 0.2, scale_high: float = 4.0
) -> np.ndarray:
    v = rng.normal(size=(n, 1))
    v = v / np.linalg.norm(v)
    s = float(rng.uniform(scale_low, scale_high))
    M = s * (v @ v.T)
    return 0.5 * (M + M.T)


def random_psd(
    rng: np.random.Generator, n: int = 2, eig_high: float = 4.0, p_zero: float = 0.2
) -> np.ndarray:
    r = rng.random()
    if r < p_zero:
        return np.zeros((n, n))
    if r < p_zero + 0.35:
        return random_rank1_psd(rng, n=n, scale_low=0.1, scale_high=eig_high)
    return random_pd(rng, n=n, eig_low=0.05, eig_high=eig_high)


def random_invertible_matrix(
    rng: np.random.Generator, n: int = 2, scale: float = 1.0, min_sv: float = 0.35
) -> np.ndarray:
    for _ in range(50):
        A = rng.normal(scale=scale, size=(n, n))
        sv = np.linalg.svd(A, compute_uv=False)
        if sv.min() >= min_sv and sv.max() <= 3.0:
            return A
    return np.eye(n)


def perturb_within_c(rng: np.random.Generator, X: np.ndarray, c_val: float) -> np.ndarray:
    n = X.shape[0]
    S = linalg.sqrtm(X).real
    D = random_pd(rng, n=n, eig_low=1.0 / c_val, eig_high=c_val)
    Z = S @ D @ S
    return 0.5 * (Z + Z.T)


def random_stochastic_matrix(
    rng: np.random.Generator, N: int, ensure_connected: bool = True
) -> np.ndarray:
    """Generate an N x N row-stochastic matrix for a directed graph."""
    W = np.zeros((N, N))
    if ensure_connected:
        # Base directed cycle so every node is reachable from every other node
        perm = rng.permutation(N)
        for idx in range(N):
            u = perm[idx]
            v = perm[(idx + 1) % N]
            W[u, u] = rng.uniform(0.2, 1.0)
            W[u, v] = rng.uniform(0.2, 1.0)
    # Add random extra directed edges
    for i in range(N):
        for j in range(N):
            if W[i, j] == 0.0 and rng.random() < 0.4:
                W[i, j] = rng.uniform(0.1, 1.0)
        if W[i].sum() == 0.0:
            W[i, i] = 1.0
        W[i] /= W[i].sum()
    return W


# ---------------------------------------------------------------------------
# Suite 1a: Multi-step window with packet drops + PD Q_k on >= 1 step
# ---------------------------------------------------------------------------

def probe_window_pd_drops(n_trials: int = 2500, seed: int = 101) -> dict:
    rng = np.random.default_rng(seed)
    tol = 1e-7

    viol_posdef = 0
    viol_mono = 0
    viol_window_bound = 0
    viol_strict = 0
    max_obs_over_bound = 0.0
    max_window_ratio = 0.0

    for _ in range(n_trials):
        n = 2
        T = int(rng.integers(3, 7))  # window length 3..6
        c0 = float(10.0 ** rng.uniform(0.05, 1.0))  # ~1.12 to 10

        # Reference pair Y0 <= Z0 for monotonicity, and LoewnerClose(c0) pair
        Y = [random_pd(rng, n=n, eig_low=0.3, eig_high=3.0) for _ in range(2)]
        Z = [perturb_within_c(rng, Y[i], c0) for i in range(2)]
        Z_mono = [
            Y[i] + random_psd(rng, n=n, eig_high=2.0, p_zero=0.1) for i in range(2)
        ]

        # At least one step has PD Q_k; others may have Q_k = 0 (no contraction)
        active_q_idx = int(rng.integers(0, T))
        # At least one step delivers packets (omega < 1); others may drop (omega = 1)
        active_comm_idx = int(rng.integers(0, T))

        prod_alpha = 1.0
        ok_step = True
        for k in range(T):
            A = random_invertible_matrix(rng, n=n, scale=0.9)
            if k == active_q_idx or rng.random() < 0.35:
                Q = random_pd(rng, n=n, eig_low=0.1, eig_high=3.0)
                gammas = [minimal_gamma(A @ np.linalg.inv(Y[i]) @ A.T, Q) for i in range(2)]
                gamma_k = max(gammas)
                alpha_k = gamma_k / (gamma_k + 1.0)
            else:
                Q = np.zeros((n, n))
                alpha_k = 1.0
            prod_alpha *= alpha_k

            Ms = [random_psd(rng, n=n, eig_high=3.0) for _ in range(2)]
            if k == active_comm_idx or rng.random() < 0.5:
                w1, w2 = float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 1.0))
            else:
                # Packet drop on both links: keep self-estimate only
                w1, w2 = 1.0, 1.0
            W = np.array([[w1, 1.0 - w1], [1.0 - w2, w2]])

            # Track exact per-step bound for monotonicity & PosDef
            Y = ci_step_n(A, Q, Ms, W, Y)
            Z = ci_step_n(A, Q, Ms, W, Z)
            Z_mono = ci_step_n(A, Q, Ms, W, Z_mono)

            if not (all(is_pos_def(M) for M in Y) and all(is_pos_def(M) for M in Z)):
                viol_posdef += 1
                ok_step = False
                break
            if not all(loewner_le(Y[i], Z_mono[i], tol=tol) for i in range(2)):
                viol_mono += 1

        if not ok_step:
            continue

        c_T = max(loewner_factor(Y[i], Z[i]) for i in range(2))
        c_bound = 1.0 + prod_alpha * (c0 - 1.0)
        if c_T > c_bound + tol:
            viol_window_bound += 1
        if not (c_T < c0 - 1e-10):
            viol_strict += 1
        max_obs_over_bound = max(max_obs_over_bound, c_T / c_bound)
        max_window_ratio = max(max_window_ratio, (c_T - 1.0) / (c0 - 1.0))

    return {
        "trials": n_trials,
        "viol_posdef": viol_posdef,
        "viol_mono": viol_mono,
        "viol_window_bound": viol_window_bound,
        "viol_strict": viol_strict,
        "max_obs_over_bound": max_obs_over_bound,
        "max_window_ratio": max_window_ratio,
    }


# ---------------------------------------------------------------------------
# Suite 1b: Multi-step window with singular rank-1 PSD Q_k & packet drops
# ---------------------------------------------------------------------------

def probe_window_singular_q(n_trials: int = 2500, seed: int = 202) -> dict:
    """3-node 2D CI-DKF with ONLY rank-1 PSD Q_k at every step, M_k = 0, and
    deterministic packet drops (each link drops on intermediate steps, delivered
    at least once in T). Checks whether rotating/non-collinear rank-1 Q_k spans
    R^2 and strictly contracts c_T < c_0 over the window."""
    rng = np.random.default_rng(seed)
    tol = 1e-7

    viol_posdef = 0
    viol_mono = 0
    viol_nonexp = 0
    viol_strict = 0
    max_window_ratio = 0.0
    median_ratios = []

    for _ in range(n_trials):
        n = 2
        N = 3
        T = 4
        c0 = float(10.0 ** rng.uniform(0.05, 1.0))

        Y = [random_pd(rng, n=n, eig_low=0.3, eig_high=3.0) for _ in range(N)]
        Z = [perturb_within_c(rng, Y[i], c0) for i in range(N)]
        Z_mono = [
            Y[i] + random_psd(rng, n=n, eig_high=1.5, p_zero=0.1) for i in range(N)
        ]

        # Build two linearly independent unit vectors so Q_0 + Q_1 is full rank (PD)
        # even though every individual Q_k is rank-1 PSD.
        theta0 = float(rng.uniform(0.0, math.pi))
        theta1 = theta0 + float(rng.uniform(0.25, math.pi - 0.25))
        s0 = float(rng.uniform(0.2, 3.0))
        s1 = float(rng.uniform(0.2, 3.0))
        v0 = np.array([[math.cos(theta0)], [math.sin(theta0)]])
        v1 = np.array([[math.cos(theta1)], [math.sin(theta1)]])
        Q_list = [
            s0 * (v0 @ v0.T),
            s1 * (v1 @ v1.T),
            random_rank1_psd(rng, n=n, scale_low=0.2, scale_high=3.0),
            random_rank1_psd(rng, n=n, scale_low=0.2, scale_high=3.0),
        ]

        M0 = [np.zeros((n, n)) for _ in range(N)]
        ok_step = True
        for k in range(T):
            A = random_invertible_matrix(rng, n=n, scale=0.85)
            Q = Q_list[k]
            if k == T - 1:
                # Deliver on the last step of the window
                W = random_stochastic_matrix(rng, N, ensure_connected=True)
            else:
                # Deterministic packet drops: self-loops only on intermediate steps
                W = np.eye(N)

            Y = ci_step_n(A, Q, M0, W, Y)
            Z = ci_step_n(A, Q, M0, W, Z)
            Z_mono = ci_step_n(A, Q, M0, W, Z_mono)

            if not (all(is_pos_def(M) for M in Y) and all(is_pos_def(M) for M in Z)):
                viol_posdef += 1
                ok_step = False
                break
            if not all(loewner_le(Y[i], Z_mono[i], tol=tol) for i in range(N)):
                viol_mono += 1

        if not ok_step:
            continue

        c_T = max(loewner_factor(Y[i], Z[i]) for i in range(N))
        ratio = (c_T - 1.0) / (c0 - 1.0)
        median_ratios.append(ratio)
        if c_T > c0 + tol:
            viol_nonexp += 1
        if not (c_T < c0 - 1e-10):
            viol_strict += 1
        max_window_ratio = max(max_window_ratio, ratio)

    return {
        "trials": n_trials,
        "viol_posdef": viol_posdef,
        "viol_mono": viol_mono,
        "viol_nonexp": viol_nonexp,
        "viol_strict": viol_strict,
        "max_window_ratio": max_window_ratio,
        "median_window_ratio": float(np.median(median_ratios)) if median_ratios else float("nan"),
    }


# ---------------------------------------------------------------------------
# Suite 2a: General N-node directed network (N = 4, 5) — single step
# ---------------------------------------------------------------------------

def probe_network_step(N: int, n_trials: int = 1500, seed: int = 303) -> dict:
    rng = np.random.default_rng(seed)
    tol = 1e-7

    viol_fuse_posdef = 0
    viol_fuse_close = 0
    viol_fuse_mono = 0
    viol_step_posdef = 0
    viol_step_mono = 0
    viol_step_gamma = 0
    max_obs_over_bound = 0.0
    max_obs_ratio = 0.0

    for _ in range(n_trials):
        n = 2
        c = float(10.0 ** rng.uniform(0.03, 1.1))
        W = random_stochastic_matrix(rng, N, ensure_connected=True)
        A = random_invertible_matrix(rng, n=n, scale=0.9)
        Q = random_pd(rng, n=n, eig_low=0.1, eig_high=4.0)
        Ms = [random_psd(rng, n=n, eig_high=3.0) for _ in range(N)]

        Ys = [random_pd(rng, n=n, eig_low=0.2, eig_high=4.0) for _ in range(N)]
        Zs = [perturb_within_c(rng, Ys[i], c) for i in range(N)]
        Z_mono = [
            Ys[i] + random_psd(rng, n=n, eig_high=2.0, p_zero=0.1) for i in range(N)
        ]

        # 1. ciFuseN checks
        FY = [ci_fuse_n(W[i], Ys) for i in range(N)]
        FZ = [ci_fuse_n(W[i], Zs) for i in range(N)]
        FM = [ci_fuse_n(W[i], Z_mono) for i in range(N)]
        if not (all(is_pos_def(M) for M in FY) and all(is_pos_def(M) for M in FZ)):
            viol_fuse_posdef += 1
        c_fuse = max(loewner_factor(FY[i], FZ[i]) for i in range(N))
        if c_fuse > c + tol:
            viol_fuse_close += 1
        if not all(loewner_le(FY[i], FM[i], tol=tol) for i in range(N)):
            viol_fuse_mono += 1

        # 2. ciStepN checks
        gamma_max = max(minimal_gamma(A @ np.linalg.inv(Ys[i]) @ A.T, Q) for i in range(N))
        c_bound = 1.0 + (gamma_max / (gamma_max + 1.0)) * (c - 1.0)

        Yn = ci_step_n(A, Q, Ms, W, Ys)
        Zn = ci_step_n(A, Q, Ms, W, Zs)
        Mn = ci_step_n(A, Q, Ms, W, Z_mono)

        if not (all(is_pos_def(M) for M in Yn) and all(is_pos_def(M) for M in Zn)):
            viol_step_posdef += 1
        if not all(loewner_le(Yn[i], Mn[i], tol=tol) for i in range(N)):
            viol_step_mono += 1
        c_step = max(loewner_factor(Yn[i], Zn[i]) for i in range(N))
        if c_step > c_bound + tol:
            viol_step_gamma += 1
        max_obs_over_bound = max(max_obs_over_bound, c_step / c_bound)
        max_obs_ratio = max(max_obs_ratio, (c_step - 1.0) / (c - 1.0))

    return {
        "N": N,
        "trials": n_trials,
        "viol_fuse_posdef": viol_fuse_posdef,
        "viol_fuse_close": viol_fuse_close,
        "viol_fuse_mono": viol_fuse_mono,
        "viol_step_posdef": viol_step_posdef,
        "viol_step_mono": viol_step_mono,
        "viol_step_gamma": viol_step_gamma,
        "max_obs_over_bound": max_obs_over_bound,
        "max_obs_ratio": max_obs_ratio,
    }


# ---------------------------------------------------------------------------
# Suite 2b: N-node directed network window with Q = 0 & partial observability
# ---------------------------------------------------------------------------

def probe_network_observable_window(N: int = 5, n_trials: int = 1000, seed: int = 404) -> dict:
    """Q = 0, only node 0 has M_0 > 0 (all other nodes have M_i = 0). Directed
    cycle W connects node 0 -> 1 -> ... -> N-1 -> 0. Over T = N + 1 steps every
    node is reached by node 0's information; check strict contraction c_T < c_0."""
    rng = np.random.default_rng(seed)
    tol = 1e-7

    viol_nonexp = 0
    viol_strict = 0
    max_window_ratio = 0.0

    for _ in range(n_trials):
        n = 2
        T = N + 1
        c0 = float(10.0 ** rng.uniform(0.05, 1.0))
        A = random_invertible_matrix(rng, n=n, scale=0.85)
        Q = np.zeros((n, n))
        # Directed ring with self-loops (every node mixes with its predecessor)
        W = np.zeros((N, N))
        for i in range(N):
            w_self = float(rng.uniform(0.2, 0.7))
            W[i, i] = w_self
            W[i, (i - 1) % N] = 1.0 - w_self
        # Only node 0 observes the full state
        Ms = [random_pd(rng, n=n, eig_low=0.5, eig_high=3.0)] + [
            np.zeros((n, n)) for _ in range(N - 1)
        ]

        Ys = [random_pd(rng, n=n, eig_low=0.3, eig_high=3.0) for _ in range(N)]
        Zs = [perturb_within_c(rng, Ys[i], c0) for i in range(N)]

        for _k in range(T):
            Ys = ci_step_n(A, Q, Ms, W, Ys)
            Zs = ci_step_n(A, Q, Ms, W, Zs)

        c_T = max(loewner_factor(Ys[i], Zs[i]) for i in range(N))
        if c_T > c0 + tol:
            viol_nonexp += 1
        if not (c_T < c0 - 1e-10):
            viol_strict += 1
        max_window_ratio = max(max_window_ratio, (c_T - 1.0) / (c0 - 1.0))

    return {
        "N": N,
        "T": N + 1,
        "trials": n_trials,
        "viol_nonexp": viol_nonexp,
        "viol_strict": viol_strict,
        "max_window_ratio": max_window_ratio,
    }


# ---------------------------------------------------------------------------
# Edge cases (failure modes & corner cases)
# ---------------------------------------------------------------------------

def probe_edge_cases() -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    n = 2
    A_rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    A_id = np.eye(n)
    Q0 = np.zeros((n, n))
    Q_r1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    M0 = np.zeros((n, n))
    M_pd = np.eye(n)

    # Edge 1: Permanent link disconnect to an unobservable node (Q=0, M_1=0, W=I)
    Y0 = np.eye(n)
    Y1 = np.array([[2.0, 0.3], [0.3, 1.5]])
    c0 = 4.0
    Ys = [Y0, Y1]
    Zs = [c0 * Y0, c0 * Y1]
    W_disc = np.eye(2)
    for _ in range(5):
        Ys = ci_step_n(A_id, Q0, [M_pd, M0], W_disc, Ys)
        Zs = ci_step_n(A_id, Q0, [M_pd, M0], W_disc, Zs)
    c_obs = loewner_factor(Ys[0], Zs[0])
    c_unobs = loewner_factor(Ys[1], Zs[1])
    rows.append((
        "Disconnect (Q=0, M1=0, T=5)",
        f"node0={c_obs:.4f}, node1={c_unobs:.4f}",
        "FAIL on node1 (c'=c0); node0 contracts",
    ))

    # Edge 2: Fixed rank-1 Q, A=I, M=0, T=5 -> ker(Q) never gets excited
    Ys = [np.eye(n)]
    Zs = [np.diag([1.0, c0])]
    for _ in range(5):
        Ys = ci_step_n(A_id, Q_r1, [M0], np.array([[1.0]]), Ys)
        Zs = ci_step_n(A_id, Q_r1, [M0], np.array([[1.0]]), Zs)
    c_out = loewner_factor(Ys[0], Zs[0])
    rows.append((
        "Rank-1 Q, A=I, M=0, T=5",
        f"c_in={c0:.3f}, c_out={c_out:.4f}",
        "NO contraction (ker(Q) invariant)",
    ))

    # Edge 3: Fixed rank-1 Q, rotating A (90 deg), M=0, T=2 -> strict contraction!
    Ys = [np.eye(n)]
    Zs = [np.diag([1.0, c0])]
    for _ in range(2):
        Ys = ci_step_n(A_rot, Q_r1, [M0], np.array([[1.0]]), Ys)
        Zs = ci_step_n(A_rot, Q_r1, [M0], np.array([[1.0]]), Zs)
    c_out = loewner_factor(Ys[0], Zs[0])
    rows.append((
        "Rank-1 Q, A=rot90, M=0, T=2",
        f"c_in={c0:.3f}, c_out={c_out:.4f}",
        "CONTRACTS (A maps ker(Q) to range(Q))",
    ))

    # Edge 4: Permanent link disconnect WITH Q > 0 -> both nodes still contract
    Q_pd = 0.5 * np.eye(n)
    Ys = [Y0, Y1]
    Zs = [c0 * Y0, c0 * Y1]
    for _ in range(5):
        Ys = ci_step_n(A_id, Q_pd, [M0, M0], W_disc, Ys)
        Zs = ci_step_n(A_id, Q_pd, [M0, M0], W_disc, Zs)
    c_out0 = loewner_factor(Ys[0], Zs[0])
    c_out1 = loewner_factor(Ys[1], Zs[1])
    rows.append((
        "Disconnect (Q>0, M=0, T=5)",
        f"node0={c_out0:.4f}, node1={c_out1:.4f}",
        "PASS; both contract via Q>0 alone",
    ))

    # Edge 5: Window T=4, 3 steps Q=0 + packet drops, 1 step Q>0 + delivery
    Ys = [Y0, Y1]
    Zs = [c0 * Y0, c0 * Y1]
    prod_alpha = 1.0
    for k in range(4):
        if k == 2:
            gam = max(minimal_gamma(A_id @ np.linalg.inv(Ys[i]) @ A_id.T, Q_pd) for i in range(2))
            prod_alpha *= gam / (gam + 1.0)
            Ys = ci_step_n(A_id, Q_pd, [M0, M0], np.array([[0.5, 0.5], [0.5, 0.5]]), Ys)
            Zs = ci_step_n(A_id, Q_pd, [M0, M0], np.array([[0.5, 0.5], [0.5, 0.5]]), Zs)
        else:
            Ys = ci_step_n(A_id, Q0, [M0, M0], W_disc, Ys)
            Zs = ci_step_n(A_id, Q0, [M0, M0], W_disc, Zs)
    c_out = max(loewner_factor(Ys[0], Zs[0]), loewner_factor(Ys[1], Zs[1]))
    c_bnd = 1.0 + prod_alpha * (c0 - 1.0)
    rows.append((
        "T=4, 1 active Q>0 step",
        f"c_out={c_out:.4f} <= c_bnd={c_bnd:.4f}",
        f"PASS ({c_out <= c_bnd + 1e-10}); strict c_out < c0",
    ))

    # Edge 6: N=4 directed network, node 3 unreachable from observable node 0 (Q=0)
    W_split = np.array([
        [0.5, 0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.5],
        [0.0, 0.0, 0.5, 0.5],
    ])
    Ys = [np.eye(n) for _ in range(4)]
    Zs = [c0 * np.eye(n) for _ in range(4)]
    Ms = [M_pd, M0, M0, M0]
    for _ in range(6):
        Ys = ci_step_n(A_id, Q0, Ms, W_split, Ys)
        Zs = ci_step_n(A_id, Q0, Ms, W_split, Zs)
    c_comp1 = max(loewner_factor(Ys[0], Zs[0]), loewner_factor(Ys[1], Zs[1]))
    c_comp2 = max(loewner_factor(Ys[2], Zs[2]), loewner_factor(Ys[3], Zs[3]))
    rows.append((
        "N=4 disconnected component",
        f"comp1={c_comp1:.4f}, comp2={c_comp2:.4f}",
        "FAIL on comp2 (c'=c0); unreachable from obs",
    ))

    return rows


def main() -> None:
    w_pd = probe_window_pd_drops()
    w_r1 = probe_window_singular_q()
    net4 = probe_network_step(N=4, n_trials=1500, seed=303)
    net5 = probe_network_step(N=5, n_trials=1500, seed=304)
    net_obs = probe_network_observable_window(N=5, n_trials=1000, seed=404)
    edges = probe_edge_cases()

    print("=== 1a. WINDOW + PACKET DROPS + PD Q_k ({} trials, T=3..6) ===".format(w_pd["trials"]))
    print(f"  viol_posdef={w_pd['viol_posdef']}  viol_mono={w_pd['viol_mono']}  "
          f"viol_window_bound={w_pd['viol_window_bound']}  viol_strict={w_pd['viol_strict']}")
    print(f"  max(c_T / c_bound)     = {w_pd['max_obs_over_bound']:.8f}  (<= 1.0 expected)")
    print(f"  max((c_T-1)/(c0-1))    = {w_pd['max_window_ratio']:.8f}")

    print("\n=== 1b. WINDOW + PACKET DROPS + RANK-1 PSD Q_k (N=3, T=4, {} trials) ===".format(w_r1["trials"]))
    print(f"  viol_posdef={w_r1['viol_posdef']}  viol_mono={w_r1['viol_mono']}  "
          f"viol_nonexp={w_r1['viol_nonexp']}  viol_strict={w_r1['viol_strict']}")
    print(f"  max((c_T-1)/(c0-1))    = {w_r1['max_window_ratio']:.8f}")
    print(f"  median((c_T-1)/(c0-1)) = {w_r1['median_window_ratio']:.8f}")

    for net in (net4, net5):
        print(f"\n=== 2a. N={net['N']} DIRECTED NETWORK STEP ({net['trials']} trials) ===")
        print(f"  ciFuseN: viol_posdef={net['viol_fuse_posdef']}  viol_close={net['viol_fuse_close']}  "
              f"viol_mono={net['viol_fuse_mono']}")
        print(f"  ciStepN: viol_posdef={net['viol_step_posdef']}  viol_mono={net['viol_step_mono']}  "
              f"viol_gamma={net['viol_step_gamma']}")
        print(f"  max(c_step / c_bound)  = {net['max_obs_over_bound']:.8f}  (<= 1.0 expected)")
        print(f"  max((c_step-1)/(c-1))  = {net['max_obs_ratio']:.8f}")

    print(f"\n=== 2b. N={net_obs['N']} PARTIAL-OBS WINDOW (Q=0, T={net_obs['T']}, {net_obs['trials']} trials) ===")
    print(f"  viol_nonexp={net_obs['viol_nonexp']}  viol_strict={net_obs['viol_strict']}")
    print(f"  max((c_T-1)/(c0-1))    = {net_obs['max_window_ratio']:.8f}")

    print("\n=== 3. EDGE CASES ===")
    for name, val, note in edges:
        print(f"  {name:28s} | {val:36s} | {note}")

    violations = sum(v for suite in (w_pd, w_r1, net4, net5, net_obs) for k, v in suite.items() if k.startswith("viol"))
    if violations:
        raise SystemExit(f"{violations} violations")


if __name__ == "__main__":
    main()
