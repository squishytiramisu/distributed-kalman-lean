import Matek.Network
import Matek.Window

namespace Matek

open scoped Matrix MatrixOrder

/-- Non-expansiveness of a single-step `N`-node CI-DKF update in the Loewner sandwich
    (including arbitrary directed graphs and packet-dropped links). -/
theorem ciStepN_nonexpansive {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A Q : Matrix n n ℝ) (M : N → Matrix n n ℝ) (W : N → N → ℝ)
    {c : ℝ} {Y Z : N → Matrix n n ℝ}
    (hW : ∀ i, IsStochasticRow (W i))
    (hY : ∀ j, (Y j).PosDef)
    (hQ : Q.PosSemidef)
    (hM : ∀ j, (M j).PosSemidef)
    (hP : ∀ j, (kfPredict A Q (Y j)⁻¹).PosDef)
    (hc : 1 ≤ c)
    (hYZ : ∀ j, LoewnerClose c (Y j) (Z j)) :
    ∀ i, LoewnerClose c (ciStepN A Q M W Y i) (ciStepN A Q M W Z i) := by
  have hc_pos : 0 < c := lt_of_lt_of_le zero_lt_one hc
  intro i
  refine loewnerClose_ciFuseN (hW i) (fun j => ?_)
  unfold kfInfoStep
  exact loewnerClose_add_psd (hM j) hc
    (loewnerClose_inv (hP j) hc_pos
      (loewnerClose_kfPredict_nonexpansive A Q hQ hc (loewnerClose_inv (hY j) hc_pos (hYZ j))))

/-- Time-varying `N`-node CI-DKF step at step index `k`.
    Intermittent directed communication graphs and packet drops are encoded directly in
    the row-stochastic weight matrix `W k` (e.g., setting `W k i j = 0` for a dropped link
    `j → i`, and keeping `W k i i` holding the retained weight so row `i` sums to `1`). -/
noncomputable def ciStepNTV {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A Q : ℕ → Matrix n n ℝ) (M : ℕ → N → Matrix n n ℝ) (W : ℕ → N → N → ℝ)
    (k : ℕ) (Y : N → Matrix n n ℝ) : N → Matrix n n ℝ :=
  ciStepN (A k) (Q k) (M k) (W k) Y

/-- Iterating `ciStepNTV` for `T` steps starting at step `0`. -/
noncomputable def ciIterNTV {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A Q : ℕ → Matrix n n ℝ) (M : ℕ → N → Matrix n n ℝ) (W : ℕ → N → N → ℝ) :
    ℕ → (N → Matrix n n ℝ) → (N → Matrix n n ℝ)
  | 0, Y => Y
  | T + 1, Y => ciStepNTV A Q M W T (ciIterNTV A Q M W T Y)

/-- `PosDef` is preserved at every node across an arbitrary `T`-step time-varying `N`-node
    CI-DKF window, including arbitrary directed graphs and packet-dropped links. -/
theorem ciIterNTV_posDef {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A Q : ℕ → Matrix n n ℝ) (M : ℕ → N → Matrix n n ℝ) (W : ℕ → N → N → ℝ)
    {Y : N → Matrix n n ℝ} (T : ℕ)
    (hY0 : ∀ i, (Y i).PosDef)
    (hW : ∀ k < T, ∀ i, IsStochasticRow (W k i))
    (hM : ∀ k < T, ∀ j, (M k j).PosSemidef)
    (hP : ∀ k < T, ∀ j, (kfPredict (A k) (Q k) (ciIterNTV A Q M W k Y j)⁻¹).PosDef) :
    ∀ i, (ciIterNTV A Q M W T Y i).PosDef := by
  induction T with
  | zero => exact hY0
  | succ T _ =>
    have hT : T < T + 1 := Nat.lt_succ_self T
    exact ciStepN_posDef (A T) (Q T) (M T) (W T) (hW T hT) (hM T hT) (hP T hT)

/-- Loewner monotonicity holds at every node across an arbitrary `T`-step time-varying
    `N`-node CI-DKF window, including intermittent directed graphs and packet drops. -/
theorem ciIterNTV_mono {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A Q : ℕ → Matrix n n ℝ) (M : ℕ → N → Matrix n n ℝ) (W : ℕ → N → N → ℝ)
    {Y Z : N → Matrix n n ℝ} (T : ℕ)
    (hY0 : ∀ i, (Y i).PosDef)
    (hW : ∀ k < T, ∀ i, IsStochasticRow (W k i))
    (hM : ∀ k < T, ∀ j, (M k j).PosSemidef)
    (hPY : ∀ k < T, ∀ j, (kfPredict (A k) (Q k) (ciIterNTV A Q M W k Y j)⁻¹).PosDef)
    (hPZ : ∀ k < T, ∀ j, (kfPredict (A k) (Q k) (ciIterNTV A Q M W k Z j)⁻¹).PosDef)
    (h0 : ∀ i, LoewnerLE (Y i) (Z i)) :
    ∀ i, LoewnerLE (ciIterNTV A Q M W T Y i) (ciIterNTV A Q M W T Z i) := by
  induction T with
  | zero => exact h0
  | succ T ih =>
    have hlt : ∀ k < T, k < T + 1 := fun k hk => Nat.lt_succ_of_lt hk
    have hT : T < T + 1 := Nat.lt_succ_self T
    have hY_T := ciIterNTV_posDef A Q M W T hY0
      (fun k hk => hW k (hlt k hk))
      (fun k hk => hM k (hlt k hk))
      (fun k hk => hPY k (hlt k hk))
    have hmono_T := ih
      (fun k hk => hW k (hlt k hk))
      (fun k hk => hM k (hlt k hk))
      (fun k hk => hPY k (hlt k hk))
      (fun k hk => hPZ k (hlt k hk))
    exact ciStepN_mono (A T) (Q T) (M T) (W T)
      (fun i j => (hW T hT i).1 j)
      hY_T (hPZ T hT) hmono_T

/-- General multi-step contraction for arbitrary finite `N`-node time-varying CI-DKF
    windows (covering intermittent directed communication graphs and packet drops):
    each step `k < T` is either a bounded-noise step with rate `α k = γ k / (γ k + 1)`
    or a merely non-expansive step with `α k = 1`. Every node contracts by
    `windowFactor α T c = 1 + (∏ k ∈ range T, α k) * (c - 1)`. -/
theorem ciIterNTV_contract_mixed {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A Q : ℕ → Matrix n n ℝ) (M : ℕ → N → Matrix n n ℝ) (W : ℕ → N → N → ℝ)
    (α : ℕ → ℝ) {c : ℝ} {Y Z : N → Matrix n n ℝ} (T : ℕ)
    (hW : ∀ k < T, ∀ i, IsStochasticRow (W k i))
    (hQ : ∀ k < T, (Q k).PosSemidef)
    (hM : ∀ k < T, ∀ j, (M k j).PosSemidef)
    (hY0 : ∀ i, (Y i).PosDef)
    (hP : ∀ k < T, ∀ j, (kfPredict (A k) (Q k) (ciIterNTV A Q M W k Y j)⁻¹).PosDef)
    (hstep : ∀ k < T,
      (∃ γ ≥ 0, α k = γ / (γ + 1) ∧
        ∀ j, LoewnerLE (A k * (ciIterNTV A Q M W k Y j)⁻¹ * (A k)ᵀ) (γ • Q k)) ∨
      α k = 1)
    (hc : 1 ≤ c)
    (h0 : ∀ i, LoewnerClose c (Y i) (Z i)) :
    ∀ i, LoewnerClose (windowFactor α T c)
      (ciIterNTV A Q M W T Y i) (ciIterNTV A Q M W T Z i) := by
  induction T with
  | zero =>
    simpa [windowFactor_zero, ciIterNTV] using h0
  | succ T ih =>
    have hlt : ∀ k < T, k < T + 1 := fun k hk => Nat.lt_succ_of_lt hk
    have hT : T < T + 1 := Nat.lt_succ_self T
    have hα_nn : ∀ k < T, 0 ≤ α k := by
      intro k hk
      rcases hstep k (hlt k hk) with ⟨γ, hγ, hαeq, _⟩ | hαeq
      · rw [hαeq]; exact div_nonneg hγ (by linarith)
      · rw [hαeq]; exact zero_le_one
    have hY_T := ciIterNTV_posDef A Q M W T hY0
      (fun k hk => hW k (hlt k hk))
      (fun k hk => hM k (hlt k hk))
      (fun k hk => hP k (hlt k hk))
    have hcT : 1 ≤ windowFactor α T c := one_le_windowFactor hα_nn hc
    have hclose_T := ih
      (fun k hk => hW k (hlt k hk))
      (fun k hk => hQ k (hlt k hk))
      (fun k hk => hM k (hlt k hk))
      (fun k hk => hP k (hlt k hk))
      (fun k hk => hstep k (hlt k hk))
    rw [windowFactor_succ]
    rcases hstep T hT with ⟨γ, hγ, hαeq, hb⟩ | hαeq
    · rw [hαeq]
      exact ciStepN_strict_contract (A T) (Q T) (M T) (W T)
        (hW T hT) hY_T (hQ T hT) (hM T hT) (hP T hT) hcT hγ hclose_T hb
    · rw [hαeq]
      have heq : 1 + 1 * (windowFactor α T c - 1) = windowFactor α T c := by ring
      rw [heq]
      exact ciStepN_nonexpansive (A T) (Q T) (M T) (W T)
        (hW T hT) hY_T (hQ T hT) (hM T hT) (hP T hT) hcT hclose_T

/-- Strict window contraction corollary for arbitrary finite `N`-node time-varying CI-DKF:
    if a `T`-step window contains **even one** active bounded-noise step
    (`∃ k < T, α k < 1`), then there is a factor `1 ≤ c_T < c` contracting every node
    whenever `1 < c`. -/
theorem ciIterNTV_contract_strict_exists {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A Q : ℕ → Matrix n n ℝ) (M : ℕ → N → Matrix n n ℝ) (W : ℕ → N → N → ℝ)
    (α : ℕ → ℝ) {c : ℝ} {Y Z : N → Matrix n n ℝ} (T : ℕ)
    (hW : ∀ k < T, ∀ i, IsStochasticRow (W k i))
    (hQ : ∀ k < T, (Q k).PosSemidef)
    (hM : ∀ k < T, ∀ j, (M k j).PosSemidef)
    (hY0 : ∀ i, (Y i).PosDef)
    (hP : ∀ k < T, ∀ j, (kfPredict (A k) (Q k) (ciIterNTV A Q M W k Y j)⁻¹).PosDef)
    (hstep : ∀ k < T,
      (∃ γ ≥ 0, α k = γ / (γ + 1) ∧
        ∀ j, LoewnerLE (A k * (ciIterNTV A Q M W k Y j)⁻¹ * (A k)ᵀ) (γ • Q k)) ∨
      α k = 1)
    (hactive : ∃ k < T, α k < 1)
    (hc : 1 < c)
    (h0 : ∀ i, LoewnerClose c (Y i) (Z i)) :
    ∃ c_T : ℝ, 1 ≤ c_T ∧ c_T < c ∧
      ∀ i, LoewnerClose c_T (ciIterNTV A Q M W T Y i) (ciIterNTV A Q M W T Z i) := by
  have hα_bounds : ∀ k < T, 0 ≤ α k ∧ α k ≤ 1 := by
    intro k hk
    rcases hstep k hk with ⟨γ, hγ, hαeq, _⟩ | hαeq
    · rw [hαeq]
      have hpos : 0 < γ + 1 := by linarith
      exact ⟨div_nonneg hγ hpos.le, (div_le_one hpos).mpr (by linarith)⟩
    · rw [hαeq]; exact ⟨zero_le_one, le_rfl⟩
  have hclose := ciIterNTV_contract_mixed A Q M W α T
    hW hQ hM hY0 hP hstep hc.le h0
  exact ⟨windowFactor α T c,
    one_le_windowFactor (fun k hk => (hα_bounds k hk).1) hc.le,
    windowFactor_lt hc hα_bounds hactive,
    hclose⟩

end Matek
