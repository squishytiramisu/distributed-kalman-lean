import Matek.Contraction

namespace Matek

open scoped Matrix MatrixOrder

/-- `N`-node Covariance Intersection fusion in information form:
    `∑ j, ω j • Y j`. -/
def ciFuseN {N n : Type*} [Fintype N] (ω : N → ℝ) (Y : N → Matrix n n ℝ) : Matrix n n ℝ :=
  ∑ j : N, ω j • Y j

/-- A weight vector `ω : N → ℝ` is a stochastic row if all entries are nonnegative
    and they sum to `1`. -/
def IsStochasticRow {N : Type*} [Fintype N] (ω : N → ℝ) : Prop :=
  (∀ j, 0 ≤ ω j) ∧ ∑ j, ω j = 1

/-- A nonnegative weighted sum of PSD real matrices is PSD. -/
theorem ciFuseN_posSemidef {N n : Type*} [Fintype N] [Fintype n]
    {ω : N → ℝ} {Y : N → Matrix n n ℝ}
    (hω : ∀ j, 0 ≤ ω j) (hY : ∀ j, (Y j).PosSemidef) :
    (ciFuseN ω Y).PosSemidef := by
  unfold ciFuseN
  refine Finset.sum_induction _ (fun M : Matrix n n ℝ => M.PosSemidef) ?_ ?_ ?_
  · intro A B hA hB
    exact hA.add hB
  · exact Matrix.PosSemidef.zero
  · intro j _
    exact (hY j).smul (hω j)

/-- Convex combination (`IsStochasticRow ω`) of positive definite real matrices is
    positive definite. Requires no explicit `Nonempty N` assumption since `∑ j, ω j = 1`
    guarantees some `j₀` with `0 < ω j₀`. -/
theorem ciFuseN_posDef {N n : Type*} [Fintype N] [Fintype n]
    {ω : N → ℝ} {Y : N → Matrix n n ℝ}
    (hω : IsStochasticRow ω) (hY : ∀ j, (Y j).PosDef) :
    (ciFuseN ω Y).PosDef := by
  classical
  have hex : ∃ j₀ : N, 0 < ω j₀ := by
    by_contra h
    push Not at h
    have hzero : ∀ j : N, ω j = 0 := fun j => le_antisymm (h j) (hω.1 j)
    have hsum0 : ∑ j : N, ω j = 0 := Finset.sum_eq_zero (fun j _ => hzero j)
    linarith [hω.2]
  obtain ⟨j₀, hj₀⟩ := hex
  unfold ciFuseN
  rw [← Finset.add_sum_erase Finset.univ (fun j => ω j • Y j) (Finset.mem_univ j₀)]
  refine ((hY j₀).smul hj₀).add_posSemidef ?_
  refine Finset.sum_induction _ (fun M : Matrix n n ℝ => M.PosSemidef) ?_ ?_ ?_
  · intro A B hA hB
    exact hA.add hB
  · exact Matrix.PosSemidef.zero
  · intro j _
    exact (hY j).posSemidef.smul (hω.1 j)

/-- Monotonicity of `N`-node CI fusion in the Loewner order. -/
theorem ciFuseN_mono {N n : Type*} [Fintype N] [Fintype n]
    {ω : N → ℝ} {Y Z : N → Matrix n n ℝ}
    (hω : ∀ j, 0 ≤ ω j) (hYZ : ∀ j, LoewnerLE (Y j) (Z j)) :
    LoewnerLE (ciFuseN ω Y) (ciFuseN ω Z) := by
  unfold LoewnerLE ciFuseN
  have heq : (∑ j : N, ω j • Z j) - (∑ j : N, ω j • Y j) =
      ciFuseN ω (fun j => Z j - Y j) := by
    unfold ciFuseN
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [smul_sub]
  rw [heq]
  exact ciFuseN_posSemidef hω hYZ

/-- `N`-node CI fusion is non-expansive in the Loewner sandwich. -/
theorem loewnerClose_ciFuseN {N n : Type*} [Fintype N] [Fintype n]
    {c : ℝ} {ω : N → ℝ} {X Y : N → Matrix n n ℝ}
    (hω : IsStochasticRow ω) (hXY : ∀ j, LoewnerClose c (X j) (Y j)) :
    LoewnerClose c (ciFuseN ω X) (ciFuseN ω Y) := by
  have smul_ciFuseN : ∀ t : ℝ,
      ciFuseN ω (fun j => t • X j) = t • ciFuseN ω X := by
    intro t
    unfold ciFuseN
    rw [Finset.smul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [smul_comm]
  constructor
  · have h := ciFuseN_mono hω.1 (fun j => (hXY j).1)
    rwa [smul_ciFuseN c⁻¹] at h
  · have h := ciFuseN_mono hω.1 (fun j => (hXY j).2)
    rwa [smul_ciFuseN c] at h

/-- One full tick of `N`-node CI-based distributed Kalman filtering (information form)
    on a directed sensor network with row-stochastic weight matrix `W : N → N → ℝ`. -/
noncomputable def ciStepN {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A Q : Matrix n n ℝ) (M : N → Matrix n n ℝ) (W : N → N → ℝ)
    (Y : N → Matrix n n ℝ) : N → Matrix n n ℝ :=
  fun i => ciFuseN (W i) (fun j => kfInfoStep A Q (M j) (Y j))

/-- `ciStepN` preserves positive definiteness at every node when each row of `W` is
    stochastic, each measurement information `M j` is PSD, and each predicted covariance
    is positive definite. -/
theorem ciStepN_posDef {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A Q : Matrix n n ℝ) (M : N → Matrix n n ℝ) (W : N → N → ℝ)
    {Y : N → Matrix n n ℝ}
    (hW : ∀ i, IsStochasticRow (W i))
    (hM : ∀ j, (M j).PosSemidef)
    (hP : ∀ j, (kfPredict A Q (Y j)⁻¹).PosDef) :
    ∀ i, (ciStepN A Q M W Y i).PosDef :=
  fun i => ciFuseN_posDef (hW i) (fun j => (hP j).inv.add_posSemidef (hM j))

/-- Full single-step Loewner monotonicity of `N`-node CI-DKF. -/
theorem ciStepN_mono {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A Q : Matrix n n ℝ) (M : N → Matrix n n ℝ) (W : N → N → ℝ)
    {Y Z : N → Matrix n n ℝ}
    (hW : ∀ i j, 0 ≤ W i j)
    (hY : ∀ j, (Y j).PosDef)
    (hPZ : ∀ j, (kfPredict A Q (Z j)⁻¹).PosDef)
    (hYZ : ∀ j, LoewnerLE (Y j) (Z j)) :
    ∀ i, LoewnerLE (ciStepN A Q M W Y i) (ciStepN A Q M W Z i) :=
  fun i => ciFuseN_mono (hW i) (fun j => kfInfoStep_mono A Q (M j) (hY j) (hPZ j) (hYZ j))

/-- Full `N`-node CI-DKF strict contraction theorem in the Loewner sandwich:
    composes per-node `loewnerClose_kfInfoStep_strict` with `loewnerClose_ciFuseN`
    for any row-stochastic weight matrix `W`. Whenever `c > 1` and `γ ≥ 0`, the explicit
    factor `1 + (γ / (γ + 1)) * (c - 1)` is strictly less than `c` (`contractionFactor_lt`). -/
theorem ciStepN_strict_contract {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A Q : Matrix n n ℝ) (M : N → Matrix n n ℝ) (W : N → N → ℝ)
    {c γ : ℝ} {Y Z : N → Matrix n n ℝ}
    (hW : ∀ i, IsStochasticRow (W i))
    (hY : ∀ j, (Y j).PosDef)
    (hQ : Q.PosSemidef)
    (hM : ∀ j, (M j).PosSemidef)
    (hP : ∀ j, (kfPredict A Q (Y j)⁻¹).PosDef)
    (hc : 1 ≤ c) (hγ : 0 ≤ γ)
    (hYZ : ∀ j, LoewnerClose c (Y j) (Z j))
    (hb : ∀ j, LoewnerLE (A * (Y j)⁻¹ * Aᵀ) (γ • Q)) :
    ∀ i, LoewnerClose (1 + (γ / (γ + 1)) * (c - 1))
      (ciStepN A Q M W Y i) (ciStepN A Q M W Z i) :=
  fun i =>
    loewnerClose_ciFuseN (hW i)
      (fun j => loewnerClose_kfInfoStep_strict A Q (M j) (hY j) hQ (hM j) (hP j) hc hγ (hYZ j) (hb j))

end Matek
