import Matek.Observability
import Matek.NetworkWindow

namespace Matek

open scoped Matrix MatrixOrder

/-- Exact linearity of the `Q = 0` time-varying `N`-node CI-DKF step: when `A k` is invertible
    and every node's information matrix `Y j` is positive definite, the step factors as a
    congruence on the weighted average of `Y j` plus the weighted average of local information
    matrices `M k j`. -/
theorem ciStepNTV_zero_Q_eq {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A : ℕ → Matrix n n ℝ) (M : ℕ → N → Matrix n n ℝ) (W : ℕ → N → N → ℝ)
    (k : ℕ) (Y : N → Matrix n n ℝ) (i : N)
    (hA : IsUnit (A k).det) (hY : ∀ j, (Y j).PosDef) :
    ciStepNTV A (fun _ => 0) M W k Y i =
      (A k)⁻¹ᵀ * (∑ j : N, W k i j • Y j) * (A k)⁻¹ + ∑ j : N, W k i j • M k j := by
  unfold ciStepNTV ciStepN ciFuseN
  have hrew : ∀ j : N, W k i j • kfInfoStep (A k) 0 (M k j) (Y j) =
      (A k)⁻¹ᵀ * (W k i j • Y j) * (A k)⁻¹ + W k i j • M k j := by
    intro j
    rw [kfInfoStep_zero_Q (A k) (M k j) (Y j) hA (hY j).det_pos.ne'.isUnit]
    simp only [smul_add, Matrix.mul_smul, Matrix.smul_mul]
  calc ∑ j : N, W k i j • kfInfoStep (A k) 0 (M k j) (Y j)
      = ∑ j : N, ((A k)⁻¹ᵀ * (W k i j • Y j) * (A k)⁻¹ + W k i j • M k j) :=
          Finset.sum_congr rfl fun j _ => hrew j
    _ = ∑ j : N, (A k)⁻¹ᵀ * (W k i j • Y j) * (A k)⁻¹ + ∑ j : N, W k i j • M k j :=
          Finset.sum_add_distrib
    _ = (A k)⁻¹ᵀ * (∑ j : N, W k i j • Y j) * (A k)⁻¹ + ∑ j : N, W k i j • M k j := by
          rw [Matrix.mul_sum, Matrix.sum_mul]

/-- Cumulative product of time-varying row-stochastic network weight matrices:
    `weightProd W 0 = I` and `weightProd W (T + 1) = W T * weightProd W T`. -/
def weightProd {N : Type*} [Fintype N] [DecidableEq N]
    (W : ℕ → N → N → ℝ) : ℕ → N → N → ℝ
  | 0, i, j => if i = j then 1 else 0
  | T + 1, i, j => ∑ l : N, W T i l * weightProd W T l j

/-- Cumulative `T`-step distributed observability Gramian at each node `i` for the coupled
    `Q = 0` time-varying `N`-node CI-DKF recursion. -/
noncomputable def distObsGramian {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A : ℕ → Matrix n n ℝ) (M : ℕ → N → Matrix n n ℝ) (W : ℕ → N → N → ℝ) :
    ℕ → N → Matrix n n ℝ
  | 0, _ => 0
  | T + 1, i =>
      (A T)⁻¹ᵀ * (∑ l : N, W T i l • distObsGramian A M W T l) * (A T)⁻¹ +
        ∑ l : N, W T i l • M T l

/-- Every row of `weightProd W T` is stochastic whenever each `W k` (`k < T`) is
    row-stochastic. -/
theorem weightProd_isStochasticRow {N : Type*} [Fintype N] [DecidableEq N]
    (W : ℕ → N → N → ℝ) :
    ∀ T : ℕ, (∀ k < T, ∀ i, IsStochasticRow (W k i)) →
      ∀ i, IsStochasticRow (weightProd W T i)
  | 0, _, i => by
    constructor
    · intro j
      unfold weightProd
      split_ifs <;> norm_num
    · unfold weightProd
      simp
  | T + 1, hW, i => by
    have hprev := weightProd_isStochasticRow W T (fun k hk => hW k (Nat.lt_succ_of_lt hk))
    have hWT := hW T (Nat.lt_succ_self T) i
    constructor
    · intro j
      unfold weightProd
      exact Finset.sum_nonneg fun l _ => mul_nonneg (hWT.1 l) ((hprev l).1 j)
    · unfold weightProd
      rw [Finset.sum_comm]
      calc ∑ l : N, ∑ j : N, W T i l * weightProd W T l j
          = ∑ l : N, W T i l * ∑ j : N, weightProd W T l j :=
              Finset.sum_congr rfl fun l _ => (Finset.mul_sum _ _ _).symm
        _ = ∑ l : N, W T i l * 1 :=
              Finset.sum_congr rfl fun l _ => by rw [(hprev l).2]
        _ = 1 := by simp [hWT.2]

/-- Every node's cumulative distributed observability Gramian `distObsGramian A M W T i`
    is PSD whenever all weights `W k i j` and measurement information matrices `M k i`
    (`k < T`) are nonnegative / PSD. -/
theorem distObsGramian_posSemidef {N n : Type*} [Fintype N] [Fintype n] [DecidableEq n]
    (A : ℕ → Matrix n n ℝ) (M : ℕ → N → Matrix n n ℝ) (W : ℕ → N → N → ℝ) :
    ∀ T : ℕ, (∀ k < T, ∀ i j, 0 ≤ W k i j) →
      (∀ k < T, ∀ i, (M k i).PosSemidef) →
      ∀ i, (distObsGramian A M W T i).PosSemidef
  | 0, _, _, _ => Matrix.PosSemidef.zero
  | T + 1, hW, hM, i => by
    unfold distObsGramian
    have hprev := distObsGramian_posSemidef A M W T
      (fun k hk => hW k (Nat.lt_succ_of_lt hk))
      (fun k hk => hM k (Nat.lt_succ_of_lt hk))
    have hWT := hW T (Nat.lt_succ_self T) i
    have hMT := hM T (Nat.lt_succ_self T)
    have hsumG : (∑ l : N, W T i l • distObsGramian A M W T l).PosSemidef :=
      ciFuseN_posSemidef hWT hprev
    have hconj : ((A T)⁻¹ᵀ * (∑ l : N, W T i l • distObsGramian A M W T l) * (A T)⁻¹).PosSemidef := by
      have h := hsumG.mul_mul_conjTranspose_same (A T)⁻¹ᵀ
      simpa [Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.transpose_transpose] using h
    exact hconj.add (ciFuseN_posSemidef hWT hMT)

private theorem phiInv_isUnit_det' {n : Type*} [Fintype n] [DecidableEq n]
    (A : ℕ → Matrix n n ℝ) :
    ∀ T : ℕ, (∀ k < T, IsUnit (A k).det) → IsUnit (phiInv A T).det
  | 0, _ => by simp [phiInv]
  | T + 1, hA => by
    unfold phiInv
    rw [Matrix.det_mul, Matrix.det_transpose]
    have hprev := phiInv_isUnit_det' A T (fun k hk => hA k (Nat.lt_succ_of_lt hk))
    have hATinv : IsUnit (A T)⁻¹.det := by
      rw [Matrix.det_nonsing_inv]
      exact (hA T (Nat.lt_succ_self T)).ringInverse
    exact hATinv.mul hprev

private theorem posDef_cong_isUnit_det' {n : Type*} [Fintype n] [DecidableEq n]
    {P Y : Matrix n n ℝ} (hP : IsUnit P.det) (hY : Y.PosDef) :
    (P * Y * Pᵀ).PosDef := by
  rw [Matrix.posDef_iff_dotProduct_mulVec]
  refine ⟨?_, fun x hx => ?_⟩
  · have h := (hY.posSemidef.mul_mul_conjTranspose_same P).isHermitian
    simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using h
  · have hPtx : Pᵀ.mulVec x ≠ 0 := by
      intro h0
      apply hx
      have hPt_unit : IsUnit Pᵀ.det := by rwa [Matrix.det_transpose]
      have hmul := congrArg (fun v => Pᵀ⁻¹.mulVec v) h0
      simpa [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul Pᵀ hPt_unit] using hmul
    have hpos := (Matrix.posDef_iff_dotProduct_mulVec.mp hY).2 hPtx
    simpa [Matrix.star_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec,
      Matrix.mulVec_mulVec, Matrix.mul_assoc] using hpos

/-- Exact closed-form unrolling of the `T`-step coupled `Q = 0` time-varying `N`-node
    CI-DKF trajectory in terms of `phiInv`, `weightProd`, and `distObsGramian`. -/
theorem ciIterNTV_zero_Q_eq {N n : Type*} [Fintype N] [DecidableEq N] [Fintype n] [DecidableEq n]
    (A : ℕ → Matrix n n ℝ) (M : ℕ → N → Matrix n n ℝ) (W : ℕ → N → N → ℝ)
    (Y₀ : N → Matrix n n ℝ) :
    ∀ T : ℕ, (∀ k < T, IsUnit (A k).det) →
      (∀ k < T, ∀ i, IsStochasticRow (W k i)) →
      (∀ k < T, ∀ i, (M k i).PosSemidef) →
      (∀ i, (Y₀ i).PosDef) →
      ∀ i, ciIterNTV A (fun _ => 0) M W T Y₀ i =
        phiInv A T * (∑ j : N, weightProd W T i j • Y₀ j) * (phiInv A T)ᵀ +
          distObsGramian A M W T i
  | 0, _, _, _, _, i => by
    simp [ciIterNTV, phiInv, weightProd, distObsGramian]
  | T + 1, hA, hW, hM, hY₀, i => by
    have hA_prev : ∀ k < T, IsUnit (A k).det := fun k hk => hA k (Nat.lt_succ_of_lt hk)
    have hW_prev : ∀ k < T, ∀ l, IsStochasticRow (W k l) := fun k hk => hW k (Nat.lt_succ_of_lt hk)
    have hM_prev : ∀ k < T, ∀ l, (M k l).PosSemidef := fun k hk => hM k (Nat.lt_succ_of_lt hk)
    have ih := ciIterNTV_zero_Q_eq A M W Y₀ T hA_prev hW_prev hM_prev hY₀
    have hYT_posDef : ∀ l : N, (ciIterNTV A (fun _ => 0) M W T Y₀ l).PosDef := fun l => by
      rw [ih l]
      exact (posDef_cong_isUnit_det' (phiInv_isUnit_det' A T hA_prev)
        (ciFuseN_posDef (weightProd_isStochasticRow W T hW_prev l) hY₀)).add_posSemidef
        (distObsGramian_posSemidef A M W T (fun k hk a b => (hW_prev k hk a).1 b) hM_prev l)
    unfold ciIterNTV
    rw [ciStepNTV_zero_Q_eq A M W T (ciIterNTV A (fun _ => 0) M W T Y₀) i
      (hA T (Nat.lt_succ_self T)) hYT_posDef]
    have hsum_split :
        ∑ l : N, W T i l • ciIterNTV A (fun _ => 0) M W T Y₀ l =
          phiInv A T * (∑ j : N, weightProd W (T + 1) i j • Y₀ j) * (phiInv A T)ᵀ +
            ∑ l : N, W T i l • distObsGramian A M W T l := by
      have hterm : ∀ l : N, W T i l • ciIterNTV A (fun _ => 0) M W T Y₀ l =
          phiInv A T * (W T i l • ∑ j : N, weightProd W T l j • Y₀ j) * (phiInv A T)ᵀ +
            W T i l • distObsGramian A M W T l := by
        intro l
        rw [ih l]
        simp only [smul_add, Matrix.mul_smul, Matrix.smul_mul]
      calc ∑ l : N, W T i l • ciIterNTV A (fun _ => 0) M W T Y₀ l
          = ∑ l : N, (phiInv A T * (W T i l • ∑ j : N, weightProd W T l j • Y₀ j) * (phiInv A T)ᵀ +
              W T i l • distObsGramian A M W T l) :=
              Finset.sum_congr rfl fun l _ => hterm l
        _ = ∑ l : N, phiInv A T * (W T i l • ∑ j : N, weightProd W T l j • Y₀ j) * (phiInv A T)ᵀ +
              ∑ l : N, W T i l • distObsGramian A M W T l :=
              Finset.sum_add_distrib
        _ = phiInv A T * (∑ l : N, W T i l • ∑ j : N, weightProd W T l j • Y₀ j) * (phiInv A T)ᵀ +
              ∑ l : N, W T i l • distObsGramian A M W T l := by
              rw [Matrix.mul_sum, Matrix.sum_mul]
        _ = phiInv A T * (∑ j : N, weightProd W (T + 1) i j • Y₀ j) * (phiInv A T)ᵀ +
              ∑ l : N, W T i l • distObsGramian A M W T l := by
              congr 3
              calc ∑ l : N, W T i l • ∑ j : N, weightProd W T l j • Y₀ j
                  = ∑ l : N, ∑ j : N, (W T i l * weightProd W T l j) • Y₀ j :=
                      Finset.sum_congr rfl fun l _ => by
                        rw [Finset.smul_sum]
                        exact Finset.sum_congr rfl fun j _ => smul_smul _ _ _
                _ = ∑ j : N, ∑ l : N, (W T i l * weightProd W T l j) • Y₀ j :=
                      Finset.sum_comm
                _ = ∑ j : N, weightProd W (T + 1) i j • Y₀ j :=
                      Finset.sum_congr rfl fun j _ => by
                        rw [← Finset.sum_smul]
                        rfl
    rw [hsum_split]
    simp only [phiInv, distObsGramian, Matrix.mul_add, Matrix.add_mul, Matrix.transpose_mul,
      Matrix.transpose_transpose, Matrix.mul_assoc]
    abel

/-- Coupled `N`-node `Q = 0` distributed observability strict contraction theorem:
    if node `i`'s cumulative distributed observability Gramian `distObsGramian A M W T i`
    dominates its propagated fused initial information, then `ciIterNTV A (fun _ => 0) M W T · i`
    strictly contracts in the Loewner sandwich with explicit factor
    `1 + (γ / (γ + 1)) * (c - 1)`. -/
theorem ciIterNTV_zero_Q_obs_strict_contract
    {N n : Type*} [Fintype N] [DecidableEq N] [Fintype n] [DecidableEq n]
    (A : ℕ → Matrix n n ℝ) (M : ℕ → N → Matrix n n ℝ) (W : ℕ → N → N → ℝ)
    (T : ℕ) (i : N) {c γ : ℝ} {Y₁ Y₂ : N → Matrix n n ℝ}
    (hA : ∀ k < T, IsUnit (A k).det)
    (hW : ∀ k < T, ∀ l, IsStochasticRow (W k l))
    (hM : ∀ k < T, ∀ l, (M k l).PosSemidef)
    (hY₁ : ∀ j, (Y₁ j).PosDef)
    (hc : 1 ≤ c) (hγ : 0 ≤ γ)
    (hclose : ∀ j, LoewnerClose c (Y₁ j) (Y₂ j))
    (hbound : LoewnerLE
      (phiInv A T * (∑ j : N, weightProd W T i j • Y₁ j) * (phiInv A T)ᵀ)
      (γ • distObsGramian A M W T i)) :
    LoewnerClose (1 + (γ / (γ + 1)) * (c - 1))
      (ciIterNTV A (fun _ => 0) M W T Y₁ i)
      (ciIterNTV A (fun _ => 0) M W T Y₂ i) := by
  have hc_pos : 0 < c := lt_of_lt_of_le zero_lt_one hc
  have hY₂ : ∀ j, (Y₂ j).PosDef := fun j => by
    have heq : Y₂ j = c⁻¹ • Y₁ j + (Y₂ j - c⁻¹ • Y₁ j) := by abel
    rw [heq]
    exact ((hY₁ j).smul (inv_pos.mpr hc_pos)).add_posSemidef (hclose j).1
  rw [ciIterNTV_zero_Q_eq A M W Y₁ T hA hW hM hY₁ i,
      ciIterNTV_zero_Q_eq A M W Y₂ T hA hW hM hY₂ i]
  have hfuse : LoewnerClose c
      (∑ j : N, weightProd W T i j • Y₁ j)
      (∑ j : N, weightProd W T i j • Y₂ j) :=
    loewnerClose_ciFuseN (weightProd_isStochasticRow W T hW i) hclose
  have hG : (distObsGramian A M W T i).PosSemidef :=
    distObsGramian_posSemidef A M W T (fun k hk a b => (hW k hk a).1 b) hM i
  exact loewnerClose_kfPredict_strict (phiInv A T) (distObsGramian A M W T i)
    hG hc hγ hfuse hbound

end Matek
