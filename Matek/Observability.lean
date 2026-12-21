import Matek.Contraction

namespace Matek

open scoped Matrix MatrixOrder

/-- Exact algebraic identity for the `Q = 0` information-form Kalman step when `A` and `Y`
    are invertible: `(A * Y⁻¹ * Aᵀ)⁻¹ + M = A⁻¹ᵀ * Y * A⁻¹ + M`. -/
theorem kfInfoStep_zero_Q {n : Type*} [Fintype n] [DecidableEq n]
    (A M Y : Matrix n n ℝ) (hA : IsUnit A.det) (hY : IsUnit Y.det) :
    kfInfoStep A 0 M Y = A⁻¹ᵀ * Y * A⁻¹ + M := by
  unfold kfInfoStep kfPredict
  rw [add_zero]
  congr 1
  apply Matrix.inv_eq_right_inv
  have hAtA : Aᵀ * A⁻¹ᵀ = 1 := by
    rw [← Matrix.transpose_mul, Matrix.nonsing_inv_mul A hA, Matrix.transpose_one]
  calc (A * Y⁻¹ * Aᵀ) * (A⁻¹ᵀ * Y * A⁻¹)
      = A * Y⁻¹ * (Aᵀ * A⁻¹ᵀ) * Y * A⁻¹ := by simp only [Matrix.mul_assoc]
    _ = A * Y⁻¹ * 1 * Y * A⁻¹ := by rw [hAtA]
    _ = A * (Y⁻¹ * Y) * A⁻¹ := by simp only [Matrix.mul_one, Matrix.mul_assoc]
    _ = A * 1 * A⁻¹ := by rw [Matrix.nonsing_inv_mul Y hY]
    _ = 1 := by rw [Matrix.mul_one, Matrix.mul_nonsing_inv A hA]

/-- Cumulative `T`-step observability Gramian (in information coordinates) for time-varying
    dynamics `A` and measurement information matrices `M`. -/
noncomputable def obsGramian {n : Type*} [Fintype n] [DecidableEq n]
    (A M : ℕ → Matrix n n ℝ) : ℕ → Matrix n n ℝ
  | 0 => 0
  | T + 1 => (A T)⁻¹ᵀ * obsGramian A M T * (A T)⁻¹ + M T

/-- `T`-step unrolled `Q = 0` information-form Kalman trajectory. -/
noncomputable def infoTraj0 {n : Type*} [Fintype n] [DecidableEq n]
    (A M : ℕ → Matrix n n ℝ) (Y₀ : Matrix n n ℝ) : ℕ → Matrix n n ℝ
  | 0 => Y₀
  | T + 1 => kfInfoStep (A T) 0 (M T) (infoTraj0 A M Y₀ T)

/-- Cumulative state-transition inverse-transpose product:
    `phiInv A 0 = 1` and `phiInv A (T + 1) = (A T)⁻¹ᵀ * phiInv A T`. -/
noncomputable def phiInv {n : Type*} [Fintype n] [DecidableEq n]
    (A : ℕ → Matrix n n ℝ) : ℕ → Matrix n n ℝ
  | 0 => 1
  | T + 1 => (A T)⁻¹ᵀ * phiInv A T

/-- The cumulative `T`-step observability Gramian is PSD whenever each `M k` (`k < T`) is PSD. -/
theorem obsGramian_posSemidef {n : Type*} [Fintype n] [DecidableEq n]
    (A M : ℕ → Matrix n n ℝ) :
    ∀ T : ℕ, (∀ k < T, (M k).PosSemidef) → (obsGramian A M T).PosSemidef
  | 0, _ => Matrix.PosSemidef.zero
  | T + 1, hM => by
    unfold obsGramian
    have hprev := obsGramian_posSemidef A M T (fun k hk => hM k (Nat.lt_succ_of_lt hk))
    have hconj : ((A T)⁻¹ᵀ * obsGramian A M T * (A T)⁻¹).PosSemidef := by
      have h := hprev.mul_mul_conjTranspose_same (A T)⁻¹ᵀ
      simpa [Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.transpose_transpose] using h
    exact hconj.add (hM T (Nat.lt_succ_self T))

private theorem phiInv_isUnit_det {n : Type*} [Fintype n] [DecidableEq n]
    (A : ℕ → Matrix n n ℝ) :
    ∀ T : ℕ, (∀ k < T, IsUnit (A k).det) → IsUnit (phiInv A T).det
  | 0, _ => by simp [phiInv]
  | T + 1, hA => by
    unfold phiInv
    rw [Matrix.det_mul, Matrix.det_transpose]
    have hprev := phiInv_isUnit_det A T (fun k hk => hA k (Nat.lt_succ_of_lt hk))
    have hAT : IsUnit (A T).det := hA T (Nat.lt_succ_self T)
    have hATinv : IsUnit (A T)⁻¹.det := by
      rw [Matrix.det_nonsing_inv]
      exact hAT.ringInverse
    exact hATinv.mul hprev

private theorem posDef_cong_isUnit_det {n : Type*} [Fintype n] [DecidableEq n]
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

/-- Exact closed-form unrolling of the `T`-step `Q = 0` information-form trajectory:
    `infoTraj0 A M Y₀ T = phiInv A T * Y₀ * (phiInv A T)ᵀ + obsGramian A M T`. -/
theorem infoTraj0_eq {n : Type*} [Fintype n] [DecidableEq n]
    (A M : ℕ → Matrix n n ℝ) (Y₀ : Matrix n n ℝ) :
    ∀ T : ℕ, (∀ k < T, IsUnit (A k).det) →
      (∀ k < T, (M k).PosSemidef) → Y₀.PosDef →
      infoTraj0 A M Y₀ T = phiInv A T * Y₀ * (phiInv A T)ᵀ + obsGramian A M T
  | 0, _, _, _ => by simp [infoTraj0, phiInv, obsGramian]
  | T + 1, hA, hM, hY₀ => by
    have hA_prev : ∀ k < T, IsUnit (A k).det := fun k hk => hA k (Nat.lt_succ_of_lt hk)
    have hM_prev : ∀ k < T, (M k).PosSemidef := fun k hk => hM k (Nat.lt_succ_of_lt hk)
    have ih := infoTraj0_eq A M Y₀ T hA_prev hM_prev hY₀
    have hYT_posDef : (infoTraj0 A M Y₀ T).PosDef := by
      rw [ih]
      exact (posDef_cong_isUnit_det (phiInv_isUnit_det A T hA_prev) hY₀).add_posSemidef
        (obsGramian_posSemidef A M T hM_prev)
    have hYT_unit : IsUnit (infoTraj0 A M Y₀ T).det := hYT_posDef.det_pos.ne'.isUnit
    unfold infoTraj0
    rw [kfInfoStep_zero_Q (A T) (M T) (infoTraj0 A M Y₀ T) (hA T (Nat.lt_succ_self T)) hYT_unit]
    rw [ih]
    simp only [phiInv, obsGramian, Matrix.mul_add, Matrix.add_mul, Matrix.transpose_mul,
      Matrix.transpose_transpose, Matrix.mul_assoc]
    abel

/-- Multi-step observability strict contraction with `Q = 0`:
    if the cumulative `T`-step observability Gramian `W = obsGramian A M T` dominates
    the propagated initial information `phiInv A T * Y₁ * (phiInv A T)ᵀ ≼ γ • W`,
    then `infoTraj0 A M · T` strictly contracts in the Loewner sandwich even when
    process noise is identically zero (`Q = 0`) and individual `M k` are singular or zero. -/
theorem infoTraj0_obs_strict_contract {n : Type*} [Fintype n] [DecidableEq n]
    (A M : ℕ → Matrix n n ℝ) (T : ℕ) {c γ : ℝ} {Y₁ Y₂ : Matrix n n ℝ}
    (hA : ∀ k < T, IsUnit (A k).det)
    (hM : ∀ k < T, (M k).PosSemidef)
    (hY₁ : Y₁.PosDef)
    (hc : 1 ≤ c) (hγ : 0 ≤ γ)
    (h : LoewnerClose c Y₁ Y₂)
    (hbound : LoewnerLE (phiInv A T * Y₁ * (phiInv A T)ᵀ) (γ • obsGramian A M T)) :
    LoewnerClose (1 + (γ / (γ + 1)) * (c - 1))
      (infoTraj0 A M Y₁ T) (infoTraj0 A M Y₂ T) := by
  have hc_pos : 0 < c := lt_of_lt_of_le zero_lt_one hc
  have hY₂ : Y₂.PosDef := by
    have heq : Y₂ = c⁻¹ • Y₁ + (Y₂ - c⁻¹ • Y₁) := by abel
    rw [heq]
    exact (hY₁.smul (inv_pos.mpr hc_pos)).add_posSemidef h.1
  rw [infoTraj0_eq A M Y₁ T hA hM hY₁, infoTraj0_eq A M Y₂ T hA hM hY₂]
  exact loewnerClose_kfPredict_strict (phiInv A T) (obsGramian A M T)
    (obsGramian_posSemidef A M T hM) hc hγ h hbound

end Matek
