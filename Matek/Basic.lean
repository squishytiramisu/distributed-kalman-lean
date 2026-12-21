import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Analysis.Matrix.Order

namespace Matek

open scoped Matrix MatrixOrder

/-- Loewner order on real matrices: `A ≼ B` iff `B - A` is positive semidefinite. -/
def LoewnerLE {n : Type*} [Fintype n] (A B : Matrix n n ℝ) : Prop :=
  (B - A).PosSemidef

/-- Smoke test / core building block: a convex combination of two PSD real matrices
    (the information-form Covariance Intersection fusion) is PSD. -/
theorem ci_info_posSemidef {n : Type*} [Fintype n]
    {A B : Matrix n n ℝ} (hA : A.PosSemidef) (hB : B.PosSemidef)
    {ω : ℝ} (hω0 : 0 ≤ ω) (hω1 : ω ≤ 1) :
    (ω • A + (1 - ω) • B).PosSemidef :=
  (hA.smul hω0).add (hB.smul (sub_nonneg.mpr hω1))

/-- Two-node Covariance Intersection fusion in information form. -/
def ciFuse2 {n : Type*} (ω : ℝ) (Y₁ Y₂ : Matrix n n ℝ) : Matrix n n ℝ :=
  ω • Y₁ + (1 - ω) • Y₂

/-- Monotonicity of CI fusion in the Loewner order (Hu et al., 2025 core building block). -/
theorem ciFuse2_mono {n : Type*} [Fintype n] {ω : ℝ} (hω0 : 0 ≤ ω) (hω1 : ω ≤ 1)
    {Y₁ Y₂ Z₁ Z₂ : Matrix n n ℝ}
    (h1 : LoewnerLE Y₁ Z₁) (h2 : LoewnerLE Y₂ Z₂) :
    LoewnerLE (ciFuse2 ω Y₁ Y₂) (ciFuse2 ω Z₁ Z₂) := by
  unfold LoewnerLE ciFuse2
  have heq : (ω • Z₁ + (1 - ω) • Z₂) - (ω • Y₁ + (1 - ω) • Y₂) =
      ω • (Z₁ - Y₁) + (1 - ω) • (Z₂ - Y₂) := by
    simp only [smul_sub]
    abel
  rw [heq]
  exact ci_info_posSemidef h1 h2 hω0 hω1

/-- Kalman covariance prediction step: `P ↦ A * P * Aᵀ + Q`. -/
def kfPredict {n : Type*} [Fintype n] (A Q P : Matrix n n ℝ) : Matrix n n ℝ :=
  A * P * Aᵀ + Q

/-- Monotonicity of the Kalman covariance prediction step in the Loewner order. -/
theorem kfPredict_mono {n : Type*} [Fintype n]
    (A Q : Matrix n n ℝ) {P₁ P₂ : Matrix n n ℝ} (hP : LoewnerLE P₁ P₂) :
    LoewnerLE (kfPredict A Q P₁) (kfPredict A Q P₂) := by
  unfold LoewnerLE kfPredict
  have heq : (A * P₂ * Aᵀ + Q) - (A * P₁ * Aᵀ + Q) = A * (P₂ - P₁) * Aᵀ := by
    simp only [Matrix.mul_sub, Matrix.sub_mul]
    abel
  rw [heq]
  exact hP.mul_mul_conjTranspose_same A

/-- Local measurement update in information form: `Y ↦ Y + M` where `M = Cᵀ R⁻¹ C`. -/
theorem infoUpdate_mono {n : Type*} [Fintype n]
    (M : Matrix n n ℝ) {Y₁ Y₂ : Matrix n n ℝ} (hY : LoewnerLE Y₁ Y₂) :
    LoewnerLE (Y₁ + M) (Y₂ + M) := by
  unfold LoewnerLE
  have heq : (Y₂ + M) - (Y₁ + M) = Y₂ - Y₁ := by abel
  rw [heq]
  exact hY

/-- Order reversal of matrix inverse for positive definite real matrices:
    if `A ≻ 0` and `A ≼ B`, then `B⁻¹ ≼ A⁻¹` (`B ≻ 0` follows from `B = A + (B - A)`).
    Proof via the symmetric positive definite congruence `S = A⁻¹/²`, reducing to `1 ≼ C ⇒ C⁻¹ ≼ 1`. -/
theorem posDef_inv_anti {n : Type*} [Fintype n] [DecidableEq n]
    {A B : Matrix n n ℝ} (hA : A.PosDef) (hAB : LoewnerLE A B) :
    LoewnerLE B⁻¹ A⁻¹ := by
  have hB : B.PosDef := by
    have heq : B = A + (B - A) := by abel
    rw [heq]
    exact hA.add_posSemidef hAB
  have sqrt_inv_posDef : ∀ {M : Matrix n n ℝ}, M.PosDef → (CFC.sqrt M⁻¹).PosDef := by
    intro M hM
    have hMi : M⁻¹.PosDef := hM.inv
    have hRsq : CFC.sqrt M⁻¹ * CFC.sqrt M⁻¹ = M⁻¹ :=
      CFC.sqrt_mul_sqrt_self M⁻¹ hMi.posSemidef.nonneg
    have hRpos : (CFC.sqrt M⁻¹).PosSemidef := Matrix.nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg M⁻¹)
    rw [hRpos.posDef_iff_isUnit]
    have hdet : (CFC.sqrt M⁻¹).det ≠ 0 := by
      intro hd
      exact hMi.det_pos.ne' (by rw [← hRsq, Matrix.det_mul, hd, zero_mul])
    exact (Matrix.isUnit_iff_isUnit_det _).mpr hdet.isUnit
  have sqrt_inv_sandwich : ∀ {M : Matrix n n ℝ}, M.PosDef →
      CFC.sqrt M⁻¹ * M * CFC.sqrt M⁻¹ = 1 := by
    intro M hM
    set R := CFC.sqrt M⁻¹
    have hRunit : IsUnit R.det := (sqrt_inv_posDef hM).det_pos.ne'.isUnit
    have hMsqrt_unit : IsUnit (CFC.sqrt M).det := by
      have hsq : CFC.sqrt M * CFC.sqrt M = M := CFC.sqrt_mul_sqrt_self M hM.posSemidef.nonneg
      have hdet : (CFC.sqrt M).det ≠ 0 := by
        intro hd
        exact hM.det_pos.ne' (by rw [← hsq, Matrix.det_mul, hd, zero_mul])
      exact hdet.isUnit
    have hRinv : R⁻¹ = CFC.sqrt M := by
      rw [show R = CFC.sqrt M⁻¹ from rfl, ← Matrix.PosSemidef.inv_sqrt hM.posSemidef]
      exact Matrix.nonsing_inv_nonsing_inv (CFC.sqrt M) hMsqrt_unit
    have hMsq : R⁻¹ * R⁻¹ = M := by
      rw [hRinv]
      exact CFC.sqrt_mul_sqrt_self M hM.posSemidef.nonneg
    calc R * M * R
        = R * (R⁻¹ * R⁻¹) * R := by rw [hMsq]
      _ = (R * R⁻¹) * (R⁻¹ * R) := by simp only [Matrix.mul_assoc]
      _ = 1 * 1 := by rw [Matrix.mul_nonsing_inv R hRunit, Matrix.nonsing_inv_mul R hRunit]
      _ = 1 := by simp
  -- Step 1: C ≻ 0 and 1 ≼ C implies C⁻¹ ≼ 1 (1 - C⁻¹ = C⁻¹/² (C - 1) C⁻¹/²).
  have inv_le_one : ∀ {C : Matrix n n ℝ}, C.PosDef → (C - 1).PosSemidef → (1 - C⁻¹).PosSemidef := by
    intro C hC hC1
    have hR : (CFC.sqrt C⁻¹).IsHermitian :=
      (Matrix.nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg C⁻¹)).isHermitian
    have hRsq : CFC.sqrt C⁻¹ * CFC.sqrt C⁻¹ = C⁻¹ :=
      CFC.sqrt_mul_sqrt_self C⁻¹ hC.inv.posSemidef.nonneg
    have hmul : CFC.sqrt C⁻¹ * (C - 1) * (CFC.sqrt C⁻¹)ᴴ = 1 - C⁻¹ := by
      rw [hR.eq, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, sqrt_inv_sandwich hC, hRsq]
    rw [← hmul]
    exact hC1.mul_mul_conjTranspose_same (CFC.sqrt C⁻¹)
  -- Step 2: Reduce A ≼ B to 1 ≼ A⁻¹/² B A⁻¹/² via S = A⁻¹/².
  set S := CFC.sqrt A⁻¹
  have hS : S.IsHermitian :=
    (Matrix.nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg A⁻¹)).isHermitian
  have hSdef : S.PosDef := sqrt_inv_posDef hA
  have hSsq : S * S = A⁻¹ := CFC.sqrt_mul_sqrt_self A⁻¹ hA.inv.posSemidef.nonneg
  let C := S * B * S
  have hCdef : C.PosDef := by
    have hS_symm : Sᵀ = S := by simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using hS.eq
    rw [Matrix.posDef_iff_dotProduct_mulVec]
    have hSu : ∀ x : n → ℝ, Sᵀ.mulVec x = 0 → x = 0 := by
      intro x h0
      rw [hS_symm] at h0
      have hdet : IsUnit S.det := hSdef.det_pos.ne'.isUnit
      have := congrArg (fun v => S⁻¹.mulVec v) h0
      simpa [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul S hdet] using this
    refine ⟨?_, fun x hx => ?_⟩
    · have hh : (S * B * Sᴴ).IsHermitian := (hB.posSemidef.mul_mul_conjTranspose_same S).isHermitian
      rw [hS.eq] at hh
      exact hh
    · have hSx : S.mulVec x ≠ 0 := fun h0 => hx (hSu x (by rwa [hS_symm]))
      have hpos := (Matrix.posDef_iff_dotProduct_mulVec.mp hB).2 hSx
      simpa [C, Matrix.star_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec,
        Matrix.mulVec_mulVec, hS_symm, Matrix.mul_assoc] using hpos
  have hC1 : (C - 1).PosSemidef := by
    have hSAS : S * A * S = 1 := sqrt_inv_sandwich hA
    have heq : C - 1 = S * (B - A) * Sᴴ := by
      rw [hS.eq, ← hSAS]
      simp only [C, Matrix.mul_sub, Matrix.sub_mul]
    rw [heq]
    exact hAB.mul_mul_conjTranspose_same S
  have h1Ci : (1 - C⁻¹).PosSemidef := inv_le_one hCdef hC1
  unfold LoewnerLE
  have hback : A⁻¹ - B⁻¹ = S * (1 - C⁻¹) * Sᴴ := by
    rw [hS.eq, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, hSsq]
    have hCinv : S * C⁻¹ * S = B⁻¹ := by
      simp only [C, Matrix.mul_inv_rev]
      have hSu : IsUnit S.det := hSdef.det_pos.ne'.isUnit
      calc S * (S⁻¹ * (B⁻¹ * S⁻¹)) * S
          = (S * S⁻¹) * B⁻¹ * (S⁻¹ * S) := by simp only [Matrix.mul_assoc]
        _ = 1 * B⁻¹ * 1 := by
            rw [Matrix.mul_nonsing_inv S hSu, Matrix.nonsing_inv_mul S hSu]
        _ = B⁻¹ := by simp
    rw [hCinv]
  rw [hback]
  exact h1Ci.mul_mul_conjTranspose_same S

/-- Single-node information-form Kalman step: `Y ↦ (A * Y⁻¹ * Aᵀ + Q)⁻¹ + M`. -/
noncomputable def kfInfoStep {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M Y : Matrix n n ℝ) : Matrix n n ℝ :=
  (kfPredict A Q Y⁻¹)⁻¹ + M

/-- Loewner monotonicity of a single-node information-form Kalman step. -/
theorem kfInfoStep_mono {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M : Matrix n n ℝ) {Y₁ Y₂ : Matrix n n ℝ}
    (hY₁ : Y₁.PosDef)
    (hP₂ : (kfPredict A Q Y₂⁻¹).PosDef)
    (hY : LoewnerLE Y₁ Y₂) :
    LoewnerLE (kfInfoStep A Q M Y₁) (kfInfoStep A Q M Y₂) := by
  unfold kfInfoStep
  apply infoUpdate_mono
  exact posDef_inv_anti hP₂ (kfPredict_mono A Q (posDef_inv_anti hY₁ hY))

/-- Two-node CI fusion preserves positive definiteness for any convex weight `ω ∈ [0, 1]`. -/
theorem ciFuse2_posDef {n : Type*} [Fintype n] {ω : ℝ} (hω0 : 0 ≤ ω) (hω1 : ω ≤ 1)
    {Y₁ Y₂ : Matrix n n ℝ} (hY₁ : Y₁.PosDef) (hY₂ : Y₂.PosDef) :
    (ciFuse2 ω Y₁ Y₂).PosDef := by
  unfold ciFuse2
  rcases eq_or_lt_of_le hω0 with rfl | hpos
  · simpa using hY₂
  · exact (hY₁.smul hpos).add_posSemidef (hY₂.posSemidef.smul (sub_nonneg.mpr hω1))

/-- One full step of two-node CI-based distributed Kalman filtering (information form). -/
noncomputable def ciStep2 {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M₁ M₂ : Matrix n n ℝ) (ω₁ ω₂ : ℝ)
    (Y : Matrix n n ℝ × Matrix n n ℝ) : Matrix n n ℝ × Matrix n n ℝ :=
  let t₁ := kfInfoStep A Q M₁ Y.1
  let t₂ := kfInfoStep A Q M₂ Y.2
  (ciFuse2 ω₁ t₁ t₂, ciFuse2 ω₂ t₂ t₁)

/-- `ciStep2` preserves positive definiteness, enabling iteration over time steps `k = 0, 1, …`. -/
theorem ciStep2_posDef {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M₁ M₂ : Matrix n n ℝ) {ω₁ ω₂ : ℝ}
    (hω₁0 : 0 ≤ ω₁) (hω₁1 : ω₁ ≤ 1) (hω₂0 : 0 ≤ ω₂) (hω₂1 : ω₂ ≤ 1)
    (hM₁ : M₁.PosSemidef) (hM₂ : M₂.PosSemidef)
    {Y : Matrix n n ℝ × Matrix n n ℝ}
    (hP₁ : (kfPredict A Q Y.1⁻¹).PosDef) (hP₂ : (kfPredict A Q Y.2⁻¹).PosDef) :
    (ciStep2 A Q M₁ M₂ ω₁ ω₂ Y).1.PosDef ∧ (ciStep2 A Q M₁ M₂ ω₁ ω₂ Y).2.PosDef := by
  have ht1 : (kfInfoStep A Q M₁ Y.1).PosDef := hP₁.inv.add_posSemidef hM₁
  have ht2 : (kfInfoStep A Q M₂ Y.2).PosDef := hP₂.inv.add_posSemidef hM₂
  exact ⟨ciFuse2_posDef hω₁0 hω₁1 ht1 ht2, ciFuse2_posDef hω₂0 hω₂1 ht2 ht1⟩

/-- Full single-step Loewner monotonicity of two-node CI-DKF (Hu et al., 2025):
    composes prediction, inverse order-reversal, local information update, and CI fusion. -/
theorem ciStep2_mono {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M₁ M₂ : Matrix n n ℝ) {ω₁ ω₂ : ℝ}
    (hω₁0 : 0 ≤ ω₁) (hω₁1 : ω₁ ≤ 1) (hω₂0 : 0 ≤ ω₂) (hω₂1 : ω₂ ≤ 1)
    {Y Z : Matrix n n ℝ × Matrix n n ℝ}
    (hY₁ : Y.1.PosDef) (hY₂ : Y.2.PosDef)
    (hPZ₁ : (kfPredict A Q Z.1⁻¹).PosDef) (hPZ₂ : (kfPredict A Q Z.2⁻¹).PosDef)
    (h1 : LoewnerLE Y.1 Z.1) (h2 : LoewnerLE Y.2 Z.2) :
    LoewnerLE (ciStep2 A Q M₁ M₂ ω₁ ω₂ Y).1 (ciStep2 A Q M₁ M₂ ω₁ ω₂ Z).1 ∧
    LoewnerLE (ciStep2 A Q M₁ M₂ ω₁ ω₂ Y).2 (ciStep2 A Q M₁ M₂ ω₁ ω₂ Z).2 := by
  have ht1 := kfInfoStep_mono A Q M₁ hY₁ hPZ₁ h1
  have ht2 := kfInfoStep_mono A Q M₂ hY₂ hPZ₂ h2
  exact ⟨ciFuse2_mono hω₁0 hω₁1 ht1 ht2, ciFuse2_mono hω₂0 hω₂1 ht2 ht1⟩

end Matek
