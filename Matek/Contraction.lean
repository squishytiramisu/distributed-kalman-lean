import Matek.Basic

namespace Matek

open scoped Matrix MatrixOrder

/-- Loewner sandwich (Thompson-metric-equivalent closeness) on real matrices:
    `c⁻¹ • X ≼ Y ≼ c • X`. For `c ≥ 1` and `X ≻ 0`, this is equivalent to
    `d_T(X, Y) ≤ log c` in the Thompson metric. -/
def LoewnerClose {n : Type*} [Fintype n] (c : ℝ) (X Y : Matrix n n ℝ) : Prop :=
  LoewnerLE (c⁻¹ • X) Y ∧ LoewnerLE Y (c • X)

private theorem loewnerLE_cong {n : Type*} [Fintype n]
    (A : Matrix n n ℝ) {X Y : Matrix n n ℝ} (h : LoewnerLE X Y) :
    LoewnerLE (A * X * Aᵀ) (A * Y * Aᵀ) := by
  unfold LoewnerLE
  have heq : A * Y * Aᵀ - A * X * Aᵀ = A * (Y - X) * Aᵀ := by
    simp only [Matrix.mul_sub, Matrix.sub_mul]
  rw [heq]
  exact h.mul_mul_conjTranspose_same A

private theorem smul_inv_matrix {n : Type*} [Fintype n] [DecidableEq n]
    {t : ℝ} (ht : t ≠ 0) (X : Matrix n n ℝ) (hX : X.PosDef) :
    (t • X)⁻¹ = t⁻¹ • X⁻¹ := by
  have hXu : IsUnit X.det := hX.det_pos.ne'.isUnit
  have hmul : (t • X) * (t⁻¹ • X⁻¹) = 1 := by
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ ht, one_smul,
      Matrix.mul_nonsing_inv X hXu]
  exact Matrix.inv_eq_right_inv hmul

/-- Matrix inversion preserves the Loewner sandwich constant `c` (isometry in the
    Thompson metric). -/
theorem loewnerClose_inv {n : Type*} [Fintype n] [DecidableEq n]
    {c : ℝ} {X Y : Matrix n n ℝ}
    (hX : X.PosDef) (hc : 0 < c) (h : LoewnerClose c X Y) :
    LoewnerClose c X⁻¹ Y⁻¹ := by
  have hciX : (c⁻¹ • X).PosDef := hX.smul (inv_pos.mpr hc)
  have hY : Y.PosDef := by
    have heq : Y = c⁻¹ • X + (Y - c⁻¹ • X) := by abel
    rw [heq]
    exact hciX.add_posSemidef h.1
  constructor
  · have hinv := posDef_inv_anti hY h.2
    rwa [smul_inv_matrix hc.ne' X hX] at hinv
  · have hinv := posDef_inv_anti hciX h.1
    rw [smul_inv_matrix (inv_pos.mpr hc).ne' X hX, inv_inv] at hinv
    exact hinv

/-- Adding a PSD matrix (e.g., measurement information `M = Cᵀ R⁻¹ C`) is non-expansive
    in the Loewner sandwich for `c ≥ 1`. -/
theorem loewnerClose_add_psd {n : Type*} [Fintype n]
    {c : ℝ} {X Y M : Matrix n n ℝ}
    (hM : M.PosSemidef) (hc : 1 ≤ c) (h : LoewnerClose c X Y) :
    LoewnerClose c (X + M) (Y + M) := by
  have h1 : 0 ≤ 1 - c⁻¹ := sub_nonneg.mpr (inv_le_one_of_one_le₀ hc)
  have h2 : 0 ≤ c - 1 := sub_nonneg.mpr hc
  constructor
  · unfold LoewnerLE
    have heq : (Y + M) - c⁻¹ • (X + M) = (Y - c⁻¹ • X) + (1 - c⁻¹) • M := by
      simp only [smul_add, sub_smul, one_smul]
      abel
    rw [heq]
    exact h.1.add (hM.smul h1)
  · unfold LoewnerLE
    have heq : c • (X + M) - (Y + M) = (c • X - Y) + (c - 1) • M := by
      simp only [smul_add, sub_smul, one_smul]
      abel
    rw [heq]
    exact h.2.add (hM.smul h2)

/-- Two-node Covariance Intersection fusion is non-expansive in the Loewner sandwich. -/
theorem loewnerClose_ciFuse2 {n : Type*} [Fintype n]
    {c ω : ℝ} {X₁ Y₁ X₂ Y₂ : Matrix n n ℝ}
    (hω0 : 0 ≤ ω) (hω1 : ω ≤ 1)
    (h1 : LoewnerClose c X₁ Y₁) (h2 : LoewnerClose c X₂ Y₂) :
    LoewnerClose c (ciFuse2 ω X₁ X₂) (ciFuse2 ω Y₁ Y₂) := by
  constructor
  · have h := ciFuse2_mono hω0 hω1 h1.1 h2.1
    have heq : ciFuse2 ω (c⁻¹ • X₁) (c⁻¹ • X₂) = c⁻¹ • ciFuse2 ω X₁ X₂ := by
      simp only [ciFuse2, smul_add, smul_smul, mul_comm]
    rwa [heq] at h
  · have h := ciFuse2_mono hω0 hω1 h1.2 h2.2
    have heq : ciFuse2 ω (c • X₁) (c • X₂) = c • ciFuse2 ω X₁ X₂ := by
      simp only [ciFuse2, smul_add, smul_smul, mul_comm]
    rwa [heq] at h

/-- Strict contraction of the Kalman covariance prediction step `P ↦ A * P * Aᵀ + Q`
    in the Loewner sandwich whenever `A * P₁ * Aᵀ ≼ γ • Q` (expressing that process noise
    `Q` strictly dominates the predicted variance). The explicit contraction factor is
    `c' = 1 + (γ / (γ + 1)) * (c - 1)`, which satisfies `c' < c` whenever `c > 1`. -/
theorem loewnerClose_kfPredict_strict {n : Type*} [Fintype n]
    (A Q : Matrix n n ℝ) {c γ : ℝ} {P₁ P₂ : Matrix n n ℝ}
    (hQ : Q.PosSemidef) (hc : 1 ≤ c) (hγ : 0 ≤ γ)
    (h : LoewnerClose c P₁ P₂)
    (hbound : LoewnerLE (A * P₁ * Aᵀ) (γ • Q)) :
    LoewnerClose (1 + (γ / (γ + 1)) * (c - 1)) (kfPredict A Q P₁) (kfPredict A Q P₂) := by
  set U := A * P₁ * Aᵀ
  set V := A * P₂ * Aᵀ
  set c' := 1 + (γ / (γ + 1)) * (c - 1)
  have hγ1_pos : 0 < γ + 1 := by linarith
  have hc_pos : 0 < c := lt_of_lt_of_le zero_lt_one hc
  have hc'_ge_one : 1 ≤ c' := by
    have : 0 ≤ (γ / (γ + 1)) * (c - 1) :=
      mul_nonneg (div_nonneg hγ hγ1_pos.le) (sub_nonneg.mpr hc)
    linarith
  have hc'_pos : 0 < c' := lt_of_lt_of_le zero_lt_one hc'_ge_one
  have hlow_U : LoewnerLE (c⁻¹ • U) V := by
    have := loewnerLE_cong A h.1
    have heq : A * (c⁻¹ • P₁) * Aᵀ = c⁻¹ • U := by
      simp only [U, Matrix.mul_smul, Matrix.smul_mul]
    rwa [heq] at this
  have hhigh_U : LoewnerLE V (c • U) := by
    have := loewnerLE_cong A h.2
    have heq : A * (c • P₁) * Aᵀ = c • U := by
      simp only [U, Matrix.mul_smul, Matrix.smul_mul]
    rwa [heq] at this
  constructor
  · -- Lower bound: c'⁻¹ • (U + Q) ≼ V + Q
    unfold LoewnerLE kfPredict
    have hk_nonneg : 0 ≤ (c - 1) / ((γ + 1) * c * c') :=
      div_nonneg (sub_nonneg.mpr hc) (mul_nonneg (mul_nonneg hγ1_pos.le hc_pos.le) hc'_pos.le)
    have hcoeff_Q : 1 - c'⁻¹ = ((c - 1) / ((γ + 1) * c * c')) * (γ + γ * (c - 1)) := by
      have hc'eq : c' = (γ * c + 1) / (γ + 1) := by
        simp only [c']; field_simp; ring
      rw [hc'eq]; field_simp; ring
    have hcoeff_U : c'⁻¹ - c⁻¹ = (c - 1) / ((γ + 1) * c * c') := by
      have hc'eq : c' = (γ * c + 1) / (γ + 1) := by
        simp only [c']; field_simp; ring
      rw [hc'eq]; field_simp; ring
    have heq : (V + Q) - c'⁻¹ • (U + Q) =
        (V - c⁻¹ • U) + ((c - 1) / ((γ + 1) * c * c')) • ((γ • Q - U) + (γ * (c - 1)) • Q) := by
      have hsub : (1 - c'⁻¹) • Q - (c'⁻¹ - c⁻¹) • U =
          ((c - 1) / ((γ + 1) * c * c')) • ((γ • Q - U) + (γ * (c - 1)) • Q) := by
        rw [hcoeff_Q, hcoeff_U, mul_add, add_smul]
        simp only [smul_add, smul_sub, smul_smul]
        abel
      calc (V + Q) - c'⁻¹ • (U + Q)
          = (V - c⁻¹ • U) + ((1 - c'⁻¹) • Q - (c'⁻¹ - c⁻¹) • U) := by
              simp only [smul_add, sub_smul, one_smul]; abel
        _ = (V - c⁻¹ • U) + ((c - 1) / ((γ + 1) * c * c')) • ((γ • Q - U) + (γ * (c - 1)) • Q) := by
              rw [hsub]
    rw [heq]
    exact hlow_U.add ((hbound.add (hQ.smul (mul_nonneg hγ (sub_nonneg.mpr hc)))).smul hk_nonneg)
  · -- Upper bound: V + Q ≼ c' • (U + Q)
    unfold LoewnerLE kfPredict
    have hk_nonneg : 0 ≤ (c - 1) / (γ + 1) := div_nonneg (sub_nonneg.mpr hc) hγ1_pos.le
    have hcoeff_Q : c' - 1 = ((c - 1) / (γ + 1)) * γ := by
      simp only [c']; field_simp; ring
    have hcoeff_U : c - c' = (c - 1) / (γ + 1) := by
      simp only [c']; field_simp; ring
    have heq : c' • (U + Q) - (V + Q) =
        (c • U - V) + ((c - 1) / (γ + 1)) • (γ • Q - U) := by
      have hsub : (c' - 1) • Q - (c - c') • U = ((c - 1) / (γ + 1)) • (γ • Q - U) := by
        rw [hcoeff_Q, hcoeff_U]
        simp only [smul_sub, smul_smul]
      calc c' • (U + Q) - (V + Q)
          = (c • U - V) + ((c' - 1) • Q - (c - c') • U) := by
              simp only [smul_add, sub_smul, one_smul]; abel
        _ = (c • U - V) + ((c - 1) / (γ + 1)) • (γ • Q - U) := by
              rw [hsub]
    rw [heq]
    exact hhigh_U.add (hbound.smul hk_nonneg)

/-- Strict contraction of a single-node information-form Kalman step
    `Y ↦ (A * Y⁻¹ * Aᵀ + Q)⁻¹ + M`, composing `loewnerClose_inv`,
    `loewnerClose_kfPredict_strict`, and `loewnerClose_add_psd`. -/
theorem loewnerClose_kfInfoStep_strict {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M : Matrix n n ℝ) {c γ : ℝ} {Y₁ Y₂ : Matrix n n ℝ}
    (hY₁ : Y₁.PosDef)
    (hQ : Q.PosSemidef)
    (hM : M.PosSemidef)
    (hP₁ : (kfPredict A Q Y₁⁻¹).PosDef)
    (hc : 1 ≤ c) (hγ : 0 ≤ γ)
    (h : LoewnerClose c Y₁ Y₂)
    (hbound : LoewnerLE (A * Y₁⁻¹ * Aᵀ) (γ • Q)) :
    LoewnerClose (1 + (γ / (γ + 1)) * (c - 1))
      (kfInfoStep A Q M Y₁) (kfInfoStep A Q M Y₂) := by
  have hc_pos : 0 < c := lt_of_lt_of_le zero_lt_one hc
  have hγ1_pos : 0 < γ + 1 := by linarith
  have hc'_ge_one : 1 ≤ 1 + (γ / (γ + 1)) * (c - 1) := by
    have : 0 ≤ (γ / (γ + 1)) * (c - 1) :=
      mul_nonneg (div_nonneg hγ hγ1_pos.le) (sub_nonneg.mpr hc)
    linarith
  have hc'_pos : 0 < 1 + (γ / (γ + 1)) * (c - 1) := lt_of_lt_of_le zero_lt_one hc'_ge_one
  unfold kfInfoStep
  have hinv := loewnerClose_inv hY₁ hc_pos h
  have hpred := loewnerClose_kfPredict_strict A Q hQ hc hγ hinv hbound
  have hpred_inv := loewnerClose_inv hP₁ hc'_pos hpred
  exact loewnerClose_add_psd hM hc'_ge_one hpred_inv

/-- The explicit contraction factor satisfies `c' < c` whenever `1 < c` and `0 ≤ γ`. -/
theorem contractionFactor_lt {c γ : ℝ} (hc : 1 < c) (hγ : 0 ≤ γ) :
    1 + (γ / (γ + 1)) * (c - 1) < c := by
  have hγ1_pos : 0 < γ + 1 := by linarith
  have hfrac : γ / (γ + 1) < 1 := by
    rw [div_lt_one hγ1_pos]
    linarith
  have hmul : (γ / (γ + 1)) * (c - 1) < 1 * (c - 1) :=
    mul_lt_mul_of_pos_right hfrac (sub_pos.mpr hc)
  linarith

/-- Full two-node CI-DKF strict contraction theorem: composes both nodes'
    `loewnerClose_kfInfoStep_strict` bounds with `loewnerClose_ciFuse2` using a
    shared `γ` (take `γ = max γ₁ γ₂`). Whenever `c > 1`, the factor
    `1 + (γ / (γ + 1)) * (c - 1)` is strictly less than `c` (`contractionFactor_lt`). -/
theorem ciStep2_strict_contract {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M₁ M₂ : Matrix n n ℝ) {ω₁ ω₂ c γ : ℝ}
    {Y Z : Matrix n n ℝ × Matrix n n ℝ}
    (hω₁0 : 0 ≤ ω₁) (hω₁1 : ω₁ ≤ 1) (hω₂0 : 0 ≤ ω₂) (hω₂1 : ω₂ ≤ 1)
    (hY₁ : Y.1.PosDef) (hY₂ : Y.2.PosDef)
    (hQ : Q.PosSemidef) (hM₁ : M₁.PosSemidef) (hM₂ : M₂.PosSemidef)
    (hP₁ : (kfPredict A Q Y.1⁻¹).PosDef) (hP₂ : (kfPredict A Q Y.2⁻¹).PosDef)
    (hc : 1 ≤ c) (hγ : 0 ≤ γ)
    (h1 : LoewnerClose c Y.1 Z.1) (h2 : LoewnerClose c Y.2 Z.2)
    (hb1 : LoewnerLE (A * Y.1⁻¹ * Aᵀ) (γ • Q))
    (hb2 : LoewnerLE (A * Y.2⁻¹ * Aᵀ) (γ • Q)) :
    LoewnerClose (1 + (γ / (γ + 1)) * (c - 1))
      (ciStep2 A Q M₁ M₂ ω₁ ω₂ Y).1 (ciStep2 A Q M₁ M₂ ω₁ ω₂ Z).1 ∧
    LoewnerClose (1 + (γ / (γ + 1)) * (c - 1))
      (ciStep2 A Q M₁ M₂ ω₁ ω₂ Y).2 (ciStep2 A Q M₁ M₂ ω₁ ω₂ Z).2 := by
  have hs1 := loewnerClose_kfInfoStep_strict A Q M₁ hY₁ hQ hM₁ hP₁ hc hγ h1 hb1
  have hs2 := loewnerClose_kfInfoStep_strict A Q M₂ hY₂ hQ hM₂ hP₂ hc hγ h2 hb2
  exact ⟨loewnerClose_ciFuse2 hω₁0 hω₁1 hs1 hs2, loewnerClose_ciFuse2 hω₂0 hω₂1 hs2 hs1⟩

end Matek
