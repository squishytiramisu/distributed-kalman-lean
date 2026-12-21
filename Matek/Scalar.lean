import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace Matek

/-- 1D scalar Kalman covariance prediction step: `p ↦ a^2 * p + q`. -/
def scalarPredict (a q p : ℝ) : ℝ :=
  a ^ 2 * p + q

/-- 1D scalar information-form Kalman step: `y ↦ (a^2 * y⁻¹ + q)⁻¹ + m`. -/
noncomputable def scalarInfoStep (a q m y : ℝ) : ℝ :=
  (scalarPredict a q y⁻¹)⁻¹ + m

/-- 1D scalar two-node Covariance Intersection fusion in information form. -/
def scalarCiFuse2 (ω y₁ y₂ : ℝ) : ℝ :=
  ω * y₁ + (1 - ω) * y₂

/-- Multiplicative closeness: `c⁻¹ * x ≤ y ∧ y ≤ c * x`.
    For `c ≥ 1` and `x, y > 0`, this is equivalent to `|log (y / x)| ≤ log c`. -/
def MulClose (c x y : ℝ) : Prop :=
  c⁻¹ * x ≤ y ∧ y ≤ c * x

/-- Multiplicative closeness is preserved by inversion for positive reals. -/
theorem mulClose_inv {c x y : ℝ} (hc : 0 < c) (hx : 0 < x) (hy : 0 < y)
    (h : MulClose c x y) : MulClose c x⁻¹ y⁻¹ := by
  rcases h with ⟨hlo, hhi⟩
  constructor
  · have h := inv_anti₀ hy hhi
    simpa [mul_inv_rev, mul_comm] using h
  · have h := inv_anti₀ (mul_pos (inv_pos.mpr hc) hx) hlo
    simpa [mul_inv_rev, mul_comm] using h

/-- Local information update `x ↦ x + m` (`m ≥ 0`) preserves `MulClose c` for `c ≥ 1`. -/
theorem scalarInfoUpdate_mulClose {c x y m : ℝ} (hc : 1 ≤ c) (hm : 0 ≤ m)
    (h : MulClose c x y) : MulClose c (x + m) (y + m) := by
  have hc_pos : 0 < c := by linarith
  have hcinv_le : c⁻¹ ≤ 1 := by
    rw [inv_le_one_iff₀]
    right; exact hc
  rcases h with ⟨hlo, hhi⟩
  constructor
  · calc c⁻¹ * (x + m)
        = c⁻¹ * x + c⁻¹ * m := by ring
      _ ≤ y + 1 * m := by gcongr
      _ = y + m := by ring
  · calc y + m
        ≤ c * x + c * m := by nlinarith
      _ = c * (x + m) := by ring

/-- Two-node convex fusion `ω ∈ [0, 1]` preserves `MulClose c`. -/
theorem scalarCiFuse2_mulClose {c ω x₁ y₁ x₂ y₂ : ℝ}
    (hω0 : 0 ≤ ω) (hω1 : ω ≤ 1)
    (h₁ : MulClose c x₁ y₁) (h₂ : MulClose c x₂ y₂) :
    MulClose c (scalarCiFuse2 ω x₁ x₂) (scalarCiFuse2 ω y₁ y₂) := by
  have hω' : 0 ≤ 1 - ω := sub_nonneg.mpr hω1
  unfold scalarCiFuse2
  rcases h₁ with ⟨h1lo, h1hi⟩
  rcases h₂ with ⟨h2lo, h2hi⟩
  constructor
  · calc c⁻¹ * (ω * x₁ + (1 - ω) * x₂)
        = ω * (c⁻¹ * x₁) + (1 - ω) * (c⁻¹ * x₂) := by ring
      _ ≤ ω * y₁ + (1 - ω) * y₂ := by nlinarith
  · calc ω * y₁ + (1 - ω) * y₂
        ≤ ω * (c * x₁) + (1 - ω) * (c * x₂) := by nlinarith
      _ = c * (ω * x₁ + (1 - ω) * x₂) := by ring

/-- Strict multiplicative contraction of the scalar Kalman prediction step when `a ≠ 0` and `q > 0`:
    with `α = (a^2 * Pmax) / (a^2 * Pmax + q) < 1` and `c' = 1 + α * (c - 1)`,
    we have `1 < c' < c` and `MulClose c' (scalarPredict a q p₁) (scalarPredict a q p₂)`. -/
theorem scalarPredict_strict_contract {a q Pmax c p₁ p₂ : ℝ}
    (ha : a ≠ 0) (hq : 0 < q) (hp₁ : 0 < p₁)
    (hP₁ : p₁ ≤ Pmax) (hP₂ : p₂ ≤ Pmax) (hc : 1 < c)
    (h : MulClose c p₁ p₂) :
    let α := a ^ 2 * Pmax / (a ^ 2 * Pmax + q)
    let c' := 1 + α * (c - 1)
    1 < c' ∧ c' < c ∧ MulClose c' (scalarPredict a q p₁) (scalarPredict a q p₂) := by
  intro α c'
  have ha2 : 0 < a ^ 2 := sq_pos_of_ne_zero ha
  have hPmax : 0 < Pmax := lt_of_lt_of_le hp₁ hP₁
  have hr : 0 < a ^ 2 * Pmax := mul_pos ha2 hPmax
  have hden : 0 < a ^ 2 * Pmax + q := add_pos hr hq
  have hα_pos : 0 < α := div_pos hr hden
  have hα_lt : α < 1 := (div_lt_one hden).mpr (by linarith)
  have hc'_gt : 1 < c' := by
    have : 0 < α * (c - 1) := mul_pos hα_pos (sub_pos.mpr hc)
    linarith
  have hc'_lt : c' < c := by
    have : α * (c - 1) < 1 * (c - 1) := mul_lt_mul_of_pos_right hα_lt (sub_pos.mpr hc)
    linarith
  have hc'_pos : 0 < c' := by linarith
  have key : ∀ {u v : ℝ}, u ≤ Pmax → v ≤ c * u →
      scalarPredict a q v ≤ c' * scalarPredict a q u := by
    intro u v hu hv
    unfold scalarPredict
    have hdiff : c' * (a ^ 2 * u + q) - (c * a ^ 2 * u + q) =
        (c - 1) * q / (a ^ 2 * Pmax + q) * (a ^ 2 * Pmax - a ^ 2 * u) := by
      simp only [c', α]
      field_simp [hden.ne']
      ring
    have hnonneg : 0 ≤ (c - 1) * q / (a ^ 2 * Pmax + q) * (a ^ 2 * Pmax - a ^ 2 * u) := by
      apply mul_nonneg
      · exact div_nonneg (mul_nonneg (sub_nonneg.mpr hc.le) hq.le) hden.le
      · nlinarith
    nlinarith
  rcases h with ⟨hlo, hhi⟩
  have hsym : p₁ ≤ c * p₂ := by
    have hc_pos : 0 < c := by linarith
    have := mul_le_mul_of_nonneg_left hlo hc_pos.le
    simpa [← mul_assoc, mul_inv_cancel₀ hc_pos.ne'] using this
  refine ⟨hc'_gt, hc'_lt, ?_, key hP₁ hhi⟩
  have hrev : scalarPredict a q p₁ ≤ c' * scalarPredict a q p₂ := key hP₂ hsym
  have := mul_le_mul_of_nonneg_left hrev (inv_pos.mpr hc'_pos).le
  simpa [← mul_assoc, inv_mul_cancel₀ hc'_pos.ne'] using this

/-- Full single-step strict contraction theorem for the 1D scalar information-form Kalman step:
    composes inverse preservation of `MulClose`, `scalarPredict_strict_contract`,
    inverse preservation again, and `scalarInfoUpdate_mulClose`. -/
theorem scalarInfoStep_contract {a q m Pmax c y₁ y₂ : ℝ}
    (ha : a ≠ 0) (hq : 0 < q) (hm : 0 ≤ m)
    (hy₁ : 0 < y₁) (hy₂ : 0 < y₂)
    (hP₁ : y₁⁻¹ ≤ Pmax) (hP₂ : y₂⁻¹ ≤ Pmax) (hc : 1 < c)
    (h : MulClose c y₁ y₂) :
    let α := a ^ 2 * Pmax / (a ^ 2 * Pmax + q)
    let c' := 1 + α * (c - 1)
    1 < c' ∧ c' < c ∧ MulClose c' (scalarInfoStep a q m y₁) (scalarInfoStep a q m y₂) := by
  intro α c'
  have hc_pos : 0 < c := by linarith
  have hinv_y : MulClose c y₁⁻¹ y₂⁻¹ := mulClose_inv hc_pos hy₁ hy₂ h
  obtain ⟨hc'_gt, hc'_lt, hpred⟩ :=
    scalarPredict_strict_contract ha hq (inv_pos.mpr hy₁) hP₁ hP₂ hc hinv_y
  have hp₁ : 0 < scalarPredict a q y₁⁻¹ := by
    unfold scalarPredict; positivity
  have hp₂ : 0 < scalarPredict a q y₂⁻¹ := by
    unfold scalarPredict; positivity
  have hinv_p : MulClose c' (scalarPredict a q y₁⁻¹)⁻¹ (scalarPredict a q y₂⁻¹)⁻¹ :=
    mulClose_inv (by linarith) hp₁ hp₂ hpred
  exact ⟨hc'_gt, hc'_lt, scalarInfoUpdate_mulClose hc'_gt.le hm hinv_p⟩

end Matek
