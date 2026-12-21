import Matek.Contraction

namespace Matek

open scoped Matrix MatrixOrder

/-- When a neighbor's packet is dropped (`ω = 1`), CI fusion keeps only the local node's
    information matrix. -/
@[simp]
theorem ciFuse2_drop {n : Type*} (Y₁ Y₂ : Matrix n n ℝ) :
    ciFuse2 1 Y₁ Y₂ = Y₁ := by
  simp [ciFuse2]

/-- Time-varying two-node CI-DKF step at step index `k`.
    A dropped packet from the neighbor corresponds to setting `ω₁ k = 1` (or `ω₂ k = 1`),
    keeping only the self-estimate. -/
noncomputable def ciStep2TV {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M₁ M₂ : ℕ → Matrix n n ℝ) (ω₁ ω₂ : ℕ → ℝ) (k : ℕ)
    (Y : Matrix n n ℝ × Matrix n n ℝ) : Matrix n n ℝ × Matrix n n ℝ :=
  ciStep2 (A k) (Q k) (M₁ k) (M₂ k) (ω₁ k) (ω₂ k) Y

/-- Iterating `ciStep2TV` for `T` steps starting at step `0`. -/
noncomputable def ciIter2TV {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M₁ M₂ : ℕ → Matrix n n ℝ) (ω₁ ω₂ : ℕ → ℝ) :
    ℕ → Matrix n n ℝ × Matrix n n ℝ → Matrix n n ℝ × Matrix n n ℝ
  | 0, Y => Y
  | T + 1, Y => ciStep2TV A Q M₁ M₂ ω₁ ω₂ T (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Y)

/-- `PosDef` is preserved across an arbitrary `T`-step time-varying CI-DKF window,
    including steps where either or both neighbor packets are dropped (`ω = 1`). -/
theorem ciIter2TV_posDef {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M₁ M₂ : ℕ → Matrix n n ℝ) (ω₁ ω₂ : ℕ → ℝ)
    {Y : Matrix n n ℝ × Matrix n n ℝ} (T : ℕ)
    (hY0 : Y.1.PosDef ∧ Y.2.PosDef)
    (hω₁ : ∀ k < T, 0 ≤ ω₁ k ∧ ω₁ k ≤ 1)
    (hω₂ : ∀ k < T, 0 ≤ ω₂ k ∧ ω₂ k ≤ 1)
    (hM₁ : ∀ k < T, (M₁ k).PosSemidef)
    (hM₂ : ∀ k < T, (M₂ k).PosSemidef)
    (hP : ∀ k < T,
      (kfPredict (A k) (Q k) (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).1⁻¹).PosDef ∧
      (kfPredict (A k) (Q k) (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).2⁻¹).PosDef) :
    (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Y).1.PosDef ∧
    (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Y).2.PosDef := by
  induction T with
  | zero => exact hY0
  | succ T ih =>
    have hT : T < T + 1 := Nat.lt_succ_self T
    exact ciStep2_posDef (A T) (Q T) (M₁ T) (M₂ T)
      (hω₁ T hT).1 (hω₁ T hT).2 (hω₂ T hT).1 (hω₂ T hT).2
      (hM₁ T hT) (hM₂ T hT) (hP T hT).1 (hP T hT).2

/-- Loewner monotonicity holds across an arbitrary `T`-step time-varying CI-DKF window,
    including steps with dropped packets (`ω = 1`). -/
theorem ciIter2TV_mono {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M₁ M₂ : ℕ → Matrix n n ℝ) (ω₁ ω₂ : ℕ → ℝ)
    {Y Z : Matrix n n ℝ × Matrix n n ℝ} (T : ℕ)
    (hY0 : Y.1.PosDef ∧ Y.2.PosDef)
    (hω₁ : ∀ k < T, 0 ≤ ω₁ k ∧ ω₁ k ≤ 1)
    (hω₂ : ∀ k < T, 0 ≤ ω₂ k ∧ ω₂ k ≤ 1)
    (hM₁ : ∀ k < T, (M₁ k).PosSemidef)
    (hM₂ : ∀ k < T, (M₂ k).PosSemidef)
    (hPY : ∀ k < T,
      (kfPredict (A k) (Q k) (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).1⁻¹).PosDef ∧
      (kfPredict (A k) (Q k) (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).2⁻¹).PosDef)
    (hPZ : ∀ k < T,
      (kfPredict (A k) (Q k) (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Z).1⁻¹).PosDef ∧
      (kfPredict (A k) (Q k) (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Z).2⁻¹).PosDef)
    (h0 : LoewnerLE Y.1 Z.1 ∧ LoewnerLE Y.2 Z.2) :
    LoewnerLE (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Y).1 (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Z).1 ∧
    LoewnerLE (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Y).2 (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Z).2 := by
  induction T with
  | zero => exact h0
  | succ T ih =>
    have hlt : ∀ k < T, k < T + 1 := fun k hk => Nat.lt_succ_of_lt hk
    have hT : T < T + 1 := Nat.lt_succ_self T
    have hY_T := ciIter2TV_posDef A Q M₁ M₂ ω₁ ω₂ T hY0
      (fun k hk => hω₁ k (hlt k hk)) (fun k hk => hω₂ k (hlt k hk))
      (fun k hk => hM₁ k (hlt k hk)) (fun k hk => hM₂ k (hlt k hk))
      (fun k hk => hPY k (hlt k hk))
    have hmono_T := ih
      (fun k hk => hω₁ k (hlt k hk)) (fun k hk => hω₂ k (hlt k hk))
      (fun k hk => hM₁ k (hlt k hk)) (fun k hk => hM₂ k (hlt k hk))
      (fun k hk => hPY k (hlt k hk)) (fun k hk => hPZ k (hlt k hk))
    exact ciStep2_mono (A T) (Q T) (M₁ T) (M₂ T)
      (hω₁ T hT).1 (hω₁ T hT).2 (hω₂ T hT).1 (hω₂ T hT).2
      hY_T.1 hY_T.2 (hPZ T hT).1 (hPZ T hT).2 hmono_T.1 hmono_T.2

/-- Non-expansiveness of the Kalman covariance prediction step in the Loewner sandwich
    for any `c ≥ 1` and PSD process noise `Q`. -/
theorem loewnerClose_kfPredict_nonexpansive {n : Type*} [Fintype n]
    (A Q : Matrix n n ℝ) {c : ℝ} {P₁ P₂ : Matrix n n ℝ}
    (hQ : Q.PosSemidef) (hc : 1 ≤ c) (h : LoewnerClose c P₁ P₂) :
    LoewnerClose c (kfPredict A Q P₁) (kfPredict A Q P₂) := by
  unfold kfPredict
  have hlow : LoewnerLE (c⁻¹ • (A * P₁ * Aᵀ)) (A * P₂ * Aᵀ) := by
    have hm := kfPredict_mono A 0 h.1
    simp only [kfPredict, add_zero, Matrix.mul_smul, Matrix.smul_mul] at hm
    exact hm
  have hhigh : LoewnerLE (A * P₂ * Aᵀ) (c • (A * P₁ * Aᵀ)) := by
    have hm := kfPredict_mono A 0 h.2
    simp only [kfPredict, add_zero, Matrix.mul_smul, Matrix.smul_mul] at hm
    exact hm
  exact loewnerClose_add_psd hQ hc ⟨hlow, hhigh⟩

/-- Non-expansiveness of a single-step two-node CI-DKF update (including dropped packets). -/
theorem ciStep2_nonexpansive {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M₁ M₂ : Matrix n n ℝ) {ω₁ ω₂ c : ℝ}
    {Y Z : Matrix n n ℝ × Matrix n n ℝ}
    (hω₁0 : 0 ≤ ω₁) (hω₁1 : ω₁ ≤ 1) (hω₂0 : 0 ≤ ω₂) (hω₂1 : ω₂ ≤ 1)
    (hY₁ : Y.1.PosDef) (hY₂ : Y.2.PosDef)
    (hQ : Q.PosSemidef) (hM₁ : M₁.PosSemidef) (hM₂ : M₂.PosSemidef)
    (hP₁ : (kfPredict A Q Y.1⁻¹).PosDef) (hP₂ : (kfPredict A Q Y.2⁻¹).PosDef)
    (hc : 1 ≤ c)
    (h1 : LoewnerClose c Y.1 Z.1) (h2 : LoewnerClose c Y.2 Z.2) :
    LoewnerClose c (ciStep2 A Q M₁ M₂ ω₁ ω₂ Y).1 (ciStep2 A Q M₁ M₂ ω₁ ω₂ Z).1 ∧
    LoewnerClose c (ciStep2 A Q M₁ M₂ ω₁ ω₂ Y).2 (ciStep2 A Q M₁ M₂ ω₁ ω₂ Z).2 := by
  have hc_pos : 0 < c := lt_of_lt_of_le zero_lt_one hc
  have hs1 : LoewnerClose c (kfInfoStep A Q M₁ Y.1) (kfInfoStep A Q M₁ Z.1) := by
    unfold kfInfoStep
    exact loewnerClose_add_psd hM₁ hc
      (loewnerClose_inv hP₁ hc_pos
        (loewnerClose_kfPredict_nonexpansive A Q hQ hc (loewnerClose_inv hY₁ hc_pos h1)))
  have hs2 : LoewnerClose c (kfInfoStep A Q M₂ Y.2) (kfInfoStep A Q M₂ Z.2) := by
    unfold kfInfoStep
    exact loewnerClose_add_psd hM₂ hc
      (loewnerClose_inv hP₂ hc_pos
        (loewnerClose_kfPredict_nonexpansive A Q hQ hc (loewnerClose_inv hY₂ hc_pos h2)))
  exact ⟨loewnerClose_ciFuse2 hω₁0 hω₁1 hs1 hs2, loewnerClose_ciFuse2 hω₂0 hω₂1 hs2 hs1⟩

/-- Composed multi-step Loewner sandwich factor over a `T`-step window with per-step
    rates `α : ℕ → ℝ`: `c_T = 1 + (∏ k ∈ range T, α k) * (c - 1)`. -/
def windowFactor (α : ℕ → ℝ) (T : ℕ) (c : ℝ) : ℝ :=
  1 + (∏ k ∈ Finset.range T, α k) * (c - 1)

@[simp]
theorem windowFactor_zero (α : ℕ → ℝ) (c : ℝ) :
    windowFactor α 0 c = c := by
  simp [windowFactor]

theorem windowFactor_succ (α : ℕ → ℝ) (T : ℕ) (c : ℝ) :
    windowFactor α (T + 1) c = 1 + α T * (windowFactor α T c - 1) := by
  simp only [windowFactor, Finset.prod_range_succ]
  ring

theorem one_le_windowFactor {α : ℕ → ℝ} {T : ℕ} {c : ℝ}
    (hα : ∀ k < T, 0 ≤ α k) (hc : 1 ≤ c) :
    1 ≤ windowFactor α T c := by
  unfold windowFactor
  have hprod : 0 ≤ ∏ k ∈ Finset.range T, α k :=
    Finset.prod_nonneg (fun k hk => hα k (Finset.mem_range.mp hk))
  linarith [mul_nonneg hprod (sub_nonneg.mpr hc)]

/-- Strict contraction across the whole `T`-step window: if every step is non-expansive
    (`0 ≤ α k ≤ 1`) and **at least one** step strictly contracts (`α k₀ < 1`), then
    `windowFactor α T c < c` whenever `1 < c`. -/
theorem windowFactor_lt {α : ℕ → ℝ} {T : ℕ} {c : ℝ}
    (hc : 1 < c)
    (hα : ∀ k < T, 0 ≤ α k ∧ α k ≤ 1)
    (hstrict : ∃ k < T, α k < 1) :
    windowFactor α T c < c := by
  unfold windowFactor
  obtain ⟨k₀, hk₀T, hk₀_lt⟩ := hstrict
  have hmem : k₀ ∈ Finset.range T := Finset.mem_range.mpr hk₀T
  have hrest_le : ∏ k ∈ (Finset.range T).erase k₀, α k ≤ 1 := by
    have aux : ∀ s : Finset ℕ, (∀ k ∈ s, 0 ≤ α k ∧ α k ≤ 1) → ∏ k ∈ s, α k ≤ 1 := by
      intro s hs
      induction s using Finset.cons_induction with
      | empty => simp
      | cons a s ha ih =>
        rw [Finset.prod_cons]
        have ha_b := hs a (Finset.mem_cons_self a s)
        have hs_b : ∀ k ∈ s, 0 ≤ α k ∧ α k ≤ 1 := fun k hk => hs k (Finset.mem_cons_of_mem hk)
        have hih := ih hs_b
        have hnn : 0 ≤ ∏ k ∈ s, α k := Finset.prod_nonneg (fun k hk => (hs_b k hk).1)
        calc α a * ∏ k ∈ s, α k
            ≤ α a * 1 := mul_le_mul_of_nonneg_left hih ha_b.1
          _ = α a := mul_one _
          _ ≤ 1 := ha_b.2
    exact aux _ (fun k hk => hα k (Finset.mem_range.mp (Finset.mem_of_mem_erase hk)))
  have hprod_lt : ∏ k ∈ Finset.range T, α k < 1 := by
    rw [← Finset.mul_prod_erase (Finset.range T) α hmem]
    have hrest_nn : 0 ≤ ∏ k ∈ (Finset.range T).erase k₀, α k :=
      Finset.prod_nonneg (fun k hk => (hα k (Finset.mem_range.mp (Finset.mem_of_mem_erase hk))).1)
    calc α k₀ * ∏ k ∈ (Finset.range T).erase k₀, α k
        ≤ α k₀ * 1 := mul_le_mul_of_nonneg_left hrest_le (hα k₀ hk₀T).1
      _ = α k₀ := mul_one _
      _ < 1 := hk₀_lt
  have hmul : (∏ k ∈ Finset.range T, α k) * (c - 1) < 1 * (c - 1) :=
    mul_lt_mul_of_pos_right hprod_lt (sub_pos.mpr hc)
  linarith

/-- General multi-step contraction for time-varying / packet-drop CI-DKF:
    each step `k < T` is either a bounded-noise step with rate `α k = γ k / (γ k + 1)`
    or a merely non-expansive step with `α k = 1`. The `T`-step window contracts by
    `windowFactor α T c = 1 + (∏ k < T, α k) * (c - 1)`. -/
theorem ciIter2TV_contract_mixed {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M₁ M₂ : ℕ → Matrix n n ℝ) (ω₁ ω₂ α : ℕ → ℝ) {c : ℝ}
    {Y Z : Matrix n n ℝ × Matrix n n ℝ} (T : ℕ)
    (hω₁ : ∀ k < T, 0 ≤ ω₁ k ∧ ω₁ k ≤ 1)
    (hω₂ : ∀ k < T, 0 ≤ ω₂ k ∧ ω₂ k ≤ 1)
    (hQ : ∀ k < T, (Q k).PosSemidef)
    (hM₁ : ∀ k < T, (M₁ k).PosSemidef)
    (hM₂ : ∀ k < T, (M₂ k).PosSemidef)
    (hY0 : Y.1.PosDef ∧ Y.2.PosDef)
    (hP : ∀ k < T,
      (kfPredict (A k) (Q k) (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).1⁻¹).PosDef ∧
      (kfPredict (A k) (Q k) (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).2⁻¹).PosDef)
    (hstep : ∀ k < T,
      (∃ γ ≥ 0, α k = γ / (γ + 1) ∧
        LoewnerLE (A k * (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).1⁻¹ * (A k)ᵀ) (γ • Q k) ∧
        LoewnerLE (A k * (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).2⁻¹ * (A k)ᵀ) (γ • Q k)) ∨
      α k = 1)
    (hc : 1 ≤ c)
    (h0 : LoewnerClose c Y.1 Z.1 ∧ LoewnerClose c Y.2 Z.2) :
    LoewnerClose (windowFactor α T c)
      (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Y).1 (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Z).1 ∧
    LoewnerClose (windowFactor α T c)
      (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Y).2 (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Z).2 := by
  induction T with
  | zero =>
    simpa [windowFactor_zero, ciIter2TV] using h0
  | succ T ih =>
    have hlt : ∀ k < T, k < T + 1 := fun k hk => Nat.lt_succ_of_lt hk
    have hT : T < T + 1 := Nat.lt_succ_self T
    have hα_nn : ∀ k < T, 0 ≤ α k := by
      intro k hk
      rcases hstep k (hlt k hk) with ⟨γ, hγ, hαeq, _⟩ | hαeq
      · rw [hαeq]; exact div_nonneg hγ (by linarith)
      · rw [hαeq]; exact zero_le_one
    have hY_T := ciIter2TV_posDef A Q M₁ M₂ ω₁ ω₂ T hY0
      (fun k hk => hω₁ k (hlt k hk)) (fun k hk => hω₂ k (hlt k hk))
      (fun k hk => hM₁ k (hlt k hk)) (fun k hk => hM₂ k (hlt k hk))
      (fun k hk => hP k (hlt k hk))
    have hcT : 1 ≤ windowFactor α T c := one_le_windowFactor hα_nn hc
    have hclose_T := ih
      (fun k hk => hω₁ k (hlt k hk)) (fun k hk => hω₂ k (hlt k hk))
      (fun k hk => hQ k (hlt k hk))
      (fun k hk => hM₁ k (hlt k hk)) (fun k hk => hM₂ k (hlt k hk))
      (fun k hk => hP k (hlt k hk))
      (fun k hk => hstep k (hlt k hk))
    rw [windowFactor_succ]
    rcases hstep T hT with ⟨γ, hγ, hαeq, hb1, hb2⟩ | hαeq
    · rw [hαeq]
      exact ciStep2_strict_contract (A T) (Q T) (M₁ T) (M₂ T)
        (hω₁ T hT).1 (hω₁ T hT).2 (hω₂ T hT).1 (hω₂ T hT).2
        hY_T.1 hY_T.2 (hQ T hT) (hM₁ T hT) (hM₂ T hT)
        (hP T hT).1 (hP T hT).2 hcT hγ hclose_T.1 hclose_T.2 hb1 hb2
    · rw [hαeq]
      have heq : 1 + 1 * (windowFactor α T c - 1) = windowFactor α T c := by ring
      rw [heq]
      exact ciStep2_nonexpansive (A T) (Q T) (M₁ T) (M₂ T)
        (hω₁ T hT).1 (hω₁ T hT).2 (hω₂ T hT).1 (hω₂ T hT).2
        hY_T.1 hY_T.2 (hQ T hT) (hM₁ T hT) (hM₂ T hT)
        (hP T hT).1 (hP T hT).2 hcT hclose_T.1 hclose_T.2

/-- `ciIter2TV_contract`: when every step `k < T` in a time-varying / packet-drop window
    satisfies the bounded-noise condition with `γ k ≥ 0`, the `T`-step window contracts
    with the product rate `∏ k ∈ range T, (γ k / (γ k + 1))`. -/
theorem ciIter2TV_contract {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M₁ M₂ : ℕ → Matrix n n ℝ) (ω₁ ω₂ γ : ℕ → ℝ) {c : ℝ}
    {Y Z : Matrix n n ℝ × Matrix n n ℝ} (T : ℕ)
    (hω₁ : ∀ k < T, 0 ≤ ω₁ k ∧ ω₁ k ≤ 1)
    (hω₂ : ∀ k < T, 0 ≤ ω₂ k ∧ ω₂ k ≤ 1)
    (hQ : ∀ k < T, (Q k).PosSemidef)
    (hM₁ : ∀ k < T, (M₁ k).PosSemidef)
    (hM₂ : ∀ k < T, (M₂ k).PosSemidef)
    (hγ : ∀ k < T, 0 ≤ γ k)
    (hY0 : Y.1.PosDef ∧ Y.2.PosDef)
    (hP : ∀ k < T,
      (kfPredict (A k) (Q k) (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).1⁻¹).PosDef ∧
      (kfPredict (A k) (Q k) (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).2⁻¹).PosDef)
    (hb : ∀ k < T,
      LoewnerLE (A k * (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).1⁻¹ * (A k)ᵀ) (γ k • Q k) ∧
      LoewnerLE (A k * (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).2⁻¹ * (A k)ᵀ) (γ k • Q k))
    (hc : 1 ≤ c)
    (h0 : LoewnerClose c Y.1 Z.1 ∧ LoewnerClose c Y.2 Z.2) :
    LoewnerClose (windowFactor (fun k => γ k / (γ k + 1)) T c)
      (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Y).1 (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Z).1 ∧
    LoewnerClose (windowFactor (fun k => γ k / (γ k + 1)) T c)
      (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Y).2 (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Z).2 :=
  ciIter2TV_contract_mixed A Q M₁ M₂ ω₁ ω₂ (fun k => γ k / (γ k + 1)) T
    hω₁ hω₂ hQ hM₁ hM₂ hY0 hP
    (fun k hk => Or.inl ⟨γ k, hγ k hk, rfl, (hb k hk).1, (hb k hk).2⟩)
    hc h0

/-- Strict window contraction corollary: if a `T`-step time-varying / packet-drop window
    contains **even one** active bounded-noise step (`∃ k₀ < T, α k₀ < 1`), then the
    window contracts strictly (`c_T < c`) whenever `1 < c`. -/
theorem ciIter2TV_contract_strict_exists {n : Type*} [Fintype n] [DecidableEq n]
    (A Q M₁ M₂ : ℕ → Matrix n n ℝ) (ω₁ ω₂ α : ℕ → ℝ) {c : ℝ}
    {Y Z : Matrix n n ℝ × Matrix n n ℝ} (T : ℕ)
    (hω₁ : ∀ k < T, 0 ≤ ω₁ k ∧ ω₁ k ≤ 1)
    (hω₂ : ∀ k < T, 0 ≤ ω₂ k ∧ ω₂ k ≤ 1)
    (hQ : ∀ k < T, (Q k).PosSemidef)
    (hM₁ : ∀ k < T, (M₁ k).PosSemidef)
    (hM₂ : ∀ k < T, (M₂ k).PosSemidef)
    (hY0 : Y.1.PosDef ∧ Y.2.PosDef)
    (hP : ∀ k < T,
      (kfPredict (A k) (Q k) (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).1⁻¹).PosDef ∧
      (kfPredict (A k) (Q k) (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).2⁻¹).PosDef)
    (hstep : ∀ k < T,
      (∃ γ ≥ 0, α k = γ / (γ + 1) ∧
        LoewnerLE (A k * (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).1⁻¹ * (A k)ᵀ) (γ • Q k) ∧
        LoewnerLE (A k * (ciIter2TV A Q M₁ M₂ ω₁ ω₂ k Y).2⁻¹ * (A k)ᵀ) (γ • Q k)) ∨
      α k = 1)
    (hactive : ∃ k < T, α k < 1)
    (hc : 1 < c)
    (h0 : LoewnerClose c Y.1 Z.1 ∧ LoewnerClose c Y.2 Z.2) :
    ∃ c_T : ℝ, 1 ≤ c_T ∧ c_T < c ∧
      LoewnerClose c_T (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Y).1 (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Z).1 ∧
      LoewnerClose c_T (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Y).2 (ciIter2TV A Q M₁ M₂ ω₁ ω₂ T Z).2 := by
  have hα_bounds : ∀ k < T, 0 ≤ α k ∧ α k ≤ 1 := by
    intro k hk
    rcases hstep k hk with ⟨γ, hγ, hαeq, _⟩ | hαeq
    · rw [hαeq]
      have hpos : 0 < γ + 1 := by linarith
      exact ⟨div_nonneg hγ hpos.le, (div_le_one hpos).mpr (by linarith)⟩
    · rw [hαeq]; exact ⟨zero_le_one, le_rfl⟩
  have hclose := ciIter2TV_contract_mixed A Q M₁ M₂ ω₁ ω₂ α T
    hω₁ hω₂ hQ hM₁ hM₂ hY0 hP hstep hc.le h0
  exact ⟨windowFactor α T c,
    one_le_windowFactor (fun k hk => (hα_bounds k hk).1) hc.le,
    windowFactor_lt hc hα_bounds hactive,
    hclose.1, hclose.2⟩

end Matek
