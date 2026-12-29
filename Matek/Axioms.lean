import Matek.CoupledObs
import Matek.Scalar

/-! The build fails if a main theorem uses `sorry` or any axiom other than Lean's three standard
ones: `propext`, `Classical.choice` and `Quot.sound`. -/

open Lean Elab Command in
/-- Fails if one of the named theorems depends on an axiom that is not standard. -/
elab "#check_axioms " names:ident+ : command => do
  for name in names do
    let theoremName ← liftCoreM (realizeGlobalConstNoOverloadWithInfo name)
    for ax in ← liftCoreM (collectAxioms theoremName) do
      unless [``propext, ``Classical.choice, ``Quot.sound].contains ax do
        throwErrorAt name "{theoremName} depends on the axiom {ax}"

open Matek in
#check_axioms
  ci_info_posSemidef ciFuse2_mono kfPredict_mono infoUpdate_mono posDef_inv_anti kfInfoStep_mono
  ciFuse2_posDef ciStep2_posDef ciStep2_mono mulClose_inv scalarInfoUpdate_mulClose
  scalarCiFuse2_mulClose scalarPredict_strict_contract scalarInfoStep_contract loewnerClose_inv
  loewnerClose_add_psd loewnerClose_ciFuse2 loewnerClose_kfPredict_strict
  loewnerClose_kfInfoStep_strict contractionFactor_lt ciStep2_strict_contract ciFuse2_drop
  ciIter2TV_posDef ciIter2TV_mono loewnerClose_kfPredict_nonexpansive ciStep2_nonexpansive
  windowFactor_zero windowFactor_succ one_le_windowFactor windowFactor_lt ciIter2TV_contract_mixed
  ciIter2TV_contract ciIter2TV_contract_strict_exists ciFuseN_posSemidef ciFuseN_posDef
  ciFuseN_mono loewnerClose_ciFuseN ciStepN_posDef ciStepN_mono ciStepN_strict_contract
  kfInfoStep_zero_Q obsGramian_posSemidef infoTraj0_eq infoTraj0_obs_strict_contract
  ciStepN_nonexpansive ciIterNTV_posDef ciIterNTV_mono ciIterNTV_contract_mixed
  ciIterNTV_contract_strict_exists ciStepNTV_zero_Q_eq weightProd_isStochasticRow
  distObsGramian_posSemidef ciIterNTV_zero_Q_eq ciIterNTV_zero_Q_obs_strict_contract
