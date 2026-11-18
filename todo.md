# TODO — Step 8: Interpret the tuned XGBoost model

## Where things stand
Steps 1–7 of `plan.md` are done in `main.py`:

| Test set | ROC-AUC | PR-AUC |
|---|---|---|
| Baseline | 0.653 | 0.276 |
| Tuned | 0.715 | 0.352 |

- At the F1-optimal threshold (0.214, picked from out-of-fold training predictions), Dead recall is 0.47, compared with 0.07 at the 0.5 threshold.
- The search picked `scale_pos_weight ≈ 1.04`, so predicted probabilities run low. The tuned threshold makes up for it.
- CV ROC-AUC was 0.749 and test ROC-AUC was 0.715. With only 123 Dead patients in the test set, a gap that size is normal.

Next is **Step 8: Interpret**: gain importance, a SHAP summary plot, and a sanity check against clinical knowledge. `shap` is **not installed** and not in `requirements.txt`.

---

## 1. Install SHAP
- [ ] `pip install shap`
- [ ] Add `shap` to `requirements.txt`, pinned to the version that installs (e.g. `shap==0.46.0`, which supports xgboost 2.1.x)

## 2. Add the interpretation block to `main.py`
Put it after the step 7 comparison table. It reuses `best_model` (the fitted Pipeline), `x_train`, and the `"preprocess"` / `"model"` step names.

- [ ] Add `import shap` with the other top-level imports
- [ ] Add the code below

```python
#step 8: interpret
pre = best_model.named_steps["preprocess"]
model = best_model.named_steps["model"]
#"num__Age" -> "Age", "nom__Estrogen Status_Positive" -> "Estrogen Status_Positive"
feature_names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]

#gain importance: average loss reduction from splits on each feature
#keys are f0, f1, ... because the pipeline feeds XGBoost a NumPy array
gain = model.get_booster().get_score(importance_type="gain")
importance = (pd.Series({feature_names[int(k[1:])]: v for k, v in gain.items()})
                .reindex(feature_names, fill_value=0).sort_values())
print("\nGain importance (top 10):")
print(importance.sort_values(ascending=False).head(10).round(2))

#SHAP on the training set: explains what the model learned without using the test set again
x_train_t = pd.DataFrame(pre.transform(x_train), columns=feature_names, index=x_train.index)
explainer = shap.TreeExplainer(model)
shap_values = explainer(x_train_t)

#mean |SHAP| ranking, plus the sign of each feature's effect (corr of value vs SHAP)
mean_abs = pd.Series(np.abs(shap_values.values).mean(axis=0), index=feature_names)
direction = pd.Series(
    [np.corrcoef(x_train_t[c], shap_values.values[:, i])[0, 1] if x_train_t[c].std() > 0 else 0
     for i, c in enumerate(feature_names)], index=feature_names)
print("\nMean |SHAP| (top 10) and direction (+ = higher value -> higher death risk):")
print(pd.DataFrame({"mean_abs_shap": mean_abs, "direction": direction})
        .sort_values("mean_abs_shap", ascending=False).head(10).round(3))

fig, ax = plt.subplots(figsize=(7, 6))
importance.plot.barh(ax=ax)
ax.set_title("XGBoost gain importance")
plt.tight_layout()

plt.figure()
shap.plots.beeswarm(shap_values, max_display=15, show=False)
plt.title("SHAP summary (training set)")
plt.tight_layout()
```

- [ ] Move the existing `plt.show()` (end of step 7) to the very end of the script, so all three figures open together and the first window doesn't block step 8

## 3. Sanity check (read the printed output by eye)
What to expect if the model learned real signal:
- [ ] **Strong:** `Reginol Node Positive`, `N Stage`, `6th Stage`, `T Stage` / `Tumor Size`, `Grade` (direction +), `Age` (direction +)
- [ ] **Protective (direction −):** `Estrogen Status_Positive`, `Progesterone Status_Positive`, `A Stage_Regional` (Distant is worse)
- [ ] **Weak:** `Race_*`, `Marital Status_*`
- [ ] Keep in mind that the stage features overlap: `6th Stage` is derived from T + N, `Tumor Size` tracks `T Stage`, and node counts track `N Stage`. Importance gets split between correlated columns, so a low rank for one of them does not mean the feature doesn't matter.
- [ ] `Regional Node Examined` often comes out with a negative direction (more nodes examined means more thorough surgery and better outcomes). That's plausible, not a bug.

## 4. Verify
- [ ] `python main.py`: steps 1–7 output is unchanged (same seeds), and the gain table, the SHAP table and three figures (ROC/PR, gain bar, beeswarm) appear
- [ ] Check the directions against the sanity-check list above
- [ ] Run `pytest`: the cleaning tests still pass (step 8 sits under `__main__`, so importing `main` is unaffected)

## 5. Housekeeping
- [ ] Tick the completed checkboxes for steps 1–8 in `plan.md`
- [ ] Next up: **Step 9 — Save and predict** (`joblib.dump`, `predict(new_data)` helper)
