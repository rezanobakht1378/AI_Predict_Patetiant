import pandas as pd

root = r"D:\Projects\AI_Predict_Patetiant\oct\refactor\results\leakage_free"
s1 = pd.read_csv(root + r"\strategy1_oof_metrics.csv")
reg = pd.read_csv(root + r"\strategy2_regression_metrics.csv")
clf = pd.read_csv(root + r"\strategy2_classification_metrics.csv")
print("failures file empty:", open(root + r"\fit_failures.csv", encoding="utf-8").read().strip() == "")
print("s1 scenarios", sorted(s1.scenario.unique()))
print("s1 models", sorted(s1.model.unique()))
print("outcome levels", s1.outcome_level.unique().tolist())
print("reg scenarios", sorted(reg.scenario.unique()))
print("clf scenarios", sorted(clf.scenario.unique()))

primary = s1[s1.scenario.eq("S1_All_Data")].copy()
baselines = {"Majority_baseline", "Persistence_baseline"}
print("\n=== STRATEGY 1 S1 ===")
for (window, indicator), group in primary.groupby(["window", "indicator"], sort=False):
    level = group.outcome_level.iloc[0]
    n = int(group.n_children.max())
    counts = group.class_counts.iloc[0]
    maj = group[group.model.eq("Majority_baseline")].iloc[0]
    per = group[group.model.eq("Persistence_baseline")]
    models = group[~group.model.isin(baselines)]
    best = models.loc[models.macro_f1.idxmax()]
    per_f1 = float(per.macro_f1.iloc[0]) if len(per) else float("nan")
    per_n = int(per.n_children.iloc[0]) if len(per) else None
    auc = best.macro_ovr_auc
    print(
        f"{window} {indicator} {level} n={n} pers_n={per_n} counts={counts}"
    )
    print(
        f"  majority F1={maj.macro_f1:.3f} acc={maj.accuracy:.3f} | "
        f"persist F1={per_f1:.3f} | best {best.model} F1={best.macro_f1:.3f} "
        f"({best.macro_f1_fmt}) AUC={auc if pd.notna(auc) else 'NA'} "
        f"sens={best.macro_sensitivity:.3f} spec={best.macro_specificity:.3f} "
        f"deltaF1={best.macro_f1 - per_f1:+.3f}"
    )

print("\nbeats persistence (point F1)?")
beats = 0
total = 0
for (window, indicator), group in primary.groupby(["window", "indicator"], sort=False):
    per = group[group.model.eq("Persistence_baseline")]
    models = group[~group.model.isin(baselines)]
    if per.empty or models.empty:
        continue
    total += 1
    best = models.loc[models.macro_f1.idxmax()]
    if best.macro_f1 > float(per.macro_f1.iloc[0]):
        beats += 1
        # CI overlap?
        print(
            window, indicator, best.model,
            "best", round(best.macro_f1, 3), best.macro_f1_fmt,
            "pers", round(float(per.macro_f1.iloc[0]), 3), per.macro_f1_fmt.iloc[0],
        )
print("beats", beats, "of", total)

print("\n=== S5 vs S1 best F1 ===")
for (window, indicator), group in s1.groupby(["window", "indicator"], sort=False):
    def best_f1(scenario):
        g = group[group.scenario.eq(scenario) & ~group.model.isin(baselines)]
        if g.empty:
            return None
        row = g.loc[g.macro_f1.idxmax()]
        return f"{row.model} {row.macro_f1:.3f}"
    print(window, indicator, "S1", best_f1("S1_All_Data"), "S5", best_f1("S5_Base_Only"), "S4", best_f1("S4_Zscore_Only"))

print("\n=== STRATEGY 2 REG S1 ===")
preg = reg[reg.scenario.eq("S1_All_Data")]
for (window, indicator), group in preg.groupby(["window", "indicator"], sort=False):
    n = int(group.n_children.iloc[0])
    dt = int(group.delta_t_months.iloc[0])
    mean = group[group.model.eq("Mean_baseline")].iloc[0]
    zero = group[group.model.eq("Zero_change_baseline")].iloc[0]
    models = group[~group.model.isin(["Mean_baseline", "Zero_change_baseline"])]
    best_r = models.loc[models.r2.idxmax()]
    best_m = models.loc[models.mae.idxmin()]
    print(
        f"{window} {indicator} n={n} dt={dt} meanR2={mean.r2:.3f} meanMAE={mean.mae:.3f} "
        f"zeroR2={zero.r2:.3f} zeroMAE={zero.mae:.3f} | "
        f"bestR2 {best_r.model} {best_r.r2:.3f} ({best_r.r2_fmt}) MAE={best_r.mae:.3f} | "
        f"bestMAE {best_m.model} MAE={best_m.mae:.3f} R2={best_m.r2:.3f}"
    )

print("\n=== STRATEGY 2 CLF S1 ===")
pclf = clf[clf.scenario.eq("S1_All_Data")]
for (window, indicator), group in pclf.groupby(["window", "indicator"], sort=False):
    n = int(group.n_children.iloc[0])
    pos = int(group.n_positive.iloc[0])
    thr = group.threshold_z.iloc[0]
    maj = group[group.model.eq("Majority_baseline")].iloc[0]
    models = group[~group.model.isin(["Majority_baseline"])]
    best = models.loc[models.roc_auc.idxmax()]
    print(
        f"{window} {indicator} n={n} pos={pos}/{n} ({pos/n:.1%}) thr={thr} "
        f"majAUC={maj.roc_auc:.3f} sens={maj.sensitivity:.2f} spec={maj.specificity:.2f} | "
        f"best {best.model} AUC={best.roc_auc:.3f} ({best.roc_auc_fmt}) "
        f"sens={best.sensitivity:.3f} spec={best.specificity:.3f} F1={best.f1:.3f}"
    )

print("\nAUC > 0.60 count", int((pclf.loc[~pclf.model.eq("Majority_baseline"), "roc_auc"] > 0.60).sum()),
      "of", int((~pclf.model.eq("Majority_baseline")).sum()))
print("R2 > 0 count", int((preg.loc[~preg.model.isin(["Mean_baseline","Zero_change_baseline"]), "r2"] > 0).sum()))
print("R2 > mean baseline", end=" ")
better = 0
checked = 0
for (window, indicator), group in preg.groupby(["window", "indicator"], sort=False):
    mean_mae = float(group.loc[group.model.eq("Mean_baseline"), "mae"].iloc[0])
    models = group[~group.model.isin(["Mean_baseline", "Zero_change_baseline"])]
    checked += 1
    if models.mae.min() < mean_mae - 0.01:
        better += 1
        row = models.loc[models.mae.idxmin()]
        print(window, indicator, row.model, round(row.mae, 3), "vs", round(mean_mae, 3))
print("better MAE than mean by >0.01:", better, "of", checked)
