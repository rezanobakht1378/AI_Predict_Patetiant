from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from openpyxl import load_workbook


ROOT = Path(r"D:\Projects\AI_Predict_Patetiant\oct\refactor")
RESULTS = ROOT / "results" / "leakage_free"
OUT = RESULTS / "Complete_scientific_report.docx"
TECH = RESULTS / "Technical_implementation_report.docx"
FIGDIR = RESULTS / "complete_report_figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

WINDOW = {
    "birth_to_6m": "Birth to 6 months",
    "m6_to_12m": "6 to 12 months",
    "m12_to_18m": "12 to 18 months",
    "m18_to_24m": "18 to 24 months",
    "m24_to_36m": "24 to 36 months",
    "m36_to_48m": "36 to 48 months",
}
IND = {"HAZ": "Height-for-age", "WAZ": "Weight-for-age", "BAZ": "BMI-for-age"}
MODEL = {
    "Multinomial_Logistic": "Multinomial logistic",
    "Random_Forest": "Random forest",
    "Support_Vector_Classifier": "SVC",
    "Neural_Network_MLP": "MLP",
    "KNN": "KNN",
    "XGBoost": "XGBoost",
    "OLS_AIC": "OLS (AIC)",
    "OLS_BIC": "OLS (BIC)",
    "Gradient_Boosting_Regression": "Gradient boosting",
    "Random_Forest_Regression": "Random forest",
    "SVR": "SVR",
    "Linear_Regression": "Linear regression",
}


def fmt(x, d=3):
    return "-" if pd.isna(x) else f"{float(x):.{d}f}"


def ci(low, high, d=3):
    return f"{fmt(low, d)} to {fmt(high, d)}"


def add_heading(doc, text, level=1):
    doc.add_heading(text, level=level)


def add_p(doc, text, bold_prefix=None):
    p = doc.add_paragraph()
    if bold_prefix and text.startswith(bold_prefix):
        r = p.add_run(bold_prefix)
        r.bold = True
        p.add_run(text[len(bold_prefix):])
    else:
        p.add_run(text)
    p.paragraph_format.space_after = Pt(6)
    return p


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for j, h in enumerate(headers):
        table.rows[0].cells[j].text = str(h)
    for row in rows:
        cells = table.add_row().cells
        for j, value in enumerate(row):
            cells[j].text = "" if value is None else str(value)
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for run in p.runs:
                    run.font.size = Pt(8)
    if widths:
        for row in table.rows:
            for cell, width in zip(row.cells, widths):
                cell.width = Inches(width)
    return table


def add_figure(doc, path, caption, width=6.6):
    doc.add_picture(str(path), width=Inches(width))
    p = doc.add_paragraph(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].italic = True
    p.runs[0].font.size = Pt(9)


def table1_rows():
    wb = load_workbook(ROOT / "Table1_Study_participants_characteristics_corrected.xlsx", data_only=True)
    ws = wb["Table 1"]
    rows = []
    for r in range(2, ws.max_row + 1):
        vals = [ws.cell(r, c).value for c in range(1, 6)]
        if vals[0] is not None:
            rows.append(vals)
    return rows


def make_figure1():
    df = pd.read_csv(ROOT / "Table2_longitudinal_zscores_corrected.csv")
    age_order = ["Birth", "6 months", "12 months", "18 months", "24 months", "36 months", "48 months"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=False)
    colors = {"Healthy": "#1f4e79", "Malnourished": "#c45911"}
    for ax, ind in zip(axes, ["HAZ", "WAZ", "BAZ"]):
        sub = df[df["indicator"].eq(ind)]
        for group in ["Healthy", "Malnourished"]:
            g = sub[(sub["row_type"].eq("group")) & (sub["group"].eq(group))]
            g = g.set_index("age").loc[age_order]
            x = np.arange(len(age_order))
            ax.plot(x, g["median"], marker="o", label=group, color=colors[group])
            ax.fill_between(x, g["q1"], g["q3"], alpha=0.18, color=colors[group])
            counts = " | ".join(str(int(n)) for n in g["n_valid"])
            ax.text(0.5, -0.22, counts, transform=ax.transAxes, ha="center", fontsize=7)
        ax.axhline(-2, ls="--", c="gray", lw=1)
        ax.set_title(IND[ind])
        ax.set_xticks(np.arange(len(age_order)))
        ax.set_xticklabels(["Birth", "6", "12", "18", "24", "36", "48"])
        ax.set_ylabel("Z-score")
    axes[0].legend(frameon=False)
    fig.suptitle("Age-specific median Z-scores by group")
    fig.text(0.5, 0.01, "Numbers under each panel: healthy | malnourished valid observations", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    path = FIGDIR / "Figure1_age_specific_zscores.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def make_paired_figure():
    s1 = pd.read_csv(RESULTS / "strategy1_oof_metrics.csv")
    x = s1[s1["scenario"].eq("S1_All_Data")]
    rows = []
    for (w, i), g in x.groupby(["window", "indicator"], sort=False):
        p = g[g["model"].eq("Persistence_baseline")]
        f = g[(~g["model"].isin(["Persistence_baseline", "Majority_baseline"])) & g["paired_macro_f1"].notna()]
        if p.empty or f.empty:
            continue
        b = f.loc[f["paired_macro_f1"].idxmax()]
        rows.append((WINDOW[w] + "\n" + IND[i], b["paired_diff_point"], b["paired_diff_ci_low"], b["paired_diff_ci_high"]))
    labels, points, lows, highs = zip(*rows)
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.errorbar(points, y, xerr=[np.array(points)-np.array(lows), np.array(highs)-np.array(points)], fmt="o", capsize=3)
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Paired ΔF1 = F1model − F1Persistence")
    ax.set_title("Paired 95% confidence intervals for model superiority")
    fig.tight_layout()
    path = FIGDIR / "Figure5_paired_delta_f1.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def make_roc_figure():
    d = pd.read_csv(RESULTS / "strategy2_classification_metrics.csv")
    x = d[d["scenario"].eq("S1_All_Data") & d["model"].ne("Majority_baseline")]
    rows = []
    for (w, i), g in x.groupby(["window", "indicator"], sort=False):
        b = g.loc[g["roc_auc"].idxmax()]
        rows.append((WINDOW[w] + "\n" + IND[i], b["roc_auc"], b["roc_auc_ci_low"], b["roc_auc_ci_high"]))
    labels, points, lows, highs = zip(*rows)
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.errorbar(points, y, xerr=[np.array(points)-np.array(lows), np.array(highs)-np.array(points)], fmt="o", capsize=3)
    ax.axvline(0.5, color="black", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("ROC-AUC")
    ax.set_title("Best large-change classifier in each task")
    fig.tight_layout()
    path = FIGDIR / "Figure4_large_change_roc_auc.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def build_article():
    s1 = pd.read_csv(RESULTS / "strategy1_oof_metrics.csv")
    reg = pd.read_csv(RESULTS / "strategy2_regression_metrics.csv")
    cls = pd.read_csv(RESULTS / "strategy2_classification_metrics.csv")
    fig1 = make_figure1()
    fig2 = RESULTS / "strategy1_macro_f1_S1.png"
    fig3 = RESULTS / "strategy2_mae_per_month_S1.png"
    fig4 = make_roc_figure()
    fig5 = make_paired_figure()

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.7)
    sec.bottom_margin = Inches(0.7)
    sec.left_margin = Inches(0.75)
    sec.right_margin = Inches(0.75)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Leakage-free longitudinal growth prediction in Larestan children")
    r.bold = True
    r.font.size = Pt(18)
    add_p(doc, "A complete scientific report based on the executed leakage-free pipeline")
    add_heading(doc, "Abstract", 1)
    add_p(doc, "Background: Routine child-health records contain longitudinal anthropometric measurements, but predictive claims require that the model use only information known at the index visit. Objective: To evaluate next-visit nutritional category, change in Z-score, and large-change classification using a leakage-free child-level pipeline. Methods: The 504-child data-oct.csv file was used. Predictors were restricted by explicit registered age; the next-visit Z-score was excluded; preprocessing was fitted inside training folds; and the split was stratified by national identifier. Results: Across 18 Strategy 1 tasks, the best fitted model had a higher point estimate than Persistence in 7 tasks. A paired 95% CI for ΔF1 = F1model − F1Persistence was entirely above zero in 2 of 18 tasks: WAZ 18–24 months and BAZ 18–24 months. In all remaining tasks, the paired interval included zero or did not show superiority. Strategy 2 regression was weak after the first six months. Conclusion: The leakage-free analysis does not support a general claim that fitted models outperform Persistence. External validation and a documented growth reference remain required.")
    add_heading(doc, "1. Introduction", 1)
    add_p(doc, "Growth monitoring is repeated over time. A clinically useful model should predict a later category or change from information available at the index visit. This report evaluates the executed leakage-free pipeline and separates the target from the predictors. It does not claim clinical deployment.")
    add_heading(doc, "2. Methods", 1)
    add_heading(doc, "2.1 Data and cohort", 2)
    add_p(doc, "The analytic unit was the child. The source file contained 504 rows and 504 distinct national identifiers. The 504-child file was not modified. The healthy/malnourished group comparison was descriptive; the predictive pipeline did not use the group label as a target.")
    add_heading(doc, "2.2 Leakage control and future-data restriction", 2)
    add_p(doc, "For a prediction at age t, predictors were selected from an explicit allowlist whose registered age was t or earlier, plus time-invariant baseline fields. Column names were not searched for an age token. The next-visit Z-score was excluded from its own category outcome and from its own change outcome. Future raw height, weight, BMI, and Z-score columns were not predictors. The 36-month fields containing text 6m were explicitly registered at age 36 and entered only when t was at least 36 months.")
    add_p(doc, "The future outcome was used only as the supervised label. A future Z-score may be the target label, but it was never an input feature. For Strategy 1, the next category was derived from the future Z-score. For Strategy 2, delta Z was calculated as future Z minus current Z, but the future Z value was not included in X.")
    add_p(doc, "Imputation and DeltaZ columns were excluded. Linear interpolation and category-specific mean change from 36 to 48 months were not used. Missing predictors were imputed only inside the training fold with the training-fold median. Missing outcomes were left missing.")
    add_heading(doc, "2.3 Validation", 2)
    add_p(doc, "Stratified group cross-validation was performed on national identifier, with random state 42. The split was formed before imputation, scaling, constant-column removal, class weights, oversampling, and feature selection. Preprocessing statistics came from the training fold only.")
    add_heading(doc, "2.4 Paired Persistence comparison", 2)
    add_p(doc, "Persistence predicted that the next category equalled the current category and was scored only for children with an observed current category. Model and Persistence predictions were aligned by child identifier. In each bootstrap draw, the same child-level resample index was applied to both predictions. Macro-F1 was calculated for both methods and ΔF1 = F1model − F1Persistence was calculated. The 2.5th and 97.5th percentiles of the paired ΔF1 distribution formed the 95% CI.")
    add_heading(doc, "2.5 Statistical analysis", 2)
    add_p(doc, "The primary comparison was the paired 95% CI for ΔF1. A CI entirely above zero was evidence of model superiority. A CI containing zero did not establish statistical superiority. Separate CIs for model and Persistence were not used to decide superiority.")
    add_heading(doc, "3. Results", 1)
    add_heading(doc, "3.1 Participant characteristics", 2)
    add_p(doc, "Table 1 shows the participant characteristics. The 504-child analytic file contained 293 healthy and 211 malnourished children.")
    add_table(doc, ["Variable", "Total", "Healthy", "Malnourished", "P"], table1_rows())
    add_figure(doc, fig1, "Figure 1. Age-specific median Z-scores. Counts are valid observations: healthy | malnourished.")
    add_heading(doc, "3.2 Longitudinal Z-scores", 2)
    add_p(doc, "Table 2 reports the age-specific median and IQR. The counts are valid observations after exclusion of absolute Z-score values above 8.")
    table2 = pd.read_csv(ROOT / "Table2_longitudinal_zscores_corrected.csv")
    rows2 = []
    for age in ["Birth", "6 months", "12 months", "18 months", "24 months", "36 months", "48 months"]:
        vals = [age]
        for ind in ["HAZ", "WAZ", "BAZ"]:
            sub = table2[(table2["indicator"].eq(ind)) & (table2["age"].eq(age)) & (table2["row_type"].eq("group"))]
            h = sub[sub["group"].eq("Healthy")].iloc[0]
            m = sub[sub["group"].eq("Malnourished")].iloc[0]
            vals.append(f"{fmt(h['median'])} [{fmt(h['q1'])}, {fmt(h['q3'])}] (n={int(h['n_valid'])})")
            vals.append(f"{fmt(m['median'])} [{fmt(m['q1'])}, {fmt(m['q3'])}] (n={int(m['n_valid'])})")
        rows2.append(vals)
    add_table(doc, ["Age", "HAZ H", "HAZ M", "WAZ H", "WAZ M", "BAZ H", "BAZ M"], rows2)
    add_heading(doc, "3.3 Persistence comparison", 2)
    add_p(doc, "The best fitted model had a higher point estimate than Persistence in 7 of 18 tasks. A paired 95% CI for ΔF1 was entirely above zero in 2 of 18 tasks: WAZ 18–24 months and BAZ 18–24 months.")
    add_figure(doc, fig2, "Figure 2. Out-of-fold macro-F1 for the primary predictor set.")
    add_figure(doc, fig5, "Figure 5. Paired 95% confidence intervals for ΔF1.")
    table3 = []
    x = s1[s1["scenario"].eq("S1_All_Data")]
    for (w, i), g in x.groupby(["window", "indicator"], sort=False):
        p = g[g["model"].eq("Persistence_baseline")]
        f = g[(~g["model"].isin(["Persistence_baseline", "Majority_baseline"])) & g["paired_macro_f1"].notna()]
        if p.empty or f.empty:
            continue
        b = f.loc[f["paired_macro_f1"].idxmax()]
        pr = p.iloc[0]
        table3.append([WINDOW[w], IND[i], int(b["n_children"]), MODEL.get(b["model"], b["model"]), fmt(b["paired_macro_f1"]), fmt(b["paired_diff_point"]), ci(b["paired_diff_ci_low"], b["paired_diff_ci_high"]), fmt(pr["macro_f1"]), ci(pr["macro_f1_ci_low"], pr["macro_f1_ci_high"])])
    add_table(doc, ["Window", "Indicator", "n", "Best model", "Paired F1", "ΔF1", "95% CI ΔF1", "Persistence", "Persistence CI"], table3)
    add_heading(doc, "3.4 Change in Z-score", 2)
    add_p(doc, "Strategy 2 regression was weak after the first six months. The first-six-month models showed some explanation of change, but individual errors remained large.")
    add_figure(doc, fig3, "Figure 3. MAE per month for delta Z.")
    table4 = []
    x = reg[reg["scenario"].eq("S1_All_Data")]
    for (w, i), g in x.groupby(["window", "indicator"], sort=False):
        b = g.loc[g["r2"].idxmax()]
        table4.append([WINDOW[w], IND[i], int(b["n_children"]), MODEL.get(b["model"], b["model"]), fmt(b["r2"]), ci(b["r2_ci_low"], b["r2_ci_high"]), fmt(b["rmse"]), ci(b["rmse_ci_low"], b["rmse_ci_high"]), fmt(b["mae"]), ci(b["mae_ci_low"], b["mae_ci_high"])])
    add_table(doc, ["Window", "Indicator", "n", "Best model", "R2", "R2 CI", "RMSE", "RMSE CI", "MAE", "MAE CI"], table4)
    add_heading(doc, "3.5 Large-change classification", 2)
    add_p(doc, "The large-change threshold was 0.67 Z for 6-month intervals and 1.34 Z for 12-month intervals. It was a study rule.")
    add_figure(doc, fig4, "Figure 4. Best ROC-AUC for large-change classification.")
    table5 = []
    x = cls[cls["scenario"].eq("S1_All_Data") & cls["model"].ne("Majority_baseline")]
    for (w, i), g in x.groupby(["window", "indicator"], sort=False):
        b = g.loc[g["roc_auc"].idxmax()]
        table5.append([WINDOW[w], IND[i], int(b["n_children"]), MODEL.get(b["model"], b["model"]), fmt(b["roc_auc"]), ci(b["roc_auc_ci_low"], b["roc_auc_ci_high"]), fmt(b["sensitivity"]), fmt(b["specificity"]), fmt(b["f1"])])
    add_table(doc, ["Window", "Indicator", "n", "Best model", "ROC-AUC", "CI", "Sensitivity", "Specificity", "F1"], table5)
    add_heading(doc, "4. Discussion", 1)
    add_p(doc, "The paired bootstrap analysis addresses the statistical error in the earlier comparison. Overlap or non-overlap of two independent CIs is not a direct test of model versus Persistence. The paired CI for ΔF1 is the appropriate test. Only WAZ 18–24 and BAZ 18–24 had a paired CI entirely above zero.")
    add_p(doc, "Future-data leakage was prevented by the explicit allowlist and target exclusion. The future outcome was used only as a label. Future Z-scores and future raw measurements were not predictors. The 36-month fields containing 6m were explicitly age-registered at 36.")
    add_p(doc, "The 504-child file was internal validation. External validation, a documented growth reference, and a documented sampling frame remain required.")
    add_heading(doc, "5. Conclusion", 1)
    add_p(doc, "The leakage-free pipeline provides a valid temporal structure, but it does not support a general claim of model superiority over Persistence. Statistical superiority was established by paired ΔF1 CI in only 2 of 18 tasks.")
    add_heading(doc, "Declarations", 1)
    add_p(doc, "Ethics approval, consent, funding, conflict of interest, author roles, and data availability statements require author confirmation.")
    doc.save(OUT)


def build_technical():
    doc = Document()
    add_heading(doc, "Technical implementation report", 1)
    add_p(doc, "This report describes how the leakage-free pipeline was implemented and how future data were prevented from entering the model.")
    add_heading(doc, "1. Code entry point", 2)
    add_p(doc, "version2.py imports main from leakage_free_pipeline.py. Running version2.py executes the leakage-free pipeline. version2_invalidated.py is rejected and stops immediately.")
    add_heading(doc, "2. Explicit predictor allowlist", 2)
    add_p(doc, "For each window, predictor columns are selected from an explicit allowlist. Each column has a registered age. A column is allowed only if its registered age is <= t. Baseline fields are time-invariant. No age-token substring search is used.")
    add_p(doc, "The 36-month fields ht_36m_zscore, BMI_36m_zscore, height_36m_cm, and weight_36m_g contain text 6m. They are registered at age 36, not 6. They enter only windows with t >= 36.")
    add_heading(doc, "3. Future outcome versus future predictor", 2)
    add_p(doc, "A future Z-score is used only as the supervised outcome label. In Strategy 1, the next category is derived from the future Z-score. In Strategy 2, delta Z = future Z − current Z. The future Z-score is never placed in X.")
    add_p(doc, "Future raw height, weight, BMI, and Z-score columns are excluded by the age allowlist. The next-visit Z-score is explicitly excluded from its own outcome and change target.")
    add_heading(doc, "4. Split and preprocessing", 2)
    add_p(doc, "The split is stratified group cross-validation on national identifier. The split is formed before imputation, scaling, constant-column removal, class weights, oversampling, and feature selection.")
    add_p(doc, "Missing predictors are imputed with the training-fold median. The training-fold mean and population standard deviation are used for standardisation. Held-out values are not used to calculate preprocessing statistics.")
    add_heading(doc, "5. Outcome construction", 2)
    add_p(doc, "Stored Z-scores with absolute value > 8 are set to missing. Missing outcomes are not imputed. A child is omitted from a window when either required Z-score is missing.")
    add_p(doc, "Imputation and DeltaZ columns are excluded. Linear interpolation and category-specific mean change from 36 to 48 months are not used.")
    add_heading(doc, "6. Paired bootstrap", 2)
    add_p(doc, "Model and Persistence predictions are aligned by child identifier. In each bootstrap draw, the same child-level resample index is applied to both methods. Macro-F1 is calculated for both, and ΔF1 is calculated. The 95% CI is the 2.5th to 97.5th percentile of paired ΔF1.")
    add_heading(doc, "7. Outputs", 2)
    add_p(doc, "The pipeline writes strategy1_oof_metrics.csv, strategy2_regression_metrics.csv, strategy2_classification_metrics.csv, predictor_allowlists.csv, aic_bic_selected_features.csv, analysis_counts.csv, fit_failures.csv, cleaning_log.csv, the Excel workbook, figures, and the report DOCX.")
    add_heading(doc, "8. Technical conditions", 2)
    add_p(doc, "Python 3.14, pandas, NumPy, SciPy, statsmodels, scikit-learn, XGBoost, matplotlib, openpyxl, and python-docx were used. The source CSV was not overwritten.")
    doc.save(TECH)


if __name__ == "__main__":
    build_article()
    build_technical()
    print("WROTE", OUT)
    print("WROTE", TECH)
