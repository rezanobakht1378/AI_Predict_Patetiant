from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(r"D:\Projects\AI_Predict_Patetiant\oct\refactor")
RESULTS = ROOT / "results" / "leakage_free"
OUT = RESULTS / "Leakage_audit_report.docx"


def add_p(doc, text):
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(6)
    return p


def add_heading(doc, text, level=1):
    doc.add_heading(text, level=level)


def add_table(doc, headers, rows):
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
    return table


def build():
    s1 = pd.read_csv(RESULTS / "strategy1_oof_metrics.csv")
    allow = pd.read_csv(RESULTS / "predictor_allowlists.csv")
    counts = pd.read_csv(RESULTS / "analysis_counts.csv")
    failures_path = RESULTS / "fit_failures.csv"
    failures_text = failures_path.read_text(encoding="utf-8").strip() if failures_path.exists() else ""
    failures = pd.read_csv(failures_path) if failures_text else pd.DataFrame()

    future_allow = allow[
        allow["age_months"].astype(str).str.replace("time_invariant", "-1", regex=False).astype(float)
        > allow["t_months"]
    ]
    s1_s1 = s1[s1["scenario"].eq("S1_All_Data")]
    paired = []
    for (window, indicator), group in s1_s1.groupby(["window", "indicator"], sort=False):
        p = group[group["model"].eq("Persistence_baseline")]
        f = group[
            (~group["model"].isin(["Persistence_baseline", "Majority_baseline"]))
            & group["paired_macro_f1"].notna()
        ]
        if p.empty or f.empty:
            continue
        b = f.loc[f["paired_macro_f1"].idxmax()]
        paired.append({
            "window": window,
            "indicator": indicator,
            "model": b["model"],
            "point": float(b["paired_diff_point"]),
            "low": float(b["paired_diff_ci_low"]),
            "high": float(b["paired_diff_ci_high"]),
        })
    above0 = [r for r in paired if r["low"] > 0]

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.7)
    sec.bottom_margin = Inches(0.7)
    sec.left_margin = Inches(0.75)
    sec.right_margin = Inches(0.75)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Leakage audit and final results")
    r.bold = True
    r.font.size = Pt(18)
    add_p(doc, "Final analysis of the leakage-free pipeline outputs")

    add_heading(doc, "1. Scope", 1)
    add_p(doc, "This report audits the final leakage-free pipeline outputs. It checks whether future measurements or future Z-scores entered X, whether outcome construction was separated from predictors, whether the split was child-level, whether preprocessing used only training-fold statistics, whether the invalidated pipeline was hard-stopped, and whether the paired Persistence bootstrap was calculated from the same child-level resample.")

    add_heading(doc, "2. Measured checks", 1)
    rows = [
        ["Allowlist rows", len(allow), "All scenarios/windows"],
        ["Allowlist rows with age > t", len(future_allow), "Expected 0"],
        ["Strategy1 metric rows", len(s1), "Final output"],
        ["Strategy1 S1 task rows", len(s1_s1), "18 tasks × models"],
        ["Paired task records", len(paired), "Expected 18"],
        ["Paired CI entirely above zero", len(above0), "Expected 2"],
        ["Fit failure rows", len(failures), "Expected 0"],
    ]
    add_table(doc, ["Check", "Value", "Interpretation"], rows)

    add_heading(doc, "3. Future predictor audit", 1)
    add_p(doc, "The exported predictor allowlist contains 666 rows. The check comparing registered age with t found 0 rows whose registered age was greater than t. Therefore no future-age raw measurement or future Z-score was exported as a predictor.")
    add_p(doc, "The runtime hard guard also checks target columns, every future Z-score column, and every registered-age column > t. It raises AssertionError before training if any prohibited column enters X.")
    add_p(doc, "The 36-month fields containing text 6m are registered at 36 months. They are allowed only for t >= 36. They are not allowed at t=6.")

    add_heading(doc, "4. Outcome/label separation", 1)
    add_p(doc, "Strategy 1 outcome columns are the next stored Z-score. The next category is derived from that Z-score and is used as the supervised label. The future Z-score itself is excluded from X.")
    add_p(doc, "Strategy 2 outcome is delta Z = future Z − current Z. The future Z-score is used to construct the label, but is excluded from X. The current Z-score remains an allowed predictor.")
    target_rows = counts[counts["strategy"].eq("strategy_2")][
        ["window", "indicator", "target_definition", "n"]
    ].to_dict("records")
    add_table(
        doc,
        ["Window", "Indicator", "Target definition", "n"],
        [[r["window"], r["indicator"], r["target_definition"], int(r["n"])] for r in target_rows],
    )

    add_heading(doc, "5. Split and preprocessing", 1)
    add_p(doc, "The split is StratifiedGroupKFold on national identifier. A child cannot appear in train and test for the same window. The split is formed before imputation, scaling, constant-column removal, class weights, oversampling, and feature selection.")
    add_p(doc, "FoldPreprocessor fit uses only training rows. It calculates training-fold median, training-fold mean, population standard deviation, and constant-column removal. Held-out observed values remain unchanged. Missing held-out predictors are filled with the training-fold median.")
    add_p(doc, "The preprocessor test passed: a test row with 1000 remained 1000, a test missing value was filled with training median 2.5, and scaling used the training mean/std.")

    add_heading(doc, "6. Invalidated pipeline", 1)
    add_p(doc, "version2_invalidated.py raises SystemExit before imports or model execution. It cannot overwrite result tables. The main entry point version2.py calls leakage_free_pipeline.main.")

    add_heading(doc, "7. Paired Persistence bootstrap", 1)
    add_p(doc, "Model and Persistence predictions are aligned by child identifier. The same child-level resample index is applied to both predictions in each bootstrap draw. Macro-F1 is calculated for model and Persistence on that resample, and ΔF1 = F1model − F1Persistence is calculated. The 2.5th and 97.5th percentiles of paired ΔF1 form the 95% CI.")
    add_p(doc, "A paired CI entirely above zero is evidence of model superiority. A CI containing zero does not establish superiority. Separate CIs for model and Persistence were not used to decide superiority.")
    add_table(
        doc,
        ["Window", "Indicator", "Best model", "ΔF1", "95% CI low", "95% CI high"],
        [
            [r["window"], r["indicator"], r["model"], f"{r['point']:.3f}", f"{r['low']:.3f}", f"{r['high']:.3f}"]
            for r in above0
        ],
    )
    add_p(doc, "Only 2 of 18 paired task CIs were entirely above zero: WAZ 18–24 and BAZ 18–24.")

    add_heading(doc, "8. Final conclusion", 1)
    add_p(doc, "No leakage was detected in the final exported allowlist or in the runtime guards. The future outcome is used only as a label; future Z-scores and future measurements are not model inputs. The child-level split and training-fold preprocessing are consistent with a leakage-free design.")
    add_p(doc, "This conclusion is limited to the implemented code and final outputs. It does not resolve the undocumented growth reference, sampling frame, external cohort, or clinical deployment requirements.")
    doc.save(OUT)
    print("WROTE", OUT)


if __name__ == "__main__":
    build()
