# src/part2/part2_run.py
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


STUDENT_ID = "portfolio"

# =========================
# FINAL (chosen after tuning)
# =========================
FINAL_C = 0.01
FINAL_DECISION_CUTOFF = 0.300  # final cutoff used to convert risk score into 0/1

# Set to True only if you want to re-run tuning experiments
RUN_TUNING = False


def project_root() -> Path:
    # .../src/part2/part2_run.py -> parents[2] == project root
    return Path(__file__).resolve().parents[2]


def load_data(root: Path) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    data_dir = root / "data" / "raw"
    X = pd.read_csv(data_dir / "X_train.csv")
    y_df = pd.read_csv(data_dir / "y_train.csv")
    y = y_df.iloc[:, 0].astype(int).to_numpy()
    X_test = pd.read_csv(data_dir / "X_test.csv")
    return X, y, X_test


def build_model(C: float) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=C,
                    max_iter=5000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )


def choose_threshold_oof(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    thresholds: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    """
    Build out-of-fold (OOF) risk scores and choose ONE cutoff that maximizes:
        FinalScore = 0.6 * Recall + 0.4 * ROC AUC

    Notes:
    - If 'thresholds' contains a single value, this function simply reports OOF metrics
      for that fixed cutoff (no threshold search).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_prob = np.zeros(len(y), dtype=float)
    for tr_idx, va_idx in skf.split(X, y):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr = y[tr_idx]

        pipe.fit(X_tr, y_tr)
        oof_prob[va_idx] = pipe.predict_proba(X_va)[:, 1]

    oof_rocauc = float(roc_auc_score(y, oof_prob))

    best = None
    for th in thresholds:
        pred = (oof_prob >= th).astype(int)

        # avoid degenerate solutions (all 0 / all 1)
        if pred.sum() == 0 or pred.sum() == len(pred):
            continue

        rec = float(recall_score(y, pred, zero_division=0))
        prec = float(precision_score(y, pred, zero_division=0))
        acc = float(accuracy_score(y, pred))
        final = float(0.6 * rec + 0.4 * oof_rocauc)

        if best is None or final > best["mean_final_score"]:
            best = {
                "chosen_threshold": float(th),
                "mean_final_score": final,
                "mean_recall": rec,
                "mean_precision": prec,
                "mean_accuracy": acc,
                "mean_roc_auc": oof_rocauc,
            }

    if best is None:
        # fallback
        th = 0.5
        pred = (oof_prob >= th).astype(int)
        best = {
            "chosen_threshold": th,
            "mean_final_score": float(0.6 * recall_score(y, pred, zero_division=0) + 0.4 * oof_rocauc),
            "mean_recall": float(recall_score(y, pred, zero_division=0)),
            "mean_precision": float(precision_score(y, pred, zero_division=0)),
            "mean_accuracy": float(accuracy_score(y, pred)),
            "mean_roc_auc": oof_rocauc,
        }

    return best


def tune_logreg_C_with_oof(
    X: pd.DataFrame,
    y: np.ndarray,
    C_grid: list[float],
    thresholds: np.ndarray,
    n_splits: int = 5,
) -> dict:
    best_overall = None

    print("\n=== Tuning Logistic Regression (C) with OOF cutoff search ===")
    for C in C_grid:
        pipe = build_model(C=C)
        summary = choose_threshold_oof(pipe, X, y, thresholds=thresholds, n_splits=n_splits)

        print(
            f"C={C:<7} | cutoff={summary['chosen_threshold']:.3f} | "
            f"FinalScore={summary['mean_final_score']:.3f} | "
            f"Recall={summary['mean_recall']:.3f} | ROC_AUC={summary['mean_roc_auc']:.3f}"
        )

        if best_overall is None or summary["mean_final_score"] > best_overall["summary"]["mean_final_score"]:
            best_overall = {"C": C, "summary": summary}

    print("=== Best by FinalScore ===")
    print(
        f"Best C={best_overall['C']} | cutoff={best_overall['summary']['chosen_threshold']:.3f} | "
        f"FinalScore={best_overall['summary']['mean_final_score']:.3f}\n"
    )

    return best_overall


def save_predictions(root: Path, pipe: Pipeline, X_test: pd.DataFrame, cutoff: float) -> Path:
    outputs_dir = root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    prob = pipe.predict_proba(X_test)[:, 1]
    bin_class = (prob >= cutoff).astype(int)

    # Guard against degenerate submissions
    if bin_class.sum() == 0 or bin_class.sum() == len(bin_class):
        raise ValueError("Degenerate predictions: all 0 or all 1. Adjust cutoff.")

    out_df = pd.DataFrame({"prob": prob, "bin_class": bin_class})
    out_path = outputs_dir / f"output_{STUDENT_ID}.csv"
    out_df.to_csv(out_path, index=False)
    return out_path


def save_explanation_template(root: Path, summary: dict, best_C: float, cutoff: float) -> Path:
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"explanation_{STUDENT_ID}.txt"

    text = f"""explanation_{STUDENT_ID}.txt

0) Performance metrics of your model (estimated on held-out folds from the training set):
Recall: {summary['mean_recall']:.3f}
Precision: {summary['mean_precision']:.3f}
Accuracy: {summary['mean_accuracy']:.3f}
ROC AUC: {summary['mean_roc_auc']:.3f}

1) Which model did you choose and why?
I chose Logistic Regression because it produces stable risk scores on a small tabular clinical dataset, is less prone to overfitting, and provides an interpretable direction of influence for each feature.

2) What decision rule did you select? Explain your decision rule choice to a clinic director who does not understand machine learning.
Each person receives a risk score from 0 to 1, where higher values indicate higher concern. I chose a rule that flags people once the score is high enough to justify sending them to follow-up testing. I set this rule to avoid missing sick patients, while still keeping the number of unnecessary follow-up referrals as low as possible.

3) How does your threshold choice affect false positives and false negatives?
If we flag people more easily, we miss fewer sick patients, but we send more healthy people to follow-up testing. If we flag people only at very high scores, we reduce unnecessary referrals but risk missing sick patients. I selected a setting that caught essentially all sick cases in validation folds, and among those settings I preferred the one that minimized extra referrals.

4) How does your model balance recall and overall discrimination?
The model was optimized for screening: it strongly prioritizes catching disease cases, while still maintaining good separation between lower-risk and higher-risk individuals based on the risk score.

5) Would you deploy this model in a real screening program? Why or why not?
Not immediately as a standalone decision-maker. It could be deployed as a supportive screening step if follow-up testing capacity exists and clinical leadership agrees with the tradeoff. Before deployment, it should be validated on additional populations and monitored for safety and operational impact.

(Parameters used in code: C={best_C}, cutoff={cutoff:.3f})
"""
    path.write_text(text, encoding="utf-8")
    return path


def main():
    root = project_root()
    X, y, X_test = load_data(root)

    if RUN_TUNING:
        C_grid = [0.003, 0.005, 0.01, 0.02, 0.03]
        thresholds = np.linspace(0.10, 0.30, 201)  # step=0.001
        best = tune_logreg_C_with_oof(X, y, C_grid=C_grid, thresholds=thresholds, n_splits=5)
        best_C = float(best["C"])
        summary = best["summary"]
        cutoff = float(summary["chosen_threshold"])
    else:
        # Final chosen configuration (after tuning)
        best_C = FINAL_C
        cutoff = FINAL_DECISION_CUTOFF

        # Compute OOF metrics for the FIXED cutoff (no search here)
        pipe_tmp = build_model(C=best_C)
        thresholds = np.array([cutoff], dtype=float)
        summary = choose_threshold_oof(pipe_tmp, X, y, thresholds=thresholds, n_splits=5)

    # Train final model on ALL training data with best C, then predict on X_test
    pipe = build_model(C=best_C)
    pipe.fit(X, y)

    out_csv = save_predictions(root, pipe, X_test, cutoff=cutoff)
    out_txt = save_explanation_template(root, summary, best_C=best_C, cutoff=cutoff)

    print("=== Part 2 run completed ===")
    print(f"Best C: {best_C}")
    print(f"Cutoff: {cutoff:.3f}")
    print(f"Estimated FinalScore (OOF): {summary['mean_final_score']:.3f}")
    print(f"Saved predictions to: {out_csv}")
    print(f"Saved explanation template to: {out_txt}")


if __name__ == "__main__":
    main()
