import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve
)
from sklearn.tree import DecisionTreeClassifier

from src.utils.config import DATA_DIR, OUTPUTS_DIR, RANDOM_STATE


# =========================
# Helpers
# =========================

def load_data():
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv")

    # y יכול להגיע כ-DataFrame עם עמודה אחת
    if isinstance(y_train, pd.DataFrame):
        if y_train.shape[1] == 1:
            y_train = y_train.iloc[:, 0]
        else:
            # אם יש יותר מעמודה אחת - ניקח את הראשונה (אלא אם אתה יודע אחרת)
            y_train = y_train.iloc[:, 0]

    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    return X_train, y_train, X_test


def ensure_dirs():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "figures").mkdir(parents=True, exist_ok=True)


def plot_auc_vs_depth(depths, auc_train, auc_test, save_path):
    plt.figure()
    plt.plot(depths, auc_train, label="Train ROC AUC")
    plt.plot(depths, auc_test, label="Test ROC AUC")
    plt.xlabel("max_depth")
    plt.ylabel("ROC AUC")
    plt.title("ROC AUC vs Tree Depth")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def plot_roc_with_thresholds(y_true, y_prob, save_path):
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label="ROC curve")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")

    # לסמן ספים נבחרים
    wanted = np.arange(0.1, 1.01, 0.1)
    for w in wanted:
        idx = np.argmin(np.abs(thr - w))
        plt.scatter(fpr[idx], tpr[idx])
        plt.text(fpr[idx], tpr[idx], f"{w:.1f}", fontsize=8)

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (with threshold markers)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def plot_pr(y_true, y_prob, save_path):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


# =========================
# Main (Part 1: REGION 0-7)
# =========================

def main():
    ensure_dirs()

    # REGION 0: Load + basic stats
    X, y, _ = load_data()
    print("REGION 0")
    print("X shape:", X.shape)
    print("y distribution (counts):")
    print(y.value_counts())
    print("y distribution (ratio):")
    print(y.value_counts(normalize=True))
    print("=" * 60)

    # REGION 1: Split with stratify + comparison without stratify
    print("REGION 1")
    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    X_train_ns, X_test_ns, y_train_ns, y_test_ns = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=None
    )

    print("With stratify: y_test ratio")
    print(y_test_s.value_counts(normalize=True))
    print("Without stratify: y_test ratio")
    print(y_test_ns.value_counts(normalize=True))
    print("=" * 60)

    # נמשיך עם ה-split המומלץ (stratify)
    X_train, X_test, y_train, y_test = X_train_s, X_test_s, y_train_s, y_test_s

    # REGION 2: Naive baseline (always 0)
    print("REGION 2")
    y_pred_baseline = np.zeros_like(y_test)
    acc_baseline = accuracy_score(y_test, y_pred_baseline)
    cm_baseline = confusion_matrix(y_test, y_pred_baseline)
    print("Baseline accuracy:", acc_baseline)
    print("Baseline confusion matrix:\n", cm_baseline)
    print("=" * 60)

    # REGION 3: Decision Tree default + overfitting check
    print("REGION 3")
    dt_default = DecisionTreeClassifier(random_state=RANDOM_STATE)
    dt_default.fit(X_train, y_train)

    prob_train = dt_default.predict_proba(X_train)[:, 1]
    prob_test = dt_default.predict_proba(X_test)[:, 1]

    auc_train = roc_auc_score(y_train, prob_train)
    auc_test = roc_auc_score(y_test, prob_test)

    print("Default DT - ROC AUC train:", auc_train)
    print("Default DT - ROC AUC test :", auc_test)
    print("=" * 60)

    # REGION 4: AUC vs depth
    print("REGION 4")
    depths = list(range(1, 21))
    auc_train_list, auc_test_list = [], []

    for d in depths:
        clf = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE)
        clf.fit(X_train, y_train)
        p_tr = clf.predict_proba(X_train)[:, 1]
        p_te = clf.predict_proba(X_test)[:, 1]
        auc_train_list.append(roc_auc_score(y_train, p_tr))
        auc_test_list.append(roc_auc_score(y_test, p_te))

    best_idx = int(np.argmax(auc_test_list))
    best_depth = depths[best_idx]
    print("Best depth by TEST AUC:", best_depth, "AUC:", auc_test_list[best_idx])

    plot_auc_vs_depth(
        depths, auc_train_list, auc_test_list,
        save_path=OUTPUTS_DIR / "figures" / "auc_vs_depth.png"
    )
    print("=" * 60)

    # REGION 5: Train best tree + metrics + threshold 0.5 vs 0.3
    print("REGION 5")
    best_tree = DecisionTreeClassifier(max_depth=best_depth, random_state=RANDOM_STATE)
    best_tree.fit(X_train, y_train)

    y_prob = best_tree.predict_proba(X_test)[:, 1]

    # threshold 0.5
    y_pred_05 = (y_prob >= 0.5).astype(int)
    print("Threshold 0.5")
    print("Accuracy:", accuracy_score(y_test, y_pred_05))
    print("ROC AUC:", roc_auc_score(y_test, y_prob))
    print(classification_report(y_test, y_pred_05))

    # threshold 0.3
    y_pred_03 = (y_prob >= 0.3).astype(int)
    print("Threshold 0.3")
    print("Accuracy:", accuracy_score(y_test, y_pred_03))
    print("ROC AUC (same probs):", roc_auc_score(y_test, y_prob))
    print(classification_report(y_test, y_pred_03))
    print("=" * 60)

    # REGION 6: ROC curve with threshold labels
    print("REGION 6")
    plot_roc_with_thresholds(
        y_test, y_prob,
        save_path=OUTPUTS_DIR / "figures" / "roc_with_thresholds.png"
    )
    print("=" * 60)

    # REGION 7: Precision-Recall curve
    print("REGION 7")
    plot_pr(
        y_test, y_prob,
        save_path=OUTPUTS_DIR / "figures" / "pr_curve.png"
    )
    print("=" * 60)

    print("Done. Figures saved to outputs/figures/")


if __name__ == "__main__":
    main()
