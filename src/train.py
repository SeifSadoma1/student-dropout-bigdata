"""Baseline vs. proposed dropout models, SHAP explanations and Fairlearn fairness analysis.

Target   : at risk of not completing the course (final result Withdrawn or Fail), predicted from data
           up to day CUTOFF; students who had already unregistered by then are excluded.
Baseline : logistic regression on what is known at registration (demographics, prior attempts,
           credits, registration date, course).
Proposed : XGBoost on the same fields plus the behavioural features PySpark built from the
           first CUTOFF days of clicks and assessments; decision threshold tuned on validation;
           fairness post-processing (Fairlearn ThresholdOptimizer) for the most unequal group.

Split    : temporal. Train on 2013B + 2013J, validate on 2014B, test on 2014J (never used to choose).

Usage: python src/train.py [--cutoff 60] [--quick]   (--quick: metrics only, for the cutoff sweep)
"""
import argparse
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config import (CUTOFF_DAY, GOLD, MODELS, RESULTS, SEED, SENSITIVE, TEST_PRESENTATIONS,
                    TOP_ACTIVITIES, TRAIN_PRESENTATIONS, VALID_PRESENTATIONS)
from utils import PeakMemory, environment, get_logger, load_json, save_json

warnings.filterwarnings("ignore")
log = get_logger("train")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})

CAT = ["code_module", "gender", "region", "highest_education", "imd_band", "age_band", "disability"]
NUM_BASE = ["num_of_prev_attempts", "studied_credits", "registered_days_before_start"]
NUM_BEHAV = (["clicks_total", "active_days", "distinct_materials", "clicks_before_start", "clicks_first_half",
              "clicks_second_half", "clicks_last_14d", "days_since_last_activity", "click_trend"]
             + [f"clicks_{a}" for a in TOP_ACTIVITIES]
             + ["assessments_due", "assessments_submitted", "submission_rate", "mean_score",
                "late_submissions", "mean_days_early", "weighted_score_points"]
             + [f"{c}_pct" for c in ["clicks_total", "active_days", "distinct_materials", "clicks_last_14d", "mean_score",
                                     "submission_rate", "weighted_score_points", "clicks_quiz", "clicks_oucontent", "clicks_forumng"]])


def load(cutoff, target="label"):
    df = pd.read_parquet(GOLD / f"features_day{cutoff}")
    df["label"] = df[target]
    df["registered_days_before_start"] = df["registered_days_before_start"].astype(float)
    parts = {"train": df[df.code_presentation.isin(TRAIN_PRESENTATIONS)],
             "valid": df[df.code_presentation.isin(VALID_PRESENTATIONS)],
             "test": df[df.code_presentation.isin(TEST_PRESENTATIONS)]}
    return df, {k: v.reset_index(drop=True) for k, v in parts.items()}


def preprocessor(num, scale):
    num_steps = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
                              ("num", Pipeline(num_steps), num)])


def make_model(kind, num):
    if kind == "lr":
        clf = LogisticRegression(max_iter=2000, random_state=SEED)
        return Pipeline([("prep", preprocessor(num, True)), ("clf", clf)])
    clf = XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                        min_child_weight=2, eval_metric="logloss", random_state=SEED, n_jobs=2, tree_method="hist")
    return Pipeline([("prep", preprocessor(num, False)), ("clf", clf)])


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def metrics(y, p, t):
    yhat = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"threshold": t, "accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0), "f1": f1_score(y, yhat, zero_division=0),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}, "n": int(len(y)),
            "positives": int(y.sum())}


def fit_eval(name, kind, num, S):
    cols = CAT + num
    model = make_model(kind, num)
    with PeakMemory() as t_fit:
        model.fit(S["train"][cols], S["train"]["label"])
    p_val = model.predict_proba(S["valid"][cols])[:, 1]
    thr = best_threshold(S["valid"]["label"].values, p_val)
    with PeakMemory() as t_pred:
        p_test = model.predict_proba(S["test"][cols])[:, 1]
    m = metrics(S["test"]["label"].values, p_test, thr)
    m.update({"name": name, "model": kind, "features": len(cols), "fit_seconds": t_fit.seconds,
              "predict_seconds": t_pred.seconds, "fit_peak_memory_gb": t_fit.peak_gb,
              "valid_f1": f1_score(S["valid"]["label"], p_val >= thr)})
    log.info("%-38s F1=%.3f recall=%.3f precision=%.3f AUC=%.3f thr=%.2f fit=%.1fs",
             name, m["f1"], m["recall"], m["precision"], m["roc_auc"], thr, t_fit.seconds)
    return model, m, p_val, p_test


# ------------------------------------------------------------------ fairness
def fairness(S, p_val, p_test, thr, model_cols):
    from fairlearn.metrics import (MetricFrame, equalized_odds_difference, false_positive_rate,
                                   selection_rate, true_positive_rate)
    from fairlearn.postprocessing import ThresholdOptimizer

    yv, yt = S["valid"]["label"].values, S["test"]["label"].values
    out = {"groups": {}, "summary": {}}
    for attr in SENSITIVE:
        mf = MetricFrame(metrics={"accuracy": accuracy_score, "recall": true_positive_rate,
                                  "fpr": false_positive_rate, "selection_rate": selection_rate,
                                  "f1": lambda a, b: f1_score(a, b, zero_division=0)},
                         y_true=yt, y_pred=(p_test >= thr).astype(int), sensitive_features=S["test"][attr])
        g = mf.by_group.reset_index()
        g["n"] = S["test"][attr].value_counts().reindex(g[attr]).values
        out["groups"][attr] = g.round(4).to_dict(orient="records")
        out["summary"][attr] = {
            "valid_equalized_odds_diff": float(equalized_odds_difference(yv, (p_val >= thr).astype(int), sensitive_features=S["valid"][attr])),
            "test_equalized_odds_diff": float(equalized_odds_difference(yt, (p_test >= thr).astype(int), sensitive_features=S["test"][attr])),
            "test_recall_gap": float(mf.difference()["recall"]), "test_accuracy_gap": float(mf.difference()["accuracy"])}

    # mitigate the attribute with the largest equalized-odds gap on VALIDATION (test is not looked at)
    attr = max(SENSITIVE, key=lambda a: out["summary"][a]["valid_equalized_odds_diff"])

    from sklearn.base import BaseEstimator, ClassifierMixin

    class Fixed(ClassifierMixin, BaseEstimator):  # prefit "model" that returns precomputed probabilities
        def __init__(self, p=None):
            self.p = p
            self.p_ = p
            self.classes_ = np.array([0, 1])
        def fit(self, X, y): return self
        def predict_proba(self, X):
            i = np.asarray(X)[:, 0].astype(int)
            return np.c_[1 - self.p_[i], self.p_[i]]
        def predict(self, X): return (self.predict_proba(X)[:, 1] >= thr).astype(int)

    # one lookup table: rows 0..nv-1 are validation students, the rest are test students
    Xv = pd.DataFrame({"row": np.arange(len(yv), dtype=float)})
    Xt = pd.DataFrame({"row": np.arange(len(yv), len(yv) + len(yt), dtype=float)})
    to = ThresholdOptimizer(estimator=Fixed(np.concatenate([p_val, p_test])), constraints="equalized_odds", objective="balanced_accuracy_score",
                            prefit=True, predict_method="predict_proba")
    to.fit(Xv, yv, sensitive_features=S["valid"][attr].astype(str).values)
    rng = np.random.RandomState(SEED)
    # randomized group thresholds, as ThresholdOptimizer.predict does (computed directly to avoid a pandas dtype issue)
    pmf = to._pmf_predict(Xt, sensitive_features=S["test"][attr].astype(str).values)
    yhat_fair = (rng.rand(len(yt)) < np.asarray(pmf)[:, 1]).astype(int)
    yhat_base = (p_test >= thr).astype(int)

    def summ(yhat):
        return {"f1": f1_score(yt, yhat), "recall": recall_score(yt, yhat), "precision": precision_score(yt, yhat),
                "accuracy": accuracy_score(yt, yhat),
                "equalized_odds_diff": float(equalized_odds_difference(yt, yhat, sensitive_features=S["test"][attr])),
                "by_group": MetricFrame(metrics={"recall": true_positive_rate, "fpr": false_positive_rate, "accuracy": accuracy_score},
                                        y_true=yt, y_pred=yhat, sensitive_features=S["test"][attr]).by_group.round(4).reset_index().to_dict(orient="records")}
    out["mitigation"] = {"attribute": attr, "method": "ThresholdOptimizer (equalized odds), fitted on 2014B validation",
                         "before": summ(yhat_base), "after": summ(yhat_fair)}
    log.info("fairness: mitigated %s, EOD %.3f -> %.3f, F1 %.3f -> %.3f", attr,
             out["mitigation"]["before"]["equalized_odds_diff"], out["mitigation"]["after"]["equalized_odds_diff"],
             out["mitigation"]["before"]["f1"], out["mitigation"]["after"]["f1"])
    return out, yhat_fair


# ------------------------------------------------------------------ SHAP
def explain(model, X_test, out_prefix="shap"):
    import shap
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    Xt = prep.transform(X_test)
    names = list(prep.get_feature_names_out())
    sv = shap.TreeExplainer(clf).shap_values(Xt)
    # fold one-hot columns back into their original field
    def base(n):
        n = n.split("__", 1)[1]
        for c in CAT:
            if n.startswith(c + "_"):
                return c
        return n
    groups = pd.Series([base(n) for n in names])
    agg = pd.DataFrame(sv, columns=names).T.groupby(groups.values).sum().T
    imp = agg.abs().mean().sort_values(ascending=False)
    imp.to_csv(RESULTS / "shap_importance.csv", header=["mean_abs_shap"])

    plt.figure()
    shap.summary_plot(sv, pd.DataFrame(Xt, columns=[n.split("__", 1)[1] for n in names]), max_display=15, show=False, plot_size=(7, 5))
    plt.title("SHAP summary: what pushes the predicted dropout risk up or down", fontsize=10)
    plt.savefig(RESULTS / "fig_shap_summary.png", bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    top = imp.head(12)[::-1]
    ax.barh(top.index, top.values, color="#3A6FB5")
    ax.set_xlabel("Mean |SHAP value| (impact on log-odds of dropout)")
    ax.set_title("Most influential features (test set)")
    fig.savefig(RESULTS / "fig_shap_importance.png"); plt.close(fig)

    # top three reasons per student for the dashboard
    reasons = []
    for row in agg.values:
        idx = np.argsort(-row)[:3]
        reasons.append("; ".join(f"{agg.columns[i]} (+{row[i]:.2f})" for i in idx if row[i] > 0))
    return imp, reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", type=int, default=CUTOFF_DAY)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    df, S = load(args.cutoff)
    sizes = {k: {"rows": len(v), "dropout_rate": float(v.label.mean())} for k, v in S.items()}
    log.info("cutoff day %d, splits: %s", args.cutoff, sizes)

    runs = {}
    base_model, runs["baseline"], _, p_base = fit_eval("Baseline: LR, registration data", "lr", NUM_BASE, S)
    prop_model, runs["proposed"], p_val, p_test = fit_eval("Proposed: XGBoost, + Spark behaviour", "xgb", NUM_BASE + NUM_BEHAV, S)
    _, runs["ablation_lr_all"], _, _ = fit_eval("Ablation: LR, + Spark behaviour", "lr", NUM_BASE + NUM_BEHAV, S)
    _, runs["ablation_xgb_base"], _, _ = fit_eval("Ablation: XGBoost, registration data", "xgb", NUM_BASE, S)

    # secondary target: withdrawal only (harder; reported for transparency)
    _, Sw = load(args.cutoff, "label_withdrawn")
    sec = {}
    _, sec["baseline"], _, _ = fit_eval("Withdrawal only: LR, registration", "lr", NUM_BASE, Sw)
    _, sec["proposed"], _, _ = fit_eval("Withdrawal only: XGBoost, + behaviour", "xgb", NUM_BASE + NUM_BEHAV, Sw)
    result = {"cutoff": args.cutoff, "target": "at risk = Withdrawn or Fail", "splits": sizes, "runs": runs,
              "withdrawal_only": sec}
    if args.quick:
        save_json(result, f"metrics_day{args.cutoff}.json")
        return

    cols = CAT + NUM_BASE + NUM_BEHAV
    fair, yhat_fair = fairness(S, p_val, p_test, runs["proposed"]["threshold"], cols)
    imp, reasons = explain(prop_model, S["test"][cols])
    result.update({"fairness": fair, "shap_top": imp.head(15).round(4).to_dict(), "environment": environment()})
    save_json(result, f"metrics_day{args.cutoff}.json")
    joblib.dump(prop_model, MODELS / "proposed_xgb.joblib")
    joblib.dump(base_model, MODELS / "baseline_lr.joblib")

    pred = S["test"][["code_module", "code_presentation", "id_student", "gender", "age_band", "disability", "imd_band",
                      "region", "final_result", "label", "clicks_total", "active_days", "days_since_last_activity",
                      "submission_rate", "mean_score"]].copy()
    pred["risk"], pred["risk_baseline"] = p_test, p_base
    pred["predicted_dropout"] = (p_test >= runs["proposed"]["threshold"]).astype(int)
    pred["predicted_dropout_fair"] = yhat_fair
    pred["top_reasons"] = reasons
    pred.to_parquet(RESULTS / "test_predictions.parquet", index=False)

    # figures: model comparison + confusion matrices
    fig, ax = plt.subplots(figsize=(7, 3.4))
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(keys)); w = 0.38
    for i, (k, c) in enumerate((("baseline", "#3A6FB5"), ("proposed", "#C8622A"))):
        vals = [runs[k][m] for m in keys]
        b = ax.bar(x + (i - 0.5) * w, vals, w, color=c, label=runs[k]["name"])
        ax.bar_label(b, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]); ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.set_title(f"Test set (2014J, {sizes['test']['rows']:,} students)")
    fig.savefig(RESULTS / "fig_model_comparison.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7, 3))
    for a, k in zip(ax, ("baseline", "proposed")):
        c = runs[k]["confusion"]; mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        a.imshow(mat, cmap="Blues")
        for (i, j), v in np.ndenumerate(mat):
            a.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > mat.max() / 2 else "#14213D")
        a.set_xticks([0, 1], ["Stays", "Drops out"]); a.set_yticks([0, 1], ["Stays", "Drops out"])
        a.set_xlabel("Predicted"); a.set_ylabel("Actual"); a.set_title(k.capitalize(), fontsize=10)
    fig.savefig(RESULTS / "fig_confusion.png"); plt.close(fig)
    log.info("saved metrics, models, predictions and figures")


if __name__ == "__main__":
    main()
