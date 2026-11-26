"""Reproducible Milestone 4 experiment for the curated Davao complaint release."""

from __future__ import annotations

import hashlib
import math
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest, ttest_rel
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data Preparatory"
EXPERIMENT_DIR = ROOT / "experiments"
RELEASE_PATH = DATA_DIR / "Davao_Complaints_Matrix_Clean_Release_600.csv"
GROUP_PATH = DATA_DIR / "Davao_CV_Group_Map_Clean_600.csv"
REPORT_PATH = EXPERIMENT_DIR / "RESULTS_SUMMARY.md"
MODEL_PATH = EXPERIMENT_DIR / "model_v1.joblib"

EXPECTED_HASHES = {
    "Davao_Complaints_Matrix_Clean_Release_600.csv": "94B0E9FF220FCD563B4BCE08DE9CA4822898DCCD8FCBF365E44B9B1CFFFC77D4",
    "Davao_CV_Group_Map_Clean_600.csv": "14B35FB0170C0F2AEE25F817251EDEC6FF81B6D88D5CFEEA51B5917E4132447C",
}
LABELS = ["Valid", "Suspicious", "Spam"]
SEED = 42
TEXT_COLUMN = "Original text as stored"
TARGET_COLUMN = "Final matrix label"
PLATFORM_COLUMN = "Platform"
GROUP_COLUMN = "group_id"
FOLD_COLUMN = "proposed_validation_fold"

WORD_12 = {"kind": "word", "ngram_range": (1, 2), "sublinear_tf": True}
ABLATIONS = {
    "Full: word (1,2), sublinear TF": WORD_12,
    "Unigrams only: word (1,1)": {"kind": "word", "ngram_range": (1, 1), "sublinear_tf": True},
    "Linear term frequency: sublinear_tf=False": {"kind": "word", "ngram_range": (1, 2), "sublinear_tf": False},
    "Word (1,2) + char_wb (3,5)": {"kind": "word_char", "ngram_range": (1, 2), "sublinear_tf": True},
}


class WhitespaceNormalizer(BaseEstimator, TransformerMixin):
    """Apply deterministic lowercase and whitespace normalization to raw text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=object).reshape(-1)
        return np.asarray([" ".join(str(value).lower().split()) for value in values], dtype=object)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def make_estimator(family: str, value: float):
    if family == "LinearSVC":
        return LinearSVC(C=float(value), random_state=SEED)
    if family == "MultinomialNB":
        return MultinomialNB(alpha=float(value))
    if family == "LogisticRegression":
        return LogisticRegression(C=float(value), max_iter=10000, random_state=SEED)
    raise ValueError(f"Unknown estimator family: {family}")


def make_pipeline(estimator, feature_config=WORD_12) -> Pipeline:
    if feature_config["kind"] == "word_char":
        features = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                        lowercase=False, stop_words=None, norm="l2",
                    ),
                ),
                (
                    "char_wb",
                    TfidfVectorizer(
                        analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                        sublinear_tf=True, lowercase=False, stop_words=None, norm="l2",
                    ),
                ),
            ]
        )
    else:
        features = TfidfVectorizer(
            ngram_range=feature_config["ngram_range"],
            min_df=2,
            sublinear_tf=feature_config["sublinear_tf"],
            lowercase=False,
            stop_words=None,
            norm="l2",
        )
    return Pipeline([("normalize", WhitespaceNormalizer()), ("tfidf", features), ("classifier", estimator)])


def candidate_grid(family: str):
    if family == "LinearSVC":
        return [0.1, 0.5, 1.0, 2.0]
    if family == "MultinomialNB":
        return [0.1, 0.5, 1.0]
    if family == "LogisticRegression":
        return [0.1, 0.5, 1.0, 2.0]
    raise ValueError(f"Unknown estimator family: {family}")


def tie_break_value(family: str, value: float):
    # Prefer stronger regularization on an exact inner-score tie.
    return float(value) if family == "MultinomialNB" else -float(value)


def tune_parameter(X, y, groups, family: str, n_splits: int = 4, seed: int = SEED):
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    inner_splits = list(splitter.split(np.zeros(len(y)), y, groups))
    scored = []
    for value in candidate_grid(family):
        fold_scores = []
        for inner_train, inner_valid in inner_splits:
            model = make_pipeline(make_estimator(family, value))
            model.fit(X.iloc[inner_train], y.iloc[inner_train])
            prediction = model.predict(X.iloc[inner_valid])
            fold_scores.append(f1_score(y.iloc[inner_valid], prediction, labels=LABELS, average="macro", zero_division=0))
        scored.append({"value": value, "mean_macro_f1": float(np.mean(fold_scores)), "fold_scores": fold_scores})
    best = max(scored, key=lambda row: (row["mean_macro_f1"], tie_break_value(family, row["value"])))
    return float(best["value"]), scored


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))


def metric_summary(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": macro_f1(y_true, y_pred),
        "per_class": {
            label: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i, label in enumerate(LABELS)
        },
    }


def fmt_mean_sd(values):
    array = np.asarray(values, dtype=float)
    sd = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    return f"{np.mean(array):.4f} ± {sd:.4f}"


def exact_mcnemar(y_true, pred_a, pred_b):
    correct_a = np.asarray(y_true) == np.asarray(pred_a)
    correct_b = np.asarray(y_true) == np.asarray(pred_b)
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    p_value = float(binomtest(min(b, c), n=b + c, p=0.5, alternative="two-sided").pvalue) if b + c else 1.0
    return b, c, p_value


def load_and_assert_data():
    for path in (RELEASE_PATH, GROUP_PATH):
        actual = file_sha256(path)
        expected = EXPECTED_HASHES[path.name]
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {path.name}: expected {expected}; got {actual}")

    data = pd.read_csv(RELEASE_PATH, dtype={"Record": str}, keep_default_na=False)
    group_map = pd.read_csv(GROUP_PATH, dtype={"Record": str, GROUP_COLUMN: str})
    if len(data) != 600:
        raise AssertionError(f"Expected 600 release rows; got {len(data)}")
    if data[TARGET_COLUMN].value_counts().to_dict() != {"Valid": 200, "Suspicious": 200, "Spam": 200}:
        raise AssertionError(f"Unexpected class distribution: {data[TARGET_COLUMN].value_counts().to_dict()}")
    if len(group_map) != 600 or group_map["Record"].duplicated().any():
        raise AssertionError("The group map must contain exactly one row for each release Record")

    merged = data.merge(group_map, on="Record", how="left", validate="one_to_one", indicator=True)
    if len(merged) != 600 or not merged["_merge"].eq("both").all():
        raise AssertionError("Record alignment failed: expected 600 one-to-one release/group-map matches")
    merged = merged.drop(columns="_merge")
    group_count = merged[GROUP_COLUMN].nunique()
    if group_count != 478:
        raise AssertionError(f"Expected 478 canonical groups; got {group_count}")
    folds = sorted(merged[FOLD_COLUMN].astype(int).unique().tolist())
    if folds != [1, 2, 3, 4, 5]:
        raise AssertionError(f"Unexpected proposed_validation_fold values: {folds}")

    fold_groups = {
        int(fold): set(merged.loc[merged[FOLD_COLUMN].astype(int).eq(int(fold)), GROUP_COLUMN].astype(str))
        for fold in folds
    }
    for i, fold_a in enumerate(folds):
        for fold_b in folds[i + 1 :]:
            overlap = fold_groups[fold_a] & fold_groups[fold_b]
            if overlap:
                raise AssertionError(f"Group overlap between folds {fold_a} and {fold_b}: {len(overlap)}")
    if merged[TEXT_COLUMN].isna().any() or merged[TARGET_COLUMN].isna().any():
        raise AssertionError("Text input and target labels must not contain missing values")
    if merged[PLATFORM_COLUMN].eq("Reddit").sum() != 349 or (~merged[PLATFORM_COLUMN].eq("Reddit")).sum() != 251:
        raise AssertionError("Platform slice sizes do not match the declared Reddit=349 / non-Reddit=251")
    return merged, fold_groups


def run_outer_cv(merged):
    X = merged[TEXT_COLUMN].astype(str).reset_index(drop=True)
    y = merged[TARGET_COLUMN].astype(str).reset_index(drop=True)
    groups = merged[GROUP_COLUMN].astype(str).reset_index(drop=True)
    fold_id = merged[FOLD_COLUMN].astype(int).to_numpy()

    specs = {
        "LinearSVC default": ("LinearSVC", 1.0, False),
        "LinearSVC tuned": ("LinearSVC", None, True),
        "MultinomialNB default": ("MultinomialNB", 1.0, False),
        "MultinomialNB tuned": ("MultinomialNB", None, True),
        "LogisticRegression default": ("LogisticRegression", 1.0, False),
        "LogisticRegression tuned": ("LogisticRegression", None, True),
    }
    results = {
        name: {"predictions": np.full(len(y), None, dtype=object), "fold_stats": [], "chosen": []}
        for name in specs
    }

    for fold in range(1, 6):
        valid = np.flatnonzero(fold_id == fold)
        train = np.flatnonzero(fold_id != fold)
        X_train, y_train, group_train = X.iloc[train], y.iloc[train], groups.iloc[train]
        X_valid, y_valid = X.iloc[valid], y.iloc[valid]
        print(f"Outer fold {fold}/5: train n={len(train)}, validation n={len(valid)}", flush=True)
        for name, (family, fixed_value, tuned) in specs.items():
            if tuned:
                value, _ = tune_parameter(X_train, y_train, group_train, family, n_splits=4, seed=SEED)
            else:
                value = float(fixed_value)
            model = make_pipeline(make_estimator(family, value))
            model.fit(X_train, y_train)
            prediction = model.predict(X_valid)
            results[name]["predictions"][valid] = prediction
            results[name]["fold_stats"].append(metric_summary(y_valid, prediction))
            results[name]["chosen"].append(value)
        print(
            "  selected C/alpha: "
            + ", ".join(f"{key}={results[key]['chosen'][-1]:g}" for key in ("LinearSVC tuned", "MultinomialNB tuned", "LogisticRegression tuned")),
            flush=True,
        )
    for name, result in results.items():
        if any(value is None for value in result["predictions"]):
            raise AssertionError(f"Missing out-of-fold prediction(s) for {name}")
    return X, y, groups, results


def run_ablations(X, y, fold_id):
    output = {}
    for name, config in ABLATIONS.items():
        fold_scores = []
        for fold in range(1, 6):
            train = np.flatnonzero(fold_id != fold)
            valid = np.flatnonzero(fold_id == fold)
            model = make_pipeline(LinearSVC(C=1.0, random_state=SEED), config)
            model.fit(X.iloc[train], y.iloc[train])
            prediction = model.predict(X.iloc[valid])
            fold_scores.append(macro_f1(y.iloc[valid], prediction))
        output[name] = fold_scores
        print(f"Ablation complete: {name}", flush=True)
    return output


def margin_and_prediction(model, X):
    prediction = model.predict(X)
    scores = np.asarray(model.decision_function(X), dtype=float)
    if scores.ndim != 2 or scores.shape[1] < 2:
        raise AssertionError("Expected multiclass decision scores with at least two columns")
    sorted_scores = np.sort(scores, axis=1)
    margins = sorted_scores[:, -1] - sorted_scores[:, -2]
    return prediction, margins


def run_threshold_sweep(merged, X, y, results):
    fold_id = merged[FOLD_COLUMN].astype(int).to_numpy()
    predictions = results["LinearSVC tuned"]["predictions"]
    margins = np.full(len(y), np.nan, dtype=float)
    for fold in range(1, 6):
        train = np.flatnonzero(fold_id != fold)
        valid = np.flatnonzero(fold_id == fold)
        C = results["LinearSVC tuned"]["chosen"][fold - 1]
        model = make_pipeline(LinearSVC(C=C, random_state=SEED))
        model.fit(X.iloc[train], y.iloc[train])
        fold_pred, fold_margin = margin_and_prediction(model, X.iloc[valid])
        if not np.array_equal(fold_pred, predictions[valid]):
            raise AssertionError("Margin-scoring refit did not reproduce the saved tuned LinearSVC OOF predictions")
        margins[valid] = fold_margin
    if np.isnan(margins).any():
        raise AssertionError("Missing OOF decision margins")

    rows = []
    for tau in np.round(np.arange(0.1, 1.01, 0.1), 1):
        human_review = (predictions == "Suspicious") | (margins < tau)
        false_quarantine = (y.to_numpy() == "Valid") & (predictions == "Spam") & (margins >= tau)
        rows.append({
            "tau": float(tau),
            "review_n": int(human_review.sum()),
            "review_pct": float(100 * human_review.mean()),
            "false_quarantine_valid_as_spam": int(false_quarantine.sum()),
        })
    safe = [row for row in rows if row["false_quarantine_valid_as_spam"] == 0]
    if safe:
        selected = min(safe, key=lambda row: (row["review_pct"], row["tau"]))
        reason = "lowest OOF review rate among grid thresholds with zero Valid-to-Spam quarantines"
    else:
        selected = min(rows, key=lambda row: (row["false_quarantine_valid_as_spam"], row["review_pct"], row["tau"]))
        reason = "no grid threshold achieved zero Valid-to-Spam quarantines; selected minimum observed count, then review rate"
    return rows, selected, reason


def allocate_quotas(counts, k):
    total = sum(counts.values())
    raw = {key: k * value / total for key, value in counts.items()}
    quotas = {key: min(counts[key], int(math.floor(raw[key]))) for key in counts}
    remaining = k - sum(quotas.values())
    order = sorted(counts, key=lambda key: (raw[key] - math.floor(raw[key]), counts[key]), reverse=True)
    while remaining > 0:
        changed = False
        for key in order:
            if quotas[key] < counts[key]:
                quotas[key] += 1
                remaining -= 1
                changed = True
                if remaining == 0:
                    break
        if not changed:
            raise ValueError("Not enough unique groups to fill a stratified batch")
    return quotas


def choose_stratified_random(representatives, predicted, k, seed):
    rng = np.random.default_rng(seed)
    strata = {}
    for index, label in zip(representatives, predicted):
        strata.setdefault(str(label), []).append(int(index))
    quotas = allocate_quotas({key: len(value) for key, value in strata.items()}, k)
    selected = []
    for label in sorted(strata):
        if quotas[label]:
            selected.extend(rng.choice(strata[label], size=quotas[label], replace=False).tolist())
    return np.asarray(selected, dtype=int)


def select_review_pool_and_anchor(merged):
    work = merged.reset_index(drop=True)
    development = np.flatnonzero(work[FOLD_COLUMN].astype(int).to_numpy() != 5)
    dev_y = work.loc[development, TARGET_COLUMN].astype(str).to_numpy()
    dev_groups = work.loc[development, GROUP_COLUMN].astype(str).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    splits = list(splitter.split(np.zeros(len(development)), dev_y, dev_groups))
    candidates = []
    for split_number, (anchor_local, pool_local) in enumerate(splits, start=1):
        candidates.append((abs(len(pool_local) - 80), split_number, anchor_local, pool_local))
    _, chosen_split, anchor_local, pool_local = min(candidates, key=lambda row: (row[0], row[1]))
    anchor = development[anchor_local]
    pool = development[pool_local]
    if set(work.loc[anchor, GROUP_COLUMN].astype(str)) & set(work.loc[pool, GROUP_COLUMN].astype(str)):
        raise AssertionError("Anchor and simulated review pool share a group")
    if len(pool) < 40:
        raise AssertionError(f"Simulated review pool too small for two 20-record batches: {len(pool)}")
    return work, anchor, pool, chosen_split


def group_representatives(work, pool_indices):
    frame = work.loc[pool_indices, ["Record", GROUP_COLUMN]].copy()
    frame["row_index"] = frame.index
    frame = frame.sort_values([GROUP_COLUMN, "Record"], kind="stable").drop_duplicates(GROUP_COLUMN, keep="first")
    return frame["row_index"].to_numpy(dtype=int)


def mcnemar_report(y_true, pred_a, pred_b):
    b, c, p_value = exact_mcnemar(y_true, pred_a, pred_b)
    return {"b": b, "c": c, "p_value": p_value}


def run_replay_simulation(merged):
    work, anchor, pool, chosen_split = select_review_pool_and_anchor(merged)
    X = work[TEXT_COLUMN].astype(str).reset_index(drop=True)
    y = work[TARGET_COLUMN].astype(str).reset_index(drop=True)
    groups = work[GROUP_COLUMN].astype(str).reset_index(drop=True)
    anchor_groups = groups.iloc[anchor].to_numpy()
    anchor_c = np.flatnonzero(np.isin(np.arange(len(work)), anchor))
    anchor_param, anchor_grid = tune_parameter(
        X.iloc[anchor_c], y.iloc[anchor_c], groups.iloc[anchor_c], "LinearSVC", n_splits=4, seed=SEED
    )
    fold5 = np.flatnonzero(work[FOLD_COLUMN].astype(int).to_numpy() == 5)
    if len(fold5) != 120 or len(set(groups.iloc[fold5])) != 100:
        raise AssertionError("Fold 5 must remain the untouched 120-record / 100-group evaluation set")
    if set(groups.iloc[fold5]) & (set(groups.iloc[anchor]) | set(groups.iloc[pool])):
        raise AssertionError("Fold 5 group overlap detected in replay simulation partition")

    baseline = make_pipeline(LinearSVC(C=anchor_param, random_state=SEED))
    baseline.fit(X.iloc[anchor], y.iloc[anchor])
    baseline_pred, baseline_margin = margin_and_prediction(baseline, X.iloc[fold5])
    representatives = group_representatives(work, pool)
    pool_groups = set(groups.iloc[pool])
    if len(representatives) < 40:
        raise AssertionError("Need at least 40 distinct groups in the simulated review pool")

    strategies = ["Uncertainty (lowest margin)", "Stratified random intake (by current predicted class)"]
    rows = []
    selection_rows = []
    comparisons = []
    for strategy_index, strategy in enumerate(strategies):
        selected_groups = set()
        selected_batches = []
        current_model = baseline
        for round_index in (1, 2):
            remaining = np.asarray(
                [idx for idx in representatives if groups.iloc[idx] not in selected_groups], dtype=int
            )
            pool_prediction, pool_margin = margin_and_prediction(current_model, X.iloc[remaining])
            if strategy_index == 0:
                order = np.lexsort((work.loc[remaining, "Record"].astype(str).to_numpy(), pool_margin))
                batch = remaining[order[:20]]
            else:
                batch = choose_stratified_random(remaining, pool_prediction, 20, SEED + 100 * strategy_index + round_index)
            if len(batch) != 20 or len(set(groups.iloc[batch])) != 20:
                raise AssertionError(f"{strategy} round {round_index} did not select 20 distinct groups")
            selected_batches.append(batch)
            selected_groups.update(groups.iloc[batch].astype(str))
            batch_labels = y.iloc[batch].value_counts().reindex(LABELS, fill_value=0).to_dict()
            selection_rows.append({
                "strategy": strategy,
                "batch": round_index,
                "records": len(batch),
                "simulated_reference_label_counts": batch_labels,
            })
            train_indices = np.concatenate([anchor, *selected_batches])
            replay_model = make_pipeline(LinearSVC(C=anchor_param, random_state=SEED))
            replay_model.fit(X.iloc[train_indices], y.iloc[train_indices])
            test_prediction = replay_model.predict(X.iloc[fold5])
            metric = metric_summary(y.iloc[fold5], test_prediction)
            rows.append({
                "strategy": strategy,
                "round": round_index,
                "feedback_cumulative": 20 * round_index,
                "training_n": len(train_indices),
                "accuracy": metric["accuracy"],
                "macro_f1": metric["macro_f1"],
            })
            current_model = replay_model
        final_prediction = current_model.predict(X.iloc[fold5])
        comparisons.append({
            "strategy": strategy,
            "baseline_prediction": baseline_pred,
            "round2_prediction": final_prediction,
            **mcnemar_report(y.iloc[fold5].to_numpy(), baseline_pred, final_prediction),
        })
    baseline_metric = metric_summary(y.iloc[fold5], baseline_pred)
    rows.insert(0, {
        "strategy": "Shared Round 0 baseline",
        "round": 0,
        "feedback_cumulative": 0,
        "training_n": len(anchor),
        "accuracy": baseline_metric["accuracy"],
        "macro_f1": baseline_metric["macro_f1"],
    })
    return {
        "anchor_n": len(anchor),
        "anchor_group_n": len(set(groups.iloc[anchor])),
        "pool_n": len(pool),
        "pool_group_n": len(pool_groups),
        "heldout_n": len(fold5),
        "heldout_group_n": len(set(groups.iloc[fold5])),
        "sgkf_split_number": chosen_split,
        "anchor_C": anchor_param,
        "anchor_tuning": anchor_grid,
        "rounds": rows,
        "selection": selection_rows,
        "comparisons": comparisons,
    }


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |")
    return lines


def build_report(merged, results, y, ablations, threshold_rows, selected_tau, tau_reason, replay, final_c, final_tuning, production_model):
    lines = [
        "# Milestone 4 — Full Results and Discussion",
        "",
        f"Experiment run: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Scope, data integrity, and leakage controls",
        "",
        "The active input is the 600-record curated clean release joined one-to-one to its saved CV group map by Record. The sole model input is Original text as stored; Final matrix label is the target. No restricted master file was read. Preprocessing lowercases and collapses whitespace, preserves language-specific particles, removes no English stopwords, and performs no stemming. TF-IDF is fitted within each applicable training split, uses min_df=2 and L2 normalization, and has no stopword list.",
        "",
        "Both required SHA-256 digests, row and class counts, Record alignment, 478 canonical groups, saved folds 1–5, and zero cross-fold group overlap were asserted before fitting. Fold 5 is separately reserved for the offline replay simulation and was not used to select its anchor or feedback batches.",
        "",
        "| Integrity item | Verified value |",
        "| --- | ---: |",
        f"| Release rows / class counts | 600 / Valid 200, Suspicious 200, Spam 200 |",
        f"| Canonical group count | {merged[GROUP_COLUMN].nunique()} |",
        f"| Record join | {len(merged)} one-to-one matches |",
        f"| Fold sizes | {merged[FOLD_COLUMN].value_counts().sort_index().to_dict()} |",
        f"| Reddit / non-Reddit | {int(merged[PLATFORM_COLUMN].eq('Reddit').sum())} / {int((~merged[PLATFORM_COLUMN].eq('Reddit')).sum())} |",
        f"| Release SHA-256 | {EXPECTED_HASHES[RELEASE_PATH.name]} |",
        f"| Group-map SHA-256 | {EXPECTED_HASHES[GROUP_PATH.name]} |",
        "",
        "## Five-fold model comparison",
        "",
        "The saved proposed_validation_fold values define the common outer test folds. Tuning used four inner StratifiedGroupKFold splits (shuffle=True, random_state=42), grouped by group_id, with the complete normalization, TF-IDF, and estimator pipeline refitted inside each inner training split. Macro-F1 selected parameters; exact ties favored stronger regularization (lower C or higher alpha). Default rows use C=1.0 for LinearSVC and LogisticRegression, and alpha=1.0 for MultinomialNB. LogisticRegression used max_iter=10000 to allow convergence.",
        "",
        "### Accuracy and Macro-F1",
        "",
    ]
    main_rows = []
    class_rows = []
    for name, result in results.items():
        main_rows.append([
            name,
            fmt_mean_sd([row["accuracy"] for row in result["fold_stats"]]),
            fmt_mean_sd([row["macro_f1"] for row in result["fold_stats"]]),
            ", ".join(f"{v:g}" for v in result["chosen"]),
        ])
        for label in LABELS:
            class_rows.append([
                name,
                label,
                fmt_mean_sd([row["per_class"][label]["precision"] for row in result["fold_stats"]]),
                fmt_mean_sd([row["per_class"][label]["recall"] for row in result["fold_stats"]]),
                fmt_mean_sd([row["per_class"][label]["f1"] for row in result["fold_stats"]]),
            ])
    lines += table(["Model", "Accuracy (mean ± SD)", "Macro-F1 (mean ± SD)", "C / alpha by outer fold"], main_rows)
    lines += ["", "### Per-class metrics (mean ± sample SD across five folds)", ""]
    lines += table(["Model", "Class", "Precision", "Recall", "F1"], class_rows)
    lines += ["", "### Pooled out-of-fold confusion matrices", "", "Rows are actual labels; columns are predicted labels. Class order is Valid, Suspicious, Spam.", ""]
    for name, result in results.items():
        matrix = confusion_matrix(y, result["predictions"], labels=LABELS)
        lines += [f"#### {name}", ""]
        lines += table(["Actual \\ Predicted", *LABELS], [[LABELS[i], *matrix[i].tolist()] for i in range(len(LABELS))])
        lines.append("")

    tuned_svc = results["LinearSVC tuned"]
    svc_pred = tuned_svc["predictions"]
    reddit_mask = merged[PLATFORM_COLUMN].eq("Reddit").to_numpy()
    non_reddit_mask = ~reddit_mask
    lines += ["### Platform slice diagnostics (tuned LinearSVC, pooled OOF predictions)", ""]
    lines += table(
        ["Slice", "n", "Macro-F1"],
        [
            ["Within-Reddit", int(reddit_mask.sum()), f"{macro_f1(y.to_numpy()[reddit_mask], svc_pred[reddit_mask]):.4f}"],
            ["Non-Reddit", int(non_reddit_mask.sum()), f"{macro_f1(y.to_numpy()[non_reddit_mask], svc_pred[non_reddit_mask]):.4f}"],
        ],
    )

    lines += ["", "## Statistical model comparisons", "", "McNemar tests use paired out-of-fold correctness for tuned LinearSVC versus each tuned baseline. b counts cases LinearSVC gets correct and the comparator gets wrong; c counts the reverse. The exact two-sided binomial test uses n=b+c and p=0.5. Paired t-tests compare the five corresponding outer-fold Macro-F1 values; shared outer-training data means the five pairs are dependent, so the test is descriptive and should be interpreted cautiously.", ""]
    stat_rows = []
    for comparator in ("MultinomialNB tuned", "LogisticRegression tuned"):
        b, c, p_value = exact_mcnemar(y.to_numpy(), results["LinearSVC tuned"]["predictions"], results[comparator]["predictions"])
        svc_scores = [row["macro_f1"] for row in results["LinearSVC tuned"]["fold_stats"]]
        cmp_scores = [row["macro_f1"] for row in results[comparator]["fold_stats"]]
        t_result = ttest_rel(svc_scores, cmp_scores, alternative="two-sided")
        diff = np.asarray(svc_scores) - np.asarray(cmp_scores)
        stat_rows.append([
            f"LinearSVC tuned vs {comparator}", b, c, f"{p_value:.6g}",
            ", ".join(f"{value:+.4f}" for value in diff), f"{float(t_result.statistic):.4f}", f"{float(t_result.pvalue):.6g}",
        ])
    lines += table(["Comparison", "b: SVC correct / comparator wrong", "c: reverse", "McNemar exact p", "Fold Macro-F1 differences", "Paired t", "t-test p"], stat_rows)

    base_scores = ablations["Full: word (1,2), sublinear TF"]
    ablation_rows = []
    for name, scores in ablations.items():
        ablation_rows.append([
            name,
            fmt_mean_sd(scores),
            ", ".join(f"{value:.4f}" for value in scores),
            f"{np.mean(scores) - np.mean(base_scores):+.4f}",
        ])
    lines += ["", "## Feature ablation", "", "All ablations use the same five saved outer folds and LinearSVC C=1.0. Each vectorizer is fit only on its fold's training text. The combined word/character system is a FeatureUnion of word (1,2) and char_wb (3,5), both min_df=2 and sublinear TF with L2 normalization.", ""]
    lines += table(["Representation", "Macro-F1 (mean ± SD)", "Fold Macro-F1 values", "Mean difference vs full"], ablation_rows)

    lines += ["", "## OOF margin routing threshold sweep", "", "The score margin is the difference between the largest and second-largest LinearSVC one-vs-rest decision scores; it is not a probability. An item routes to human review when its predicted class is Suspicious or its margin is below tau. The counterfactual false-quarantine count is the number of reference-Valid records predicted Spam with margin at least tau. This is a triage diagnostic only: the model does not discard a complaint or make an official decision. Tau was selected on OOF predictions by the stated zero-Valid-to-Spam constraint and minimum review rate where possible; it is an empirical operating threshold, not probability calibration.", ""]
    lines += table(["tau", "Human review n", "Human review %", "Valid predicted Spam outside review"], [[f"{r['tau']:.1f}", r["review_n"], f"{r['review_pct']:.2f}%", r["false_quarantine_valid_as_spam"]] for r in threshold_rows])
    lines += ["", f"Selected provisional OOF tau: {selected_tau['tau']:.1f}; review routing {selected_tau['review_n']}/600 ({selected_tau['review_pct']:.2f}%); Valid-to-Spam counterfactual quarantines {selected_tau['false_quarantine_valid_as_spam']}. Rule: {tau_reason}.", ""]

    lines += ["## Controlled Offline Batch Replay Simulation using Curated Reference Labels", "", "No independent external barangay review-label file exists for this run. The replay therefore uses Final matrix label solely as a simulated reviewer-confirmed reference label, and is not evidence of actual human verification, field annotation, deployed HITL learning, or a causal workload reduction. Selection uses model outputs/text and group constraints; the curated labels are revealed only when a selected simulated record is added to training. Fold 5 (120 records, 100 groups) remains untouched for the replay test. Folds 1–4 are partitioned with six-way StratifiedGroupKFold, grouped by group_id, into an anchor and held-out simulated review pool; the split nearest the requested 400/80 sizes is selected. The anchor-only model's C is chosen by four-fold grouped tuning and then held fixed for all rounds to isolate the addition of records.", "", "Two selection strategies are simulated from the same review pool. Uncertainty selects the 20 lowest current-model margins, one record per group, and recomputes margins after each retraining. Stratified random intake samples 20 unique groups in proportion to the current model's predicted classes using a fixed seed; it does not stratify by the hidden curated target. Round 1 adds 20 records, and Round 2 adds a further 20 (40 cumulative). All selected labels are curated reference labels, not human-verified labels.", ""]
    replay_rows = []
    for row in replay["rounds"]:
        replay_rows.append([row["strategy"], row["round"], row["feedback_cumulative"], row["training_n"], f"{row['accuracy']:.4f}", f"{row['macro_f1']:.4f}"])
    lines += [f"Replay partition: anchor n={replay['anchor_n']} ({replay['anchor_group_n']} groups); simulated review pool n={replay['pool_n']} ({replay['pool_group_n']} groups); Fold 5 evaluation n={replay['heldout_n']} ({replay['heldout_group_n']} groups). The selected anchor/pool split was split {replay['sgkf_split_number']} of six. Anchor-selected LinearSVC C={replay['anchor_C']:g}.", ""]
    lines += table(["Selection strategy", "Round", "Cumulative added", "Training n", "Accuracy", "Macro-F1"], replay_rows)
    lines += ["", "### Simulated batch composition by curated reference label", ""]
    selection_rows = []
    for row in replay["selection"]:
        counts = row["simulated_reference_label_counts"]
        selection_rows.append([row["strategy"], row["batch"], row["records"], counts["Valid"], counts["Suspicious"], counts["Spam"]])
    lines += table(["Strategy", "Batch", "n", "Valid reference", "Suspicious reference", "Spam reference"], selection_rows)
    lines += ["", "### Round 0 versus Round 2 exact McNemar tests on Fold 5", ""]
    lines += table(["Round 2 strategy", "b: Round 0 correct / Round 2 wrong", "c: Round 2 correct / Round 0 wrong", "Exact two-sided p"], [[row["strategy"], row["b"], row["c"], f"{row['p_value']:.6g}"] for row in replay["comparisons"]])
    lines += ["", "This experiment is a controlled simulation under curated reference labels. It must not be described as externally human-verified feedback or as evidence that real officials' feedback improves the model. The held-out Fold 5 metrics are used only here for the prespecified replay comparison; the five-fold OOF summaries above are the general model comparison.", ""]

    lines += ["## Full-release model and weighted features", "", f"For the artifact, a five-fold group-aware search on the full 600-record release selected LinearSVC C={final_c:g} by mean inner Macro-F1; this value is used for the full-release fit. The performance estimates above remain based on held-out outer predictions. The saved bundle contains the fitted normalization + TF-IDF + LinearSVC pipeline, corpus hashes, selected C, the provisional OOF tau, label order, feature settings, and an explicit human-authority / no-auto-discard policy.", "", "The following coefficients are from the full-release LinearSVC and are descriptive model weights, not causal explanations. Top 15 positive and top 10 negative features are listed for each one-vs-rest class.", ""]
    feature_rows = []
    fitted_pipeline = production_model
    vectorizer = fitted_pipeline.named_steps["tfidf"]
    classifier = fitted_pipeline.named_steps["classifier"]
    feature_names = vectorizer.get_feature_names_out()
    for class_index, label in enumerate(classifier.classes_):
        weights = classifier.coef_[class_index]
        positive = np.argsort(weights)[-15:][::-1]
        negative = np.argsort(weights)[:10]
        for rank, idx in enumerate(positive, start=1):
            feature_rows.append([label, "Positive", rank, str(feature_names[idx]), f"{weights[idx]:.6f}"])
        for rank, idx in enumerate(negative, start=1):
            feature_rows.append([label, "Negative", rank, str(feature_names[idx]), f"{weights[idx]:.6f}"])
    lines += table(["Class", "Direction", "Rank", "Feature", "LinearSVC weight"], feature_rows)

    lines += ["", "## Reproducibility and interpretation notes", "", f"Python {sys.version.split()[0]}; scikit-learn {sklearn.__version__}; pandas {pd.__version__}; numpy {np.__version__}; scipy {scipy.__version__}; joblib {joblib.__version__}. random_state={SEED}. SHA-256 values are recorded in the integrity table.", "", "The curated corpus is balanced by purposive quota sampling and is not a prevalence sample. Platform composition is skewed (including a high Reddit share in Spam), and short news excerpts can omit context needed to interpret a quoted complaint. Report platform-slice metrics as diagnostics rather than estimates of deployment performance. No resampling, SMOTE, stemming, or English stopword stripping was used. The classifier supplies preliminary triage only; Suspicious is displayed to staff as Needs Human Review, and officials retain final authority.", ""]
    return "\n".join(lines)


def main():
    warnings.filterwarnings("default")
    merged, _ = load_and_assert_data()
    print("Integrity assertions passed: 600 rows; 200/200/200; 478 groups; no cross-fold group overlap; SHA-256 exact.", flush=True)
    X, y, groups, results = run_outer_cv(merged)
    fold_id = merged[FOLD_COLUMN].astype(int).to_numpy()
    ablations = run_ablations(X, y, fold_id)
    threshold_rows, selected_tau, tau_reason = run_threshold_sweep(merged, X, y, results)
    print("OOF margin threshold sweep complete.", flush=True)
    replay = run_replay_simulation(merged)
    print(
        f"Replay simulation complete: anchor={replay['anchor_n']}, pool={replay['pool_n']}, Fold 5={replay['heldout_n']}; labels are curated reference labels, not independent human annotations.",
        flush=True,
    )

    final_c, final_tuning = tune_parameter(X, y, groups, "LinearSVC", n_splits=5, seed=SEED)
    production_model = make_pipeline(LinearSVC(C=final_c, random_state=SEED))
    production_model.fit(X, y)
    bundle = {
        "pipeline": production_model,
        "model_name": "TF-IDF word (1,2) + LinearSVC",
        "model_version": "v1",
        "selected_C": final_c,
        "provisional_oof_tau": selected_tau["tau"],
        "tau_selection_rule": tau_reason,
        "tau_is_probability_calibrated": False,
        "auto_discard": False,
        "human_authority": True,
        "classes": [str(label) for label in production_model.named_steps["classifier"].classes_],
        "display_label_order": LABELS,
        "feature_settings": {"ngram_range": (1, 2), "min_df": 2, "sublinear_tf": True, "stop_words": None, "stemming": False, "norm": "l2"},
        "normalization": "lowercase; collapse and trim whitespace; preserve language-specific particles",
        "training_rows": int(len(merged)),
        "training_label_counts": y.value_counts().to_dict(),
        "group_count": int(groups.nunique()),
        "random_state": SEED,
        "dataset_sha256": EXPECTED_HASHES[RELEASE_PATH.name],
        "group_map_sha256": EXPECTED_HASHES[GROUP_PATH.name],
        "replay_evidence_type": "controlled simulation using curated Final matrix label reference labels; not independent human verification",
        "python_version": sys.version.split()[0],
        "scikit_learn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "joblib_version": joblib.__version__,
    }

    # Make the single-file normalizer importable by its stable namespace when the joblib bundle is loaded later.
    repo_root = str(ROOT)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    if __name__ == "__main__":
        sys.modules.setdefault("experiments.run_pipeline", sys.modules[__name__])
        WhitespaceNormalizer.__module__ = "experiments.run_pipeline"
    joblib.dump(bundle, MODEL_PATH, compress=3)
    REPORT_PATH.write_text(
        build_report(merged, results, y, ablations, threshold_rows, selected_tau, tau_reason, replay, final_c, final_tuning, production_model),
        encoding="utf-8",
    )
    print(f"Full-release selected C={final_c:g}; provisional OOF tau={selected_tau['tau']:.1f}.", flush=True)
    print(f"Wrote {REPORT_PATH.relative_to(ROOT)} and {MODEL_PATH.relative_to(ROOT)}.", flush=True)


if __name__ == "__main__":
    main()
