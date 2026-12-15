"""Train and evaluate all baselines, our model and the controls.

  B0  srcip-in-attacker-/24 rule        (diagnostic, uses the IP)
  B1  global XGBoost (Stage 1)
  B2  sticky host rule on p1            (k_alerts chosen on val)
  B3  per-host EWMA of p1               (alpha chosen on val)
  M   Stage 2: flow features + context  (k chosen on val)
  C1  M with context from shuffled p1   (order destroyed, same k as M)
  C2  M with context from true labels   (oracle, same k as M)

Every choice (k, k_alerts, alpha) uses validation PR-AUC only; the test split
is scored once at the end. Thresholds for TPR@FPR come from validation.

Run:  python run_experiments.py            (all features)
      python run_experiments.py --drop-ttl (without sttl, dttl, ct_state_ttl)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import host_baselines as hb
from src import stage1, stage2
from src.evaluate import evaluate, recall_by_category
from src.features import CONTEXT_COLUMNS, HostHistory, flow_feature_names, shuffle_within
from src.load_split import load_flows, split_flows

ROOT = Path(__file__).resolve().parent


def duplicate_of_train(df, features):
    """True for flows whose exact feature vector also occurs in train."""
    key = pd.util.hash_pandas_object(df[features], index=False)
    return key.isin(set(key[df.split == "train"])).to_numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--drop-ttl", action="store_true")
    p.add_argument("--m", type=int, default=5, help="number of OOF blocks")
    p.add_argument("--ks", type=int, nargs="+", default=[5, 20, 100])
    p.add_argument("--k-alerts", type=int, nargs="+", default=[1, 5, 20])
    p.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    variant = "no_ttl" if args.drop_ttl else "all_features"
    out = ROOT / "results" / "main" / variant
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    df = split_flows(load_flows(), seed=args.seed,
                     boundaries_file=out / "split_boundaries.json")
    y = df.label.to_numpy()
    features = flow_feature_names(df, drop_ttl=args.drop_ttl)
    X = df[features]
    rows = {s: np.flatnonzero(df.split == s) for s in ["train", "val", "test"]}
    history = HostHistory(df)
    log(f"{len(features)} flow features: {features}")

    # Stage 1 (B1): OOF scores on train, final model for val/test.
    p1 = np.full(len(df), np.nan)
    p1_oof, blocks = stage1.oof_scores(X.iloc[rows["train"]], y[rows["train"]], args.m)
    p1[rows["train"]] = p1_oof
    final = stage1.fit(X.iloc[rows["train"]], y[rows["train"]])
    for s in ["val", "test"]:
        p1[rows[s]] = stage1.score(final, X.iloc[rows[s]])
    log("stage 1 done")

    selection = []  # every candidate tried on validation

    def val_pr(scores):
        return average_precision_score(y[rows["val"]], scores[rows["val"]])

    def choose(name, candidates):
        """candidates: {setting: full-length score array}; pick best val PR-AUC."""
        best = None
        for setting, scores in candidates.items():
            pr = val_pr(scores)
            selection.append({"model": name, "setting": setting, "pr_auc_val": pr})
            if best is None or pr > best[1]:
                best = (setting, pr, scores)
        log(f"{name}: chose {best[0]} (val PR-AUC {best[1]:.4f})")
        return best[0], best[2]

    scores = {"B0 prefix rule": hb.prefix_rule_scores(df), "B1 global XGBoost": p1}
    chosen = {}
    chosen["B2 k_alerts"], scores["B2 sticky host"] = choose(
        "B2", {k: hb.sticky_scores(history, p1, k) for k in args.k_alerts})
    chosen["B3 alpha"], scores["B3 host EWMA"] = choose(
        "B3", {a: hb.ewma_scores(history, p1, a) for a in args.alphas})

    # Stage 2 (M): trained on OOF blocks 2..m only.
    train2 = rows["train"][len(blocks[0]):]
    evals = {"val": rows["val"], "test": rows["test"]}

    def run_stage2(context_score, k):
        model, s = stage2.fit_and_score(X, y, history, context_score, k, train2, evals)
        full = np.full(len(df), np.nan)
        full[rows["val"]], full[rows["test"]] = s["val"], s["test"]
        return model, full

    fits = {k: run_stage2(p1, k) for k in args.ks}
    log("stage 2 candidates done")
    k, scores["M stage 2"] = choose("M", {k: f[1] for k, f in fits.items()})
    chosen["M k"] = k
    importance = pd.Series(fits[k][0].get_booster().get_score(importance_type="gain"))
    importance = (importance / importance.sum()).sort_values(ascending=False)

    shuffled = shuffle_within(df, p1, seed=args.seed + 1)
    c1_model, scores["C1 shuffled context"] = run_stage2(shuffled, k)
    c2_model, scores["C2 oracle context"] = run_stage2(y.astype(float), k)
    log("controls done")

    # Trained models. B0, B2 and B3 are rules, so have no file.
    model_dir = ROOT / "models" / variant
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, model in {"B1_global_xgboost": final, "M_stage2": fits[k][0],
                        "C1_shuffled_context": c1_model,
                        "C2_oracle_context": c2_model}.items():
        model.save_model(model_dir / f"{name}.ubj")
    log(f"models saved to {model_dir}")

    # Evaluation on test (once).
    y_val, y_test = y[rows["val"]], y[rows["test"]]
    not_dup = ~duplicate_of_train(df, features)[rows["test"]]
    cats = df.attack_cat.to_numpy()[rows["test"]]
    metrics, cat_recall = [], {}
    for name, s in scores.items():
        s_val, s_test = s[rows["val"]], s[rows["test"]]
        for subset, mask in [("all test", None), ("test w/o train duplicates", not_dup)]:
            metrics.append({"model": name, "subset": subset,
                            **evaluate(y_val, s_val, y_test, s_test, mask)})
        cat_recall[name] = recall_by_category(y_val, s_val, cats, s_test)
    metrics = pd.DataFrame(metrics)
    cat_recall = pd.DataFrame(cat_recall)

    metrics.to_csv(out / "metrics.csv", index=False)
    cat_recall.to_csv(out / "recall_by_category_at_fpr_0.01.csv")
    pd.DataFrame(selection).to_csv(out / "validation_selection.csv", index=False)
    np.savez_compressed(out / "scores.npz", y_val=y_val, y_test=y_test,
                        **{f"{n}|val": s[rows["val"]] for n, s in scores.items()},
                        **{f"{n}|test": s[rows["test"]] for n, s in scores.items()})

    pd.set_option("display.width", 200)
    report = [
        f"variant: {variant}   seed {args.seed}   OOF blocks m={args.m}",
        f"flow features ({len(features)}): {', '.join(features)}",
        f"chosen on validation: {json.dumps({a: float(b) for a, b in chosen.items()})}",
        f"stage 2 trained on {len(train2):,} flows (OOF blocks 2..{args.m})",
        f"test flows without an exact duplicate in train: {not_dup.sum():,} of {len(not_dup):,}",
        "", "=== Metrics (thresholds for @FPR from validation normals) ===",
        metrics.round(4).to_string(index=False),
        "", "=== Recall per attack category at val-chosen FPR 1% threshold ===",
        cat_recall.round(3).to_string(),
        "", "=== Validation selection ===",
        pd.DataFrame(selection).round(4).to_string(index=False),
        "", f"=== Stage 2 (k={k}) feature importance, share of total gain, top 15 ===",
        importance.head(15).round(4).to_string(),
        f"context features' total share: {importance.reindex(CONTEXT_COLUMNS).fillna(0).sum():.4f}",
    ]
    (out / "report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    log(f"written to {out}")


if __name__ == "__main__":
    main()
