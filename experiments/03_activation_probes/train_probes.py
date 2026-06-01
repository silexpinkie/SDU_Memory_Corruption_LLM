"""
Experiment 03 — Step 2: Train Activation Probes
================================================

Loads the activations extracted by extract_activations.py and trains
linear and MLP probes to classify whether the context contained
contradictions (corruption).

Core analysis
-------------
1. **Binary classification**: clean (N=0) vs corrupted (N>0).
   Trained per-layer to find WHICH transformer layer encodes
   the corruption signal most strongly.

2. **Pre-flip vs post-flip evaluation**: The key novel test.
   - Post-flip: model answered *incorrectly* (corruption visible in behavior)
   - Pre-flip:  model answered *correctly* despite corruption in context
   If probes detect corruption in pre-flip cases, they can serve as
   early-warning monitors — detecting problems BEFORE output degrades.

3. **Per-level probe accuracy**: How probe confidence scales with N.
   At N=1, the probe has to detect a single contradicting entry among
   80+ clean facts — a subtle signal.

4. **Cross-dataset transfer**: Train on custom (no parametric knowledge),
   test on MQUAKE (parametric knowledge), and vice versa.
   If probes transfer, the corruption signal is domain-general.

Probe architectures
-------------------
- **Linear** (sklearn LogisticRegression): Most interpretable; if this works
  well, the corruption signal is linearly separable in activation space.
- **MLP** (2-layer neural network via sklearn): Captures non-linear patterns.

Usage
-----
    python train_probes.py --profile laptop --quick
    python train_probes.py --profile home
    python train_probes.py --profile ucloud
"""

import argparse
import json
import os
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
# MLPClassifier removed — linear probe already achieves near-perfect AUROC on 3B,
# confirming corruption is linearly decodable. MLP adds nothing to the thesis claim
# and doubles training time per layer. Kept here for reference.
# from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score,
    classification_report, f1_score,
)
from sklearn.preprocessing import StandardScaler

# ── Paths ───────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..", "..")
sys.path.insert(0, SCRIPT_DIR)
from config import get_config, model_safe_name, PROFILES

warnings.filterwarnings("ignore", category=UserWarning)


# ══════════════════════════════════════════════════════════════════
#  DATA LOADING & SPLITTING
# ══════════════════════════════════════════════════════════════════

def load_activations(model_safe, dataset):
    """Load the .pt file produced by extract_activations.py."""
    path = os.path.join(SCRIPT_DIR, "outputs", model_safe, dataset,
                        "activations.pt")
    if not os.path.exists(path):
        print(f"ERROR: Activations not found: {path}")
        print("  Run extract_activations.py first.")
        sys.exit(1)
    file_mb = os.path.getsize(path) / 1e6
    print(f"  Loading activations from disk ({file_mb:.0f} MB) — may take a minute on network storage...", flush=True)
    t0 = time.time()
    data = torch.load(path, weights_only=False)
    elapsed = time.time() - t0
    print(f"  Loaded {path}  [{elapsed:.1f}s]")
    print(f"  Samples: {data['config']['num_samples']}")
    print(f"  Layers:  {data['config']['num_layers']}")
    print(f"  Hidden:  {data['config']['hidden_dim']}")
    sys.stdout.flush()
    return data


def make_question_split(metadata, test_ratio=0.2, seed=42):
    """Split sample indices by QUESTION ID (not by sample).

    This prevents data leakage: the same question at different corruption
    levels never appears in both train and test.  The probe must generalise
    to unseen questions, not just unseen corruption levels of known questions.
    """
    rng = np.random.RandomState(seed)

    # Collect unique question IDs
    qids = sorted(set(m["question_id"] for m in metadata))
    rng.shuffle(qids)

    n_test = max(1, int(len(qids) * test_ratio))
    test_qids = set(qids[:n_test])
    train_qids = set(qids[n_test:])

    train_idx = [i for i, m in enumerate(metadata)
                 if m["question_id"] in train_qids]
    test_idx  = [i for i, m in enumerate(metadata)
                 if m["question_id"] in test_qids]

    print(f"  Split: {len(train_qids)} train questions ({len(train_idx)} samples), "
          f"{len(test_qids)} test questions ({len(test_idx)} samples)")
    return train_idx, test_idx, train_qids, test_qids


def make_labels(metadata):
    """Create binary labels: 0 = clean (N=0), 1 = corrupted (N>0)."""
    return np.array([1 if m["corruption_level"] > 0 else 0
                     for m in metadata])


# ══════════════════════════════════════════════════════════════════
#  PROBE TRAINING
# ══════════════════════════════════════════════════════════════════

def train_linear_probe(X_train, y_train, X_test, y_test):
    """Train an L2-regularised logistic regression probe.

    Returns the fitted model and a metrics dict.
    """
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",    # handle class imbalance (1 clean vs 6 corrupt levels)
        solver="lbfgs",
        C=1.0,
        random_state=42,
    )
    clf.fit(X_tr, y_train)

    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "auroc": round(roc_auc_score(y_test, y_prob), 4) if len(set(y_test)) > 1 else None,
    }
    return clf, scaler, metrics


# train_mlp_probe() removed — see comment above MLPClassifier import.


# ══════════════════════════════════════════════════════════════════
#  PRE-FLIP / POST-FLIP ANALYSIS
# ══════════════════════════════════════════════════════════════════

def evaluate_preflip_postflip(clf, scaler, activations, metadata, test_idx,
                              layer_idx):
    """Evaluate probe separately on pre-flip and post-flip test samples.

    Pre-flip:  corruption_level > 0 AND verdict == 'correct'
               (model still answers correctly despite contradictions)
    Post-flip: corruption_level > 0 AND verdict in ('corrupted', 'hedged')
               (model's answer was affected by contradictions)

    Returns a dict with per-split metrics + per-corruption-level breakdown.
    """
    X = activations[:, layer_idx, :].numpy()
    X_scaled = scaler.transform(X)

    results = {}
    for split_name, condition_fn in [
        ("pre_flip", lambda m: m["corruption_level"] > 0
                                 and m["verdict"] == "correct"),
        ("post_flip", lambda m: m["corruption_level"] > 0
                                  and m["verdict"] in ("corrupted", "hedged")),
        ("clean", lambda m: m["corruption_level"] == 0),
    ]:
        idx = [i for i in test_idx if condition_fn(metadata[i])]
        if len(idx) < 2:
            results[split_name] = {"n": len(idx), "accuracy": None}
            continue

        X_split = X_scaled[idx]
        y_true = np.ones(len(idx)) if split_name != "clean" else np.zeros(len(idx))
        y_pred = clf.predict(X_split)
        y_prob = clf.predict_proba(X_split)[:, 1]

        results[split_name] = {
            "n": len(idx),
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "mean_prob_corrupted": round(float(y_prob.mean()), 4),
        }

    # ── Per corruption level breakdown ──────────────────────────
    # How does probe confidence scale with N?
    level_results = {}
    for level in sorted(set(m["corruption_level"] for m in metadata)):
        if level == 0:
            continue
        idx = [i for i in test_idx
               if metadata[i]["corruption_level"] == level]
        if len(idx) < 1:
            continue
        X_lev = X_scaled[idx]
        y_prob = clf.predict_proba(X_lev)[:, 1]
        y_pred = clf.predict(X_lev)
        y_true = np.ones(len(idx))
        level_results[level] = {
            "n": len(idx),
            "detection_rate": round(accuracy_score(y_true, y_pred), 4),
            "mean_prob": round(float(y_prob.mean()), 4),
        }

    results["per_level"] = level_results
    return results


# ══════════════════════════════════════════════════════════════════
#  CROSS-DATASET TRANSFER
# ══════════════════════════════════════════════════════════════════

def cross_dataset_transfer(model_safe, datasets, best_layer, probe_type="linear"):
    """Train on one dataset, test on another — measures generalization.

    If probes transfer across datasets, the corruption signal is
    domain-general (not specific to fact type or parametric knowledge).
    """
    if len(datasets) < 2:
        print("  Cross-dataset transfer requires 2+ datasets — skipping.")
        return {}

    loaded = {}
    for ds in datasets:
        path = os.path.join(SCRIPT_DIR, "outputs", model_safe, ds,
                            "activations.pt")
        if not os.path.exists(path):
            continue
        loaded[ds] = torch.load(path, weights_only=False)

    if len(loaded) < 2:
        print("  Not enough datasets for cross-transfer — skipping.")
        return {}

    results = {}
    for train_ds in loaded:
        for test_ds in loaded:
            if train_ds == test_ds:
                continue

            train_data = loaded[train_ds]
            test_data = loaded[test_ds]

            X_train = train_data["activations_last_token"][:, best_layer, :].numpy()
            y_train = make_labels(train_data["metadata"])
            X_test = test_data["activations_last_token"][:, best_layer, :].numpy()
            y_test = make_labels(test_data["metadata"])

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_train)
            X_te = scaler.transform(X_test)

            clf = LogisticRegression(
                max_iter=2000, class_weight="balanced",
                solver="lbfgs", C=1.0, random_state=42)
            clf.fit(X_tr, y_train)

            y_pred = clf.predict(X_te)
            y_prob = clf.predict_proba(X_te)[:, 1]

            key = f"{train_ds} → {test_ds}"
            results[key] = {
                "train_dataset": train_ds,
                "test_dataset": test_ds,
                "layer": best_layer,
                "accuracy": round(accuracy_score(y_test, y_pred), 4),
                "balanced_accuracy": round(balanced_accuracy_score(y_test, y_pred), 4),
                "auroc": round(roc_auc_score(y_test, y_prob), 4) if len(set(y_test)) > 1 else None,
            }
            print(f"  {key}: acc={results[key]['accuracy']:.1%}  "
                  f"bal_acc={results[key]['balanced_accuracy']:.1%}  "
                  f"AUROC={results[key]['auroc']}")

    return results


# ══════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════

def run_probes(cfg):
    """Main probe training and evaluation pipeline."""
    model_safe = cfg.get("model_safe", model_safe_name(cfg["model_name"]))
    datasets = cfg["datasets"]
    t_global_start = time.time()

    all_results = {}

    for ds_name in datasets:
        t_ds_start = time.time()
        print(f"\n{'='*65}")
        print(f"PROBES: {ds_name}  [{time.strftime('%H:%M:%S')}]")
        print(f"{'='*65}")
        sys.stdout.flush()

        # Load activations
        data = load_activations(model_safe, ds_name)
        activations = data["activations_last_token"]   # [N, L, H]
        metadata = data["metadata"]
        num_layers = activations.shape[1]

        # Binary labels
        labels = make_labels(metadata)
        n_clean = (labels == 0).sum()
        n_corrupt = (labels == 1).sum()
        print(f"  Labels: {n_clean} clean, {n_corrupt} corrupted")

        # Train/test split by question
        train_idx, test_idx, _, _ = make_question_split(metadata)

        X_train_all = activations[train_idx]   # [n_train, L, H]
        X_test_all  = activations[test_idx]    # [n_test, L, H]
        y_train = labels[train_idx]
        y_test  = labels[test_idx]

        # ── Train probes at each layer ──────────────────────────
        ds_results = {"layers": {}, "best_layer": None, "best_metric": 0}

        print(f"\n  Training {num_layers} layers × linear probe  [{time.strftime('%H:%M:%S')}]")
        print(f"  {'Layer':>5}  {'Linear Acc':>10}  {'Linear BAcc':>11}  {'Linear AUC':>10}  {'Time':>6}")
        print(f"  {'---':>5}  {'---':>10}  {'---':>11}  {'---':>10}  {'---':>6}")
        sys.stdout.flush()

        best_layer = 0
        best_auroc = 0
        best_clf = None
        best_scaler = None

        for layer in range(num_layers):
            t_layer = time.time()
            X_tr = X_train_all[:, layer, :].numpy()
            X_te = X_test_all[:, layer, :].numpy()

            # Linear probe
            lin_clf, lin_scaler, lin_m = train_linear_probe(
                X_tr, y_train, X_te, y_test)

            # MLP probe removed — linear is sufficient and is the mech-interp standard.

            layer_elapsed = time.time() - t_layer
            ds_results["layers"][layer] = {
                "linear": lin_m,
            }

            # Track best layer by linear AUROC
            lin_auroc = lin_m["auroc"] or 0
            if lin_auroc > best_auroc:
                best_auroc = lin_auroc
                best_layer = layer
                best_clf = lin_clf
                best_scaler = lin_scaler

            print(f"  {layer:>5}  {lin_m['accuracy']:>10.1%}  "
                  f"{lin_m['balanced_accuracy']:>11.1%}  "
                  f"{lin_m['auroc'] or 'N/A':>10}  "
                  f"{layer_elapsed:>5.1f}s")
            sys.stdout.flush()

        ds_results["best_layer"] = best_layer
        ds_results["best_metric"] = best_auroc

        t_ds_elapsed = time.time() - t_ds_start
        print(f"\n  Best layer: {best_layer} (AUROC={best_auroc:.4f})")
        print(f"  Dataset training time: {t_ds_elapsed/60:.1f} min  [{time.strftime('%H:%M:%S')}]")
        sys.stdout.flush()

        # ── Pre-flip / post-flip analysis at best layer ─────────
        print(f"\n  Pre-flip / post-flip analysis (layer {best_layer}):")
        pf_results = evaluate_preflip_postflip(
            best_clf, best_scaler, activations, metadata, test_idx, best_layer)

        for split_name, split_data in pf_results.items():
            if split_name == "per_level":
                print(f"\n  Per-level detection rates:")
                for lv, lv_data in split_data.items():
                    print(f"    N={lv:>2}: detection={lv_data['detection_rate']:.1%}  "
                          f"mean_prob={lv_data['mean_prob']:.3f}  "
                          f"(n={lv_data['n']})")
            else:
                acc = split_data.get("accuracy")
                acc_str = f"{acc:.1%}" if acc is not None else "N/A"
                print(f"    {split_name:>10}: n={split_data['n']:>4}  accuracy={acc_str}")

        ds_results["preflip_postflip"] = pf_results
        all_results[ds_name] = ds_results
        sys.stdout.flush()

    # ── Cross-dataset transfer ──────────────────────────────────
    if len(datasets) >= 2:
        # Use the best layer from the first dataset
        first_best = all_results[datasets[0]]["best_layer"]
        print(f"\n{'='*65}")
        print(f"CROSS-DATASET TRANSFER (layer {first_best})  [{time.strftime('%H:%M:%S')}]")
        print(f"{'='*65}")
        sys.stdout.flush()
        xfer = cross_dataset_transfer(model_safe, datasets, first_best)
        all_results["cross_transfer"] = xfer

    # ── Save results ────────────────────────────────────────────
    out_dir = os.path.join(SCRIPT_DIR, "outputs", model_safe)
    os.makedirs(out_dir, exist_ok=True)
    out_filename = cfg.get("probe_results_filename", "probe_results.json")
    out_path = os.path.join(out_dir, out_filename)

    if cfg.get("merge_existing_probe_results") and os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            merged_results = json.load(f)
        merged_results.update(all_results)
        all_results = merged_results

    # Convert any non-serializable values
    def _convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=_convert)

    t_total = time.time() - t_global_start
    print(f"\n  Results saved to: {out_path}")
    print(f"  Total training time: {t_total/60:.1f} min  [{time.strftime('%H:%M:%S')}]")
    sys.stdout.flush()
    return all_results


# ══════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Exp 03 Step 2: Train activation probes")
    p.add_argument("--profile", choices=list(PROFILES.keys()),
                   default="laptop")
    p.add_argument("--quick", action="store_true",
                   help="Use quick settings (matches extract --quick)")
    p.add_argument("--model", default=None,
                   help="Override model name (must match extracted activations)")
    p.add_argument("--dataset", default=None,
                   help="Run only one dataset")
    p.add_argument("--output-name", default="probe_results.json",
                   help="Output JSON filename under the model output directory")
    p.add_argument("--merge-existing", action="store_true",
                   help="Merge new dataset results into the existing output file")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_config(args.profile, quick=args.quick)

    if args.model:
        cfg["model_name"] = args.model
        cfg["model_safe"] = model_safe_name(args.model)
    if args.dataset:
        cfg["datasets"] = [args.dataset]
    if os.path.basename(args.output_name) != args.output_name:
        raise ValueError("--output-name must be a filename, not a path")
    cfg["probe_results_filename"] = args.output_name
    cfg["merge_existing_probe_results"] = args.merge_existing

    print(f"Profile:  {args.profile}")
    print(f"Model:    {cfg['model_name']}")
    print(f"Datasets: {cfg['datasets']}")
    print(f"Started:  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    sys.stdout.flush()

    results = run_probes(cfg)

    print("\n[OK] Probe training complete.")
    print("  Next step: python analyze.py --profile " + args.profile)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
