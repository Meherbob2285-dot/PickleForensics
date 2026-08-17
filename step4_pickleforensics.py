"""
═══════════════════════════════════════════════════════════════════
PICKLEFORENSICS  —  STEP 4: The PickleForensics Classifier
═══════════════════════════════════════════════════════════════════

WHAT THIS DOES
--------------
Trains a Decision Tree classifier (Alhazen-style) and extracts:
  1. A LEARNED CIRCUMSTANCE PREDICATE — the human-readable "why"
  2. FEATURE IMPORTANCES — which features matter most
  3. STATIC MONITORING RULES — lightweight scanner rules (RQ3)

ALHAZEN CONNECTION
------------------
Alhazen (Kampmann et al. 2023) answers: "WHEN does program P exhibit
behaviour B?" by training a decision tree over grammar-derived input
features. PickleForensics applies the same idea to malicious PTMs:
  - "Program P" = the pickle deserialiser
  - "Behaviour B" = malicious code execution
  - "Grammar features" = pickle opcode features (our grammar)
  - "Input" = the pickle file being loaded

The decision tree learns a CIRCUMSTANCE: a set of conditions on
the pickle's opcode structure that predict malicious behaviour.
This is the OUTPUT that DynaHug does NOT produce.

WHAT ARE CONSTRAINTS? (important distinction)
--------------------------------------------
The decision tree produces THRESHOLD PREDICATES like:
  global_nonstd_any > 0.5  AND  op_present_REDUCE > 0.5

These are NOT constraints in the formal sense. They are:
  - Independent threshold checks on individual feature values
  - Learned from data (not specified by a human)
  - Cannot express ORDERING (e.g. GLOBAL must come BEFORE REDUCE)
  - Cannot express QUANTIFIERS (e.g. FOR ALL GLOBAL calls, ...)

The bigram feature "bigram_GLOBAL_then_REDUCE" is our CLOSEST
thing to a sequential constraint — it checks whether GLOBAL
immediately precedes REDUCE. But it's still just a binary count,
not a formal constraint.

WHAT CONSTRAINTS WE ARE CURRENTLY HANDLING:
  ✓ Presence constraint:  "GLOBAL opcode must/must not exist"
  ✓ Frequency constraint: "GLOBAL frequency > threshold"
  ✓ Namespace constraint: "GLOBAL must import from standard namespace"
  ✓ Sequence constraint:  "GLOBAL must precede REDUCE" (via bigram)
  ✗ Quantified constraint: "FOR ALL GLOBAL calls, namespace ∈ std_lib"
  ✗ Structural constraint: "REDUCE must follow its GLOBAL within 5 ops"
  ✗ Relational constraint: "IF namespace is non-std THEN arg has no URL"

PLANNED CONSTRAINTS (Approach B — AVICENNA/ISLa):
  These require a formal pickle grammar + Z3 solver integration.
  They would catch more sophisticated evasion attempts.
"""

import os, json, warnings
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text, _tree
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (precision_score, recall_score, f1_score,
                              confusion_matrix, classification_report)
import joblib
warnings.filterwarnings("ignore")

META_COLS = ["filename", "label", "label_str", "attack_type", "picklescan_blocks"]
OPCODE_FEATURE_PRIORITY = [
    "global_nonstd_any", "global_nonstd_freq", "global_nonstd_count",
    "op_present_REDUCE", "op_freq_REDUCE", "op_present_GLOBAL",
    "bigram_GLOBAL_then_REDUCE", "bigram_STACK_GLOBAL_then_REDUCE",
    "global_total",
]
SYSCALL_FEATURE_PRIORITY = [
    "sc_freq_execve", "sc_freq_clone", "sc_freq_socket",
    "sc_freq_connect", "sc_freq_vfork",
]


# ─────────────────────────────────────────────────────────────────────
# PREDICATE EXTRACTION
# ─────────────────────────────────────────────────────────────────────

def extract_all_predicates(tree: DecisionTreeClassifier,
                            feat_names: list) -> list:
    """
    Walk EVERY path in the decision tree from root to leaf.
    For each path that ends in a MALICIOUS leaf, record:
      - The conditions along that path (the "circumstance")
      - The confidence (fraction of malicious samples at that leaf)
      - The support (number of samples at that leaf)

    Returns ALL malicious paths sorted by confidence, so we can show
    both the primary predicate and alternatives.
    """
    t     = tree.tree_
    paths = []

    def walk(node, depth, conditions):
        # Base case: this is a leaf node
        is_leaf = (t.children_left[node] == _tree.TREE_LEAF)
        if is_leaf or depth > 8:
            values = t.value[node][0]
            total  = values.sum()
            if total == 0:
                return
            n_ben = values[0]
            n_mal = values[1]
            if n_mal > 0:  # Only record paths to malicious leaves
                confidence = n_mal / total
                paths.append({
                    "confidence": round(confidence, 4),
                    "support":    int(n_mal),
                    "n_benign":   int(n_ben),
                    "conditions": list(conditions),
                    "pure":       (n_ben == 0),  # True = no benign samples in leaf
                })
            return

        # Recursive: split at this internal node
        feat_idx = t.feature[node]
        if feat_idx == _tree.TREE_UNDEFINED or feat_idx < 0:
            return
        feat_name = feat_names[feat_idx]
        threshold = round(t.threshold[node], 6)

        walk(t.children_left[node],  depth + 1,
             conditions + [f"{feat_name} ≤ {threshold}"])
        walk(t.children_right[node], depth + 1,
             conditions + [f"{feat_name} > {threshold}"])

    walk(0, 0, [])

    # Sort: pure leaves first, then by confidence, then by support
    paths.sort(key=lambda p: (-int(p["pure"]), -p["confidence"], -p["support"]))
    return paths


def format_predicate(path: dict) -> str:
    """Format a single decision path as a human-readable predicate."""
    conf  = path["confidence"]
    supp  = path["support"]
    conds = path["conditions"]
    lines = [f"  [Confidence: {conf:.0%} | Malicious samples: {supp}]"]
    lines.append("  A model is MALICIOUS when ALL of the following hold:")
    for c in conds:
        lines.append(f"    AND  {c}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────
# STATIC RULE EXTRACTION (RQ3 — Monitoring)
# ─────────────────────────────────────────────────────────────────────

def extract_monitoring_rules(tree: DecisionTreeClassifier,
                              feat_names: list) -> list:
    """
    Extract high-confidence decision paths that use OPCODE features only.
    These can be deployed as static scanner rules without Docker overhead.
    A "rule" here means: a conjunctive condition that, if true, should
    trigger a malicious flag — derived from the tree structure.

    Current constraints we handle in these rules:
      - Presence constraint:  "global_nonstd_any > 0.5"
      - Frequency constraint: "global_nonstd_freq > X"
      - Sequence constraint:  "bigram_GLOBAL_then_REDUCE > 0.5"
    """
    all_paths = extract_all_predicates(tree, feat_names)

    # Filter to paths using only opcode/grammar features (deployable without strace)
    opcode_keywords = ["global_", "op_", "bigram_"]
    rules = []
    for path in all_paths:
        if path["confidence"] < 0.85:
            continue
        opcode_conds = [c for c in path["conditions"]
                        if any(c.startswith(k) for k in opcode_keywords)]
        if opcode_conds:
            rules.append({
                "rule_id":    f"PF-{len(rules)+1:03d}",
                "confidence": path["confidence"],
                "support":    path["support"],
                "conditions": opcode_conds,
                "rule_str":   "  AND  ".join(opcode_conds),
                "type":       "opcode_static",  # can run without Docker
            })
    return rules[:5]  # Top 5 rules


# ─────────────────────────────────────────────────────────────────────
# MAIN TRAINING
# ─────────────────────────────────────────────────────────────────────

def train_pickleforensics(feat_df: pd.DataFrame, feat_cols: list) -> dict:
    """
    Train the PickleForensics decision tree with opcode-first features.
    We train TWO trees:
      Tree A: opcode features ONLY (no syscall simulation)
              → This is the "primary" tree — deployable without Docker
      Tree B: opcode + syscall features combined
              → Shows how behavioural evidence adds supporting context
    """
    X_all = feat_df[feat_cols].values.astype(np.float32)
    y_all = feat_df["label"].values

    # Separate feature families
    opcode_cols  = [c for c in feat_cols
                    if c.startswith("op_") or c.startswith("global_")
                    or c.startswith("bigram_")]
    syscall_cols = [c for c in feat_cols if c.startswith("sc_")]

    X_op = feat_df[opcode_cols].values.astype(np.float32)
    X_sc = feat_df[syscall_cols].values.astype(np.float32)

    # Stratified train/test split (80/20)
    idx     = np.arange(len(y_all))
    tr_idx, te_idx = train_test_split(
        idx, test_size=0.2, random_state=42, stratify=y_all)

    X_all_tr, X_all_te = X_all[tr_idx], X_all[te_idx]
    X_op_tr,  X_op_te  = X_op[tr_idx],  X_op[te_idx]
    y_tr,     y_te      = y_all[tr_idx], y_all[te_idx]

    results = {}

    # Curated opcode features for Tree A — only the semantically
    # meaningful ones. Using ALL 116 opcode features risks the tree
    # picking proxy features (e.g. op_present_PERSID: benign PyTorch
    # models happen to have it; simple payloads don't — discriminating
    # but not meaningful). Curated set forces the genuine attack signature.
    curated_cols = [c for c in opcode_cols if any(k in c for k in [
        "global_nonstd", "global_total",
        "op_present_REDUCE", "op_freq_REDUCE",
        "op_present_GLOBAL", "op_freq_GLOBAL",
        "op_present_TUPLE1", "op_present_BINUNICODE",
        "op_present_SHORT_BINUNICODE", "bigram_",
    ])]
    X_cur_tr = feat_df.iloc[tr_idx][curated_cols].values.astype(np.float32)
    X_cur_te = feat_df.iloc[te_idx][curated_cols].values.astype(np.float32)

    for name, X_tr, X_te, cols in [
        ("Tree A — Curated opcode features (static, no Docker)",
         X_cur_tr, X_cur_te, curated_cols),
        ("Tree B — Opcode + Syscall features combined",
         X_all_tr, X_all_te, feat_cols),
    ]:
        print(f"\n  ── {name} ──")

        # Grid search over depth and leaf size
        best_dt, best_f1, best_params = None, -1, {}
        for max_depth in [2, 3, 4, 5]:
            for msl in [1, 2, 3, 5]:
                dt = DecisionTreeClassifier(
                    max_depth=max_depth,
                    min_samples_leaf=msl,
                    class_weight="balanced",
                    random_state=42
                ).fit(X_tr, y_tr)
                f = f1_score(y_te, dt.predict(X_te), zero_division=0)
                if f > best_f1:
                    best_f1    = f
                    best_dt    = dt
                    best_params = {"max_depth": max_depth, "min_samples_leaf": msl}

        preds = best_dt.predict(X_te)
        tn, fp, fn, tp = confusion_matrix(y_te, preds, labels=[0,1]).ravel()
        prec   = precision_score(y_te, preds, zero_division=0)
        recall = recall_score(y_te, preds, zero_division=0)
        f1     = f1_score(y_te, preds, zero_division=0)
        cv     = cross_val_score(
            DecisionTreeClassifier(**best_params, class_weight="balanced",
                                   random_state=42),
            X_tr, y_tr, cv=StratifiedKFold(5), scoring="f1")

        print(f"    Best params: max_depth={best_params['max_depth']}, "
              f"min_samples_leaf={best_params['min_samples_leaf']}")
        print(f"    TP={tp}  TN={tn}  FP={fp}  FN={fn}")
        print(f"    Precision={prec:.4f}  Recall={recall:.4f}  F1={f1:.4f}")
        print(f"    5-fold CV F1: {cv.mean():.4f} ± {cv.std():.4f}")

        # Feature importances
        imp = pd.Series(best_dt.feature_importances_, index=cols)
        imp = imp[imp > 0].sort_values(ascending=False)
        print(f"\n    Top features by Gini importance:")
        for feat, val in imp.head(8).items():
            feat_type = "OPCODE" if any(feat.startswith(k)
                                        for k in ["op_","global_","bigram_"]) else "SYSCALL"
            print(f"      [{feat_type}] {feat:<45} {val:.4f}")

        # Extract all predicates
        all_paths = extract_all_predicates(best_dt, list(cols))
        print(f"\n    Learned circumstance predicates (all malicious paths):")
        for i, path in enumerate(all_paths[:3], 1):
            print(f"\n    Predicate {i}:")
            print(format_predicate(path))

        # Per-attack detection
        te_df = feat_df.iloc[te_idx].copy()
        te_df["pf_pred"] = preds
        print(f"\n    Detection by attack type:")
        for att, grp in te_df[te_df.label==1].groupby("attack_type"):
            rate = grp["pf_pred"].mean()
            sym  = "✓" if rate > 0.5 else "✗"
            print(f"      {sym} {att:<22} {rate*100:.0f}%")

        # Save model
        key = "opcode_only" if "Curated" in name else "combined"
        joblib.dump(best_dt, f"models/pf_tree_{key}.joblib")
        np.save(f"models/feat_cols_{key}.npy", np.array(cols))

        metrics = {"TP":int(tp),"TN":int(tn),"FP":int(fp),"FN":int(fn),
                   "precision":round(prec,4),"recall":round(recall,4),
                   "f1":round(f1,4),
                   "cv_mean":round(cv.mean(),4),"cv_std":round(cv.std(),4)}

        rules = extract_monitoring_rules(best_dt, list(cols))
        results[key] = {
            "metrics": metrics, "params": best_params,
            "predicates": all_paths[:3], "rules": rules,
            "top_features": imp.head(8).to_dict()
        }

    with open("results/pickleforensics_metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    return results, te_idx, y_te


if __name__ == "__main__":
    print("─" * 60)
    print("STEP 4: PickleForensics Classifier")
    print("─" * 60)

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    df  = pd.read_parquet("features/features.parquet")
    fc  = [c for c in df.columns if c not in META_COLS]

    results, te_idx, y_te = train_pickleforensics(df, fc)

    print("\n  Monitoring rules (deployable without Docker):")
    for tree_key in ["opcode_only", "combined"]:
        rules = results.get(tree_key, {}).get("rules", [])
        if rules:
            print(f"\n  From {tree_key} tree:")
            for r in rules:
                print(f"    {r['rule_id']}  [conf={r['confidence']:.0%}  "
                      f"support={r['support']}]")
                print(f"      IF  {r['rule_str']}")

    print(f"\n  Models saved → models/")
    print(f"  Metrics saved → results/pickleforensics_metrics.json\n")
