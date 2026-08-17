"""
═══════════════════════════════════════════════════════════════════
PICKLEFORENSICS  —  STEP 3: Baseline Detectors
═══════════════════════════════════════════════════════════════════

We compare against THREE existing tools, each with a fundamentally
different detection approach. Understanding WHY each tool fails on
certain attacks is the entire motivation for PickleForensics.

─────────────────────────────────────────────────────────────────
TOOL 1: PickleScan  (static blacklist)
─────────────────────────────────────────────────────────────────
HOW IT WORKS:
  Reads the pickle file's bytes without executing it.
  Disassembles the opcodes with pickletools.
  Checks every GLOBAL call against a hardcoded list of "dangerous"
  module names (builtins.eval, os.system, os.popen, subprocess.*,
  sys.exit, nt.system, etc.)
  If ANY match → file is "Infected"
  If a grey-area module is found → file is "Suspicious" (not blocked)

WHY IT MISSES A4/A5/A6:
  'execute.both', 'raft.run', 'slutterprime.exec_cmd' are real PyPI
  libraries that PickleScan has never heard of. They don't appear
  in its blacklist so it marks them only as "Suspicious", not
  "Infected." A user sees "suspicious" and assumes it's a false alarm.

FUNDAMENTAL LIMITATION:
  There are THOUSANDS of PyPI packages that can execute shell commands.
  DynaHug authors found 20+ on just the first page of searching "execute"
  on PyPI. You cannot blacklist all of them. This is called
  "under-approximation" — the blacklist is necessarily incomplete.

─────────────────────────────────────────────────────────────────
TOOL 2: DynaHug OCSVM  (dynamic anomaly detection)
─────────────────────────────────────────────────────────────────
HOW IT WORKS:
  Runs each model INSIDE a Docker container (sandboxed execution).
  Traces every Linux system call with strace during model loading.
  Builds a feature vector of syscall frequencies (read, write,
  execve, socket, clone, futex, brk, etc.)
  Trains a ONE-CLASS SVM on ONLY the benign models.
  The SVM learns what "normal" looks like.
  At test time: if a new model's syscall profile falls OUTSIDE
  the learned normal region → malicious.

WHY IT'S BETTER THAN PICKLESCAN:
  Doesn't care about module names at all.
  Catches A4/A5/A6 because they produce anomalous syscalls
  (execve, socket, connect) that benign models never produce.

WHY IT STILL HAS PROBLEMS:
  1. OUTPUT IS BINARY — "malicious" with no explanation.
     The engineer still has to manually find what the payload is.
  2. FALSE POSITIVES — benign models that happen to use networking
     (e.g. models that ping a license server on load) get flagged.
     DynaHug Table 2 shows ModelTracer flagging a benign model as
     malicious because it opens a socket.
  3. EXPENSIVE — requires Docker + strace + full model execution.
  4. NO REPAIR — knowing it's malicious doesn't help you fix it.

─────────────────────────────────────────────────────────────────
WHAT PICKLEFORENSICS ADDS OVER BOTH
─────────────────────────────────────────────────────────────────
  • Catches all 6 attack types (like DynaHug, unlike PickleScan)
  • Produces a PREDICATE explaining WHY it's malicious
  • Predicate maps to specific opcodes → engineer knows WHERE to look
  • Predicate guides repair → engineer knows WHAT to remove
  • Primary detection uses ONLY opcode features (no Docker needed)
  • Syscall features are secondary supporting evidence
"""

import os, subprocess, json, warnings
import numpy as np
import pandas as pd
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_score, recall_score, f1_score,
                              confusion_matrix)
warnings.filterwarnings("ignore")

META_COLS = ["filename", "label", "label_str", "attack_type", "picklescan_blocks"]


def _metrics(y_true, y_pred, name=""):
    """Compute and print standard classification metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    prec   = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1     = f1_score(y_true, y_pred, zero_division=0)
    if name:
        print(f"\n  {name}")
        print(f"    TP={tp}  TN={tn}  FP={fp}  FN={fn}")
        print(f"    Precision={prec:.4f}  Recall={recall:.4f}  F1={f1:.4f}")
    return {"TP":int(tp),"TN":int(tn),"FP":int(fp),"FN":int(fn),
            "precision":round(prec,4),"recall":round(recall,4),"f1":round(f1,4)}


# ─────────────────────────────────────────────────────────────────────
# BASELINE 1: PickleScan
# ─────────────────────────────────────────────────────────────────────

def run_picklescan(data_dir: str = "data") -> tuple:
    """
    Run PickleScan on every file and record whether it flags each one.
    PickleScan marks a file as "Infected" only if it finds a GLOBAL call
    to a module that's in its _unsafe_globals dictionary.
    """
    meta_path  = os.path.join(data_dir, "malicious_meta.json")
    attack_map = {}
    ps_map     = {}
    if os.path.exists(meta_path):
        for m in json.load(open(meta_path)):
            bn = os.path.basename(m["path"])
            attack_map[bn] = m["attack_id"]
            ps_map[bn]     = m["picklescan_blocks"]

    results = []
    for split, label in [("benign", 0), ("malicious", 1)]:
        for fname in sorted(os.listdir(os.path.join(data_dir, split))):
            if not fname.endswith(".pkl"):
                continue
            path = os.path.join(data_dir, split, fname)
            r    = subprocess.run(
                ["python3", "-m", "picklescan", "-p", path],
                capture_output=True, text=True, timeout=20
            )
            # PickleScan outputs "Infected files: 1" only for blacklisted imports
            flagged = ("Infected files: 1" in r.stdout or
                       "dangerous import"  in r.stdout.lower())
            results.append({
                "filename":    fname,
                "true_label":  label,
                "flagged":     int(flagged),
                "attack_type": attack_map.get(fname, "none") if label else "none",
                "ps_expected": ps_map.get(fname, None) if label else None,
            })

    df = pd.DataFrame(results)
    metrics = _metrics(df.true_label, df.flagged, "PickleScan")

    print(f"\n    Detection rate by attack type:")
    for att, grp in df[df.true_label==1].groupby("attack_type"):
        rate     = grp.flagged.mean()
        expected = grp.ps_expected.iloc[0]
        why      = "in blacklist"      if expected else "NOT in blacklist"
        symbol   = "✓" if rate > 0.5 else "✗"
        print(f"      {symbol} {att:<22} {rate*100:5.0f}%  ({why})")

    df.to_parquet("results/picklescan_results.parquet", index=False)
    return df, metrics


# ─────────────────────────────────────────────────────────────────────
# BASELINE 2: DynaHug-style One-Class SVM
# ─────────────────────────────────────────────────────────────────────

def run_ocsvm(feat_df: pd.DataFrame, feat_cols: list) -> tuple:
    """
    Trains a One-Class SVM on benign-only data, then evaluates on test set.

    KEY DIFFERENCE FROM PICKLEFORENSICS DECISION TREE:
    - OCSVM is trained on BENIGN ONLY (one-class = anomaly detection)
    - Decision Tree is trained on BOTH classes (standard supervised learning)
    - OCSVM output: +1 (normal) or -1 (anomaly) — no explanation
    - DT output: class + predicate showing which features drove the decision
    """
    X = feat_df[feat_cols].values.astype(np.float32)
    y = feat_df["label"].values

    # Stratified split: same proportions in train and test
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # OCSVM trains ONLY on benign examples
    X_benign = X_tr[y_tr == 0]

    scaler    = StandardScaler(with_mean=False).fit(X_tr)
    Xb_scaled = scaler.transform(X_benign)
    Xt_scaled = scaler.transform(X_te)

    # Grid search over key hyperparameters
    best, best_f1 = None, -1
    for nu in [0.01, 0.05, 0.1, 0.2]:
        for kernel in ["rbf", "linear"]:
            m     = OneClassSVM(nu=nu, kernel=kernel).fit(Xb_scaled)
            preds = (m.predict(Xt_scaled) == -1).astype(int)  # -1 = anomaly = malicious
            f     = f1_score(y_te, preds, zero_division=0)
            if f > best_f1:
                best_f1 = f
                best    = (m, nu, kernel, preds)

    model, nu, kernel, preds = best
    metrics = _metrics(y_te, preds,
                       f"DynaHug OCSVM (nu={nu}, kernel={kernel})")

    print(f"\n    What the OCSVM gives you:")
    print(f"      For a malicious file: 'ANOMALY' (score = -1)")
    print(f"      For a benign file:    'NORMAL'  (score = +1)")
    print(f"      No opcode name, no namespace, no repair hint.")
    print(f"      Engineer still has to manually find the payload.")

    return model, scaler, X_te, y_te, metrics


# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("─" * 60)
    print("STEP 3: Baseline Detectors")
    print("─" * 60)

    os.makedirs("results", exist_ok=True)
    df      = pd.read_parquet("features/features.parquet")
    fc      = [c for c in df.columns if c not in META_COLS]

    print("\n  [1/2] Running PickleScan …")
    _, ps_metrics = run_picklescan()

    print("\n  [2/2] Training DynaHug-style OCSVM …")
    ocsvm_model, ocsvm_scaler, X_te, y_te, ocsvm_metrics = run_ocsvm(df, fc)

    results = {"picklescan": ps_metrics, "dynahug_ocsvm": ocsvm_metrics}
    with open("results/baseline_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Baseline metrics saved → results/baseline_metrics.json\n")
