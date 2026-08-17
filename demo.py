"""
═══════════════════════════════════════════════════════════════════
PICKLEFORENSICS  —  MASTER DEMO
═══════════════════════════════════════════════════════════════════
Entry point. Runs all 6 steps and prints a full summary.
"""

import os, sys, json, time, shutil

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

DIV  = "═" * 66
DIV2 = "─" * 66

def section(title, step):
    print(f"\n{DIV}")
    print(f"  STEP {step}: {title}")
    print(DIV)


# ── STEP 1: Dataset ───────────────────────────────────────────────────
section("Dataset Generation", 1)
from step1_generate_dataset import (
    generate_benign, generate_malicious, ATTACK_TYPES
)
for d in ["data/benign","data/malicious","data/repaired",
          "features","models","results","viz"]:
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)

t0     = time.time()
benign = generate_benign(100)
mal    = generate_malicious(20)
print(f"\n  Benign files : {len(benign):>4}  (real PyTorch models)")
print(f"  Malicious    : {len(mal):>4}  (6 attack types × 20 files)")
print(f"  Total        : {len(benign)+len(mal):>4}")
print(f"  Time: {time.time()-t0:.1f}s")

print(f"\n  {'Attack ID':<22} {'PickleScan catches':<22} Description")
print(f"  {'─'*22} {'─'*22} {'─'*35}")
for aid, (mod, fn, arg, desc, blocks) in ATTACK_TYPES.items():
    tag = "✓ YES (blacklisted)   " if blocks else "✗ NO  (novel namespace)"
    print(f"  {aid:<22} {tag} {desc}")


# ── STEP 2: Features ──────────────────────────────────────────────────
section("Feature Extraction", 2)
from step2_extract_features import extract_all_features, META_COLS

t0 = time.time()
df = extract_all_features("data/benign", "data/malicious")
fc = [c for c in df.columns if c not in META_COLS]

ben = df[df.label == 0]
mal_df = df[df.label == 1]

op_feats  = [c for c in fc if c.startswith("op_")]
gl_feats  = [c for c in fc if "global" in c or "bigram" in c]
sc_feats  = [c for c in fc if c.startswith("sc_")]

print(f"\n  Feature breakdown:")
print(f"    Opcode presence + frequency : {len(op_feats)}")
print(f"    GLOBAL namespace + bigrams  : {len(gl_feats)}")
print(f"    Syscall presence + frequency: {len(sc_feats)}")
print(f"    Total features per file     : {len(fc)}")

print(f"\n  Key discriminating features (benign → malicious mean):")
key = [
    ("global_nonstd_any",        "Non-standard GLOBAL import exists [BINARY]"),
    ("global_nonstd_freq",       "Fraction of GLOBALs non-standard"),
    ("op_present_REDUCE",        "REDUCE opcode present [BINARY]"),
    ("bigram_GLOBAL_then_REDUCE","GLOBAL immediately before REDUCE [BINARY]"),
    ("sc_freq_execve",           "execve syscall freq [DynaHug Fig 5]"),
    ("sc_freq_clone",            "clone syscall freq  [DynaHug Fig 5]"),
    ("sc_freq_socket",           "socket syscall freq [DynaHug Fig 5]"),
    ("sc_freq_futex",            "futex freq — HIGH in benign [DynaHug Fig 7]"),
    ("sc_freq_read",             "read freq  — HIGH in benign [DynaHug Fig 7]"),
]
for feat, desc in key:
    if feat in df.columns:
        bv = ben[feat].mean(); mv = mal_df[feat].mean()
        arrow = "  ⬆ MALICIOUS INDICATOR" if mv > bv * 2 else \
                "  ⬇ BENIGN INDICATOR"    if bv > mv * 2 else ""
        print(f"    {feat:<42} {bv:.5f} → {mv:.5f}{arrow}")
print(f"  Time: {time.time()-t0:.1f}s")


# ── STEP 3: Baselines ─────────────────────────────────────────────────
section("Baseline Detectors", 3)
from step3_baselines import run_picklescan, run_ocsvm

os.makedirs("results", exist_ok=True)
t0 = time.time()
print("\n  [1/2] PickleScan (static blacklist) …")
_, ps_metrics = run_picklescan()

print("\n  [2/2] DynaHug-style OCSVM (dynamic anomaly detection) …")
ocsvm_model, ocsvm_scaler, _, _, ocsvm_metrics = run_ocsvm(df, fc)

baselines = {"picklescan": ps_metrics, "dynahug_ocsvm": ocsvm_metrics}
with open("results/baseline_metrics.json","w") as f:
    json.dump(baselines, f, indent=2)
print(f"  Time: {time.time()-t0:.1f}s")


# ── STEP 4: PickleForensics ───────────────────────────────────────────
section("PickleForensics — Alhazen Decision Tree", 4)
from step4_pickleforensics import train_pickleforensics

t0 = time.time()
pf_results, te_idx, y_te = train_pickleforensics(df, fc)
print(f"\n  Time: {time.time()-t0:.1f}s")


# ── STEP 5: Visualisation ─────────────────────────────────────────────
section("Decision Tree Visualisation", 5)
import step5_visualise_tree as vis
t0 = time.time()
vis.visualise_opcode_tree()
vis.export_text_trees()
vis.plot_feature_importance()
vis.plot_comparison_chart(
    ps_metrics, ocsvm_metrics,
    pf_results["opcode_only"]["metrics"],
    pf_results.get("combined", pf_results["opcode_only"])["metrics"],
)
print(f"  Time: {time.time()-t0:.1f}s")


# ── STEP 6: Repair ────────────────────────────────────────────────────
section("Predicate-Guided Repair", 6)
from step6_repair import run_repair_demo
t0 = time.time()
repair_results, repair_rate = run_repair_demo(30)
print(f"  Time: {time.time()-t0:.1f}s")


# ── FINAL SUMMARY ─────────────────────────────────────────────────────
print(f"\n{DIV}")
print(f"  FINAL RESULTS COMPARISON")
print(DIV)

pf_op  = pf_results["opcode_only"]["metrics"]
pf_all = pf_results.get("combined", pf_results["opcode_only"])["metrics"]

print(f"""
  ┌─────────────────────────────────┬───────┬────────┬────────┬──────────────────────────────────┐
  │ Detector                        │  F1   │  Prec  │  Rec   │ Key limitation                   │
  ├─────────────────────────────────┼───────┼────────┼────────┼──────────────────────────────────┤
  │ PickleScan  (static blacklist)  │{ps_metrics['f1']:>7.4f}│{ps_metrics['precision']:>8.4f}│{ps_metrics['recall']:>8.4f}│ Misses A4/A5/A6 (novel namespace)│
  │ DynaHug OCSVM (dynamic)        │{ocsvm_metrics['f1']:>7.4f}│{ocsvm_metrics['precision']:>8.4f}│{ocsvm_metrics['recall']:>8.4f}│ Binary output, no explanation    │
  │ PickleForensics Opcode Only     │{pf_op['f1']:>7.4f}│{pf_op['precision']:>8.4f}│{pf_op['recall']:>8.4f}│ Our primary — no Docker needed   │
  │ PickleForensics Combined        │{pf_all['f1']:>7.4f}│{pf_all['precision']:>8.4f}│{pf_all['recall']:>8.4f}│ + Syscall evidence               │
  └─────────────────────────────────┴───────┴────────┴────────┴──────────────────────────────────┘
  Repair excision rate: {repair_rate*100:.0f}%
""")

# Constraints summary
print(f"{DIV}")
print(f"  CONSTRAINTS: WHAT WE HANDLE VS WHAT'S PLANNED")
print(DIV)
print(f"""
  CURRENTLY HANDLED (Approach A — Alhazen Decision Tree):
  ─────────────────────────────────────────────────────────
  ✓ Presence constraint:   "does GLOBAL opcode exist?"
                            → op_present_GLOBAL
  ✓ Frequency constraint:  "how often does GLOBAL appear?"
                            → global_nonstd_freq > threshold
  ✓ Namespace constraint:  "is the GLOBAL namespace standard?"
                            → global_nonstd_any > 0.5
  ✓ Sequence constraint:   "does GLOBAL immediately precede REDUCE?"
                            → bigram_GLOBAL_then_REDUCE > 0.5
                            (partial — counts occurrences, not order)

  NOT YET HANDLED — PLANNED (Approach B — AVICENNA/ISLa + Z3):
  ─────────────────────────────────────────────────────────────
  ✗ Universal quantifier:  "FOR ALL GLOBAL calls, namespace ∈ std_lib"
                            → ISLa: ∀ GLOBAL n: namespace(n) ∈ STD
  ✗ Structural ordering:   "REDUCE must follow its GLOBAL within 5 opcodes"
                            → ISLa: ∃ REDUCE r: offset(r) - offset(g) < 5
  ✗ Relational constraint: "IF namespace non-standard THEN arg has no URL"
                            → ISLa: non_std(g) → ¬contains_url(arg(g))
  ✗ Argument constraint:   "argument string must not contain shell metachar"
                            → ISLa: ∀ BINUNICODE u: ¬matches(u, SHELL_PAT)

  WHY THESE MATTER:
  An attacker who knows PickleForensics checks global_nonstd_any could
  try to mimic benign behaviour. The planned ISLa constraints are harder
  to evade because they check STRUCTURAL RELATIONSHIPS between opcodes,
  not just individual feature values.
""")

# Predicates
print(f"{DIV}")
print(f"  LEARNED CIRCUMSTANCE PREDICATES")
print(DIV)

for tree_key, label in [("opcode_only", "Tree A (Opcode Only — Primary)"),
                         ("combined",    "Tree B (Opcode + Syscall — Supporting)")]:
    preds = pf_results.get(tree_key, {}).get("predicates", [])
    print(f"\n  {label}:")
    if preds:
        for i, p in enumerate(preds[:2], 1):
            print(f"    Predicate {i} [conf={p['confidence']:.0%} support={p['support']}]:")
            print(f"      A file is MALICIOUS when:")
            for c in p["conditions"]:
                print(f"        AND  {c}")
    else:
        print("    No predicates extracted.")

# Monitoring rules
rules_op = pf_results.get("opcode_only",{}).get("rules",[])
rules_co = pf_results.get("combined",{}).get("rules",[])
all_rules = rules_op + rules_co

print(f"\n{DIV}")
print(f"  STATIC MONITORING RULES (deployable without Docker)")
print(DIV)
if all_rules:
    for r in all_rules[:4]:
        print(f"\n  {r['rule_id']}  [confidence={r['confidence']:.0%}  support={r['support']}]")
        print(f"    IF  {r['rule_str']}")
        print(f"    THEN flag as MALICIOUS")
else:
    print("\n  No high-confidence rules extracted at current dataset size.")
    print("  Increase n_per_attack to 50+ to populate leaf nodes further.")

# Visualisations
print(f"\n{DIV}")
print(f"  OUTPUTS")
print(DIV)
print("""
  viz/tree_opcode_only.png    ← Decision tree diagram (open this!)
  viz/tree_text.txt           ← Text version of both trees
  viz/feature_importance.png  ← What features matter most
  viz/comparison_chart.png    ← All 4 detectors side-by-side
  results/demo_summary.json   ← All numbers in one file
  results/repair_results.json ← Per-file repair outcomes
""")

# Master summary JSON
summary = {
    "picklescan":           ps_metrics,
    "dynahug_ocsvm":        ocsvm_metrics,
    "pf_opcode_only":       pf_op,
    "pf_combined":          pf_all,
    "repair_rate":          round(repair_rate, 3),
    "constraints_handled":  ["presence","frequency","namespace","sequence_bigram"],
    "constraints_planned":  ["universal_quantifier","structural_ordering",
                             "relational","argument_content"],
    "predicates_opcode":    pf_results.get("opcode_only",{}).get("predicates",[])[:2],
    "predicates_combined":  pf_results.get("combined", pf_results.get("opcode_only",{})).get("predicates",[])[:2],
    "monitoring_rules":     all_rules,
}
with open("results/demo_summary.json","w") as f:
    json.dump(summary, f, indent=2, default=str)

print(f"{DIV}")
print(f"  Demo complete.")
print(f"{DIV}\n")
