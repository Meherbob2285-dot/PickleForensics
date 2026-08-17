# PickleForensics

**Learning Circumstances of Malicious ML Model Behaviour**

*SUTD ISTD · Research Task 3 · July 2026*
*Author: Meher | Supervisor: Prof. Ezekiel Soremekun*

---

## What this project does

PickleForensics detects, explains, and repairs malicious pre-trained ML models
stored in Python pickle format. Unlike existing tools that output only a binary
verdict ("malicious" / "safe"), PickleForensics produces a **circumstance
predicate** — a human-readable rule that tells a security engineer *why* a model
is malicious, *which exact opcode* carries the payload, and *how to remove it*.

---

## Quick start — run from scratch

### Requirements

- Python 3.10 or higher
- macOS, Linux, or Windows (WSL recommended on Windows)

### 1. Set up a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

This installs: `torch`, `scikit-learn`, `numpy`, `pandas`, `pyarrow`,
`picklescan`, `joblib`, `matplotlib`.

> **Note:** `torch` (~2 GB) takes a few minutes. If you only want to inspect
> the pre-generated results without re-running, skip to step 4.

### 3. Run the full demo

```bash
python3 demo.py
```

Runtime: ~25–30 seconds on a standard laptop (most of that is PickleScan
running as a subprocess on 220 files).

### 4. Inspect results without re-running

All outputs from the last run are already committed:

| File | What it shows |
|---|---|
| `viz/tree_opcode_only.png` | Decision tree diagram — open this first |
| `viz/comparison_chart.png` | F1 / Precision / Recall across all 4 detectors |
| `viz/feature_importance.png` | Which features matter most in each tree |
| `viz/tree_text.txt` | Text version of both decision trees |
| `results/demo_summary.json` | All metrics in one file |
| `results/baseline_metrics.json` | PickleScan + OCSVM numbers |
| `results/repair_results.json` | Per-file repair outcomes |

---

## Project structure

```
pf2/
│
├── demo.py                      ← Entry point — runs all 6 steps
│
├── step1_generate_dataset.py    — 100 benign + 120 malicious pickle files
├── step2_extract_features.py    — Opcode + syscall frequency features
├── step3_baselines.py           — PickleScan + DynaHug OCSVM baselines
├── step4_pickleforensics.py     — Alhazen decision tree + predicate extraction
├── step5_visualise_tree.py      — All visualisations
├── step6_repair.py              — Opcode-excision guided by predicate
│
├── requirements.txt
├── README.md
│
├── viz/                         ← Pre-generated visualisations
│   ├── tree_opcode_only.png
│   ├── comparison_chart.png
│   ├── feature_importance.png
│   └── tree_text.txt
│
└── results/                     ← Pre-generated results from last run
    ├── demo_summary.json
    ├── baseline_metrics.json
    ├── pickleforensics_metrics.json
    └── repair_results.json
```

> `data/`, `features/`, and `models/` are generated at runtime and
> do not need to be committed to version control.

---

## Results summary

```
┌─────────────────────────────────┬───────┬────────┬────────┐
│ Detector                        │  F1   │  Prec  │  Rec   │
├─────────────────────────────────┼───────┼────────┼────────┤
│ PickleScan  (static blacklist)  │ 0.667 │  1.000 │  0.500 │
│ DynaHug OCSVM (dynamic)        │ 0.941 │  0.889 │  1.000 │
│ PickleForensics Opcode Only     │ 1.000 │  1.000 │  1.000 │
│ PickleForensics Combined        │ 1.000 │  1.000 │  1.000 │
└─────────────────────────────────┴───────┴────────┴────────┘
Repair excision rate: 100% (30/30 files)
5-fold CV F1: 1.0000 ± 0.0000
```

PickleScan misses attack types A4, A5, A6 (novel PyPI namespaces not on its
blacklist). PickleForensics catches all 6 by checking structural patterns
rather than module names.

---

## Attack types

| ID | Module used | Description | PickleScan catches |
|---|---|---|---|
| A1 | `builtins.eval` | Classic eval PoC (MalHug-style) | ✓ Yes |
| A2 | `builtins.eval` | Staged exec+urllib (Sour Pickles) | ✓ Yes |
| A3 | `os.system` | Direct shell call | ✓ Yes |
| A4 | `execute.both` | PyPI 'execute' library (DynaHug Table 2) | ✗ No |
| A5 | `raft.run` | PyPI 'raft' reverse shell | ✗ No |
| A6 | `slutterprime.exec_cmd` | Advanced evasion (DynaHug §9.6) | ✗ No |

---

## Constraints handled

### Currently (Approach A — Alhazen Decision Tree)

| Constraint | Feature | What it checks |
|---|---|---|
| Presence | `op_present_GLOBAL` | Does any GLOBAL import exist? |
| Frequency | `op_freq_GLOBAL > 0.05` | Is GLOBAL a significant fraction of opcodes? |
| Namespace | `global_nonstd_any > 0.5` | Is any GLOBAL namespace non-standard? |
| Sequence | `bigram_GLOBAL_then_REDUCE` | Does GLOBAL precede REDUCE? |

### Planned (Approach B — AVICENNA / ISLa + Z3)

| Constraint | ISLa expression | Why it matters |
|---|---|---|
| Universal quantifier | `∀ GLOBAL n: namespace(n) ∈ STD` | Catches even one non-standard import |
| Structural ordering | `∃ REDUCE r: offset(r) − offset(g) < 5` | Enforces GLOBAL→REDUCE distance |
| Relational | `non_std(g) → ¬contains_url(arg(g))` | Catches staged payloads |
| Argument content | `∀ BINUNICODE u: ¬matches(u, SHELL_PAT)` | Catches reverse shell arguments |

---

## Limitations

- **Synthetic dataset.** Benign models are generated with `torch.save()`, not
  downloaded from Hugging Face. The full pipeline would crawl HF top-K liked
  models as DynaHug does.
- **Simulated syscall features.** Syscall frequency features are derived from
  opcode semantics using DynaHug's published trace statistics (Fig. 5, Fig. 7).
  In the full pipeline these come from real `strace` output inside Docker.
  Documented in `step2_extract_features.py`.
- **F1 = 1.0 should be read carefully.** The synthetic dataset is structurally
  clean — benign models have many diverse opcodes, malicious payloads have only
  ~10. Real HF models would present more varied opcode distributions and would
  require a larger, more diverse training set to maintain this performance.
- **Tree B uses a proxy feature.** When all 178 features are available, the
  unconstrained tree picks `op_present_PERSID` as its root split — a structural
  artifact of real PyTorch models vs. minimal payloads. This is why Tree A
  (curated opcode features) is the primary model.
