"""
═══════════════════════════════════════════════════════════════════
PICKLEFORENSICS  —  STEP 5: Decision Tree Visualisation
═══════════════════════════════════════════════════════════════════

Produces three visual outputs:
  1. viz/tree_opcode_only.png   — the primary opcode-only tree (clean)
  2. viz/tree_text.txt          — text representation of both trees
  3. viz/feature_importance.png — bar chart of top features

Reading a decision tree diagram:
  - Each INTERNAL NODE shows: feature name, threshold, gini impurity,
    number of samples, and class distribution [benign, malicious]
  - LEFT BRANCH = condition is FALSE (feature ≤ threshold)
  - RIGHT BRANCH = condition is TRUE (feature > threshold)
  - LEAF NODES show the final prediction and sample counts
  - BLUE nodes = majority benign, ORANGE nodes = majority malicious
  - Darker colour = purer node (more confident prediction)
"""

import os, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.tree import plot_tree, export_text

os.makedirs("viz", exist_ok=True)
META_COLS = ["filename", "label", "label_str", "attack_type", "picklescan_blocks"]


def make_short_name(feat: str) -> str:
    """Shorten feature names for readable tree diagrams."""
    replacements = {
        "global_nonstd_any":            "GLOBAL:non_std?",
        "global_nonstd_freq":           "GLOBAL:non_std_freq",
        "global_nonstd_count":          "GLOBAL:non_std_n",
        "global_total":                 "GLOBAL:total_n",
        "op_present_REDUCE":            "OP:REDUCE?",
        "op_freq_REDUCE":               "OP:REDUCE_freq",
        "op_present_GLOBAL":            "OP:GLOBAL?",
        "bigram_GLOBAL_then_REDUCE":    "BIGRAM:GLOBAL→REDUCE",
        "bigram_STACK_GLOBAL_then_REDUCE":"BIGRAM:STKGL→REDUCE",
        "bigram_BINUNICODE_then_REDUCE":"BIGRAM:BINU→REDUCE",
        "bigram_TUPLE1_then_REDUCE":    "BIGRAM:TUP1→REDUCE",
        "bigram_REDUCE_then_STOP":      "BIGRAM:REDUCE→STOP",
    }
    for sc in ["execve","clone","socket","connect","vfork","futex","read","brk"]:
        replacements[f"sc_freq_{sc}"]    = f"SC:{sc}_freq"
        replacements[f"sc_present_{sc}"] = f"SC:{sc}?"
    return replacements.get(feat, feat.replace("op_present_","OP:").replace("op_freq_","FREQ:"))


def visualise_opcode_tree():
    """Visualise the opcode-only decision tree — the primary PickleForensics model."""
    model_path = "models/pf_tree_opcode_only.joblib"
    cols_path  = "models/feat_cols_opcode_only.npy"
    if not os.path.exists(model_path):
        print("  [!] Opcode-only tree not found — run step4 first")
        return

    dt   = joblib.load(model_path)
    cols = list(np.load(cols_path, allow_pickle=True))
    short_names = [make_short_name(c) for c in cols]

    fig, ax = plt.subplots(figsize=(22, 10))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#0D1117")

    plot_tree(
        dt,
        feature_names=short_names,
        class_names=["BENIGN", "MALICIOUS"],
        filled=True,
        rounded=True,
        fontsize=11,
        impurity=True,
        proportion=False,
        ax=ax,
        precision=4,
    )

    # Override colours — sklearn uses blue/orange but we want clearer contrast
    for artist in ax.get_children():
        if hasattr(artist, "get_facecolor"):
            fc = artist.get_facecolor()
            if fc is not None:
                try:
                    r, g, b, a = fc
                    # More orange → more malicious
                    if r > 0.7 and g < 0.6:
                        artist.set_facecolor("#FF7B72")  # malicious = red
                    # More blue → more benign
                    elif b > 0.5 and r < 0.5:
                        artist.set_facecolor("#58A6FF")  # benign = blue
                except (TypeError, ValueError):
                    pass

    ax.set_title(
        "PickleForensics — Primary Decision Tree (Opcode Features Only)\n"
        "Blue = BENIGN | Red/Orange = MALICIOUS | Darker = more confident",
        color="white", fontsize=14, pad=15
    )

    legend_elems = [
        mpatches.Patch(color="#58A6FF", label="Benign majority"),
        mpatches.Patch(color="#FF7B72", label="Malicious majority"),
        mpatches.Patch(color="#3FB950", label="Mixed / uncertain"),
    ]
    ax.legend(handles=legend_elems, loc="upper right",
              facecolor="#161B22", labelcolor="white", fontsize=10)

    plt.tight_layout()
    plt.savefig("viz/tree_opcode_only.png", dpi=150,
                bbox_inches="tight", facecolor="#0D1117")
    plt.close()
    print("  Saved → viz/tree_opcode_only.png")


def export_text_trees():
    """Export both trees as readable text files."""
    lines = []
    for key, label in [("opcode_only", "OPCODE FEATURES ONLY"),
                        ("combined",    "OPCODE + SYSCALL FEATURES")]:
        model_path = f"models/pf_tree_{key}.joblib"
        cols_path  = f"models/feat_cols_{key}.npy"
        if not os.path.exists(model_path):
            continue
        dt   = joblib.load(model_path)
        cols = list(np.load(cols_path, allow_pickle=True))
        short = [make_short_name(c) for c in cols]
        lines.append(f"\n{'═'*70}")
        lines.append(f"  TREE: {label}")
        lines.append(f"{'═'*70}")
        lines.append("")
        lines.append("  HOW TO READ:")
        lines.append("  |--- feature <= threshold    ← go LEFT if condition is TRUE")
        lines.append("  |--- feature >  threshold    ← go RIGHT if condition is TRUE")
        lines.append("  |--- class: benign           ← leaf: predict BENIGN")
        lines.append("  |--- class: malicious        ← leaf: predict MALICIOUS")
        lines.append("")
        tree_text = export_text(dt, feature_names=short, show_weights=True)
        lines.extend(tree_text.splitlines())
        lines.append("")

    with open("viz/tree_text.txt", "w") as f:
        f.write("\n".join(lines))
    print("  Saved → viz/tree_text.txt")


def plot_feature_importance():
    """Bar chart comparing feature importance across both trees."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.patch.set_facecolor("#0D1117")

    for ax, (key, title) in zip(axes, [
        ("opcode_only", "Tree A: Opcode Features Only"),
        ("combined",    "Tree B: Opcode + Syscall Features"),
    ]):
        model_path = f"models/pf_tree_{key}.joblib"
        cols_path  = f"models/feat_cols_{key}.npy"
        if not os.path.exists(model_path):
            ax.set_visible(False)
            continue

        dt   = joblib.load(model_path)
        cols = list(np.load(cols_path, allow_pickle=True))
        imp  = pd.Series(dt.feature_importances_, index=cols)
        imp  = imp[imp > 0].sort_values(ascending=True).tail(12)

        colours = []
        for feat in imp.index:
            if "global_" in feat or "op_" in feat or "bigram_" in feat:
                colours.append("#58A6FF")   # blue = opcode feature
            else:
                colours.append("#3FB950")   # green = syscall feature

        ax.set_facecolor("#161B22")
        bars = ax.barh(
            [make_short_name(f) for f in imp.index],
            imp.values,
            color=colours,
            edgecolor="#30363D",
            height=0.7
        )
        for bar, val in zip(bars, imp.values):
            ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                    f"{val:.4f}", va="center", ha="left",
                    color="white", fontsize=9)

        ax.set_title(title, color="white", fontsize=13, pad=10)
        ax.set_xlabel("Gini Importance", color="white")
        ax.tick_params(colors="white", labelsize=10)
        ax.spines[:].set_color("#30363D")
        ax.set_facecolor("#161B22")
        for spine in ax.spines.values():
            spine.set_color("#30363D")

        legend = [
            mpatches.Patch(color="#58A6FF", label="Opcode/Grammar feature"),
            mpatches.Patch(color="#3FB950", label="Syscall feature (simulated)"),
        ]
        ax.legend(handles=legend, facecolor="#0D1117",
                  labelcolor="white", fontsize=9)

    fig.suptitle("PickleForensics — Feature Importances by Tree Type",
                 color="white", fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig("viz/feature_importance.png", dpi=150,
                bbox_inches="tight", facecolor="#0D1117")
    plt.close()
    print("  Saved → viz/feature_importance.png")


def plot_comparison_chart(picklescan_res, ocsvm_res, pf_opcode_res, pf_combined_res):
    """Side-by-side bar chart of all four detectors on all three metrics."""
    tools   = ["PickleScan\n(static)", "DynaHug\nOCSVM", "PickleForensics\nOpcode Only",
                "PickleForensics\nCombined"]
    colours = ["#8B949E", "#D29922", "#58A6FF", "#3FB950"]
    metrics = {
        "F1 Score":  [picklescan_res["f1"], ocsvm_res["f1"],
                      pf_opcode_res["f1"],  pf_combined_res["f1"]],
        "Precision": [picklescan_res["precision"], ocsvm_res["precision"],
                      pf_opcode_res["precision"],  pf_combined_res["precision"]],
        "Recall":    [picklescan_res["recall"], ocsvm_res["recall"],
                      pf_opcode_res["recall"],  pf_combined_res["recall"]],
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    fig.patch.set_facecolor("#0D1117")

    for ax, (metric_name, values) in zip(axes, metrics.items()):
        ax.set_facecolor("#161B22")
        bars = ax.bar(tools, values, color=colours, edgecolor="#30363D", width=0.55)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom",
                    color="white", fontsize=11, fontweight="bold")
        ax.set_title(metric_name, color="white", fontsize=14, pad=10)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Score", color="white")
        ax.tick_params(colors="white", labelsize=10)
        for spine in ax.spines.values():
            spine.set_color("#30363D")
        ax.axhline(1.0, color="#30363D", linestyle="--", linewidth=0.8)

    fig.suptitle("Detector Comparison — PickleScan vs DynaHug OCSVM vs PickleForensics",
                 color="white", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("viz/comparison_chart.png", dpi=150,
                bbox_inches="tight", facecolor="#0D1117")
    plt.close()
    print("  Saved → viz/comparison_chart.png")


if __name__ == "__main__":
    print("─" * 60)
    print("STEP 5: Visualisation")
    print("─" * 60)
    print()

    visualise_opcode_tree()
    export_text_trees()
    plot_feature_importance()

    # Load metrics for comparison chart
    bl_path = "results/baseline_metrics.json"
    pf_path = "results/pickleforensics_metrics.json"
    if os.path.exists(bl_path) and os.path.exists(pf_path):
        bl = json.load(open(bl_path))
        pf = json.load(open(pf_path))
        import json
        plot_comparison_chart(
            bl["picklescan"],
            bl["dynahug_ocsvm"],
            pf["opcode_only"]["metrics"],
            pf["combined"]["metrics"],
        )

    print(f"\n  All visualisations → viz/\n")


# Allow being called from demo without __main__
import json
