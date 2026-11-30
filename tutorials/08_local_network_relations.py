"""Tutorial 8: the explicit local-network relations that place the band edges (Fig. 5c, Supplementary Note 7).

A relation is a closed expression in local and network descriptors of a structure, and one threshold on its value
decides whether the two band edges share a momentum.  The script (1) evaluates the spinel relation on the 442
nonmetallic states from the raw descriptors with its own expression-tree evaluator, (2) replaces the local or the
network descriptors by their medians and refits the threshold, (3) reads the out-of-fold records of the
single- and double-perovskite relations, and (4) with `--search` reruns a short symbolic search (Linux only).

usage: python tutorials/08_local_network_relations.py [--search]
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPINEL = ROOT / "data" / "spinel_relations" / "colocation_relation"
PEROVSKITE = ROOT / "data" / "perovskite_relations"
SINGLE = ROOT / "data" / "number_sources" / "sp" / "sp_rank3_out_of_fold_scores.csv"
OUTPUT = ROOT / "tutorials" / "output"


def check(name, computed, paper, tol, where):
    """Print a computed value next to the paper value and assert agreement within the absolute tolerance tol."""
    print(f"{name:<52s} computed {computed:9.4f}   paper {paper:8.4f}   ({where})")
    assert abs(computed - paper) <= tol, f"{name}: {computed} differs from {paper} by more than {tol}"


# ---------------------------------------------------------------------------------------------------------------
# Step 1: the spinel relation, evaluated from the descriptors
# ---------------------------------------------------------------------------------------------------------------
formula = json.loads((SPINEL / "best_performance_formula.json").read_text())
tree = json.loads(formula["ast_json"])                       # the relation as an expression tree
threshold, orientation = formula["threshold"], formula["orientation"]    # -114.17 and -1
names = json.loads((SPINEL / "formula_full_feature_names.json").read_text())      # 214 descriptors of the search
retained = json.loads((SPINEL / "retained_feature_indices.json").read_text())     # the 29 stored columns
raw = np.load(SPINEL / "raw_features_681x29.npy")            # descriptors of 681 states
scales = np.load(SPINEL / "feature_scales.npy")              # robust scale of each descriptor
labels = np.load(SPINEL / "labels.npy").astype(bool)         # True: the two band edges share a momentum
ids = np.load(SPINEL / "sample_ids.npy").astype(str)
challenge = np.load(SPINEL / "mask_challenge_target.npy").astype(bool) | np.load(SPINEL / "mask_challenge_guard.npy").astype(bool)
search = ~challenge                                          # the 442 nonmetallic states of the search
assert search.sum() == 442

scaled = np.zeros((len(names), len(ids)))                    # descriptors x states, each divided by its scale
for column, original in enumerate(retained):
    scaled[original] = raw[:, column] / scales[original]


def evaluate(node, x, eps=1e-6):
    """Evaluate the expression tree `node` on the descriptors x (descriptors x states).  Operators: terminal (a
    descriptor), abs, power, spower (signed power), scale (a rational coefficient), add, sub, mul, sgeometric (signed
    geometric mean) and safe_ratio, a / (|b| + eps * Q75(|b|))."""
    op = node["op"]
    if op == "terminal":
        return x[node["feature_index"]]
    if op == "abs":
        return np.abs(evaluate(node["arg"], x, eps))
    if op in ("power", "spower"):
        a = evaluate(node["arg"], x, eps)
        p = node["power"][0] / node["power"][1]
        with np.errstate(all="ignore"):
            return np.power(a, p) if op == "power" else np.sign(a) * np.power(np.abs(a), p)
    if op == "scale":
        return evaluate(node["arg"], x, eps) * node["coefficient"][0] / node["coefficient"][1]
    a, b = evaluate(node["left"], x, eps), evaluate(node["right"], x, eps)
    with np.errstate(all="ignore"):
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        if op == "sgeometric":
            q = a * b
            return np.sign(q) * np.sqrt(np.abs(q))
        if op == "safe_ratio":
            denominator = np.abs(b)
            return a / (denominator + eps * np.quantile(denominator, 0.75))
    raise ValueError(f"unknown operator {op}")


score = evaluate(tree, scaled)
stored = pd.read_csv(SPINEL / "reference_relation_scores.csv").set_index("sample_id").loc[ids, "Pi_S_raw"].to_numpy()
print(f"expression: {formula['operator_nodes']} operator nodes, {formula['raw_feature_count']} descriptors; "
      f"largest difference to the stored scores {np.abs(score - stored).max():.1e}")
assert np.allclose(score, stored, rtol=0, atol=1e-9)


def predict(s, t):
    """Orientation -1: the edges are predicted to share a momentum when the score is at most the threshold t."""
    return s <= t


prediction = predict(score, threshold)
accuracy = float(np.mean(prediction[search] == labels[search]))
print(f"threshold {threshold:.2f}: {int(prediction[search].sum())} of {int(search.sum())} states placed on the "
      f"shared-momentum side, accuracy {100 * accuracy:.1f} % ({int(labels[search].sum())} such states)")

# ---------------------------------------------------------------------------------------------------------------
# Step 2: median replacement of the local or of the network descriptors
# ---------------------------------------------------------------------------------------------------------------
used = formula["raw_features"].split(";")                    # the 19 descriptors of the relation
is_network = [bool(re.match(r"(BXB_|D_BXB_|BB_|XX_)", n)) for n in used]   # B-X-B, B-B and X-X connections
groups = {"network": [n for n, flag in zip(used, is_network) if flag],
          "local": [n for n, flag in zip(used, is_network) if not flag]}   # single elements, single octahedra


def balanced_accuracy(s, y, t=None):
    """Return the balanced accuracy of the rule s <= t on labels y; with t=None the best threshold is chosen."""
    if t is not None:
        p = s <= t
        return 0.5 * (p[y].mean() + (~p[~y]).mean())
    order = np.argsort(s)
    y_sorted = y[order]
    tp, fp = np.cumsum(y_sorted), np.cumsum(~y_sorted)
    return float(np.max(0.5 * (tp / y.sum() + (len(y) - y.sum() - fp) / (~y).sum())))


baseline = balanced_accuracy(score[search], labels[search], threshold)
drop = {}
for group, members in groups.items():
    neutral = scaled.copy()
    for n in members:
        neutral[names.index(n)] = np.median(scaled[names.index(n)][search])    # the median over the 442 states
    s = evaluate(tree, neutral)
    drop[group] = balanced_accuracy(s[search], labels[search]) - baseline      # threshold refitted
    print(f"all {len(members):2d} {group:<8s} descriptors replaced by their medians: change {drop[group]:+.3f}")

# ---------------------------------------------------------------------------------------------------------------
# Step 3: perovskites, out-of-fold records
# ---------------------------------------------------------------------------------------------------------------
single = pd.read_csv(SINGLE)
single_accuracy = float(np.mean(single["oof_prediction"].astype(int) == single["truth"].astype(int)))
double = pd.read_csv(PEROVSKITE / "dp_dual_oof_4state.csv")
valence_accuracy = float(np.mean(double["pred_V"].astype(int) == double["A_V"].astype(int)))
print(f"\nsingle perovskites: {len(single)} states, out-of-fold accuracy {100 * single_accuracy:.1f} %")
print(f"double perovskites: {len(double)} states, valence edge placed correctly in {100 * valence_accuracy:.0f} %")

# ---------------------------------------------------------------------------------------------------------------
# Checks against the paper
# ---------------------------------------------------------------------------------------------------------------
print()
check("spinel accuracy on the 442 states (percent)", 100 * accuracy, 93, 0.6, "Results, 'The start structure names the carrier': 93 %")
check("local descriptors at their medians (change)", drop["local"], -0.298, 0.001, "Supplementary Note 7")
check("network descriptors at their medians (change)", drop["network"], -0.145, 0.001, "Supplementary Note 7")
assert drop["local"] < -0.05 and drop["network"] < -0.05     # both groups matter
check("single perovskites, out-of-fold accuracy (percent)", 100 * single_accuracy, 99, 0.8, "Results, 'The start structure names the carrier': 99 %")
check("double perovskites, valence edge (percent)", 100 * valence_accuracy, 100, 0.0, "Results, 'The start structure names the carrier': every state")
print("tutorial 8 passed")

# ---------------------------------------------------------------------------------------------------------------
# Optional: a short symbolic search on the single perovskites (Linux)
# ---------------------------------------------------------------------------------------------------------------
if "--search" in sys.argv:
    OUTPUT.mkdir(exist_ok=True)
    prepared = OUTPUT / "prepared_sp"
    run = lambda args: subprocess.run([sys.executable, "-m", "symbolic_regression", *args], cwd=ROOT, check=True)
    run(["prepare", "--family", "sp", "--raw", "data/descriptor_tables/sp", "--out", str(prepared)])
    run(["run", "--config", "symbolic_regression/configs/sp.json", "--protocol", str(prepared / "protocol"),
         "--space", str(prepared / "space"), "--outdir", str(OUTPUT / "run_sp"), "--overwrite",
         "--stop-after-skeleton-generation", "2", "--jobs", "4"])
    print("search written to tutorials/output/run_sp (top30.csv, best_formula.json)")
