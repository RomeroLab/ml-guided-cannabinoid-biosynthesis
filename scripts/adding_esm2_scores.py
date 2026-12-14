#!/usr/bin/env python3
"""Round 1 Pareto-design top-k ablation. Uses existing ESM-2 scores, no inference.

Inputs are the scored assay CSV and the original Round 1 3- and 6-mutation
proposal CSVs used by ml_ablation_study.ipynb. The original design-time
VAE and target-specific MTFCNN fitness scores come from the proposal files,
not a later model or an individual ensemble-predicted ratio.

Per target, min-max normalize all four scores on the same ESM-scored proposed
designs before filtering for measured outcomes. Paired scores are negative
Euclidean distances to (1,1), with equal weights. All methods in each panel
rank the same characterized variants. A tie at the cutoff is averaged over
uniform tie breaks. Observed titers/fractions are absolute, not WT-subtracted.
This is retrospective re-ranking of the measured Round 1 Pareto pool.
"""
from __future__ import annotations

import argparse
import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = {
    "vae": ("VAE-only", "#4477AA"),
    "mlp": ("Multi-task model-only", "#AA3377"),
    "esm2_35M": ("ESM-2 35M-only", "#CC6677"),
    "esm2_650M": ("ESM-2 650M-only", "#AA4499"),
    "vae_mlp": ("VAE + multi-task", "#228833"),
    "esm2_35M_mlp": ("ESM-2 35M + multi-task", "#44AA99"),
    "esm2_650M_mlp": ("ESM-2 650M + multi-task", "#117733"),
}
PAIRS = {"vae_mlp": "vae", "esm2_35M_mlp": "esm2_35M", "esm2_650M_mlp": "esm2_650M"}
FEATURES = ["vae", "mlp", "esm2_35M", "esm2_650M"]
ASSAYS = {
    "OA": ("7_OA", "7_OA/C6", 224.25, "OA/(OA+OL+PDAL)"),
    "DVA": ("6_DVA", "6_DVA/C4", 196.2, "DVA/(DVA+DVO+VDAL)"),
}
DESIGN_NAMES = ("3mut_Variants_To_Test.csv", "6mut_Variants_To_Test.csv")
STEM = "topk_pareto_round1_vae_esm2_mlp"

def clean_sequence(value):
    if pd.isna(value):
        raise ValueError('Missing sequence')
    sequence = ''.join(str(value).upper().split()).replace('-', '').replace('.', '')
    invalid = set(sequence) - set('ACDEFGHIKLMNPQRSTVWY')
    if not sequence or invalid:
        raise ValueError(f'Empty/noncanonical sequence; invalid residues: {sorted(invalid)}')
    return sequence



def topk_weights(scores, k):
    """Expected membership of top k under uniformly randomized score ties."""
    scores = np.asarray(scores, float)
    cutoff = np.sort(scores)[::-1][k - 1]
    above, equal = scores > cutoff, scores == cutoff
    return above.astype(float) + equal * ((k - above.sum()) / equal.sum())


def topk_expected_max(scores, outcomes, k):
    """Exact expected maximum for top k when the cutoff score has ties."""
    scores, outcomes = np.asarray(scores, float), np.asarray(outcomes, float)
    cutoff = np.sort(scores)[::-1][k - 1]
    above = scores > cutoff
    tied_y = np.sort(outcomes[scores == cutoff])
    r = int(k - above.sum())
    m = len(tied_y)
    fixed_max = float(outcomes[above].max()) if above.any() else -np.inf
    denominator = math.comb(m, r)
    # Highest selected tied index j has probability C(j, r-1)/C(m, r).
    return float(sum(max(fixed_max, tied_y[j]) * math.comb(j, r - 1) / denominator
                     for j in range(r - 1, m)))



def scalar_score(value):
    if isinstance(value, str) and value.strip().startswith(("[", "(")):
        value = ast.literal_eval(value)
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(f"Expected one VAE score, got {value!r}")
    return float(arr.reshape(-1)[0])


def proposals(paths, wt_sequence):
    parts = []
    for path in paths:
        raw = pd.read_csv(path)
        seq = raw["Sequence"].map(clean_sequence)
        c4 = pd.to_numeric(raw["MTFCNN_C4_fitness"], errors="raise")
        c6 = pd.to_numeric(raw["MTFCNN_C6_fitness"], errors="raise")
        target = pd.Series(None, index=raw.index, dtype=object)
        source_col = next((c for c in raw if c.lower() == "source"), None)
        if source_col is not None:
            source = raw[source_col].fillna("").astype(str).str.upper()
            has4, has6 = source.str.contains("C4", regex=False), source.str.contains("C6", regex=False)
            target.loc[has4 & ~has6] = "DVA"
            target.loc[has6 & ~has4] = "OA"
        target.loc[target.isna() & c4.notna() & c6.isna()] = "DVA"
        target.loc[target.isna() & c6.notna() & c4.isna()] = "OA"
        variant = seq.ne(wt_sequence)
        if target.loc[variant].isna().any():
            raise ValueError(f"{path}: ambiguous C4/C6 target for a non-WT proposal")
        part = pd.DataFrame({"sequence": seq, "analyte": target,
                             "vae": raw["VAE_fitness"].map(scalar_score),
                             "mlp": c4.where(target.eq("DVA"), c6)})
        parts.append(part.loc[variant])
    data = pd.concat(parts, ignore_index=True)
    data = data.loc[np.isfinite(data[["vae", "mlp"]]).all(axis=1)].copy()
    keys = ["analyte", "sequence"]
    if data.groupby(keys)[["vae", "mlp"]].nunique().gt(1).any().any():
        raise ValueError("Duplicate Round 1 design sequences have conflicting scores")
    return data.drop_duplicates(keys)


def build_curves(assay, design, wt, titer_unit):
    keys = [c for values in ASSAYS.values() for c in values[:2]]
    columns = ["sequence", "esm2_35M", "esm2_650M"] + keys
    data = design.merge(assay[columns], on="sequence", how="left", validate="many_to_one")
    curves, baselines, bounds, coverage = [], {}, [], []
    for analyte, (titer, fraction, mw, _) in ASSAYS.items():
        group = data.loc[data.analyte.eq(analyte)].copy()
        n_proposed = len(group)
        for col in FEATURES + [titer, fraction]:
            group[col] = pd.to_numeric(group[col], errors="raise")
        for endpoint, col in [("titer", titer), ("fraction", fraction)]:
            observed = group[col].dropna()
            if not np.isfinite(observed).all() or observed.lt(0).any() or (endpoint == "fraction" and observed.gt(1).any()):
                raise ValueError(f"{analyte}: invalid observed {endpoint}")
        complete = np.isfinite(group[FEATURES]).all(axis=1)
        group = group.loc[complete].copy()
        if group.empty:
            raise ValueError(f"{analyte}: no proposals have all four ranking scores")
        normalized = {}
        for col in FEATURES:
            values = group[col]
            low, high = values.min(), values.max()
            normalized[col] = (values - low) / (high - low) if high > low else np.ones(len(values))
            bounds.append(dict(analyte=analyte, score=col, minimum=low, maximum=high, n=len(group)))
        for name, predictor in PAIRS.items():
            group[name] = -np.hypot(1 - normalized[predictor], 1 - normalized["mlp"])
        factor = mw / 1000 if titer_unit == "uM" else 1.0
        for endpoint, col, scale in [("titer", titer, factor), ("fraction", fraction, 1.0)]:
            baseline = float(wt[col]) * scale
            if not np.isfinite(baseline) or baseline < 0 or (endpoint == "fraction" and baseline > 1):
                raise ValueError(f"{analyte}: invalid WT {endpoint} baseline")
            baselines[analyte, endpoint] = baseline
            eligible = group.loc[group[col].notna()]
            if eligible.empty:
                raise ValueError(f"{analyte}: no eligible measured {endpoint}")
            coverage.append(dict(analyte=analyte, endpoint=endpoint, proposed=n_proposed,
                                 score_complete=len(group), measured=len(eligible), wt=baseline))
            y = eligible[col].to_numpy(float) * scale
            for method in METHODS:
                scores = eligible[method].to_numpy(float)
                for k in range(1, len(y) + 1):
                    mean = float(topk_weights(scores, k) @ y / k)
                    maximum = topk_expected_max(scores, y, k)
                    curves.append(dict(analyte=analyte, endpoint=endpoint, method=method,
                                       k=k, mean=mean, maximum=maximum))
    return pd.DataFrame(curves), baselines, pd.DataFrame(bounds), pd.DataFrame(coverage)


def plot_results(curves, baselines, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    rc = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
          "font.size": 9, "svg.fonttype": "none", "text.color": "black",
          "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black"}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.9))
        for row, endpoint in enumerate(("titer", "fraction")):
            for col, analyte in enumerate(("OA", "DVA")):
                ax = axes[row, col]
                sub = curves.loc[curves.analyte.eq(analyte) & curves.endpoint.eq(endpoint)]
                for method, (_, color) in METHODS.items():
                    values = sub.loc[sub.method.eq(method)]
                    ax.plot(values.k, values.maximum, color=color, lw=1.05,
                            marker="^", ms=3.4, markeredgewidth=.65)
                    ax.plot(values.k, values["mean"], color=color, lw=1.15, ls=":",
                            marker="o", ms=3, mfc="white", markeredgewidth=.85)
                ax.axhline(baselines[analyte, endpoint], color="black", lw=1, dashes=(4, 4))
                ax.set_xlabel("Number of selected variants (k)")
                if endpoint == "titer":
                    ax.set_ylabel(f"{analyte} titer (mg/L)")
                    ax.set_ylim(bottom=0)
                else:
                    ax.set_ylabel(f"{analyte} fraction ({ASSAYS[analyte][3]})")
                    ax.set_ylim(0, 1)
                ax.set_xlim(.6, max(1.4, sub.k.max() + .4))
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
        style_handles = [
            Line2D([], [], color="black", dashes=(4, 4), label="CsOAC"),
            Line2D([], [], color="black", marker="^", label="Maximum observed"),
            Line2D([], [], color="black", marker="o", mfc="white", ls=":", label="Mean observed"),
        ]
        method_handles = [Patch(facecolor=color, label=label) for label, color in METHODS.values()]
        fig.legend(handles=style_handles, loc="lower center", bbox_to_anchor=(.5, .083),
                   ncol=3, frameon=False)
        fig.legend(handles=method_handles, loc="lower center", bbox_to_anchor=(.5, .008),
                   ncol=4, frameon=False, handlelength=1, columnspacing=1.4)
        fig.tight_layout(rect=(0, .14, 1, 1), h_pad=1.4, w_pad=2)
        fig.savefig(output / f"{STEM}.svg")
        plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    default_results = root / "results/esm2_comparison"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scored-input", type=Path, default=default_results / "all_SeqFxnData_with_esm2_scores.csv")
    parser.add_argument("--design-dir", type=Path, help="Directory containing the two original Round 1 proposal CSVs")
    parser.add_argument("--output-dir", type=Path, default=default_results)
    parser.add_argument("--sequence-column", default="Sequence")
    parser.add_argument("--wt-id", default="PKC001.000")
    parser.add_argument("--input-titer-unit", choices=["uM", "mg/L"], default="uM")
    args = parser.parse_args()

    places = [args.design_dir] if args.design_dir is not None else [
        root / "Cellibre_Round_1/data",
        root.parent / "Cellibre_PKC/Cellibre_Round_1/data",
        Path.home() / "Project_0_OAC/Cellibre_PKC/Cellibre_Round_1/data",
    ]
    design_dir = next((path for path in places if all((path / name).is_file() for name in DESIGN_NAMES)), None)
    if design_dir is None:
        parser.error("Point --design-dir to the folder containing " + " and ".join(DESIGN_NAMES))
    if not args.scored_input.is_file():
        parser.error(f"Missing existing ESM-2 scores: {args.scored_input}. Set --scored-input; this script does not rescore.")

    assay = pd.read_csv(args.scored_input)
    assay["sequence"] = assay[args.sequence_column].map(clean_sequence)
    wt = assay.loc[assay.Enzyme.eq(args.wt_id)]
    if len(wt) != 1:
        raise ValueError(f"Expected exactly one WT row: {args.wt_id}")
    if assay.sequence.duplicated().any():
        raise ValueError("The assay CSV contains duplicate ungapped sequences; resolve before joining.")
    design = proposals([design_dir / name for name in DESIGN_NAMES], wt.iloc[0].sequence)
    curves, baselines, bounds, coverage = build_curves(assay, design, wt.iloc[0], args.input_titer_unit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_results(curves, baselines, args.output_dir)
    curves.to_csv(args.output_dir / f"{STEM}_curves.csv", index=False)
    bounds.to_csv(args.output_dir / f"{STEM}_bounds.csv", index=False)
    coverage.to_csv(args.output_dir / f"{STEM}_coverage.csv", index=False)
    print(coverage.to_string(index=False))
    print(f"Saved {args.output_dir / (STEM + '.svg')}")


if __name__ == "__main__":
    main()

