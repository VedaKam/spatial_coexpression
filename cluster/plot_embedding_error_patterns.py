#!/usr/bin/env python3
"""Plot interpretable patterns from test_embedding_error_links CSV outputs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def label_point(ax, row, x, y, dx=4, dy=4):
    ax.annotate(str(row["name"]), (row[x], row[y]), xytext=(dx, dy),
                textcoords="offset points", fontsize=7, alpha=0.85)


def gene_error_map(genes, out_path, bias_cutoff):
    d = genes.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["per_gene_pearson_r", "mae", "mean_signed_error_pred_minus_true"])
    fig, ax = plt.subplots(figsize=(10, 7))
    sc = ax.scatter(d["per_gene_pearson_r"], d["mean_signed_error_pred_minus_true"],
                    c=d["mae"], cmap="viridis_r", s=18, alpha=0.48, linewidths=0)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("Per-gene MAE (lower is better)")
    ax.axhline(0, color="black", linewidth=1)
    ax.axhline(bias_cutoff, color="gray", linestyle="--", linewidth=1)
    ax.axhline(-bias_cutoff, color="gray", linestyle="--", linewidth=1)
    ax.axvline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("Per-gene Pearson r (higher = relationship pattern better captured)")
    ax.set_ylabel("Mean predicted − true r (above 0 = overestimate)")
    ax.set_title("Test genes: fit quality and signed prediction bias")
    ax.grid(alpha=0.2)

    labeled = set()
    near = d[d["mean_signed_error_pred_minus_true"].abs() <= bias_cutoff]
    for _, row in near.sort_values("per_gene_pearson_r", ascending=False).head(3).iterrows():
        label_point(ax, row, "per_gene_pearson_r", "mean_signed_error_pred_minus_true")
        labeled.add(row["name"])
    for subset in [d.nsmallest(2, "mean_signed_error_pred_minus_true"),
                   d.nlargest(2, "mean_signed_error_pred_minus_true")]:
        for _, row in subset.iterrows():
            if row["name"] not in labeled:
                label_point(ax, row, "per_gene_pearson_r", "mean_signed_error_pred_minus_true")
                labeled.add(row["name"])
    ax.text(0.01, 0.01, "Right and near zero: better candidates (check MAE color).\nBelow zero: underestimation; above: overestimation.",
            transform=ax.transAxes, fontsize=9, va="bottom",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def module_error_plot(modules, out_path, bias_cutoff):
    d = modules.dropna(subset=["n_test_genes", "median_signed_error"]).copy()
    d = d[d["n_test_genes"] > 0]
    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(d["n_test_genes"], d["median_signed_error"],
                    c=d["median_mae"], cmap="magma_r", s=50, alpha=0.8,
                    edgecolors="white", linewidths=0.4)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("Module median MAE (lower is better)")
    ax.axhline(0, color="black", linewidth=1)
    ax.axhline(bias_cutoff, color="gray", linestyle="--", linewidth=1)
    ax.axhline(-bias_cutoff, color="gray", linestyle="--", linewidth=1)
    for module in [7, 9, 47]:
        g = d[d["module"] == module]
        if len(g):
            row = g.iloc[0]
            ax.annotate(f"Module {module}", (row["n_test_genes"], row["median_signed_error"]),
                        xytext=(5, 5), textcoords="offset points", fontsize=9)
    ax.text(0.99, 0.02, "Module 47 had no matched test genes in the feature plots.",
            ha="right", transform=ax.transAxes, fontsize=8)
    ax.set_xlabel("Number of test genes assigned to module (small n = uncertain)")
    ax.set_ylabel("Module median signed error (predicted − true r)")
    ax.set_title("Module-level prediction bias and test-set coverage")
    ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def feature_bias_plot(genes, assoc, out_path):
    rows = assoc[assoc["n_module_test_genes"] > 0].copy()
    if rows.empty:
        return
    fig, axes = plt.subplots(len(rows), 1, figsize=(7, max(3, 2.6 * len(rows))), squeeze=False)
    for ax, (_, feature) in zip(axes[:, 0], rows.iterrows()):
        module = int(feature["module"])
        col = feature["feature"]
        g = genes[(genes["module"] == module) & genes[col].notna() &
                  genes["mean_signed_error_pred_minus_true"].notna()]
        ax.scatter(g[col], g["mean_signed_error_pred_minus_true"], s=25, alpha=0.7)
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        q = feature.get("q_bias_BH", np.nan)
        q_label = f"BH q={q:.3g}" if pd.notna(q) else "BH q=NA"
        ax.set_title(f"Module {module}: {col} | n={len(g)}, rho={feature.get('spearman_mean_signed_error_pred_minus_true', np.nan):.2f}, {q_label}", fontsize=9)
        ax.set_xlabel("Raw embedding value"); ax.set_ylabel("Mean predicted − true r")
        ax.grid(alpha=0.2)
    fig.suptitle("Do module-highlighted features track test-gene bias? (exploratory)", y=1.0)
    fig.tight_layout(); fig.savefig(out_path, dpi=180, bbox_inches="tight"); plt.close(fig)


def candidate_feature_heatmap(genes, out_path, bias_cutoff, top_n=12):
    """Show selected embedding features for representative error groups."""
    d = genes[genes["n_partner_experiment_obs"] >= 100].copy()
    bias = "mean_signed_error_pred_minus_true"
    near = d[d[bias].abs() <= bias_cutoff].sort_values(
        ["per_gene_pearson_r", "mae"], ascending=[False, True]).head(top_n).copy()
    under = d[d[bias] <= -bias_cutoff].sort_values(bias).head(top_n).copy()
    over = d[d[bias] >= bias_cutoff].sort_values(bias, ascending=False).head(top_n).copy()
    groups = [(near, "Well-fit / near-unbiased"), (under, "Underestimated"), (over, "Overestimated")]
    blocks = []
    for frame, label in groups:
        frame = frame.copy()
        frame["plot_group"] = label
        blocks.append(frame)
    selected = pd.concat(blocks, ignore_index=True)
    feature_cols = [c for c in selected.columns if c.startswith("m") and "_p" in c and "_c" in c]
    if selected.empty or not feature_cols:
        return
    # Standardize each feature among plotted candidates, making color represent relative
    # high/low values rather than the incomparable raw scales of different channels.
    vals = selected[feature_cols].astype(float)
    means, stds = vals.mean(), vals.std(ddof=0).replace(0, np.nan)
    z = ((vals - means) / stds).fillna(0).clip(-2.5, 2.5).to_numpy()
    fig_h = max(6, 0.25 * len(selected))
    fig, (ax, bias_ax) = plt.subplots(1, 2, figsize=(12, fig_h),
                                      gridspec_kw={"width_ratios": [12, 0.45]}, sharey=True)
    im = ax.imshow(z, aspect="auto", interpolation="nearest", cmap="coolwarm", vmin=-2.5, vmax=2.5)
    ax.set_xticks(np.arange(len(feature_cols)))
    ax.set_xticklabels(feature_cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(selected)))
    ax.set_yticklabels(selected["name"].astype(str), fontsize=7)
    ax.set_title("Selected Borzoi features (z-scored within plotted genes)\nRows: well-fit, underestimates, then overestimates")
    bounds = np.cumsum([len(frame) for frame, _ in groups])[:-1]
    for y in bounds:
        ax.axhline(y - 0.5, color="black", linewidth=1)
    bias_ax.imshow(selected[[bias]].to_numpy(), aspect="auto", interpolation="nearest",
                   cmap="coolwarm", vmin=-bias_cutoff * 2, vmax=bias_cutoff * 2)
    bias_ax.set_xticks([0]); bias_ax.set_xticklabels(["bias"], rotation=45, ha="right", fontsize=8)
    # Do not call set_yticks([]) on a shared-y axis: it also removes gene labels from ax.
    bias_ax.tick_params(axis="y", left=False, labelleft=False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.05)
    cb.set_label("Feature z-score among displayed candidates")
    fig.suptitle("Do candidate gene groups show different module-highlighted embedding patterns?", y=1.0)
    fig.tight_layout(); fig.savefig(out_path, dpi=180, bbox_inches="tight"); plt.close(fig)


def named_candidate_panels(result_dir, out_path, bias_cutoff, top_n=12):
    """Put named candidates, signed bias, and per-gene correlation in one figure."""
    files = [
        ("candidate_well_predicted_genes.csv", "Well predicted: near-zero bias, high Pearson r", "best"),
        ("candidate_underestimated_genes.csv", "Underestimated: most negative bias", "under"),
        ("candidate_overestimated_genes.csv", "Overestimated: most positive bias", "over"),
        ("candidate_poor_fit_genes.csv", "Poor fit: lowest per-gene Pearson r", "poor"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    axes = axes.ravel()
    last_sc = None
    for ax, (filename, title, kind) in zip(axes, files):
        d = pd.read_csv(result_dir / filename)
        if kind == "best":
            d = d.sort_values(["per_gene_pearson_r", "mae"], ascending=[False, True]).head(top_n)
        elif kind == "under":
            d = d.sort_values("mean_signed_error_pred_minus_true").head(top_n)
        elif kind == "over":
            d = d.sort_values("mean_signed_error_pred_minus_true", ascending=False).head(top_n)
        else:
            d = d.sort_values(["per_gene_pearson_r", "mae"], ascending=[True, False]).head(top_n)
        d = d.iloc[::-1].reset_index(drop=True)
        y = np.arange(len(d))
        x = d["mean_signed_error_pred_minus_true"].to_numpy()
        last_sc = ax.scatter(x, y, c=d["per_gene_pearson_r"], cmap="viridis",
                             vmin=-0.5, vmax=0.8, s=55, edgecolors="white", linewidths=0.4)
        ax.set_yticks(y); ax.set_yticklabels(d["name"].astype(str), fontsize=8)
        ax.axvline(0, color="black", linewidth=1)
        ax.axvline(bias_cutoff, color="gray", linestyle="--", linewidth=0.9)
        ax.axvline(-bias_cutoff, color="gray", linestyle="--", linewidth=0.9)
        ax.set_xlabel("Mean signed error (predicted − true r)")
        ax.set_title(f"{title} (top {len(d)})", fontsize=10)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Named test-gene candidates: bias direction and fit quality", y=0.98)
    fig.subplots_adjust(left=0.13, right=0.86, bottom=0.08, top=0.92, wspace=0.32, hspace=0.38)
    cax = fig.add_axes([0.89, 0.20, 0.018, 0.60])
    fig.colorbar(last_sc, cax=cax,
                 label="Per-gene Pearson r (higher = better pattern agreement)")
    fig.savefig(out_path, dpi=180, bbox_inches="tight"); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", required=True,
                   help="mentor_summary directory containing gene candidates and BH associations")
    p.add_argument("--source-dir", default=None,
                   help="Original test_embedding_error_links directory (defaults to parent of results-dir)")
    p.add_argument("--out-dir", default=None, help="Plot output directory (default: <results-dir>/plots)")
    p.add_argument("--bias-cutoff", type=float, default=0.02)
    a = p.parse_args()
    result_dir = Path(a.results_dir)
    source_dir = Path(a.source_dir) if a.source_dir else result_dir.parent
    out = Path(a.out_dir) if a.out_dir else result_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)

    genes = pd.read_csv(result_dir / "candidate_well_predicted_genes.csv")
    # Candidate files contain only a subset; use the full gene table for the all-gene plot.
    genes = pd.read_csv(source_dir / "per_gene_embedding_error.csv")
    modules = pd.read_csv(source_dir / "module_error_summary.csv")
    assoc = pd.read_csv(result_dir / "module_feature_error_associations_BH.csv")
    gene_error_map(genes, out / "01_gene_fit_vs_bias.png", a.bias_cutoff)
    module_error_plot(modules, out / "02_module_bias_vs_sample_size.png", a.bias_cutoff)
    feature_bias_plot(genes, assoc, out / "03_module_feature_vs_bias.png")
    candidate_feature_heatmap(genes, out / "04_candidate_gene_feature_heatmap.png", a.bias_cutoff)
    named_candidate_panels(result_dir, out / "05_named_gene_candidate_panels.png", a.bias_cutoff)
    print(f"Wrote five plots to {out}")


if __name__ == "__main__":
    main()
