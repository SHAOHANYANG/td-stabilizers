"""Regenerate every figure and table from the saved results.

Example:
    python scripts/make_figures.py --results results/raw --figures figures --tables results/tables
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

from tdstab import analysis as A
from tdstab.plotting import (
    GAME_LABELS,
    INK,
    LOSS_COLORS,
    LOSS_LABELS,
    MUTED,
    NORM_LABELS,
    NORM_STYLES,
    millions,
    save,
    use_style,
)
from tdstab.stats import probability_of_improvement

LOSSES = ("mse", "two_hot", "hl_gauss")
NORMS = ("layer_norm", "none")
TARGETS = (0, 10)


def variant_label(loss: str, norm: str, target: int | None = None) -> str:
    label = f"{LOSS_LABELS[loss]}, {NORM_LABELS[norm]}"
    if target is not None:
        label += ", target net" if target else ", no target net"
    return label


def write_table(path: Path, header: list[str], rows: list[list[str]]) -> None:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- Baird


def load_baird(directory: Path) -> dict[tuple[str, str, float], dict[str, np.ndarray]]:
    runs = {}
    for meta_path in sorted(directory.glob("*.json")):
        config = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(meta_path.with_suffix(".npz")) as data:
            runs[(config["model"], config["loss"], config["lr"])] = {
                "config": config,
                **{key: data[key] for key in data.files},
            }
    return runs


def figure_baird(results: Path, figures: Path, tables: Path) -> None:
    runs = load_baird(results / "baird")
    if not runs:
        return
    models = [("linear", "Linear"), ("mlp", "MLP, no norm"), ("mlp_ln", "MLP, LayerNorm")]
    losses = ("mse", "mse_tanh", "two_hot", "hl_gauss")
    lrs = sorted({key[2] for key in runs})
    shown_lr = 0.01

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.1), sharey=True)
    for ax, (model, title) in zip(axes, models):
        for loss in losses:
            run = runs[(model, loss, shown_lr)]
            rmse = run["value_rmse"]
            steps = np.arange(rmse.shape[1]) * run["config"]["log_every"]
            with np.errstate(invalid="ignore"):
                median = np.nanmedian(np.where(np.isfinite(rmse), rmse, np.inf), axis=0)
            median = np.clip(median, 1e-7, 1e12)
            ax.plot(steps[1:], median[1:], color=LOSS_COLORS[loss], label=LOSS_LABELS[loss])
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 1e10)
        ax.set_xlabel("Updates")
    axes[0].set_ylabel("Value error (RMSE)")
    axes[0].legend(loc="lower left", handlelength=1.4)
    save(fig, figures / "baird")

    rows = []
    for model, title in models:
        for loss in losses:
            row = [title, LOSS_LABELS[loss]]
            for lr in lrs:
                final = runs[(model, loss, lr)]["value_rmse"][:, -1]
                diverged = ~np.isfinite(final)
                if diverged.all():
                    row.append("diverged")
                else:
                    median = np.median(np.where(diverged, np.inf, final))
                    row.append(f"{median:.2g}" + (f" ({int(diverged.sum())} div.)" if diverged.any() else ""))
            rows.append(row)
    write_table(tables / "baird.md", ["Model", "Loss"] + [f"lr={lr:g}" for lr in lrs], rows)


# ----------------------------------------------------------------------- factorial


def figure_factorial(results: Path, figures: Path, tables: Path) -> dict | None:
    runs = A.load_experiment_results(results / "factorial")
    if not runs:
        return None
    reference = A.baseline_scores(runs)
    variants = [(l, n, t) for n in NORMS for t in TARGETS for l in LOSSES]
    scores = {
        v: A.normalized_scores(runs, reference, loss=v[0], norm=v[1], target_update_interval=v[2]) for v in variants
    }
    summary = {v: A.aggregate(scores[v]) for v in variants}

    # Aggregate IQM with stratified bootstrap intervals.
    fig, ax = plt.subplots(figsize=(6.75, 2.6))
    groups = [(n, t) for n in NORMS for t in TARGETS]
    y, ticks, tick_labels = 0.0, [], []
    for norm, target in groups:
        centre = y + 1.0
        for loss in LOSSES:
            s = summary[(loss, norm, target)]
            ax.plot([s["low"], s["high"]], [y, y], color=LOSS_COLORS[loss], linewidth=5, alpha=0.35, solid_capstyle="butt")
            ax.plot(s["iqm"], y, "o", color=LOSS_COLORS[loss], markersize=5)
            ax.text(s["high"] + 0.004, y, f"{s['iqm']:.2f}", va="center", fontsize=6.5, color=INK)
            y += 1.0
        ticks.append(centre)
        tick_labels.append(f"{NORM_LABELS[norm]}\n{'target net' if target else 'no target net'}")
        y += 0.8
    ax.axvline(1.0, color=MUTED, linewidth=0.8, linestyle=":")
    ax.set_yticks(ticks, tick_labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("IQM of baseline-normalised return (4 games x 10 seeds, 95% CI)")
    ax.legend(
        handles=[Line2D([], [], marker="o", linestyle="", color=LOSS_COLORS[l], label=LOSS_LABELS[l]) for l in LOSSES],
        loc="upper left",
    )
    save(fig, figures / "factorial_iqm")

    # Per-game table of final returns.
    rows = []
    for loss, norm, target in variants:
        row = [LOSS_LABELS[loss], NORM_LABELS[norm], "yes" if target else "no"]
        for game in A.GAMES:
            final = A.one(runs, env_name=game, loss=loss, norm=norm, target_update_interval=target).final()[0]
            mean, low, high = A.mean_ci(np.where(np.isfinite(final), final, 0.0))
            row.append(f"{mean:.1f} [{low:.1f}, {high:.1f}]")
        s = summary[(loss, norm, target)]
        row.append(f"{s['iqm']:.2f} [{s['low']:.2f}, {s['high']:.2f}]")
        rows.append(row)
    header = ["Loss", "Norm", "Target net"] + [GAME_LABELS[g] for g in A.GAMES] + ["IQM (normalised)"]
    write_table(tables / "factorial.md", header, rows)

    # Probability that a classification loss beats MSE within each (norm, target) cell.
    rows = []
    for norm, target in groups:
        for loss in ("two_hot", "hl_gauss"):
            p = probability_of_improvement(scores[(loss, norm, target)], scores[("mse", norm, target)])
            rows.append([NORM_LABELS[norm], "yes" if target else "no", LOSS_LABELS[loss], f"{p:.2f}"])
    write_table(tables / "probability_of_improvement.md", ["Norm", "Target net", "Loss", "P(loss > MSE)"], rows)

    figure_learning_curves(runs, figures)
    figure_diagnostics(runs, figures)
    return {"reference": reference.tolist(), "summary": {"|".join(map(str, k)): v for k, v in summary.items()}}


def figure_learning_curves(runs: list[A.RunResult], figures: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 2.0))
    for ax, game in zip(axes, A.GAMES):
        for norm in NORMS:
            for loss in LOSSES:
                run = A.one(runs, env_name=game, loss=loss, norm=norm, target_update_interval=0)
                steps, mean, sem = A.curve(run, "eval_return")
                ax.plot(steps, mean, color=LOSS_COLORS[loss], linestyle=NORM_STYLES[norm])
                ax.fill_between(steps, mean - sem, mean + sem, color=LOSS_COLORS[loss], alpha=0.15, linewidth=0)
        ax.set_title(GAME_LABELS[game])
        ax.xaxis.set_major_formatter(FuncFormatter(millions))
        ax.set_xlabel("Environment steps")
    axes[0].set_ylabel("Greedy return")
    handles = [Line2D([], [], color=LOSS_COLORS[l], label=LOSS_LABELS[l]) for l in LOSSES]
    handles += [Line2D([], [], color=MUTED, linestyle=NORM_STYLES[n], label=NORM_LABELS[n]) for n in NORMS]
    fig.legend(handles=handles, loc="outside upper center", ncol=5)
    save(fig, figures / "learning_curves")


def figure_diagnostics(runs: list[A.RunResult], figures: Path) -> None:
    """Training diagnostics averaged over games (each normalised to be comparable)."""
    panels = [
        ("value_bias", "Value bias"),
        ("feature_rank", "Feature rank"),
        ("dormant_frac", "Dormant units"),
        ("grad_norm", "Gradient norm"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 1.9))
    for ax, (key, title) in zip(axes, panels):
        for norm in NORMS:
            for loss in LOSSES:
                curves = []
                for game in A.GAMES:
                    run = A.one(runs, env_name=game, loss=loss, norm=norm, target_update_interval=0)
                    if key == "value_bias":
                        values = run.metrics["eval_initial_value"][0] - run.metrics["eval_discounted_return"][0]
                    else:
                        values = run.metrics[key][0]
                    curves.append(np.nanmean(values, axis=0))
                mean = np.mean(curves, axis=0)
                steps = np.linspace(0, 1, mean.size + 1)[1:] * run.meta["env_steps"]
                ax.plot(steps, mean, color=LOSS_COLORS[loss], linestyle=NORM_STYLES[norm])
        ax.set_title(title)
        ax.xaxis.set_major_formatter(FuncFormatter(millions))
        ax.set_xlabel("Environment steps")
        if key == "grad_norm":
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
    handles = [Line2D([], [], color=LOSS_COLORS[l], label=LOSS_LABELS[l]) for l in LOSSES]
    handles += [Line2D([], [], color=MUTED, linestyle=NORM_STYLES[n], label=NORM_LABELS[n]) for n in NORMS]
    fig.legend(handles=handles, loc="outside upper center", ncol=5)
    save(fig, figures / "diagnostics")


# ------------------------------------------------------------------------ lr sweep


def figure_lr_sweep(results: Path, figures: Path, tables: Path, reference: np.ndarray | None) -> None:
    runs = A.load_experiment_results(results / "lr_sweep")
    if not runs or reference is None:
        return
    lrs = runs[0].meta["lrs"]
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    rows = []
    for norm in NORMS:
        for loss in ("mse", "hl_gauss"):
            points = []
            for index in range(len(lrs)):
                scores = A.normalized_scores(runs, reference, lr_index=index, loss=loss, norm=norm)
                points.append(A.aggregate(scores, num_resamples=2000))
            iqm = np.array([p["iqm"] for p in points])
            low = np.array([p["low"] for p in points])
            high = np.array([p["high"] for p in points])
            ax.plot(lrs, iqm, marker="o", markersize=3.5, color=LOSS_COLORS[loss], linestyle=NORM_STYLES[norm])
            ax.fill_between(lrs, low, high, color=LOSS_COLORS[loss], alpha=0.15, linewidth=0)
            rows.append(
                [LOSS_LABELS[loss], NORM_LABELS[norm]]
                + [f"{p['iqm']:.2f} [{p['low']:.2f}, {p['high']:.2f}]" for p in points]
            )
    ax.set_xscale("log")
    ax.set_xticks(lrs, [f"{lr:g}" for lr in lrs])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.minorticks_off()
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("IQM of normalised return")
    handles = [Line2D([], [], color=LOSS_COLORS[l], label=LOSS_LABELS[l]) for l in ("mse", "hl_gauss")]
    handles += [Line2D([], [], color=MUTED, linestyle=NORM_STYLES[n], label=NORM_LABELS[n]) for n in NORMS]
    ax.legend(handles=handles, loc="lower center")
    save(fig, figures / "lr_sweep")
    write_table(tables / "lr_sweep.md", ["Loss", "Norm"] + [f"lr={lr:g}" for lr in lrs], rows)


# ------------------------------------------------------------------ design choices


def table_design(results: Path, tables: Path) -> None:
    runs = A.load_experiment_results(results / "hl_gauss_design")
    if not runs:
        return
    games = sorted({r.config["env_name"] for r in runs})
    variants = sorted({json.dumps(r.meta["overrides"] | {"env_name": None}, sort_keys=True) for r in runs})
    rows = []
    for variant in variants:
        overrides = {k: v for k, v in json.loads(variant).items() if k != "env_name"}
        row = [", ".join(f"{k}={v:g}" for k, v in overrides.items())]
        for game in games:
            run = A.one(runs, env_name=game, **overrides, **_defaults_except(overrides))
            mean, low, high = A.mean_ci(run.final()[0])
            clip = float(run.metrics["target_clip_frac"][0][:, -20:].mean())
            row.append(f"{mean:.1f} [{low:.1f}, {high:.1f}] (clip {100 * clip:.0f}%)")
        rows.append(row)
    write_table(tables / "hl_gauss_design.md", ["Variant"] + [GAME_LABELS[g] for g in games], rows)


def _defaults_except(overrides: dict) -> dict:
    defaults = {"num_bins": 51, "sigma_ratio": 0.75, "v_max": 30.0}
    return {k: v for k, v in defaults.items() if k not in overrides}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--results", default="results/raw")
    parser.add_argument("--figures", default="figures")
    parser.add_argument("--tables", default="results/tables")
    args = parser.parse_args()

    results, figures, tables = Path(args.results), Path(args.figures), Path(args.tables)
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    use_style()

    figure_baird(results, figures, tables)
    factorial = figure_factorial(results, figures, tables)
    reference = np.array(factorial["reference"]) if factorial else None
    figure_lr_sweep(results, figures, tables, reference)
    table_design(results, tables)
    if factorial:
        (tables / "factorial_summary.json").write_text(json.dumps(factorial, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
