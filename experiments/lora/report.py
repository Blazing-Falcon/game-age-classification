"""Experiment L figures: validation figures from saved units, test figures from the scoring outputs."""
import numpy as np
import pandas as pd

from dl.common import CLASSES
from dl.train import config_id
from holdout.common import ARMS
from holdout.report import plt, save_figure
from holdout.score import draw_confusion
from lora.common import BACKBONES, FIG_L, RESULTS_L, configs

# Fixed categorical slots, one hue per entity; methods and backbones never trade colors.
METHOD_COLORS = {"frozen": "#2a78d6", "lora": "#eb6834", "full": "#1baf7a"}
BACKBONE_COLORS = dict(zip(BACKBONES, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")))
LABELS = {"mobilenet_v3_large": "MobileNetV3-L", "resnet50": "ResNet-50", "vgg16": "VGG16",
          "pe_core_b16": "PE-Core B-16", "pe_core_l14_336": "PE-Core L-14-336"}
INK, MUTED = "#2b2b2b", "#8a8a85"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e6e6e3", linewidth=.6)
    ax.set_axisbelow(True)


def config_label(r, lr):
    return f"r {r}, lr {lr:g}"


def validation_figures():
    frame = pd.read_csv(RESULTS_L / "validation_summary.csv")
    fig, axes = plt.subplots(1, len(BACKBONES), figsize=(5 * len(BACKBONES), 4.6), squeeze=False)
    for ax, backbone in zip(axes.flat, BACKBONES):
        for arm, dash in zip(ARMS, ("-", "--")):
            for index, cfg in enumerate(configs(backbone, arm)):
                log = pd.read_csv(RESULTS_L / "units" / backbone / config_id(cfg) / "log.csv")
                color = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")[index]
                ax.plot(log.epoch, log.val_macro_f1, dash, color=color, linewidth=2, marker="o", markersize=3,
                        label=f"{arm}, {config_label(cfg['r'], cfg['lr'])}")
        ax.set(title=LABELS[backbone], xlabel="Epoch (0 = warm start)", ylabel="Validation macro F1")
        style(ax)
        ax.legend(fontsize=7, frameon=False)
    save_figure(fig, FIG_L / "val_curves.png")

    fig, axes = plt.subplots(1, len(BACKBONES), figsize=(5 * len(BACKBONES), 4.4), squeeze=False)
    for ax, backbone in zip(axes.flat, BACKBONES):
        group = frame.loc[frame.backbone == backbone]
        labels = group.loc[group.arm == "none"].apply(lambda r: config_label(r.r, r.lr), axis=1).tolist()
        x = np.arange(len(labels))
        for arm, offset, color in (("none", -.2, "#2a78d6"), ("aug", .2, "#eb6834")):
            values = group.loc[group.arm == arm].val_macro_f1.to_numpy()
            ax.bar(x + offset, values, width=.38, color=color, label=arm, edgecolor="white", linewidth=1)
            for xi, value in zip(x + offset, values):
                ax.text(xi, value + .003, f"{value:.3f}", ha="center", va="bottom", fontsize=7, color=INK)
        low = group.val_macro_f1.min()
        ax.tick_params(axis="x", labelsize=8)
        ax.set(title=LABELS[backbone], xticks=x, xticklabels=labels, ylabel="Validation macro F1",
               ylim=(max(0, low - .06), min(1, group.val_macro_f1.max() + .03)))
        style(ax)
        ax.legend(frameon=False)
    save_figure(fig, FIG_L / "val_per_config.png")

    totals = frame.groupby(["backbone", "arm"]).minutes.sum().unstack().reindex(BACKBONES)
    peaks = frame.groupby("backbone").peak_vram_gb.max().reindex(BACKBONES)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
    x = np.arange(len(BACKBONES))
    for arm, offset, color in (("none", -.2, "#2a78d6"), ("aug", .2, "#eb6834")):
        axes[0].bar(x + offset, totals[arm], width=.38, color=color, label=arm, edgecolor="white", linewidth=1)
    axes[0].set(xticks=x, xticklabels=[LABELS[b] for b in BACKBONES], ylabel="GPU minutes (all configs)")
    axes[0].legend(frameon=False)
    axes[1].bar(x, peaks, width=.5, color="#2a78d6")
    axes[1].axhline(6.0, linestyle="--", color=MUTED)
    axes[1].text(len(x) - .5, 6.05, "6.0 GB limit", ha="right", va="bottom", fontsize=8, color=MUTED)
    axes[1].set(xticks=x, xticklabels=[LABELS[b] for b in BACKBONES], ylabel="Peak VRAM (GB)", ylim=(0, 7))
    for ax in axes:
        style(ax)
    save_figure(fig, FIG_L / "gpu_minutes_vram.png")


def test_figures(summary, differences, matrices):
    baseline = float(summary.loc[summary.run == "C__linear_svc__none", "test_macro_f1"].iloc[0])
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    for ax, arm in zip(axes, ARMS):
        for x, backbone in enumerate(BACKBONES):
            for offset, method in zip((-.27, 0, .27), ("frozen", "lora", "full")):
                row = summary.loc[(summary.backbone == backbone) & (summary.method == method) & (summary.arm == arm)]
                if row.empty:
                    continue
                r = row.iloc[0]
                ax.bar(x + offset, r.test_macro_f1, width=.25, color=METHOD_COLORS[method],
                       label=method if x == 0 else None, edgecolor="white", linewidth=1)
                ax.errorbar(x + offset, r.test_macro_f1, yerr=[[r.test_macro_f1 - r.test_macro_f1_lo],
                                                               [r.test_macro_f1_hi - r.test_macro_f1]],
                            color=INK, capsize=3, linewidth=1)
        large = float(summary.loc[(summary.backbone == "pe_core_l14_336") & (summary.arm == arm),
                                  "test_macro_f1"].iloc[0])
        ax.axhline(baseline, linestyle="--", color=MUTED, linewidth=1, label="LinearSVC none")
        ax.axhline(large, linestyle=":", color=INK, linewidth=1.5, label=f"frozen PE-Core L-14-336 ({arm})")
        ax.set(title=f"Arm {arm}", xticks=range(len(BACKBONES)), xticklabels=[LABELS[b] for b in BACKBONES],
               ylim=(0, 1), ylabel="Test macro F1")
        style(ax)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.08), ncol=5, fontsize=8)
    save_figure(fig, FIG_L / "test_macro_f1.png")

    rows = differences.loc[differences.comparison.isin(["lora_minus_frozen", "lora_minus_full"])].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    y = np.arange(len(rows))
    for comparison, color in (("lora_minus_frozen", METHOD_COLORS["frozen"]), ("lora_minus_full", METHOD_COLORS["full"])):
        part = rows.loc[rows.comparison == comparison]
        ax.hlines(part.index, part.lo, part.hi, color=color, linewidth=2)
        ax.plot(part["diff"], part.index, "o", color=color, markersize=8,
                label=comparison.replace("_", " ").replace("lora", "LoRA"))
    ax.axvline(0, linestyle="--", color=MUTED)
    ax.set(yticks=y, yticklabels=[r.run_a.replace("L__lora_", "") for r in rows.itertuples()],
           xlabel="Test macro F1 difference (95% game-bootstrap interval)")
    ax.invert_yaxis()
    style(ax)
    ax.legend(frameon=False)
    save_figure(fig, FIG_L / "lora_differences.png")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for backbone, group in summary.loc[summary.method.isin(["frozen", "lora", "full"])].groupby("backbone"):
        for method, marker in (("frozen", "o"), ("lora", "s"), ("full", "^")):
            part = group.loc[group.method == method]
            ax.scatter(part.trainable_params, part.test_macro_f1, s=60, marker=marker,
                       color=BACKBONE_COLORS[backbone], edgecolor="white", linewidth=1.5)
    for backbone in BACKBONE_COLORS:
        ax.scatter([], [], color=BACKBONE_COLORS[backbone], label=LABELS[backbone])
    for method, marker in (("frozen", "o"), ("lora", "s"), ("full", "^")):
        ax.scatter([], [], color=MUTED, marker=marker, label=method)
    ax.set(xscale="log", xlabel="Trainable parameters (log scale)", ylabel="Test macro F1")
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    save_figure(fig, FIG_L / "params_vs_f1.png")

    values = summary[[f"f1_{c}" for c in CLASSES]].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 11))
    im = ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set(xticks=range(3), xticklabels=CLASSES, yticks=range(len(summary)), yticklabels=summary.run)
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=7, color="white" if value > .6 else INK)
    fig.colorbar(im, ax=ax, label="Test F1")
    save_figure(fig, FIG_L / "per_class_f1_heatmap.png")

    lora = summary.loc[summary.method == "lora"]
    for row in lora.itertuples():
        fig, ax = plt.subplots(figsize=(5, 4))
        draw_confusion(ax, matrices[row.run], row.run)
        save_figure(fig, FIG_L / "confusion" / f"{row.run}.png")
    fig, axes = plt.subplots(len(BACKBONES), 2, figsize=(10, 4 * len(BACKBONES)))
    for ax, row in zip(axes.flat, lora.itertuples()):
        draw_confusion(ax, matrices[row.run], f"{LABELS[row.backbone]} | {row.arm}")
    save_figure(fig, FIG_L / "confusion_grid_lora.png")
