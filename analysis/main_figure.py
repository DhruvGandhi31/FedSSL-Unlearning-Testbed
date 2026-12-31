"""Every figure and results table in the report, generated from results/ (mean ± std over seeds).
python -m analysis.main_figure    ->  report/figures/*.{pdf,png}, report/tables/*.tex, report/tables/main_table.csv"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = {"ssl": "excl_class90_ssl", "sup": "excl_class90_sup"}
NAMES = {"ssl": "semi-supervised", "sup": "supervised"}
COLORS = {"ssl": "#2a78d6", "sup": "#eb6834"}  # categorical slots 1-2, validated on the light surface
LABELERS = [("original", "original (contaminated)", "#2a78d6"), ("current", "current", "#4a3aa7"),
            ("retrain", "retrain (clean)", "#1baf7a"), ("none", "none", "#52514e")]
METHODS = [("original", "No unlearning"), ("federaser-current", "FedEraser, current"),
           ("federaser-original", "FedEraser, original"), ("pga-current", "PGA, current"),
           ("pga-original", "PGA, original"), ("pga-retrain", "PGA, retrain"), ("pga-none", "PGA, none")]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LATE = 150  # "late" = evaluations from this round on
AGES = ["0", "1", "2", "3+"]
FIGS, TABLES = Path("report/figures"), Path("report/tables")


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def pls(ev: dict, key: str = "pl_count") -> int:
    """Confident class-0 pseudo-labels on every client except the forget client."""
    return sum(s[key][0] for s in ev["pl_scan"] if s["cid"] != 0)


def collect() -> dict:
    """{arm: {seed: {"schedule": ..., "logs": {model: metrics.jsonl lines}}}} for finished runs."""
    out: dict = {}
    for arm, name in ARMS.items():
        for run in sorted(Path("results", name).glob("s*-*")):
            if not (run / "final.pt").exists():
                continue
            logs = {"original": read(run / "metrics.jsonl")}
            for d in sorted((run / "unlearn").glob("*")):  # sorted: the latest finished run of a method wins
                if (d / "final.pt").exists():
                    key = "retrain" if d.name.startswith("retrain-") else d.name.rsplit("-", 2)[0]
                    logs[key] = read(d / "metrics.jsonl")
            out.setdefault(arm, {})[int(run.name[1:].split("-")[0])] = {
                "schedule": json.loads((run / "schedule.json").read_text()), "logs": logs}
    return out


def evals(log: list[dict]) -> list[dict]:
    return [line for line in log if "eval" in line]


def final(run: dict, model: str) -> dict:
    ev = evals(run["logs"][model])[-1]["eval"]
    return {"c0": ev["class_acc"][0], "test": ev["test_acc"], "pl": pls(ev)}


def ms(xs: list[float]) -> tuple[float, float]:
    return float(np.mean(xs)), float(np.std(xs, ddof=1))


def gap(data: dict, arm: str, model: str) -> list[float]:
    """Class-0 accuracy minus the same seed's retrain, one value per seed."""
    return [final(r, model)["c0"] - final(r, "retrain")["c0"] for _, r in sorted(data[arm].items())]


def late(run: dict, model: str) -> dict:
    ev = [e["eval"] for e in evals(run["logs"][model]) if e["round"] >= LATE]
    return {"c0": np.mean([e["class_acc"][0] for e in ev]), "test": np.mean([e["test_acc"] for e in ev]),
            "pl": np.mean([pls(e) for e in ev]), "ok": sum(pls(e, "pl_correct") for e in ev) / max(1, sum(map(pls, ev)))}


def by_age(run: dict, model: str) -> dict[str, float]:
    """Mean late class-0 accuracy, grouped by rounds since client 0 last took part (in the original schedule)."""
    groups: dict[str, list[float]] = {}
    for e in evals(run["logs"][model]):
        r = e["round"]
        if r >= LATE:
            age = next(a for a in range(r + 1) if 0 in run["schedule"][r - a])
            groups.setdefault(AGES[min(age, 3)], []).append(e["eval"]["class_acc"][0])
    return {a: float(np.mean(v)) for a, v in groups.items()}


def pga_path(run: dict, labeler: str) -> list[float]:
    """Class-0 accuracy at the reference model, after ascent, and after each recovery round."""
    log = run["logs"][f"pga-{labeler}"]
    asc = [line for line in log if "pga_step" in line]
    return [asc[0]["eval"]["class_acc"][0], asc[-1]["eval"]["class_acc"][0]] + \
           [line["eval"]["class_acc"][0] for line in log if "round" in line]


# ---------------------------------------------------------------- figures

def style(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2)


def save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)


def fig_gap(data: dict) -> None:
    rows = [m for m in METHODS if any(m[0] in r["logs"] for r in data["ssl"].values())]
    fig, ax = plt.subplots(figsize=(7.1, 2.5))
    for i, arm in enumerate(ARMS):
        for j, (key, _) in enumerate(rows):
            if not all(key in r["logs"] for r in data[arm].values()):
                continue
            g, x = gap(data, arm, key), j + (i - 0.5) * 0.36
            ax.bar(x, np.mean(g), 0.32, color=COLORS[arm], zorder=2, label=NAMES[arm] if j == 0 else None)
            ax.errorbar(x, np.mean(g), yerr=np.std(g, ddof=1), color=INK2, lw=0.8, capsize=2, zorder=3)
            ax.scatter(x + np.array([-0.07, 0, 0.07]), g, s=9, color="white", edgecolor=INK, lw=0.6, zorder=4)
    ax.axhline(0, color=INK2, lw=0.8, zorder=3)
    ax.set_xticks(range(len(rows)), [label.replace(", ", "\n") for _, label in rows])
    ax.set_ylabel("Class 0 accuracy\nminus retrain's")
    style(ax)
    ax.legend(frameon=False, loc="lower right", ncol=2)
    save(fig, "gap")


def fig_persistence(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.95), sharey=True)
    for ax, arm in zip(axes, ARMS):
        for model, color, dash, label in (("original", COLORS[arm], "-", "original"), ("retrain", INK2, "--", "retrain")):
            per_seed = [by_age(r, model) for r in data[arm].values()]
            for s in per_seed:
                ax.scatter([AGES.index(a) for a in s], list(s.values()), s=7, color=color, alpha=0.45, lw=0, zorder=2)
            ax.plot(range(4), [np.mean([s[a] for s in per_seed if a in s]) for a in AGES], dash, color=color, lw=1.6,
                    marker="o", ms=3.5, label=label, zorder=3)
        ax.set_title(NAMES[arm].capitalize(), fontsize=8, color=INK)
        ax.set_xticks(range(4), AGES)
        ax.set_ylim(0, 0.9)
        style(ax)
        ax.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("Class 0 accuracy")
    fig.supxlabel("Rounds since client 0 last took part", fontsize=8, color=INK2, y=0.07)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.02, 1, 1))
    save(fig, "persistence")


def fig_recovery(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    x = range(7)
    for lab, name, color in LABELERS:
        ax.plot(x, np.mean([pga_path(r, lab) for r in data["ssl"].values()], 0), color=color, lw=1.6, marker="o", ms=3,
                label=name, zorder=3)
    ax.plot(x, np.mean([pga_path(r, "current") for r in data["sup"].values()], 0), color=COLORS["sup"], lw=1.4, ls=":",
            marker="s", ms=2.8, label="supervised training", zorder=3)
    level = np.mean([final(r, "retrain")["c0"] for r in data["ssl"].values()])
    ax.axhline(level, color=INK2, lw=0.9, ls="--", zorder=1)
    ax.text(6.1, level, "retrain\n(SSL)", fontsize=7, color=INK2, va="center")
    ax.set_xticks(x, ["ref.", "asc.", "1", "2", "3", "4", "5"])
    ax.set_xlabel("PGA stage, then recovery round")
    ax.set_ylabel("Class 0 accuracy")
    ax.set_ylim(0, None)
    style(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, title="Recovery labeler")
    save(fig, "recovery")


def fig_training(data: dict) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.9), sharex=True)
    for arm in ARMS:
        for model, ls in (("original", "-"), ("retrain", "--")):
            ev = [evals(r["logs"][model]) for r in data[arm].values()]
            rounds = [e["round"] + 1 for e in ev[0]]
            for ax, f in zip(axes, (lambda e: e["class_acc"][0], pls)):
                y = np.mean([[f(e["eval"]) for e in run] for run in ev], 0)
                y = [np.mean(y[max(0, i - 4):i + 1]) for i in range(len(y))]  # trailing mean over 25 rounds
                ax.plot(rounds, y, ls, color=COLORS[arm], lw=1.4, label=f"{NAMES[arm]}, {model}")
    axes[0].set_ylabel("Class 0 accuracy")
    axes[1].set_ylabel("Class 0 pseudo-\nlabels, clients 1–9")
    axes[1].set_xlabel("Round")
    for ax in axes:
        style(ax)
    fig.align_ylabels()
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=2, columnspacing=1, handlelength=1.8)
    save(fig, "training")


# ---------------------------------------------------------------- tables

def pm(xs: list[float], digits: int = 3, sign: bool = False) -> str:
    m, s = ms(xs)
    return f"${m:{'+' if sign else ''}.{digits}f} \\pm {s:.{digits}f}$"


def write_tables(data: dict) -> None:
    rows, out = [], []
    for arm in ARMS:
        runs = [r for _, r in sorted(data[arm].items())]
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{NAMES[arm].capitalize()} training}}}}\\\\")
        for key, label in [("retrain", "Retrain (reference)"), *METHODS]:
            if not all(key in r["logs"] for r in runs):
                continue
            f = [final(r, key) for r in runs]
            g = gap(data, arm, key)
            rows.append(" & ".join([label, pm([x["c0"] for x in f]), "--" if key == "retrain" else pm(g, sign=True),
                                    pm([x["pl"] for x in f], 0), pm([x["test"] for x in f])]) + r"\\")
            out.append({"arm": arm, "model": key, "seeds": len(runs),
                        **{f"{n}_{s}": round(v, 4) for n, xs in (("class0_acc", [x["c0"] for x in f]), ("gap", g),
                           ("class0_pls", [x["pl"] for x in f]), ("test_acc", [x["test"] for x in f]))
                           for s, v in zip(("mean", "std"), ms(xs))},
                        "gap_per_seed": " ".join(f"{x:+.3f}" for x in g)})
        if arm == "ssl":
            rows.append(r"\midrule")
    (TABLES / "main.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    rows = []
    for arm in ARMS:
        for model in ("original", "retrain"):
            v = [late(r, model) for _, r in sorted(data[arm].items())]
            rows.append(" & ".join([NAMES[arm].capitalize() if model == "original" else "", model.capitalize(),
                                    pm([x["c0"] for x in v]), pm([x["pl"] for x in v], 0),
                                    f"{np.mean([x['ok'] for x in v]):.2f}", pm([x["test"] for x in v])]) + r"\\")
    (TABLES / "late.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    with open(TABLES / "main_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['arm']} {r['model']:19s} class-0 {r['class0_acc_mean']:.3f}±{r['class0_acc_std']:.3f}  gap "
              f"{r['gap_mean']:+.3f}±{r['gap_std']:.3f} [{r['gap_per_seed']}]  PLs {r['class0_pls_mean']:.0f}±"
              f"{r['class0_pls_std']:.0f}  test {r['test_acc_mean']:.3f}±{r['test_acc_std']:.3f}")


def contrast(name: str, a: list[float], b: list[float]) -> None:
    """Paired difference over seeds with a 95% t interval (3 seeds: df = 2, critical value 4.303)."""
    d = np.array(a) - np.array(b)
    half = 4.303 * d.std(ddof=1) / math.sqrt(len(d)) if len(d) == 3 else float("nan")
    print(f"{name:58s} {d.mean():+.3f}  95% CI [{d.mean() - half:+.3f}, {d.mean() + half:+.3f}]  per seed {np.round(d, 3)}")


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7.5, "legend.title_fontsize": 7.5, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "pdf.fonttype": 42})
    data = collect()
    write_tables(data)
    for f in (fig_gap, fig_persistence, fig_recovery, fig_training):
        f(data)

    print("\npaired contrasts over seeds")
    lg = {a: [late(r, "original")["c0"] - late(r, "retrain")["c0"] for _, r in sorted(data[a].items())] for a in ARMS}
    contrast("no unlearning: SSL gap - supervised gap (final)", gap(data, "ssl", "original"), gap(data, "sup", "original"))
    contrast("no unlearning: SSL gap - supervised gap (late rounds)", lg["ssl"], lg["sup"])
    contrast("PGA current: SSL gap - supervised gap", gap(data, "ssl", "pga-current"), gap(data, "sup", "pga-current"))
    contrast("PGA original: SSL gap - supervised gap", gap(data, "ssl", "pga-original"), gap(data, "sup", "pga-current"))
    contrast("PGA none: SSL gap - supervised gap", gap(data, "ssl", "pga-none"), gap(data, "sup", "pga-current"))
    contrast("SSL PGA original: gap vs 0", gap(data, "ssl", "pga-original"), [0] * 3)
    contrast("SSL PGA retrain: gap vs 0", gap(data, "ssl", "pga-retrain"), [0] * 3)
    for lab in ("current", "original", "retrain"):
        contrast(f"SSL PGA: labeler {lab} - none", gap(data, "ssl", f"pga-{lab}"), gap(data, "ssl", "pga-none"))
    contrast("SSL PGA: labeler original - retrain", gap(data, "ssl", "pga-original"), gap(data, "ssl", "pga-retrain"))
    for arm in ARMS:
        contrast(f"{arm} late gap vs 0", lg[arm], [0] * 3)
        contrast(f"{arm} final gap vs 0, no unlearning", gap(data, arm, "original"), [0] * 3)
        contrast(f"{arm} final gap vs 0, PGA current", gap(data, arm, "pga-current"), [0] * 3)
        print(f"  {arm} by age: original", {k: round(np.mean([by_age(r, 'original').get(k, np.nan) for r in data[arm].values()]), 3) for k in AGES},
              "retrain", {k: round(np.mean([by_age(r, 'retrain').get(k, np.nan) for r in data[arm].values()]), 3) for k in AGES})
        for lab in ("current", "original", "retrain", "none"):
            if all(f"pga-{lab}" in r["logs"] for r in data[arm].values()):
                print(f"  {arm} PGA path, {lab:8s}", np.round(np.mean([pga_path(r, lab) for r in data[arm].values()], 0), 3))


if __name__ == "__main__":
    main()
