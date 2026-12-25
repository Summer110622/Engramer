"""Summaries use only observed checkpoints. Missing milestones stay missing."""

from statistics import median

import numpy as np


def milestones(curve, threshold, min_delay):
    fit = next((p["step"] for p in curve if p["train"]["accuracy"] == 1.0), None)
    sustained = None
    for point in reversed(curve):
        if point["test"]["accuracy"] < threshold:
            break
        sustained = point["step"]
    delay = sustained - fit if fit is not None and sustained is not None else None
    return {
        "train_fit_step": fit,
        "sustained_step": sustained,
        "delay": delay,
        "meets_min_delay": delay is not None and delay >= min_delay,
        "best_accuracy": max(p["test"]["accuracy"] for p in curve),
        "final_accuracy": curve[-1]["test"]["accuracy"],
        "effective_features": curve[-1]["effective_features"],
    }


def distribution(values):
    observed = [v for v in values if v is not None]
    if not observed:
        return {"n": 0, "median": None, "q25": None, "q75": None}
    low, high = np.percentile(observed, [25, 75])
    return {
        "n": len(observed),
        "median": median(observed),
        "q25": float(low),
        "q75": float(high),
    }


def summarize(runs):
    summary = {}
    for model in dict.fromkeys(r["model"] for r in runs):
        group = [r for r in runs if r["model"] == model]
        metrics = (
            "train_fit_step",
            "sustained_step",
            "delay",
            "best_accuracy",
            "final_accuracy",
            "effective_features",
            "examples_per_second",
        )
        summary[model] = {
            "runs": len(group),
            "successes": sum(r["sustained_step"] is not None for r in group),
            "delayed": sum(r["meets_min_delay"] for r in group),
            "total_seconds": sum(r["elapsed_seconds"] for r in group),
            **{k: distribution(r[k] for r in group) for k in metrics},
        }
        final = [r["curve"][-1]["test"] for r in group]
        for key in ("loss", "bpb", "unseen_accuracy", "unseen_bpb"):
            if key in final[0]:
                summary[model][key] = distribution(p[key] for p in final)
    return summary


def plot(runs, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 7), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True)
    fields = [
        ("train", "accuracy"),
        ("test", "accuracy"),
        ("test", "loss"),
        (None, "effective_features"),
    ]
    for model in dict.fromkeys(r["model"] for r in runs):
        curves = [r["curve"] for r in runs if r["model"] == model]
        steps = [p["step"] for p in curves[0]]
        for ax, (part, key) in zip(axes.flat, fields):
            values = [[(p[part] if part else p)[key] for p in curve] for curve in curves]
            q1, mid, q3 = np.percentile(values, [25, 50, 75], axis=0)
            (line,) = ax.plot(steps, mid, label=model)
            ax.fill_between(steps, q1, q3, color=line.get_color(), alpha=0.1)
    for ax, title in zip(
        axes.flat,
        ["Train accuracy", "Test accuracy", "Test loss (nats)", "Effective coefficients"],
    ):
        ax.set_title(title)
        ax.grid(alpha=0.2)
    for ax in axes[1]:
        ax.set_xlabel("Updates")
    axes[0, 0].legend(fontsize="small")
    fig.suptitle("Across splits · median and interquartile range")
    fig.savefig(path, dpi=150)
