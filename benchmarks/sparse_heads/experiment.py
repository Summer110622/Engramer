"""Compare fixed settings or select from a grid by final validation loss."""

import math
import sys
from itertools import product
from time import perf_counter

import torch
import torch.nn.functional as F

from engramer.heads import LogisticHead

from .data import binary_data
from .report import milestones


class BinaryTask:
    def __init__(self, splits, args):
        self.data, self.info = binary_data(splits, args)
        self.dim = self.info["features"]
        self.classes = 1
        self.batch_size = args.train

    def update(self, head, lr, decay, generator):
        head.step(*self.data["train"], lr, decay)

    def evaluate(self, head, part):
        x, y = self.data[part]
        logits = head.logits(x)
        return {
            "loss": F.softplus(-y * logits).mean().item(),
            "accuracy": ((logits >= 0) == (y > 0)).sum().item() / len(y),
        }


def grid(args, model):
    linear = model in ("l1", "l2")
    rates = args.rates or [args.learning_rate * (4 if linear else 0.25)]
    decays = [0.0] if model == "no_decay" else args.decays
    return list(product(rates, decays))


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def peak_rss():
    if sys.platform in ("linux", "darwin"):
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1024 if sys.platform == "linux" else 1
        )
    return None


@torch.inference_mode()
def fit(task, args, seed, model, lr, decay, *, tuning):
    """Tuning never evaluates test. Replay the winner from the same initial state."""
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(args.device)
    start = perf_counter()
    alpha = args.small_alpha if model == "small_init" else args.alpha
    kind = model if model in ("l1", "l2") else "quadratic"
    head = LogisticHead(
        task.dim,
        kind,
        classes=task.classes,
        seed=seed,
        device=args.device,
        alpha=alpha,
        noise=args.noise,
    )
    generator = torch.Generator(device=args.device).manual_seed(seed)
    curve = []
    training_time = 0
    previous = 0
    checkpoints = [] if tuning else range(0, args.steps, args.log_every)
    for step in [*checkpoints, args.steps]:
        sync(args.device)
        before = perf_counter()
        for _ in range(previous, step):
            task.update(head, lr, decay, generator)
        sync(args.device)
        training_time += perf_counter() - before
        previous = step
        if tuning:
            return task.evaluate(head, "validation")["loss"]
        point = {"step": step, "effective_features": head.effective_features()}
        for part in ("train", "validation", "test"):
            point[part] = task.evaluate(head, part)
            if not math.isfinite(point[part]["loss"]):
                raise FloatingPointError(
                    f"non-finite loss for {model} seed {seed} at step {step}"
                )
        point["seconds"] = perf_counter() - start
        curve.append(point)

    result = {
        "model": model,
        "seed": seed,
        "lr": lr,
        "decay": decay,
        "alpha": alpha if kind == "quadratic" else None,
        "curve": curve,
        "elapsed_seconds": curve[-1]["seconds"],
        "training_seconds": training_time,
        "examples_per_second": task.batch_size * args.steps / training_time,
        "peak_process_rss_bytes": peak_rss(),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
        **milestones(curve, args.threshold, args.min_delay),
    }
    if args.task == "byte":
        result["generation"] = task.generation(head)
    return result


def compare(task, args, seed, model):
    candidates = grid(args, model)
    trials = []
    lr, decay = candidates[0]
    if len(candidates) > 1:
        for rate, penalty in candidates:
            loss = fit(task, args, seed, model, rate, penalty, tuning=True)
            trials.append(
                {
                    "lr": rate,
                    "decay": penalty,
                    "validation_loss": loss if math.isfinite(loss) else None,
                }
            )
        valid = [trial for trial in trials if trial["validation_loss"] is not None]
        if not valid:
            raise FloatingPointError(f"all settings diverged for {model} seed {seed}")
        winner = min(valid, key=lambda trial: trial["validation_loss"])
        lr, decay = winner["lr"], winner["decay"]
    result = fit(task, args, seed, model, lr, decay, tuning=False)
    result["trials"] = trials
    return result
