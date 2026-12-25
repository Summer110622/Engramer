"""FineWeb-Edu rule learning, score classification and causal byte prediction."""

import argparse
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import CONFIG, DATASET, REVISION, load_pool, split
from .experiment import BinaryTask, compare
from .report import plot, summarize


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--task", choices=["rule", "education", "byte"], default="rule")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--input", help="local JSONL with text and optional score")
    src.add_argument("--smoke", action="store_true", help="small synthetic offline run")
    p.add_argument("--revision", default=REVISION)
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--output-dir", help="default: benchmarks/work/heads/<task>")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--max-words", type=int, default=300)
    p.add_argument("--score-threshold", type=float, default=3.5)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--alpha", type=float, default=2.0)
    p.add_argument("--small-alpha", type=float, default=0.1)
    p.add_argument("--noise", type=float, default=0.25)
    p.add_argument(
        "--learning-rate", type=float, default=0.1, help="nominal rate before model scaling"
    )
    p.add_argument(
        "--rates",
        type=float,
        nargs="+",
        help="matched actual learning rates, overrides scaling",
    )
    p.add_argument(
        "--decays", type=float, nargs="+", default=[0.001], help="regularization grid"
    )
    p.add_argument("--threshold", type=float, default=0.95)
    p.add_argument("--min-delay", type=int, default=1000)
    p.add_argument("--order", type=int, default=3, help="maximum byte suffix length")
    p.add_argument(
        "--byte-limit", type=int, default=128, help="maximum UTF-8 bytes per document"
    )
    p.add_argument("--batch-size", type=int, default=256, help="byte training batch size")
    p.add_argument("--prompt", default="The ")
    p.add_argument(
        "--generate", type=int, default=64, help="greedy continuation length in bytes"
    )
    for name in (
        "documents",
        "train",
        "validation",
        "test",
        "dim",
        "seeds",
        "steps",
        "log-every",
    ):
        p.add_argument("--" + name, type=int)
    args = p.parse_args(argv)
    byte = args.task == "byte"
    defaults = {
        "documents": 20000,
        "train": 300,
        "validation": 1000,
        "test": 5000,
        "dim": 2000,
        "seeds": 5,
        "steps": 1000 if byte else 80000,
        "log_every": 100 if byte else 500,
    }
    if args.smoke:
        defaults.update(
            documents=96,
            train=48,
            validation=16,
            test=32,
            dim=64,
            seeds=1,
            steps=10,
            log_every=5,
        )
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    for name, value in vars(args).items():
        if type(value) is int and value < (0 if name in ("first_seed", "min_delay") else 1):
            p.error(f"invalid {name}")
    if args.train + args.validation + args.test > args.documents:
        p.error("train + validation + test must not exceed documents")
    if (args.task == "rule" and args.dim < 3) or (
        byte and (args.byte_limit < 2 or not args.prompt)
    ):
        p.error("rule needs dim >= 3, byte needs byte-limit >= 2 and a nonempty prompt")
    if not (0 < args.threshold <= 1 and math.isfinite(args.score_threshold)):
        p.error("threshold must be in (0, 1] and score-threshold must be finite")
    if not all(
        0 < n < math.inf
        for n in [args.learning_rate, args.alpha, args.small_alpha, *(args.rates or [])]
    ):
        p.error("learning rates and initialization scales must be finite and positive")
    if not all(0 <= n < math.inf for n in [args.noise, *args.decays]):
        p.error("noise and decay must be finite and non-negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    return args


def main(argv=None):
    args = parse_args(argv)
    output = Path(args.output_dir or f"benchmarks/work/heads/{args.task}")
    output.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    pool, info = load_pool(args)
    info["load_seconds"] = perf_counter() - start
    if args.input or args.smoke:
        info["source"] = "synthetic" if args.smoke else "local"
    else:
        info.update(
            source=DATASET, config=CONFIG, revision=args.revision, datasets=version("datasets")
        )
    report = {
        "args": vars(args),
        "data": info,
        "environment": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
            "threads": torch.get_num_threads(),
        },
        "splits": [],
        "runs": [],
    }
    models = ["quadratic", "l2", "l1", "small_init", "no_decay"]
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        splits = split(pool, args, seed)
        if args.task == "byte":
            from .byte import ByteTask

            task = ByteTask(splits, args)
        else:
            task = BinaryTask(splits, args)
        task.info["seed"] = seed
        report["splits"].append(task.info)
        for model in models + (["hybrid"] if args.task == "byte" else []):
            if args.task == "byte":
                task.use_memory(model == "hybrid")
            run = compare(task, args, seed, model)
            report["runs"].append(run)
            report["summary"] = summarize(report["runs"])
            tmp = output / "sparse_heads.json.tmp"
            tmp.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            tmp.replace(output / "sparse_heads.json")
            print(
                f"{seed=} {model:12} test={run['final_accuracy']:.2%} "
                f"sustained={run['sustained_step']} time={run['elapsed_seconds']:.2f}s",
                flush=True,
            )
        del task
    if not args.no_plot:
        plot(report["runs"], output / "sparse_heads.png")


if __name__ == "__main__":
    main()
