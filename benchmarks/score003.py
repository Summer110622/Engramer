"""Compute frozen, full-vocabulary SmolLM2 next-token scores once for all routing arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from common import MODEL, RESULTS, REVISION
from edits import COLORS, QUERIES, SEEDS, data
from release002 import TEST
from scope_data import NUMERIC_OOS, TEST_NEG, TEST_POS, validate
from transformers import AutoModelForCausalLM, AutoTokenizer

from engramer import EngramAdapter

OUT = RESULTS / "v003"


def cases():
    validate()
    rows = []
    for name, (positive, template) in TEST.items():
        for i in range(64):
            rows.append(
                (
                    "original",
                    "en",
                    name,
                    i,
                    positive,
                    name in ("multiple_ids", "unknown_id"),
                    template.format(i=i, j=i + 300),
                )
            )
    for group, positive in [(TEST_POS, True), (TEST_NEG, False)]:
        for name, template in group.items():
            for i in range(64):
                rows.append(
                    (
                        "bilingual",
                        name[:2],
                        name,
                        i,
                        positive,
                        name in NUMERIC_OOS,
                        template.format(i=i, j=i + 300),
                    )
                )
    rows.extend(
        ("replay", "en", "canonical", i, True, False, prompt)
        for i, prompt in enumerate(QUERIES["replay"])
    )
    return rows


def digest(rows):
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def checkpoint_options(directory):
    return {"local_files_only": True} if directory else {"revision": REVISION}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", help="Local copy of the pinned SmolLM2 checkpoint")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(11)
    args.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model or MODEL, **checkpoint_options(args.model))
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model or MODEL,
            **checkpoint_options(args.model),
            dtype=torch.float32,
            attn_implementation="sdpa",
            use_safetensors=True,
        )
        .cpu()
        .eval()
    )
    rows = cases()
    prompts = tok([t[-1] for t in rows], add_special_tokens=False).input_ids
    lengths = defaultdict(list)
    for i, ids in enumerate(prompts):
        lengths[len(ids)].append(i)
    colors = tok([" " + c for c in COLORS], add_special_tokens=False).input_ids
    assert all(len(c) == 1 for c in colors)
    colors = [c[0] for c in colors]
    base_id = np.empty(len(rows), dtype=np.int64)
    base_max = np.empty(len(rows), dtype=np.float32)
    color_logits = np.empty((len(rows), len(colors)), dtype=np.float32)
    start = perf_counter()
    done = 0
    for size, indices in sorted(lengths.items()):
        for off in range(0, len(indices), args.batch_size):
            group = indices[off : off + args.batch_size]
            x = torch.tensor([prompts[i] for i in group])
            z = model(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1]
            assert torch.isfinite(z).all()
            top, choice = z.max(dim=-1)
            base_id[group] = choice.numpy()
            base_max[group] = top.numpy()
            color_logits[group] = z[:, colors].numpy()
            done += len(group)
        print(
            f"{done}/{len(rows)}  length={size}  elapsed={perf_counter() - start:.2f}s",
            flush=True,
        )
    meta = {
        "digest": digest(rows),
        "model": MODEL,
        "revision": REVISION,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "threads": args.threads,
        "batch_size": args.batch_size,
        "dtype": "float32",
        "device": "cpu",
        "cases": len(rows),
        "seconds": perf_counter() - start,
        "seeds": SEEDS,
        "colors": COLORS,
        "fit_seconds": {},
    }
    arrays = {
        "base_id": base_id,
        "base_max": base_max,
        "color_logits": color_logits,
        "colors": np.array(colors, dtype=np.int64),
    }
    # Every registered prompt has one positive target. Verify before compressing
    # each row to the target's index and additive weight.
    for seed in SEEDS:
        x, y, docs = data(tok, seed)
        arrays[f"target_{seed}"] = y.numpy()
        for key, ref in (("uniform", None), ("residual", model)):
            tic = perf_counter()
            memory = EngramAdapter.fit_texts(docs, tok, model=ref)
            w = []
            for ids, token in zip(x.tolist(), y.tolist(), strict=True):
                delta = memory.lookup(ids)
                assert list(delta) == [token] and delta[token] > 0
                w.append(delta[token])
            arrays[f"{key}_{seed}"] = np.array(w, np.float32)
            meta["fit_seconds"][f"{key}_{seed}"] = perf_counter() - tic
            print("fitted", key, seed, meta["fit_seconds"][f"{key}_{seed}"], flush=True)
    np.savez_compressed(args.out / "scores.npz", **arrays)
    (args.out / "scores.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
