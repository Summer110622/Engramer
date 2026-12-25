"""Confirmation split: direct full-vocabulary processor test on independently authored cases.

Frozen registration, fitting, calibration and policies are imported unchanged.
Sixteen random IDs out of 64 per family, all 40 families. One label assignment
(seed 11), uniform memory, strength 1.0. No editing of weights or query rewriting.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from blind003 import BLIND_NEG, BLIND_POS
from common import MODEL
from edits import data
from release003 import ALIGN, Cache, fit_models, save_csv
from scope_data import CAL_NEG, CAL_POS, FIT_NEG, FIT_POS, NEG_POOL, POS_ALIAS
from score003 import OUT, cases, checkpoint_options
from transformers import AutoModelForCausalLM, AutoTokenizer

from engramer import EngramAdapter, MiniLMEncoder
from engramer.retrieval import _split


def probes():
    def mask(q):
        return "".join(c for c in _split(q)[1] if c.isalnum())

    used = {
        mask(t.format(i=1, j=301))
        for group in [CAL_NEG, CAL_POS, FIT_NEG, FIT_POS, NEG_POOL, POS_ALIAS]
        for t in group.values()
    }
    used.update(mask(s.format(i=1)) for s in ALIGN)
    used.update(mask(r[-1]) for r in cases())
    result = []
    rng = random.Random(909)
    for group, positive in [(BLIND_POS, True), (BLIND_NEG, False)]:
        for family, t in group.items():
            key = mask(t.format(i=1))
            assert key and key not in used, family
            used.add(key)
            for i in rng.sample(range(64), 16):
                q = t.format(i=i)
                assert _split(q)[0] == (f"{i:03d}",)
                result.append(
                    {
                        "family": family,
                        "language": family[:2],
                        "positive": positive,
                        "query": q,
                        "office": i,
                    }
                )
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--encoder")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(11)
    jobs = probes()
    opts = checkpoint_options(args.model)
    tok = AutoTokenizer.from_pretrained(args.model or MODEL, **opts)
    if args.encoder:

        class Local(MiniLMEncoder):
            name = args.encoder
            revision = None

        encoder = Local(local_files_only=True)
    else:
        encoder = MiniLMEncoder()
    enc = Cache(encoder)
    fitted = fit_models(tok, enc)
    methods = {
        name: fitted[name]
        for name in [
            "v002_gate",
            "v002_matched",
            "v003_no_rules",
            "v003_no_ridge",
            "v003_no_mining",
            "v003_uncalibrated",
            "v003_strict",
            "v003",
        ]
    }
    texts = [r["query"] for r in jobs]
    for name, (idx, gate) in methods.items():
        for r, winner in zip(jobs, idx.match_many(texts, gate=gate), strict=True):
            r[name + "_owner"] = winner
    _, y, docs = data(tok, 11)
    memory = EngramAdapter.fit_texts(docs, tok)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model or MODEL,
            **opts,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        .cpu()
        .eval()
    )
    tokenized = tok(texts, add_special_tokens=False).input_ids
    by_length = defaultdict(list)
    for idx_job, row_ids in enumerate(tokenized):
        by_length[len(row_ids)].append(idx_job)
    done = 0
    for _, group in sorted(by_length.items()):
        for start in range(0, len(group), 16):
            indices = group[start : start + 16]
            batch = [jobs[i] for i in indices]
            query = [texts[i] for i in indices]
            ids = torch.tensor([tokenized[i] for i in indices], dtype=torch.long)
            z = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]
            original = z.clone()
            for r, top in zip(batch, z.argmax(-1).tolist(), strict=True):
                r["base_token"] = top
                r["target_token"] = int(y[r["office"]]) if r["positive"] else None
            for name, (idx, gate) in methods.items():
                proc = idx.logits_processor(memory, ids, tokenizer=tok, texts=query, gate=gate)
                changed = proc(ids, z)
                for i, r in enumerate(batch):
                    r[name + "_token"] = int(changed[i].argmax())
                    if r[name + "_owner"] is None:
                        assert torch.equal(changed[i], z[i])
                assert torch.equal(z, original)
            done += len(batch)
            if done % 128 == 0 or done == len(jobs):
                print(done, "/", len(jobs), flush=True)
    save_csv(args.out / "confirmation_queries.csv", jobs)
    metrics = []
    for language in ("all", "en", "ja"):
        part = [r for r in jobs if language == "all" or r["language"] == language]
        pos = [r for r in part if r["positive"]]
        neg = [r for r in part if not r["positive"]]
        for name in methods:
            pred = name + "_token"
            owner = name + "_owner"
            metrics.append(
                {
                    "language": language,
                    "method": name,
                    "positives": len(pos),
                    "negatives": len(neg),
                    "correct_route": sum(r[owner] == r["office"] for r in pos),
                    "top1": sum(r[pred] == r["target_token"] for r in pos),
                    "false_accept": sum(r[owner] is not None for r in neg),
                    "negative_flip": sum(r[pred] != r["base_token"] for r in neg),
                }
            )
    save_csv(args.out / "confirmation.csv", metrics)
    print(json.dumps(metrics[:5], indent=2))


if __name__ == "__main__":
    main()
