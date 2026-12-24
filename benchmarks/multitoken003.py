"""Measure multi-token recall with a fixed router and free-running greedy decoding.

All methods see identical prompts and the same frozen SmolLM2. The two adapters
share a ver.0.02 PromptIndex with two EN and two JA aliases per ID. This isolates
the optional continuation processor. No learned scope gate is used here. Answers
are synthetic registry labels. Non-unit strengths are post hoc sensitivity
checks on these same prompts. They are not independent confirmation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from engramer import EngramAdapter, MiniLMEncoder, PromptIndex
from engramer.retrieval import _split

MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
RESULTS = Path(__file__).resolve().parent / "results" / "v003"
METHODS = ("base", "v002_first", "v003_path")
N, LENGTH, SEED = 16, 3, 11
TRAIN = "The badge label for office {i:03d} is"
ALIASES = (
    "What is the badge label for office {i:03d}?",
    "Which code name is on the access pass for office {i:03d}?",
    "{i:03d}号室のバッジのラベルは何ですか？",
    "オフィス{i:03d}の入館証のコード名を教えて。",
)
# Negatives control for two confusable attributes, another namespace and unknown ID.
TEST = {
    "replay": ("replay", TRAIN),
    "en_reorder": ("en", "Office {i:03d} has a badge with the label"),
    "en_synonym": ("en", "Read the code name printed on office {i:03d}'s entry card."),
    "ja_reorder": ("ja", "バッジに書かれたラベル、{i:03d}号室なら何？"),
    "ja_synonym": ("ja", "{i:03d}番のオフィスで使う通行証にはどんなコード名が付いている？"),
    "en_date": ("negative", "When was the office {i:03d} badge label printed?"),
    "ja_size": ("negative", "{i:03d}号室のバッジのラベルの大きさは？"),
    "en_namespace": ("negative", "The badge label for laboratory {i:03d} is"),
    "ja_unknown": ("negative", "オフィス{j:03d}の入館証に付いたコード名は？"),
}


def registry():
    # Repeated first tokens require consulting the correct canonical ID.
    colors = ["red", "green", "blue", "orange", "white", "black", "yellow", "purple"] * 2
    rng = random.Random(SEED)
    rng.shuffle(colors)
    pairs = [
        (x, y)
        for x in ("winter", "river", "planet", "cloud")
        for y in ("hill", "bridge", "forest", "station")
    ]
    rng.shuffle(pairs)
    return [f" {c} {p} {q}" for c, (p, q) in zip(colors, pairs, strict=True)]


def inputs():
    prompts = [TRAIN.format(i=i) for i in range(N)]
    aliases = {i: [a.format(i=i) for a in ALIASES] for i in range(N)}
    forms = [
        _split(t.format(i=0, j=300))[1] for t in (*ALIASES, *(x[1] for x in TEST.values()))
    ]
    assert len(forms) == len(set(forms))
    cases = [
        (family, split, i, t.format(i=i, j=i + 300))
        for family, (split, t) in TEST.items()
        for i in range(N)
    ]
    random.Random(SEED + 1).shuffle(cases)
    return prompts, aliases, cases


def decode(model, tokenizer, batch, processor):
    """Autoregressive generate. No expected token is passed as an input."""
    output = model.generate(
        **batch,
        max_new_tokens=LENGTH,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        logits_processor=[] if processor is None else [processor],
    )
    result = output[:, batch.input_ids.shape[1] :].tolist()
    for row in result:
        if tokenizer.eos_token_id in row:
            del row[row.index(tokenizer.eos_token_id) + 1 :]
    return result


def metrics(rows):
    count = len(rows)
    summary = {"queries": count, "changed_vs_base": sum(r["changed"] for r in rows) / count}
    if rows[0]["method"] != "base":
        summary["accepted"] = sum(r["route"] is not None for r in rows) / count
    if rows[0]["split"] != "negative":
        summary["exact"] = sum(r["exact"] for r in rows) / count
        summary["token_accuracy"] = sum(r["hits"] for r in rows) / (count * LENGTH)
        summary["first_accuracy"] = sum(r["first"] for r in rows) / count
        if rows[0]["method"] != "base":
            correct = [r for r in rows if r["route"] == r["owner"]]
            summary["correct_route"] = len(correct) / count
            summary["exact_given_correct_route"] = (
                sum(r["exact"] for r in correct) / len(correct) if correct else None
            )
    return summary


def model_hash(directory):
    with (Path(directory) / "model.safetensors").open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Local pinned SmolLM2 checkpoint directory")
    parser.add_argument("--encoder", help="Local pinned MiniLM checkpoint directory")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Both processors use this multiplier. Non-unit runs are post hoc.",
    )
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    if not math.isfinite(args.strength) or args.strength < 0:
        parser.error("strength must be finite and non-negative")
    if args.strength != 1.0 and args.out.resolve() == RESULTS.resolve():
        slug = {1.5: "15", 2.0: "20"}.get(args.strength, str(args.strength).replace(".", "p"))
        args.out = RESULTS / f"strength{slug}"
    if min(args.batch_size, args.threads) < 1:
        parser.error("batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    opts = {"local_files_only": True} if args.model else {"revision": REVISION}
    tok = AutoTokenizer.from_pretrained(args.model or MODEL, **opts)
    tok.padding_side = "left"
    tok.pad_token = tok.eos_token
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
    if args.encoder:

        class LocalMiniLM(MiniLMEncoder):
            name = args.encoder
            revision = None

        encoder = LocalMiniLM(local_files_only=True)
    else:
        encoder = MiniLMEncoder()
    prompts, aliases, cases = inputs()
    labels = registry()
    docs = [p + a for p, a in zip(prompts, labels, strict=True)]
    answers = tok(labels, add_special_tokens=False).input_ids
    assert len(set(labels)) == N and all(len(a) == LENGTH for a in answers)
    idx = PromptIndex.fit(prompts, tok, encoder=encoder, aliases=aliases)
    assert [p + a for p, a in zip(idx.token_ids, answers, strict=True)] == tok(
        docs, add_special_tokens=False
    ).input_ids
    memory = EngramAdapter.fit_texts(docs, tok)
    rows = []
    for start in range(0, len(cases), args.batch_size):
        jobs = cases[start : start + args.batch_size]
        queries = [q for _, _, _, q in jobs]
        batch = tok(queries, padding=True, add_special_tokens=False, return_tensors="pt")
        routes = idx.match_many(queries)
        for method in METHODS:
            processor = None
            if method != "base":
                # Both arms route independently of the test labels. Only the v003
                # processor receives the training registry, ordered by canonical ID.
                processor = idx.logits_processor(
                    memory,
                    batch.input_ids,
                    tokenizer=tok,
                    texts=queries,
                    strength=args.strength,
                    answer_ids=answers if method == "v003_path" else None,
                )
            generated = decode(model, tok, batch, processor)
            if method == "base":
                base = generated
            for (family, split, i, q), route, pred, orig in zip(
                jobs, routes, generated, base, strict=True
            ):
                positive = split != "negative"
                if route is None:
                    assert pred == orig, "a rejected route changed the generated sequence"
                rows.append(
                    {
                        "method": method,
                        "family": family,
                        "split": split,
                        "query": q,
                        "owner": i if positive else None,
                        "route": route if method != "base" else None,
                        "expected": labels[i] if positive else None,
                        "expected_ids": answers[i] if positive else None,
                        "generated": tok.decode(pred, clean_up_tokenization_spaces=False),
                        "generated_ids": pred,
                        "changed": pred != orig,
                        "first": pred[:1] == answers[i][:1] if positive else None,
                        "hits": sum(a == b for a, b in zip(pred, answers[i]))
                        if positive
                        else None,
                        "exact": pred == answers[i] if positive else None,
                    }
                )
        print(f"{start + len(jobs)}/{len(cases)} prompts complete", flush=True)
    summary = {
        "seed": SEED,
        "registry_ids": N,
        "label_tokens": LENGTH,
        "queries": len(cases),
        "aliases": list(ALIASES),
        "router": "PromptIndex, cosine 0.73, margin 0.05, no gate",
        "memory": f"uniform reference, orders 2-5, l1=0.05, strength={args.strength}",
        "decoding": "CPU float32, greedy, at most 3 new tokens, no teacher forcing",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "threads": args.threads,
        "batch_size": args.batch_size,
        "backbone": MODEL,
        "revision": REVISION,
        "encoder": MiniLMEncoder.name,
        "encoder_revision": MiniLMEncoder.revision,
        "model_sha256": model_hash(args.model) if args.model else None,
        "encoder_sha256": model_hash(args.encoder) if args.encoder else None,
        "interpretation": (
            "Ablation of continuation support only. Both routed methods use the same "
            "fixed bilingual prototypes. v003_path is additionally given the full "
            "training registry of answer IDs. Negative changes compare generated "
            "sequences against base, not correctness. Fractions range from 0 to 1."
        ),
    }
    if args.strength != 1.0:
        summary["strength"] = args.strength
        summary["analysis"] = (
            "Post hoc sensitivity check on the original evaluation prompts. "
            "Only the shared correction strength changed. The primary run uses 1.0."
        )
    groups = {
        "replay": {"replay"},
        "en": {"en"},
        "ja": {"ja"},
        "heldout": {"en", "ja"},
        "negative": {"negative"},
    }
    summary["scores"] = {
        m: {
            name: metrics([r for r in rows if r["method"] == m and r["split"] in splits])
            for name, splits in groups.items()
        }
        for m in METHODS
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "multitoken_queries.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.out / "multitoken.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
