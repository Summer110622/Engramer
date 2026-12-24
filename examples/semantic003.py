"""Run the synthetic office router, rebuilding from JSON on a fresh checkout."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engramer import EngramAdapter, MiniLMEncoder, Scope, SemanticGate, SemanticIndex

MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DEFAULT = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "v003"


def load_office(path, tok, encoder):
    """Use a complete checkpoint pair when available, otherwise build in memory."""
    if all((path / f"{name}.safetensors").is_file() for name in ("semantic_index", "engramer")):
        return (
            SemanticIndex.from_pretrained(path, tokenizer=tok, encoder=encoder),
            EngramAdapter.from_pretrained(path, tokenizer=tok),
        )
    registry = json.loads((path / "registry.json").read_text(encoding="utf-8"))
    colors = registry["colors_by_office"]
    ids = range(len(colors))
    prompts = [registry["prompt"].format(i=i) for i in ids]
    aliases = {i: [t.format(i=i) for t in registry["aliases"]] for i in ids}
    pool = [t.format(i=i) for t in registry["negative_pool"] for i in ids]
    index = SemanticIndex.fit(
        prompts,
        tok,
        encoder=encoder,
        aliases=aliases,
        negative_pool=pool,
        hard_k=registry["hard_k"],
        preserve_canonical=True,
        scopes=[Scope(**registry["scope"])] * len(colors),
    )
    docs = [f"{prompts[i]} {colors[i]}" for i in ids]
    return index, EngramAdapter.fit_texts(docs, tok)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "question", nargs="?", default="What color badge is used in office 042?"
    )
    parser.add_argument("--results", type=Path, default=DEFAULT)
    parser.add_argument("--model")
    parser.add_argument("--encoder")
    parser.add_argument(
        "--profile", choices=["default", "balanced", "strict"], default="default"
    )
    parser.add_argument("--strength", type=float, default=1.0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    opts = {"local_files_only": True} if args.model else {"revision": REVISION}
    tok = AutoTokenizer.from_pretrained(args.model or MODEL, **opts)
    if args.encoder:

        class Local(MiniLMEncoder):
            name = args.encoder
            revision = None

        encoder = Local(local_files_only=True)
    else:
        encoder = MiniLMEncoder()
    path = args.results / "office"
    idx, memory = load_office(path, tok, encoder)
    profiles = json.loads((args.results / "routing.json").read_text(encoding="utf-8"))
    names = {"default": "v003_uncalibrated", "balanced": "v003", "strict": "v003_strict"}
    config = profiles[names[args.profile]]
    gate = SemanticGate(config["weights"], threshold=config["threshold"])
    owner = idx.match(args.question, gate=gate)
    print("profile", args.profile, "threshold", gate.threshold, "owner", owner)
    if owner is None:
        print("Abstained. No memory correction would be applied.")
        return
    model = AutoModelForCausalLM.from_pretrained(
        args.model or MODEL,
        **opts,
        dtype=torch.float32,
        use_safetensors=True,
        attn_implementation="sdpa",
    ).eval()
    inputs = tok(args.question, return_tensors="pt", add_special_tokens=False)
    processor = idx.logits_processor(
        memory,
        inputs.input_ids,
        tokenizer=tok,
        texts=[args.question],
        gate=gate,
        strength=args.strength,
    )
    predicted = model.generate(
        **inputs,
        logits_processor=[processor],
        do_sample=False,
        max_new_tokens=1,
        pad_token_id=tok.eos_token_id,
    )
    top = predicted[0, -1].item()
    update = memory.lookup(idx.token_ids[owner])
    target = max(update, key=update.get, default=None)
    correction = repr(tok.decode([target])) if target is not None else "(none)"
    print("strongest correction", correction, "model top-1", repr(tok.decode([top])))


if __name__ == "__main__":
    main()
