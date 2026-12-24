"""Export an Engramer memory as a standalone PEFT LoRA and optionally try it."""

import argparse
from pathlib import Path
from time import perf_counter

from transformers import AutoModelForCausalLM, AutoTokenizer

from engramer import EngramAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("memory", help="Engramer directory, file or Hub model ID")
    parser.add_argument("output", type=Path, help="destination PEFT directory")
    parser.add_argument(
        "--model", required=True, help="unadapted local causal LM or HF model ID"
    )
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--max-contexts", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prompts", type=Path, help="UTF-8 calibration prompts, one per line")
    parser.add_argument("--try-prompt", help="generate with the saved LoRA via PEFT")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    memory = EngramAdapter.from_pretrained(args.memory, tokenizer=tokenizer)
    calibration = None
    if args.prompts is not None:
        lines = args.prompts.read_text(encoding="utf-8").splitlines()
        calibration = [tokenizer.encode(line, add_special_tokens=False) for line in lines if line.strip()]

    model = AutoModelForCausalLM.from_pretrained(args.model, use_safetensors=True)
    model.to(args.device).eval()
    start = perf_counter()
    report = memory.save_lora_pretrained(
        args.output,
        model,
        calibration_ids=calibration,
        rank=args.rank,
        strength=args.strength,
        ridge=args.ridge,
        max_contexts=args.max_contexts,
        batch_size=args.batch_size,
    )
    print(
        f"export={perf_counter() - start:.3f}s rank={report.rank} "
        f"contexts={report.contexts} relative_error={report.relative_error:.2%}"
    )
    if args.try_prompt:
        from peft import PeftModel

        inputs = tokenizer(args.try_prompt, return_tensors="pt").to(args.device)
        adapted = PeftModel.from_pretrained(model, str(args.output)).eval()
        output = adapted.generate(
            **inputs,
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id,
        )
        print(tokenizer.decode(output[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
