# Engramer — ver.0.04

English · [日本語](README.ja.md) · [Research paper](paper/README.md) · [Benchmarks and raw results](benchmarks/README.md)

## 0.04: optional constrained semantic gate

Use `SemanticGate.fit_constrained(index, train_questions, train_labels)` to fit
a gate with zero weight on `log_prototypes` and nonnegative weight on
`lexical_dice`. With other features fixed, bucket size alone cannot change
the score and higher lexical overlap cannot lower it. Adding records can still
change the winner or margin. Because `lexical_dice` is the best overlap over an
owner's prototypes, adding near-duplicate aliases can still raise the score
through that feature; compare recall and false accepts before and after adding
aliases. Similar wording can also indicate a wrong
attribute. Check recall, false accepts and exact replay on separate evaluation
questions after calibrating on a disjoint set. This option does not guarantee
exact replay or bypass vetoes.

`fit` keeps the previous behavior. Loading or recalibrating a saved gate
keeps its weights; refit to apply these constraints. Both fits use the same
14-feature file format.

## 0.03: semantic routing and continuation support

The new opt-in `SemanticIndex` aligns wording variants with identity-regularized ridge regression. It mines difficult negative prototypes inside each numeric bucket. `SemanticGate` learns which questions can use a record. For an accepted question the LM keeps the original prompt. A registered answer path can extend the sparse correction beyond the first token. The original `PromptIndex`, `ConfidenceGate`, SSD, online updates, residual fits, layer insertion and PEFT export remain available.

[Measurement report (Japanese)](Engramer_v0.03_results_ja.md) · [Protocol and reproduction](benchmarks/VER003.md) · [Raw data](benchmarks/results/v003) · [Working example](examples/semantic003.py)

### Independent test

With the default gate threshold of 0.5, false accepts fell from **320 to 144** across 384 out-of-scope questions. Correct retrieval also fell from 208 to 192 across 256 paraphrases. The new router uses bilingual examples and an office-specific glossary. The comparison measures the complete configurations.

![Independent test. False acceptance fell from 83.3% to 37.5%, while correct retrieval fell from 81.3% to 75.0%.](benchmarks/figures/v003/confirmation.en.png)

[Original and bilingual tests](benchmarks/VER003.md#paraphrase-results) · [Capital retrieval](benchmarks/VER003.md#capital-retrieval) · [Three-token answers](benchmarks/VER003.md#continuation-results) · [Question-level predictions](benchmarks/results/v003/confirmation_queries.csv)

### Getting started

Install from this source directory. Python normalizes the package version to 0.4.

```bash
python -m pip install -e '.[hf]'
python examples/semantic003.py "What color badge is used in office 042?"
python examples/semantic003.py "042号室のバッジの色は？"
```

The included demonstration uses 64 fictional records. It downloads pinned public SmolLM2 and MiniLM checkpoints on first use. For local paths add `--model PATH --encoder PATH`. The example uses a gate threshold of 0.5. On a fresh checkout, the example reconstructs the synthetic memory and index in RAM from the [registry](benchmarks/results/v003/office/registry.json). It reads the requested profile from [routing.json](benchmarks/results/v003/routing.json).

### Train on your own facts

```python
from engramer import EngramAdapter, MiniLMEncoder, Scope, SemanticGate, SemanticIndex

# tok and model must use the same vocabulary. Each answer includes its separator.
prompts = ["The badge for office 042 is", "The badge for office 043 is"]
answers = [" pale green", " dark blue"]
paths = tok(answers, add_special_tokens=False).input_ids
docs = [p + a for p, a in zip(prompts, answers)]
memory = EngramAdapter.fit_texts(docs, tok)
schema = Scope(entity=("badge", "pass", "入館証"), relation=("color", "colour", "色"),
               namespace=("office", "号室"), conflicts=("case", "ケース"))
index = SemanticIndex.fit(
    prompts, tok, encoder=MiniLMEncoder(), scopes=[schema] * 2,
    aliases={0: ["What color is the pass for office 042?", "042号室の入館証は何色？"],
             1: ["What color is the pass for office 043?", "043号室の入館証は何色？"]},
    negative_pool=["How much is the rent for office 042?", "How much is the rent for office 043?"],
    hard_k=1, preserve_canonical=True,
)
assert [p + a for p, a in zip(index.token_ids, paths)] == tok(docs, add_special_tokens=False).input_ids
# Supply your own disjoint gate-fit and calibration examples. Labels are
# canonical indices for applicable queries, and None for out-of-scope queries.
gate = SemanticGate.fit(index, train_questions, train_labels)
balanced = gate.calibrated(index, cal_questions, cal_labels, max_fpr=None)
# Use the gate you have evaluated. Only the current question is embedded.
processor = index.logits_processor(memory, inputs.input_ids, tokenizer=tok,
                                   texts=[question], gate=gate, answer_ids=paths)
out = model.generate(**inputs, logits_processor=[processor], max_new_tokens=3, do_sample=False)
```

The training snippet assumes user-supplied labeled data, tokenizer and current question. The complete executable example above loads a fitted index. Gate fitting needs eligible correct and incorrect routes. A prototype that already vetoes a query removes that example from the fit. Keep calibration and evaluation families separate. Save the index and gate with their respective `save_pretrained` methods and store answer paths with your own registry. Do not stack an unconditional suffix processor on a rejecting router.

### Earlier interfaces and ver.0.02 results

The technical report in `paper/` and the historical results below document the previous experiment. The ver.0.03 benchmark is separate.

Engramer learns sparse next-token corrections from text on a CPU. It fits an L1-regularized multinomial logistic model for each token suffix. You can use the memory directly in Hugging Face Transformers, add semantic matching for reworded prompts, or approximate the memory with a standard PEFT LoRA.

| Use case | Interface | Behavior |
| --- | --- | --- |
| Predict a continuation after a familiar phrase | `EngramAdapter.logits_processor()` | Uses the longest matching suffix at every generation step. A miss leaves all scores unchanged. |
| Recognize reordered questions and synonyms | `PromptIndex.logits_processor()` | Selects a registered prompt by meaning and numeric identifiers. Only the first generated token gets a correction. |
| Deploy in a PEFT runtime | `EngramAdapter.save_lora_pretrained()` | Fits an approximate output-head LoRA with no backpropagation. Inference works without Engramer. |

The sparse fit needs only a tokenizer or token IDs. Semantic matching uses a separate frozen encoder. LoRA export needs a forward pass over calibration inputs with the base model. The [Engram paper](https://arxiv.org/abs/2601.07372) inspired the suffix lookup. Engramer applies corrections to output logits and leaves the Transformer's internal layers unchanged.

## Release ver.0.02: optional adaptation and disk-backed memory

The original API and safetensors format remain supported. The new features are
opt-in. The display version is **ver.0.02** (Python package tooling normalizes
`0.02` to `0.2`; this sorts below the former 0.3.0 package, so install from the
desired Git revision explicitly).

### Frozen-model residual memory

```python
memory = EngramAdapter.fit_texts(docs, tok, model=model, batch_size=16)
```

With `model=`, each distinct suffix is scored by the frozen causal LM **in
isolation**. Fit the sparse residual to that distribution instead of a uniform
reference. The output vocabulary must equal the tokenizer size. This is not
training on arbitrary full-prefix per-example offsets. The memory is intended
for the same model/tokenizer used to fit it. Longer prefixes may have different
base logits; empty rows still fall back to shorter informative suffixes. No
backpropagation, but the forward passes can dominate build time. Omit `model`
for the original fast CPU-only objective.

### Supervised routing confidence

```python
from engramer import ConfidenceGate

# Separate labeled examples, not the prototype aliases or evaluation queries.
gate = ConfidenceGate.fit(
    index,
    ["Which badge colour applies to office 042?", "What is the rent for office 043?"],
    [0, None],
    ridge=0.01,
)
gate.save_pretrained("./memory")
gate = ConfidenceGate.from_pretrained("./memory")
processor = index.logits_processor(memory, inputs.input_ids, tokenizer=tok, gate=gate)
```

The example assumes both candidates are eligible; fitting requires both correct
and incorrect eligible routes. The learned sigmoid uses cosine, gap, competing
score and bucket size (plus intercept). A missing numeric bucket, tied or
negative winner remains rejected. The gate replaces fixed cosine/margin
cutoffs; its probability threshold defaults to 0.5. Calibrate on independent
representative queries and tune the threshold for your risk tolerance. It does
not guarantee safe decisions, particularly for negation or competing entity
types. Do not combine a rejected semantic route with unconditional suffix lookup.

### Protected PEFT export

```python
report = memory.save_lora_pretrained(
    "./protected-lora",
    model,
    rank=8,
    calibration_ids=edit_prompts,
    protection_ids=unrelated_prompts,
    protection_weight=10.0,
)
print(report.relative_error, report.protection_rms)
```

Both prompt lists contain unpadded token ID sequences and must be disjoint.
Protection minimizes squared additive score changes on the supplied control
activations, using all supplied protection examples and preserving the original
ridge scale. The returned RMS is over protected positions and the full output
vocabulary. The standalone PEFT adapter contains no retrieval or gate.
Protection trades off recall and interference; it is not a guarantee of
preserved knowledge. Do not merge into tied embeddings.

### SSD storage and online learning

```python
from engramer import SSDMemory, OnlineMemory

memory.save_ssd_pretrained("/path/on/ssd/static-memory")
with SSDMemory.from_pretrained(
    "/path/on/ssd/static-memory", tokenizer=tok, cache_mib=8
) as disk:
    out = model.generate(**inputs, logits_processor=[disk.logits_processor()], max_new_tokens=1)

# Create once, then reopen with OnlineMemory.from_pretrained(path).
with OnlineMemory.create(
    "/path/on/ssd/live-memory", vocab_size=len(tok), tokenizer=tok
) as live:
    live.update_texts(["The badge for office 042 is green"], tok)
    live.update_texts(["The badge for office 043 is red"], tok)
    out = model.generate(**inputs, logits_processor=[live.logits_processor()], max_new_tokens=1)
```

SQLite stores indexed binary suffix keys and sparse coefficients, with bounded
SQLite page cache and no eager loading of all rows. OS filesystem caching is
separate. The database can reside on SSD, HDD or any local filesystem supporting
SQLite locking; physical SSD performance is deployment-specific. Static
conversion starts from an in-memory adapter. Online memory additionally stores
raw transition counts, retaining even below-threshold rows. Each update counts
complete documents, refits only changed suffixes with the **uniform-reference**
objective, and commits atomically. It is equivalent to a batch fit of accumulated
documents (up to numerical precision). Updates do not cross document boundaries;
there is no deletion/forgetting or residual-LM online mode yet. Use one writer
and separate connections per reader/worker; reopen readers to refresh metadata.
OnlineMemory uses WAL on a local, writable filesystem, with a 30-second SQLite
busy timeout. Independent readers see committed rows during a writer's
transaction; shared connections still serialize access. To migrate a legacy
rollback-journal database, close all connections, take a consistent SQLite
backup, then open it with OnlineMemory. WAL is required; migration errors are
reported rather than silently falling back. To distribute a live database,
use SQLite's backup API, not a copy of the database and its changing sidecars.
For a portable offline copy, stop all writers/readers and use a clean
checkpoint/close or a consistent SQLite backup. Do not remove live WAL/SHM
files. For read-only media, convert an offline backup to DELETE journal mode
while it is still writable. WAL does not eliminate every SQLITE_BUSY condition.
Use an up-to-date SQLite (3.51.3 or later, or a patched distribution) and do
not run concurrent writers or checkpoints; see the
[SQLite WAL limitations](https://sqlite.org/wal.html) and
[backup API](https://sqlite.org/backup.html). Static export publishes a completed database with a hard link, or an atomic
no-replace rename where supported (Linux/Windows). If neither is available,
it fails without publishing a partial database; export to a local filesystem
first. Google Drive/FUSE support has not been verified. Existing databases and
stale sidecars are rejected. Use a fresh directory for a replacement snapshot.
A chunk's counts live in RAM during update, so use bounded chunks. SSDMemory supports
generation and PromptIndex routing, not direct PEFT export.

### Experimental intermediate-layer insertion

```python
from engramer import intermediate_memory

# SmolLM2 example: zero-indexed decoder layer 14.
with intermediate_memory(model, memory, model.model.layers[14], strength=0.1):
    out = model.generate(**inputs, use_cache=False, max_new_tokens=1)
```

The context manager inserts retrieval-conditioned hidden-state corrections at
the chosen decoder block, using a ridge projection through the selected frozen
output-head rows. It supports RAM or SSD memory, and removes hooks on exit.
This is an experimental proxy, **not** a learned Engram embedding layer or an
exact output-logit correction. Only unpadded token inputs, no KV cache, matching
hidden sizes, single-threaded inference; no concurrent forwards or training.
Do not combine with the logit processor unless deliberately testing both.


### ver.0.02 measured results

SmolLM2-135M, CPU, three seeds, 64 synthetic associations per seed and 2,048
WikiText test predictions. See [raw CSVs](benchmarks/results) and the
[manuscript](paper/engramer.tex).

| Method | Replay accuracy | Foil top-token change | Wiki top-token change | Wiki NLL |
| --- | ---: | ---: | ---: | ---: |
| Uniform lookup | 100% | 89.1% | 2.3% | 4.266 |
| Residual lookup | 100% | 94.3% | 1.4% | 4.198 |
| Residual LoRA, unprotected | 42.7% | 100% | 99.2% | 38.116 |
| Residual LoRA, protected | 21.4% | 100% | 32.1% | 5.094 |

Base Wiki NLL: 4.182. The mean fit time was 0.119 s for uniform lookup and
8.003 s for residual lookup (excluding backbone loading). Fixed semantic routing
achieved 75% new-template accuracy and 50% negative acceptance; the learned gate
achieved 100% and 66.7%, respectively. **Higher recall did not mean better
adversarial selectivity.**

| Storage (116,735 rows) | File size | Open time | Mean lookup |
| --- | ---: | ---: | ---: |
| RAM safetensors | 4.01 MiB | 0.351 s | 2.24 µs |
| SQLite, 4 MiB cache | 3.66 MiB | 0.007 s | 14.27 µs |

All 2,000 mixed hit/miss lookups matched. Local filesystem with OS caching;
physical SSD hardware was not verified. Eight online updates of 64 documents
took 0.074 s including creation, and matched all 64 batch-fit prompts after
reopening. Experimental last-block insertion (layer 29, strength 10, seed 11)
achieved 87.5% replay and 62.5% foil changes; midpoint insertion at layer 14
achieved 0% replay at all tested strengths.


## Quick start

Run these commands from the repository root with Python 3.10 or later. The examples download public checkpoints on first use.

```bash
python -m pip install -e '.[hf]'
python examples/generate.py
python examples/paraphrase.py
```

### Answer a reworded prompt

This example registers two canonical prompts without the answers. The text used for fitting includes the answers. Each alias is another way to ask about the same record.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from engramer import EngramAdapter, MiniLMEncoder, PromptIndex

name = "HuggingFaceTB/SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(name)
prompts = ["The badge for office 042 is", "The badge for office 043 is"]
memory = EngramAdapter.fit_texts([prompts[0] + " green", prompts[1] + " red"], tok)

encoder = MiniLMEncoder()
index = PromptIndex.fit(
    prompts,
    tok,
    encoder=encoder,
    aliases={0: ["What color is the badge for office 042?"]},
    negatives=["How much is the rent for office 042?"],
)
memory.save_pretrained("./memory")
index.save_pretrained("./memory")

model = AutoModelForCausalLM.from_pretrained(name, use_safetensors=True).eval()
inputs = tok("Office 042 has a badge colored", return_tensors="pt")
processor = index.logits_processor(memory, inputs.input_ids, tokenizer=tok)
out = model.generate(
    **inputs,
    logits_processor=[processor],
    do_sample=False,
    max_new_tokens=1,
    pad_token_id=tok.eos_token_id,
)
print(tok.decode(out[0, -1:]))  # green
```

Create a new processor for each input batch. For a chat prompt, pass `texts=[question]` to the processor so matching uses only the current question. Supply one string per batch item. The original input IDs still go to the causal model. An ambiguous or rejected query gets no correction. Combining this processor with the ordinary suffix processor can double the effect or defeat rejection.

The default [multilingual MiniLM encoder](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) requires a separate download of about 470 MB. It runs locally and accepts up to 128 encoder tokens per normalized question. You can supply a callable that maps a list of strings to a 2D NumPy embedding matrix. Use the same encoder and tokenizer when reloading. A custom encoder may expose a stable `fingerprint` string to validate its identity. Read `MiniLMEncoder.fingerprint` through an instance, not the class; the default
identifier is unchanged. Custom subclasses now derive the identifier from
their own name and revision. Rebuild indexes saved with an incorrectly
inherited identifier using the original verified encoder and source examples;
do not bypass the identity check by relabeling an index. A custom encoder can
expose its own fingerprint string (including via a subclass attribute).
Local paths with revision=None are not content hashes.

```python
memory = EngramAdapter.from_pretrained("./memory", tokenizer=tok)
index = PromptIndex.from_pretrained("./memory", tokenizer=tok, encoder=encoder)
print(index.match("Office 042 has a badge colored"))  # 0
```

The index compares normalized embeddings within buckets of identical numeric strings, preserving order and leading zeros. It accepts the best cosine similarity at or above `threshold=0.73` if it exceeds every other prompt's score by more than `margin=0.05`. Aliases for the same prompt do not compete. Negative examples can block a match. A matching number alone cannot distinguish a badge from its sleeve. Evaluate both missed matches and unintended answers on your own prompts.

### Use ordinary suffix lookup

For a UTF-8 corpus, use one document per line. Empty lines are ignored. The tokenizer must match the inference model.

```bash
printf '%s\n' 'The mascot of Blue Mountain is a penguin.' > facts.txt
python examples/train.py facts.txt ./facts-memory \
  --tokenizer HuggingFaceTB/SmolLM2-135M --min-order 2 --max-order 5 --l1 0.05
```

```python
memory = EngramAdapter.from_pretrained("./facts-memory", tokenizer=tok)
inputs = tok("The mascot of Blue Mountain is a", return_tensors="pt")
out = model.generate(
    **inputs,
    logits_processor=[memory.logits_processor(strength=1.0)],
    renormalize_logits=True,
    do_sample=False,
    max_new_tokens=3,
    pad_token_id=tok.eos_token_id,
)
print(tok.decode(out[0], skip_special_tokens=True))
```

If your application already runs a different LoRA, use its `PeftModel` as `model` above. You can also fit IDs without PyTorch using `python -m pip install -e .` and `EngramAdapter.fit([[1, 2, 3]], vocab_size=10)`. Supply unpadded sequences and keep the token mapping consistent.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `min_order` | 2 | Shortest suffix in tokens. Raise it to include the attribute as well as the identifier. |
| `max_order` | 5 | Longest stored suffix. Canonical prompts with identical final keys can collide even after successful semantic matching. |
| `min_count` | 1 | Minimum context support. Raise it to discard single observations. |
| `l1` | 0.05 | L1 penalty on the mean loss within each context. Must be strictly between 0 and 1. |
| `strength` | 1.0 | Multiplier at generation time. Zero disables updates. Try 0.1 for natural text and validate on held-out inputs. |

The correction for one observed continuation is about +13.75 logits with a 49,152-token vocabulary and the default penalty. Even a short key can strongly steer an answer. The processor reads a short suffix on the CPU at each step, which introduces synchronization on GPU workloads.

`engramer.safetensors` stores the sparse memory. Loading accepts a file, directory, or HF Hub repository ID with optional `revision` and `local_files_only`. The optional local `prompt_index.safetensors` stores original prompt IDs, numeric identifiers and vectors. Treat both files as sensitive when the training corpus is private.

### Predict the next byte

The base installation includes a NumPy predictor. It combines a quadratic logistic head over hashed byte suffixes with an Engramer memory fitted to the same documents.

```python
from engramer import BytePredictor

model = BytePredictor.fit(["The color is blue.", "The color is blue."])
probabilities = model.predict_proba(b"The color is ")
print(model.generate(b"The color is ", 5))  # b'blue.'
```

Pass separate strings or byte sequences to `fit`. Strings use UTF-8. Prefixes and continuations are raw bytes, so a cutoff can split a character. See the [comparison protocol](benchmarks/sparse_heads/README.md) for the classifier, baselines and PyTorch runs.

## Export a PEFT LoRA

```bash
python -m pip install -e '.[peft]'
python examples/export_lora.py ./facts-memory ./lora \
  --model HuggingFaceTB/SmolLM2-135M --rank 8 \
  --try-prompt 'The mascot of Blue Mountain is a'
```

Export writes `adapter_config.json` and `adapter_model.safetensors`. The destination does not need the memory or prompt index. To choose the inputs for fitting, pass a text file with one calibration prompt per line via `--prompts`, or use the Python API.

```python
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(name, use_safetensors=True)
memory = EngramAdapter.from_pretrained("./facts-memory", tokenizer=tok)
report = memory.save_lora_pretrained(
    "./lora",
    base,
    rank=8,
    calibration_ids=tok(["The mascot of Blue Mountain is a"])["input_ids"],
)
print(report.rank, report.contexts, report.relative_error)
adapted = PeftModel.from_pretrained(base, "./lora").eval()
```

You may also use `base.load_adapter("./lora")` on a fresh base model. Export requires an unadapted, decoder-only causal model with a linear output head. Use tied-embedding adapters unmerged to avoid affecting the input embedding. The default calibration sample uses up to 256 stored suffixes with seed 0. The requested rank is capped by sample count, hidden width and number of active target columns. Unmatched calibration prompts have zero targets.

The LoRA approximates the memory with reduced-rank ridge regression. It can change predictions for unrelated inputs. Neither exact suffix lookup nor semantic routing is encoded in its weights. Check the saved adapter on both target prompts and negative controls, even if calibration error is low.

## Benchmarks

The [paper](paper/README.md) by **Okamoto hiroki** and the [reproduction guide](benchmarks/README.md) include controlled experiments on SmolLM2-135M, gradient-trained LoRA baselines, and a WikiText-2 evaluation. The measurements below use different tasks.

- **Fitting speed.** The median of five CPU fits was 0.55 seconds for 122,186 synthetic tokens including tokenization. This excludes model loading, index construction, export and inference.
- **Reworded prompts.** On set B, the two-alias index raised first-token accuracy from 20.7% to 83.3%. The change rate on unrelated questions also rose from 14.6% to 29.2%. Each group had six English templates, 64 office IDs and three label assignments.
- **LoRA export.** Rank-8 calibration on all 64 original prompts yielded 52.1% replay accuracy and changed 99.4% of top predictions on an unrelated 2,048-token sample. The direct lookup and a simple modal count control both achieved 100% replay.

Run the offline tests with `python -m pip install -e '.[test]'` followed by `python -m pytest -q`. The benchmark environment pins separate dependencies and model revisions.

### Conservative online memory for broad corpora

The existing numerical fitting defaults remain compatible; storage now uses WAL.
For broad-corpus experiments, `OnlineMemory.create_guarded(...)` uses
`min_order=4, max_order=5, min_count=2`; `guarded_logits_processor()` limits
strength to 0.3 by default (and rejects greater values). These controls are not a
quality guarantee.

Do not feed unverified model output back into memory: it can make the model
repeat its earlier samples. `update_verified(sequences, verifier=...)` accepts
only documents approved by a caller-supplied independent verifier. The verifier
receives a tuple of token IDs and must return a boolean; the method returns
`(accepted, rejected)`. No independent verifier is provided by Engramer, and
lower strength alone does not prevent feedback.
`min_count` counts occurrences, not unique documents. For large streams,
`update_batched(sequences, batch_documents=256)` limits per-chunk counting
memory and commits chunks individually; earlier chunks are not rolled back
after a subsequent failure.

For chat templates, use a prompt/semantic index with
`texts=[query]` and `require_explicit_texts=True`, not a decoded entire
conversation. The suffix-only processor may miss a memory at the assistant
prefix. Prefer one local SQLite writer and independent readers; shared
connections serialize access. WAL requires local shared-memory support; Google Drive/FUSE reliability is
not established. The updated negation feature distinguishes numeric labels
such as No. 42 from negation; previously fitted semantic gates may need
recalibration on affected queries.
Avoid identity/length-only vocabulary hash caches: same-size remapping can
invalidate the memory without changing either value.
