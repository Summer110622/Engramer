# Targeted adversarial audit — Engramer 0.03

**Base revision:** d8abca278d4263a4613312208d8837a2a0e20b1f. The patch is the proposed change, not a new release.

## Environment and reproduction

Linux x86_64, Intel Xeon Platinum 8573C; Python 3.12, PyTorch 2.16.0+cpu,
Transformers 5.27.1, PEFT 0.22.0. CPU, Qwen BF16, six threads for real-model
tests and four for component/pytest tests. Public
[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
pinned revision, loaded as Qwen3_5ForConditionalGeneration with no missing,
unexpected or mismatched parameters. The parameter hash before/after the
original online-memory intervention matched exactly. No base weights are
included here. Qwen model license: Apache-2.0 (see upstream model LICENSE).
Text corpus: [TinyShakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt),
public-domain Shakespeare text, SHA256
`86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
All other prompts/registries are synthetic and contain no personal data.

To reproduce the original rows: run the scripts `audit_components.py` and
`audit_qwen.py` with the pinned original Engramer on PYTHONPATH. Run
`audit_patched.py` with this proposed branch on PYTHONPATH. Set
`ENGRAM_AUDIT_MODEL` to the downloaded local pinned Qwen snapshot directory,
and `ENGRAM_AUDIT_CORPUS` to the verified corpus file. Run from a writable
working directory so the scripts can write results. All experiments use the
local model, never remote model code.

```sh
python -m pip install -e '.[test]'
python -m pytest -q
# Use absolute paths to the selected code, model, corpus and script.
export PYTHONPATH=/path/to/engramer/src
export ENGRAM_AUDIT_MODEL=/path/to/pinned-qwen
export ENGRAM_AUDIT_CORPUS=/path/to/tinyshakespeare.txt
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 python /path/to/audit_qwen.py
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 python /path/to/audit_patched.py
```

## Findings and changes

| Report item | Result | Proposed change |
|---|---|---|
| B1 | A main-thread SSD connection fails in a worker's actual tiny-GPT2 generate; OnlineMemory lookup/update also fail across threads. Connection-per-worker succeeds, as documented. | Allow cross-thread sharing with per-instance RLock around connection access, writes and closure. Separate workers remain recommended. |
| B2 | Different encoder name/revision inherits old fingerprint; wrong synthetic encoder reload succeeds and changes a match to None. | Dynamic property; reject mismatched identities. Local CLI overrides revision as well. Does not hash local encoder files. |
| B3 | First dict token 3 has weight 4.025, strongest token 4 has 6.545. | Display strongest correction, handle an empty result. |
| B4 | Synthetic BOS tokenizer gives differing calibration/model input IDs; suffix backoff still matches. Actual Qwen tokenizer encodes identically with/without added specials in the tested prompt. | Explicitly disable special tokens in the example calibration. |
| S1 | Genuine frozen-Qwen one-token self-feedback collapses sampling diversity. A low strength alone does not solve it. | Add explicit independent-verifier update API and conservative opt-in settings; never imply automatic truth verification. |
| S2 | Broad-corpus short suffixes severely contaminate held-out token predictions. | Add opt-in guarded settings (order 4–5, count>=2, strength<=0.3); do not silently change existing defaults. |
| S3 | Actual Qwen chat suffix misses a stored raw suffix. Decoded conversation includes a foreign numeric key, rejecting the otherwise matching prompt with a synthetic encoder. | Explicit query guard option; use prompt/continuation processors, not suffix matching on chat framing. |
| S4 | At 50k random tokens: 186k contexts, 86.75 MiB Python traced peak, 12.13 seconds SQLite update. Smaller sizes in raw results. Tracing overhead is included in in-memory fit timing. | Add document-batched updates; partial commit semantics documented. Not a Google Drive or million-token test. |
| S5 | Google Drive FUSE untested. | Document local filesystem recommendation. |
| S6 | Qwen vocabulary hash median 0.722 s (8 calls, 248,077 tokens). Identity/length caching can miss same-length ID remapping; no unsafe caching. | Retain correct hashing; document cache hazard. |
| S7 | Actual Qwen composite config lacks top-level use_cache; explicit False still crashes before forward. | Read explicit kwarg before config fallback; actual hook recovered, finite output, zero-strength and post-context equality verified. |
| S8 | No. 42 and No: 42 incorrectly set negation feature. | Distinguish punctuated numeric abbreviations; true negation remains. Unpunctuated No 42 remains conservative/ambiguous; no claim about all gates. |

Original suite: **111 passed, 2 failed** (Transformer 5.27.1 validates
GPT2Config initializer_range as float; test supplied int 0).
Test-only 0.0 adjustment makes original semantic suite pass (15/15).
Proposed patch: **127 passed** (113 original + 14 new). No test removed.

## Real-model results

### Repeated one-token self-feedback (S1)

12 fixed prompts × three seeds (101, 203, 307); 10 draws per prompt, paired
seed per round across arms. Actual frozen Qwen next-token logits are cached
because the input is unchanged; each draw is sampled from the adjusted
distribution. Only the sampled next token is written back, not a full
completion. This is a deliberately adversarial feedback loop, not an SFT task.

| Setting | Final entropy (nats) | First sampled token repeated in final round | Mean distinct sampled tokens / 10 |
|---|---:|---:|---:|
| No memory feedback | 3.7566 | 3/36 | 7.06 |
| Default feedback strength 1.0 | 0.0107 | 36/36 | 1.00 |
| Weak feedback strength 0.3 | 0.9838 | 14/36 | 2.69 |

The default loop locks all 36 prompt/seed rows onto their first sampled token.
This does not establish collapse of every sequence-level deployment.

### Held-out interference (S2)

20,000 training tokens from the start of TinyShakespeare; held-out sections
exclude this prefix. Eight independent-context windows of 128 next-token
positions, first four excluded, **992** evaluated positions per panel.
The first panel comes from the last 1,025 tokens of the corpus; the separate
fresh panel uses [200000:201025]. Same frozen model, inputs and scoring in
each arm. The default and guarded arms intentionally use different order,
count and strength settings, not a claim of equal-capacity optimization.
No tuning on the fresh panel. Pretraining overlap is unknown.

| Panel | Base NLL | Default NLL | Guarded NLL | Default → guarded top-1 changes vs base |
|---|---:|---:|---:|---:|
| Original held-out suffix | 3.805815 | 6.189316 | 3.808622 | 273/992 → 2/992 |
| Fresh held-out segment | 3.926498 | 6.094876 | 3.935336 | 242/992 → 11/992 |

Guarded settings reduce interference, but do not outperform base NLL. On the
fresh panel, default memory fires on 326/992 positions, guarded on 16/992.
That reduced coverage is the intended trade-off. The original audit also
measures order 4 without other guards (NLL 3.929795; 19 flips).

A small separate exact-replay control (12 synthetic registered badge colors,
two registrations each, no paraphrases) scored base 0/12, default 12/12,
guarded 12/12 first-token correctness. Mean target probabilities 0.027,
0.99999, 0.701 respectively. The example independent verifier accepted 24
registered documents and rejected 12 contradictory documents using a known
registry, not test-answer lookup at inference. This demonstrates the API
contract, not an autonomous fact checker or generalization.

Raw per-position and per-seed results are in the accompanying JSON. The
original source remains untouched in its pinned commit. No secrets, private
weights or private inputs included. No changes to the underlying sparse solver.
