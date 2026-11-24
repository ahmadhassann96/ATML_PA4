# CS-6304 PA4: Efficient LLMs

## Task 1: Model compression (pruning and quantization) of `Qwen/Qwen2.5-1.5B`

### Layout

| file | purpose |
|---|---|
| `task1/common.py` | config, seeding, model loading, eligible-weight inventory, environment record, **sequential calibration runner** |
| `task1/data.py` | readers for the course `atml-pa4-datasets` locked files; HellaSwag formatting (lm-eval-harness v1.0) |
| `task1/evaluate.py` | windowed perplexity (per-window NLL saved), zero-shot HellaSwag (acc, char-length acc_norm), dev PPL, continuations |
| `task1/prune.py` | per-row masks, magnitude / Wanda / 2:4 scoring, sparse-format storage, OWL and error-equalization allocation, exact budget matching |
| `task1/quant.py` | group-wise asymmetric quantizer, bit-packing, packed-byte accounting, AWQ-style scale search and exact folding |
| `task1/sensitivity.py` | one dense sensitivity pass: Wanda error curves, AWQ/RTN error per bit width, OWL outlier ratios, RQ1 diagnostics |
| `task1/allocate.py` | the fixed P3 / Q3 candidate allocation rules |
| `task1/resources.py` | model storage totals, prefill/decode latency, peak allocated memory |
| `task1/run.py` | experiment driver (all conditions) |
| `task1/analysis.py` | summary tables, paired bootstrap CIs, figures, qualitative cases |
| `task1/tests/` | unit tests on a tiny random Qwen2 model |

### Reproduction

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # CUDA build for your GPU
pip install -r requirements.txt
python -m pytest task1/tests -q                       # sanity tests (CPU, no download)

# course data (fixed row selections; pins HF source revisions in data/local_source_revisions.json)
git clone https://github.com/AbDu11aHHH/atml-pa4-datasets.git   # commit 6a0a9ec used here
cd atml-pa4-datasets && python scripts/setup_data.py --public && python scripts/check_setup.py && cd ..
python -m task1.data                                  # checks the Task 1 files load (counts, 50,000 tokens)

python -m task1.run --steps baseline P1 P2 P2_24      # uniform pruning
python -m task1.run --steps probe select_p3 P3        # sensitivity, dev-set selection, non-uniform pruning
python -m task1.run --steps Q1 Q2 select_q3 Q3        # quantization
python -m task1.analysis                              # tables, bootstrap CIs, figures
```

By default the checkpoint is pinned to the `model_base` commit in `atml-pa4-datasets/data/local_source_revisions.json`
(override with `--revision`). The checkpoint commit is recorded in `results/task1/environment.json`. The selected
calibration/development/HellaSwag row IDs and the pinned source revisions are in `results/task1/data_provenance.json`. Finished conditions are skipped on re-run; add `--force` to recompute.

### Conditions

| name | description | HellaSwag |
|---|---|---|
| `baseline` | unchanged FP16 | 2000 |
| `P1_s{25,50,75}` | per-row magnitude pruning | 2000 at 50%, else first 512 |
| `P2_s{25,50,75}` | per-row Wanda pruning | 2000 at 50%, else first 512 |
| `P2_24` | Wanda 2:4 (structured diagnostic, 50%) | 512 |
| `P3_s{50,75}` | non-uniform Wanda, allocation selected on the dev manifest | 2000 at 50%, else 512 |
| `Q1_b{8,4,3}` | group-wise asymmetric RTN, g=128 | 2000 for INT4/INT3, else 512 |
| `Q2_b{8,4,3}` | AWQ-style scaling + the same quantizer | 2000 for INT4/INT3, else 512 |
| `Q3_int{4,3}budget` | mixed precision {2,3,4,8} at ≤ uniform INT4 / INT3 packed bytes | 2000 |

### Method conventions

* **Calibration statistics.** Blocks are processed one at a time on the 128×512 calibration tokens. For each distinct
  projection input the runner accumulates the Gram matrix `G = XᵀX` (fp32) and the mean |x| per channel. This gives
  exact Wanda norms (`sqrt(diag G)`), the AWQ statistics, and the exact calibration output error of any weight change
  `tr(ΔW G ΔWᵀ)`, without storing activations. Pruning propagates the pruned block's outputs to the next block (as
  the reference Wanda code does). AWQ propagates FP outputs (as the reference AWQ code does); RTN (Q1) does the same,
  so Q1/Q2/Q3 calibration errors are measured on identical inputs (RTN weights do not depend on them).
* **Masks.** A matrix that loses `n` weights loses `⌊n/d_out⌋` per row, plus one more in the first `n mod d_out`
  rows, always the lowest-scoring weights of the row. Uniform targets give exactly `s·d_in` zeros per row.
* **Quantizer (Q1/Q2/Q3).** Groups of 128 input columns. `scale = max(wmax−wmin,1e-5)/(2^b−1)`, rounded to FP16.
  `z = clamp(−round(wmin/scale), 0, 2^b−1)`. Round half to even, no clipping search. Packed bytes per matrix are
  `ceil(d_out·d_in·b/8)` (codes) + `2·groups` (FP16 scales) + `ceil(groups·b/8)` (zero-points packed at b bits),
  with little-endian bit packing and byte padding per array. The packing is implemented and unit-tested against
  this formula.
* **AWQ-style scaling.** Reproduced from AWQ: activation-statistic scales `s = mean|x|^α` normalised by
  `sqrt(max·min)`, a grid search over α ∈ {0, 0.05, …, 1} (21 points, where α=0 is RTN), the same four scaling
  groups (qkv, o, gate/up, down), and folding the inverse scales into the preceding RMSNorm, v_proj or up_proj. With
  GQA, the o_proj scale is tied across the query heads that share a KV head, so it folds exactly into v_proj. As a
  result, no FP16 compensation scales are stored.
  Not reproduced: weight-clipping search (it would change the shared quantizer), the block-output (module2inspect)
  loss, which is replaced by the summed output error of the scaled projections, and the fused W4A16 inference kernels.
  Every compressed model runs as dense FP16.
* **Storage and timing.** Storage figures are calculated serialized sizes, not GPU allocations. The sparse format is
  a 1-bit mask plus FP16 nonzeros. Latency (5 warmed reps, CUDA-synchronised) and peak allocated memory are measured
  on the dense FP16 execution of each condition.

### Attribution

The Wanda score and per-output pruning follow Sun et al. (2024). AWQ scale search and folding follow Lin et al. (2024)
and `mit-han-lab/llm-awq`. The OWL allocation follows Yin et al. (2024). HellaSwag preprocessing and
context/continuation encoding follow EleutherAI `lm-evaluation-harness`. These are re-implementations; no code was
copied verbatim. Code was written with LLM assistance (Claude) and reviewed by the author.

## Task 2: Attention and context memory

### Layout

| file | purpose |
|---|---|
| `task2/attention.py` | dense / tiled online-softmax (autograd and recomputation-backward) / SDPA attention, backend detection, window / dilated / top-k / ELU+1 linear attention (parallel, chunked, recurrent) |
| `task2/part_a.py` | A1–A3: errors vs the dense FP32 reference, causality, all-masked rows, extreme scores, tile sweep, SDPA backends, latency and memory |
| `task2/models.py` | 2-block pre-norm MQAR Transformer with pluggable attention; theoretical pair counts, state bytes, receptive fields |
| `task2/mqar.py` | course MQAR generator wrapper (training streams, invariant checks), frozen dev/test readers, distance bins |
| `task2/part_b.py` | B1–B3 training/evaluation driver, test-time mask controls, forward-only inference sweep |
| `task2/kvcache.py` | group-64 INT quantiser, bit packing, byte formulas, eviction / quantized / hybrid cache policies, question-aware scores |
| `task2/part_c.py` | C1 validation, C2–C5 evaluation over the 180 prompts, packed encode/decode benchmark |
| `task2/analysis.py` | tables, paired bootstrap CIs, figures (`results/task2/analysis/`) |
| `task2/tests/` | unit tests (CPU; tiny random Qwen2 for cache editing) |

### Reproduction

```bash
python -m pytest task2/tests -q
python -m task2.part_a                                   # Part A (all of A1-A3)
python -m task2.part_b --steps verify train sweep resources   # 14 runs x 3 seeds (6304-6306)
python -m task2.part_c --steps validate evaluate bench   # Qwen2.5-1.5B-Instruct, pinned to model_target revision
python -m task2.analysis
```

Part B runs and Part C prompts are resumable (finished runs / prompts are skipped; `--force` recomputes).
`--runs`, `--seeds`, `--limit` restrict the work for smoke tests.

### Method conventions

* **Part A.** q, k, v ~ N(0,1) (seed 6304+L), B=2, H=4, d=64, TF32 off. The tiled forward keeps (m, ℓ, acc) in FP32
  and skips tiles above the diagonal. `tiled_autograd` is differentiated by autograd through the Python loop and
  therefore stores every tile's intermediates. `tiled_recompute` saves only (Q, K, V, O, logsumexp) and recomputes
  tile scores in backward (FlashAttention-2 algorithm in Python). Neither is a fused kernel. A query row with no
  admissible key returns 0. The SDPA backend that actually ran is read from the profiler's aten op names.
* **Part B.** AdamW (8e-4, wd 0.01 on weight matrices only), batch 32, 4,500 updates, 200 warmup, linear decay to
  15%, clip 1.0, FP32. Loss is cross-entropy over the 64 value classes at the query positions only. Seed s trains on
  generator indices [(s−6304)·144000, …), identical across architectures. Window and dilated masks are explicit
  boolean masks during training (a correctness implementation). The sweep also times O(T·64) gather versions.
  The linear model trains with the parallel masked form, which is numerically identical to the recurrence (tested).
  **B3 intervention:** a per-head sigmoid gate mixing exact W=16 local softmax with ELU+1 linear attention
  (+0.24% parameters). It stores its 16-position K/V buffer and (S, z) state in FP16 (evaluated with that rounding),
  which gives 16,640 B/layer against the FP32 linear comparator's 16,896 B/layer. The prediction is saved in each
  run's `config.json` before evaluation. The final checkpoint is reported; there is no dev-based selection.
* **Part C.** One chat-template encoding per prompt. The context is every token before the token containing
  `QUESTION_BEGIN`; the suffix (question + template tail, 33–34 tokens) is shared by all policies. Measured lengths
  are ≈2.64–2.68k and ≈5.23–5.28k tokens for the nominal 2,048/4,096 sets. Budget = actual packed bytes of uniform
  INT4 cktv (group 64, FP16 scale + FP16 offset, FP16 trailing L mod 64). Eviction keeps the largest number of FP16
  positions that fits. Sink+recent is shared over layers/heads (2 int32 range bounds). Question-aware selection is
  per layer, shared over KV heads, with int16 indices counted. Scores are the FP32 softmax attention of the suffix's
  rotary-positioned queries (captured from the SDPA model's q_proj) on the cached keys, summed over heads and queries,
  then average-pooled with width 7. The hybrid keeps sinks + recent + top-ranked positions in FP16 and stores the rest
  as complete 64-token INT2 cktv groups, scattered back in place. Its FP16 count is the largest L−64m that fits,
  counting indices and metadata. Retained tokens keep their absolute rotary positions; new tokens use
  `position_ids` = absolute position and `cache_position` = physical cache length. Quantized caches quantize newly
  completed 64-token blocks during decoding. Quantized entries are dequantized to FP16 before SDPA, so packed bytes
  and allocated GPU memory are reported separately.

### Attribution (Task 2)

The online softmax and recomputation backward follow Dao et al. (2022) / FlashAttention-2. Sliding-window and
dilated patterns follow Longformer (Beltagy et al., 2020). ELU+1 linear attention follows Katharopoulos et al. (2020).
The MQAR task follows Zoology (Arora et al., 2024) via the course generator. The gated local+linear intervention is
inspired by Based (Arora et al., 2024). Question-aware eviction is a simplified, fixed SnapKV-inspired policy
(Li et al., 2024), not a reproduction of its head-specific algorithm. The cktv layout follows KIVI (Liu et al., 2024).
These are re-implementations; no code was copied verbatim. Code was written with LLM assistance (Claude) and
reviewed by the author.

## Task 3: Draft-model distillation for speculative decoding

### Layout

| file | purpose |
|---|---|
| `task3/common.py` | paths, pinned `model_target` / `model_draft` revisions, FP16+SDPA loading, the single chat format, fixed EOS set |
| `task3/data.py` | 800-prompt training pool, 120 held-out prompts, seeded round-robin prompt schedule, answer extraction, prefix-bank IO (course position sampler) |
| `task3/specdec.py` | exact speculative sampling (draft proposals, one target verification, accept/reject, positive residual, bonus token, cache rollback/advance), matching target-only sampler, phase timers, Markov toy + χ² test |
| `task3/lora.py` | LoRA r=8, α=16, dropout 0 on q/k/v/o (FP32 adapters on a frozen FP16 base), seeded init, merge to FP16 |
| `task3/distill.py` | off-policy (frozen teacher collection) and on-policy (current-student rollouts) forward-KL training, merging, merged-vs-unmerged check |
| `task3/banks.py` | exact-speculative and own-student prefix banks; fKL / rKL / TV / expected acceptance / greedy agreement on shared prefixes |
| `task3/bench.py` | toy χ² check, real-model validation, isolated costs (c, v), speculative benchmarks, unmerged-adapter timing, standalone quality |
| `task3/analysis.py` | tables, paired bootstrap CIs, cost model Ŝ and break-even α, deployment break-even, figures (`results/task3/analysis/`) |
| `task3/tests/` | unit tests (CPU, tiny random Qwen2 target/draft) |

### Reproduction

```bash
python -m pytest task3/tests -q
python -m task3.bench --steps toy validate costs        # sampler χ² check, cache/template checks, c and v
python -m task3.distill --steps train merge             # off/on-policy x seeds 6304, 6305 (+ merged FP16 drafts)
python -m task3.banks --steps generate score            # spec + own-student banks, common-prefix alignment
python -m task3.bench --steps bench fixed64 unmerged    # speculative execution (resumable)
python -m task3.bench --steps quality                   # standalone answer quality (512 math / 32 short)
python -m task3.analysis
```

`--limit N`, `--drafts ...` (bench) and `--quota-scale 0.01` (distill) are for smoke tests only.

**Kaggle.** [`kaggle/task3_kaggle.ipynb`](kaggle/task3_kaggle.ipynb) runs all of the GPU steps above on a Kaggle T4
(Internet on): it clones this repo and the course data repo, pins the same HF revisions, rebuilds and checksum-verifies
the GSM8K selections, and runs each stage only if it is not finished. It stops starting work before Kaggle's 12-hour
limit; to continue, add the previous version's output as an input and run it again. Download `task3_results.zip`
at the end and unzip it into `results/task3/`. Run every Task 3 session on the same GPU type.
Merged drafts (~1 GB each) are written to `results/task3/checkpoints/merged/` (git-ignored); adapters (~4 MB) are kept.

### Method conventions

* **Format.** Every model sees `apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)`
  (default Qwen2.5 system prompt, non-thinking), the same as the course bank script. EOS = {`<|im_end|>`, `<|endoftext|>`}.
  T = 1, top-p = 1, no top-k. Probabilities are softmaxed in FP32.
* **Sampler.** Caches hold the sequence minus its last token, so a round feeds the target `[last, x1..xγ]` once and
  gets γ+1 distributions. A proposal is accepted iff `u·q(x) < p(x)`; the first rejection samples `[p−q]+`
  (normalised), and full acceptance samples a bonus from the last distribution. The target cache is cropped to the
  accepted prefix, and the draft cache to the longest valid prefix (after a fully accepted round the draft gets
  `[xγ, y]` in its next forward, with no extra pass). `γ_eff = min(γ, remaining−1)` prevents overshooting the cap.
  Generation stops at the first emitted EOS. Target-only uses the same prefill convention, so target passes per token
  are directly comparable. Tests compare the target distribution used for every emitted token against a fresh
  full forward pass.
* **Distillation.** Per-category round-robin over a permutation seeded by the training seed, with the
  lowest-consumed-quota category first; identical for both methods. Off-policy: the teacher collection is
  generated before training by walking that schedule (one sample per prompt reached, re-used cyclically).
  On-policy: a fresh rollout of the current adapter for each presentation. 30k math + 10k short teacher-scored
  tokens; an update every 256 tokens (157 updates, the last one 64 tokens). A response that crosses an update
  boundary is split there and the remainder is re-scored by the student after the step. KL is normalised by
  the tokens in each update. AdamW 3e-4 (constant), wd 0.01, FP16 autocast + GradScaler, unscale → clip 1.0.
* **Prefix banks.** `setup_data.py --prefix-banks` calls `generate(generator=...)`, which transformers 4.57.1
  rejects. When the course file is missing, `task3.banks` regenerates `teacher`/`original_draft` with the same
  seeds, caps, position sampler and schema, using `specdec.target_generate`. Alignment uses unmerged adapters
  on one shared FP16 backbone. The merged-vs-unmerged logit error is in `checkpoints/merged/<run>/merge.json`.
* **Timing.** Phases (prefill, draft proposals, target verification, accept/residual, cache rollback) are
  CUDA-synchronised. Host overhead = total − phases. Every speculative run has an adjacent target-only run of
  the same prompt and seed, and the order alternates. `c` and `v` come from both isolated decode-step timings
  (`costs.json`) and in-run timings; `v` is the cost of the γ+1-token verification pass.

### Attribution (Task 3)

Exact speculative sampling follows Leviathan et al. (2023). On-policy distillation and the off/on-policy prefix
distinction follow Agarwal et al. (2024) and DistillSpec (Zhou et al., 2024). The LoRA parameterisation and
initialisation follow Hu et al. (2022). These are re-implementations; no PEFT or reference code was used. Code was
written with LLM assistance (Claude) and reviewed by the author.
