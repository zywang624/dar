# DAR-opt on an MLA-based LLaMA-3-8B (Table 6)

DAR-opt applied to a pretrained model: LLaMA-3-8B converted to MLA by
[TransMLA](https://github.com/MuLabPKU/TransMLA)
([`fxmeng/TransMLA-llama3-8b-32k`](https://huggingface.co/fxmeng/TransMLA-llama3-8b-32k):
content latent `d_c = 512`, decoupled RoPE key `d_r = 64`). Each variant adds a
lower-rank *distant* content latent and is distilled toward the converted model.

| Row | Local latent | Distant latent | Window | Avg. cache @ 8K |
|---|---|---|---|---|
| MLA-512 | 512 | – | – | 576 |
| MLA-272 | – | 272 | 0 | 336 |
| MLA-256 | – | 256 | 0 | 320 |
| DAR-opt | 512 | 256 | 256 | 336 |

Average cache per token at length `T`: `d_c^D + d_r + d_c^L · w / T`
(for DAR-opt `256 + 64 + 512 · 256 / 8192 = 336`).

## Method

- **Student** (`init_student.py`): the converted model plus, in every layer, a
  distant latent `c^D = h W^DD` of rank `r` with its own up-projection to
  no-RoPE keys and values. Keys with `i - j < w` use the original latent, the
  rest use `c^D`; queries and the RoPE key are shared, and one softmax spans
  both. `w = 0` sends every key through `c^D`, i.e. plain MLA of rank `r`
  (the MLA baseline rows), so all rows share one code path.
  The distant latent is initialized by standard MLA rank truncation: the first
  `r` latent rows of `kv_a_proj_with_mqa`, and the first `r` columns of
  `kv_b_proj` scaled by `sqrt(512 / r)`.
- **Distillation** (`train_distill.sh`, ms-swift): teacher = the same weights
  with the distant path switched off (exactly the converted model); loss =
  mean squared error between teacher and student last hidden states on
  assistant tokens (as in DuoAttention, Eq. 1). Only the distant-latent
  projections (`*_lt*`) are trained; everything else, including the RoPE key,
  stays frozen. Open-PerfectBlend, one epoch, packed 8K sequences, global batch
  256, AdamW (lr 1e-4, betas 0.9/0.95, linear decay, 3% warm-up), grad clip 1.0.
  For MLA-512 this objective is identically zero, so that row is the
  converted model itself.
- **Export** (`export.py`): DAR-opt keeps its two latents; an MLA baseline (window 0) is
  rewritten as plain rank-`r` MLA (`kv_a = [c^D rows; RoPE rows]`,
  `kv_b = kv_b_lt`), which is exactly equivalent.
- **Evaluation** (`eval/`): lm_eval, bf16, max length 8192. MMLU and GSM8K
  5-shot with the chat template (multi-turn few-shot); RULER at 8K over 12
  subtasks (all `niah_*`, `vt`, `cwe`, `fwe`, `qa_squad`; HotpotQA left out).

## Layout

```
llama3_mla/
  modeling/            configuration_llamamla.py, mla.py (attention), modeling_llamamla.py
  init_student.py      converted model -> student (rank r, window w)
  prepare_data.sh      tokenize + cache Open-PerfectBlend once (shared by all students)
  train_distill.sh     ms-swift hidden-state distillation (identical for every row)
  export.py            training checkpoint (or the base model) -> inference folder
  eval/                run_eval.sh, summarize.py, lm_eval_ruler_entry.py
  run_table6.sh        all of the above for every row
  tests/test_modeling.py
```

## Setup

```bash
conda create -n llama3_mla python=3.10 -y && conda activate llama3_mla
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install -r requirements.txt
python -m pytest tests -q          # modeling checks (FlashAttention ones need a GPU)
```

transformers 5.x is required (the modeling uses its cache and rotary APIs).

## Reproduce Table 6

One 8-GPU node, everything in one command (each stage is skipped if its output exists):

```bash
bash run_table6.sh /path/to/work              # all rows
bash run_table6.sh /path/to/work dar_w256_r256 # one row
```

Or step by step, e.g. for DAR-opt:

```bash
W=/path/to/work
python init_student.py --out $W/dar_w256_r256/student --rank 256 --window 256
bash prepare_data.sh $W/dar_w256_r256/student $W/data/perfectblend-8192        # once, CPU
bash train_distill.sh $W/dar_w256_r256/student $W/data/perfectblend-8192/train $W/dar_w256_r256/train
python export.py --ckpt $W/dar_w256_r256/train/checkpoint-<last> --out $W/dar_w256_r256/hf
bash eval/run_eval.sh $W/dar_w256_r256/hf $W/dar_w256_r256/eval
python eval/summarize.py DAR-opt=$W/dar_w256_r256/eval
```

MLA rows: `--rank 256 --window 0` or `--rank 272 --window 0`. MLA-512:
`python export.py --ckpt fxmeng/TransMLA-llama3-8b-32k --out $W/mla512/hf`, then evaluate.

Hardware notes. Each training step runs two forward passes (teacher without
gradients, then student). With 80 GB GPUs use the defaults (8 GPUs x batch 2 x
accumulation 16 = 256). On smaller GPUs lower `BATCH_SIZE`; the accumulation
is recomputed so the global batch stays 256. `NPROC` sets the number of GPUs.
RULER at 8K needs FlashAttention (the eager DAR path builds two full
`[heads, 8K, 8K]` score matrices).

## Notes

- The KV cache used here stores both latents' decompressed keys and values; it
  is meant for correct evaluation, not for measuring memory. The cache sizes in
  the table are those of an implementation that caches latents (and drops a
  token's local latent once it leaves the window).
- `modeling/` is a cleaned-up version of the code the paper's Table 6 numbers
  were produced with (same parameter names, so those checkpoints load as is);
  in eager mode it gives bit-identical outputs. Changes: one class for training
  and cached inference, the distillation wrapper in the same file, and support
  for `window = 0` (previously coerced to 256, and not handled by the
  FlashAttention path).
