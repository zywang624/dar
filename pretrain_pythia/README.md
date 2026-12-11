# Pretraining Pythia with DAR and DAR-opt

This directory reproduces the from-scratch pretraining experiments of the paper:
Tables 1, 2, 4 and 5, and Figures 3 and 5. Models are trained with
[GPT-NeoX v1.0](https://github.com/EleutherAI/gpt-neox/tree/v1.0) (the version
used to train Pythia), converted to Hugging Face format, and evaluated with
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

```
pretrain_pythia/
├── gpt-neox/        # submodule: official EleutherAI/gpt-neox at v1.0
├── patches/         # our changes to GPT-NeoX (applied by setup_neox.sh)
├── setup_neox.sh    # apply patches/ to gpt-neox/
├── train.sh         # train one experiment in Docker
├── configs/         # Pythia base configs + one file per experiment
├── convert/         # NeoX checkpoint -> Hugging Face (+ HF modeling code)
├── eval/            # perplexity on FineWeb-Edu, C4 and WikiText-103
└── benchmark/       # KV-cache size and decoding latency (Figure 3)
```

## 1. Setup

```bash
git clone --recursive https://github.com/zywang624/DAR.git
cd DAR/pretrain_pythia
bash setup_neox.sh                    # apply patches/ to gpt-neox/ (idempotent)
docker build -t dar-neox gpt-neox     # GPT-NeoX v1.0 training image
```

The patches add two attention modules to GPT-NeoX and touch nothing else:

| Patch | Change |
|---|---|
| `0001` | requirements: add `best_download` (missing in v1.0) and pin `fastrlock` (newer versions no longer build on the image's Python 3.8) |
| `0002` | `megatron/model/dar.py`: DAR attention |
| `0003` | `megatron/model/dar_opt.py`: DAR-opt (MLA-style latent) attention |
| `0004` | new arguments (`dar_*`) and attention dispatch on `dar_type` |

Conversion and evaluation run outside Docker:

```bash
pip install -r convert/requirements.txt -r eval/requirements.txt
```

## 2. Data

All models are trained on the first 10B tokens of the deduplicated Pile, in
Pythia's original order, using Pythia's pre-tokenized data (as in the
[Pythia README](https://github.com/EleutherAI/pythia#reproducing-training)):

```bash
mkdir -p data && cd data
git lfs clone https://huggingface.co/datasets/EleutherAI/pythia_deduped_pile_idxmaps
git clone https://github.com/EleutherAI/pythia.git pythia-repo
python pythia-repo/utils/unshard_memmap.py \
    --input_file ./pythia_deduped_pile_idxmaps/pile_0.87_deduped_text_document-00000-of-00082.bin \
    --num_shards 83 --output_dir ./pythia_pile_idxmaps/
cp pythia_deduped_pile_idxmaps/pile_0.87_deduped_text_document.idx pythia_pile_idxmaps/
cp pythia-repo/utils/20B_tokenizer.json pythia_pile_idxmaps/
cd ..
```

This gives `data/pythia_pile_idxmaps/` with `pile_0.87_deduped_text_document.{bin,idx}`
and `20B_tokenizer.json`, which is where `configs/local_setup.yml` looks.
`data/` can be a symlink to another disk.

## 3. Training

```bash
bash train.sh 70M dar_d128_w128
```

Every run combines `configs/<size>/pythia-<size>.yml` (the official Pythia
deduped recipe; our changes are marked `DAR:`), one experiment file and
`configs/local_setup.yml`. All scales train for 19,073 steps with a global batch
of 256 sequences of 2,048 tokens (10B tokens). The paper uses 8 A100 GPUs (40 GB);
the micro batch times the number of GPUs must divide 256. Checkpoints are saved
to `checkpoints/pythia-<size>/<experiment>/`, and re-running the command resumes.

| Paper | Configs |
|---|---|
| Table 1 (Pythia-70M, DAR vs. Uniform) | `70M/`: `vanilla`, `dar_d{256,128,64}_w128`, `uniform_d{256,128,64}` |
| Table 1, three seeds (d_down = 128) | the d_down = 128 runs above (seed 1234) and their `_seed1235` / `_seed1236` variants |
| Table 2 (scaling) | `{70M,160M,410M}/`: `vanilla`, `dar_d*_w128`, `uniform_d*` (d_down = d / 4) |
| Table 4 (DAR-opt, Pythia-70M) | `70M/`: `dar_opt_480_120`, `uniform_mla_480`, `uniform_mla_150_seed1235`, `uniform_mla_120` |
| Table 5 (window size, Pythia-160M) | `160M/`: `dar_d192_w{2,4,8,32,128,512}`, `uniform_d192` (w = 0), `vanilla` |

Uniform reduction is DAR with `dar_window_size: 0`, and the MLA baselines
(`uniform_mla_*`) are DAR-opt with a single latent for all tokens.

## 4. Conversion to Hugging Face

```bash
python convert/convert_neox_to_hf.py \
    --input_dir checkpoints/pythia-70m/dar_d128_w128/global_step19073 \
    --output_dir hf_models/pythia-70m-dar_d128_w128 \
    --tokenizer_file data/pythia_pile_idxmaps/20B_tokenizer.json
```

The model type is read from the checkpoint's saved configs. DAR and DAR-opt
models ship their modeling file and load with
`AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)`; Vanilla
models are plain `GPTNeoXForCausalLM`. The script reloads the saved model and
checks its logits.

### Released models

All 28 pretrained models of Tables 1, 2, 4 and 5 are on the Hugging Face Hub as
`mississippiu/DAR-pythia-<size>-<experiment>`, named after their configs, e.g.
[`mississippiu/DAR-pythia-70m-dar_d128_w128`](https://huggingface.co/mississippiu/DAR-pythia-70m-dar_d128_w128)
or [`mississippiu/DAR-pythia-70m-dar_opt_480_120`](https://huggingface.co/mississippiu/DAR-pythia-70m-dar_opt_480_120).
To evaluate or benchmark them without training, download them into `hf_models/`:

```bash
huggingface-cli download mississippiu/DAR-pythia-70m-dar_d128_w128 --local-dir hf_models/pythia-70m-dar_d128_w128
```

## 5. Perplexity evaluation

The FineWeb-Edu evaluation documents are on the Hugging Face Hub at
[mississippiu/DAR-fineweb-edu-eval](https://huggingface.co/datasets/mississippiu/DAR-fineweb-edu-eval); C4 and
WikiText-103 are downloaded by lm-evaluation-harness.

```bash
huggingface-cli download mississippiu/DAR-fineweb-edu-eval fineweb_edu_valid.jsonl --repo-type dataset \
    --local-dir eval/tasks/fineweb_edu_valid
bash eval/eval_ppl.sh hf_models/pythia-70m-vanilla
bash eval/eval_ppl.sh hf_models/pythia-70m-dar_d128_w128
python eval/summarize.py eval/results/pythia-70m-vanilla eval/results/pythia-70m-dar_d128_w128
```

`summarize.py` prints word perplexity per dataset and Rel.(%), the per-dataset
perplexity ratio to the first (baseline) directory averaged over the three
datasets. Documents longer than 2,048 tokens are scored with rolling windows.

**Figure 5** uses the intermediate checkpoints of the Table 1 runs. Convert and
evaluate steps 512, 1000, 2000, 4000, 8000, 10000 and 14000 of `vanilla`,
`dar_d{256,128,64}_w128` and `uniform_d{256,128,64}` into
`hf_models/pythia-70m-<experiment>-step<N>` (results then land in
`eval/results/pythia-70m-<experiment>-step<N>`), evaluate the final checkpoints
as above, and run

```bash
cd eval && python plot_trajectory.py --out fig5.pdf
```

## 6. KV cache and decoding speed (Figure 3)

`benchmark/` decodes the converted Table 4 models with explicit caches: MLA
caches one latent per token; DAR-opt caches the distant latent for every token
and the local latent only for the last w tokens. Attention runs in Triton
kernels with weight absorption. Two kernel versions are included:

| `--kernel` | File | |
|---|---|---|
| `triton-paper` | `decode_kernels_paper.py` | the kernel used for the paper's Figure 3. A latent row is padded to the next power of two (e.g. DAR-opt's 120 + 32 = 152 columns are processed as 256). |
| `triton` (default) | `decode_kernels.py` | optimized: rows are split into up to three power-of-two segments instead of padded, which makes DAR-opt faster (about 2.1x over MLA-480 at 128K instead of 1.9x). |

```bash
cd benchmark
python bench_decode.py check ../hf_models/pythia-70m-dar_opt_480_120 --kernel triton   # cached decoding == full forward
H=../hf_models
python bench_decode.py speed $H/pythia-70m-{vanilla,uniform_mla_480,uniform_mla_150_seed1235,uniform_mla_120,dar_opt_480_120} \
    --kernel triton-paper --tune --batch 8 32 --context 2048 4096 8192 16384 32768 65536 131072 \
    --out results/speed_70m.json
python plot_cache_bars.py --models MLA-480 DAR-opt --out fig3a.pdf
python plot_latency_bars.py results/speed_70m.json --batch 32 --models MLA-480 DAR-opt --out fig3b.pdf
```

Latency is the median per-token decoding time of the whole model, with the
cache filled up to the context length (values do not affect speed) and one step
replayed as a CUDA graph. The paper's numbers were measured on one A100 (40 GB)
with `--kernel triton-paper`; use `--kernel triton` for the optimized kernel.
