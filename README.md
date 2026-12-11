# Dual Dimensionality for Local and Global Attention

[[Paper]](https://arxiv.org/abs/2606.18587) [[Project page]](https://zywang624.github.io/dar)

Code for **DAR** (Distance-Adaptive Representation): attention in which tokens
inside a local window of size w keep their full key/value dimensionality d,
while tokens beyond the window are represented with a lower dimensionality
d_down. **DAR-opt** applies the same idea to MLA-style latent attention: a
high-dimensional latent for the most recent w tokens and a low-dimensional latent
for distant ones, so that only the distant latent has to be cached for the whole
context.

## Repository

| Directory | Paper | Contents |
|---|---|---|
| [`analysis/`](analysis) | Figure 1, Appendix C | effective dimensionality of attention across token distance in pretrained Pythia models |
| [`pretrain_pythia/`](pretrain_pythia) | Tables 1, 2, 4, 5; Figures 3, 5 | GPT-NeoX patches and configs for pretraining Pythia-70M/160M/410M with DAR and DAR-opt, conversion to Hugging Face, perplexity evaluation, KV-cache and decoding-speed benchmark |
| [`llama3_mla/`](llama3_mla) | Table 6, Appendix F | DAR-opt on an MLA-converted LLaMA-3-8B by distillation |
| [`docs/`](docs) | | project page |

Each directory has its own README with setup and commands.

Pretrained models (all 28 Pythia runs of Tables 1, 2, 4 and 5) and the FineWeb-Edu
evaluation set are on the Hugging Face Hub: `mississippiu/DAR-pythia-<size>-<experiment>`
and [`mississippiu/DAR-fineweb-edu-eval`](https://huggingface.co/datasets/mississippiu/DAR-fineweb-edu-eval).

## Citation

```bibtex
@article{wang2026dual,
  title   = {Dual Dimensionality for Local and Global Attention},
  author  = {Wang, Zhiyuan and Luo, Xuan and Zeng, Sirui and Yan, Xifeng},
  journal = {arXiv preprint arXiv:2606.18587},
  year    = {2026}
}
```

## License

[Apache License 2.0](LICENSE). `pretrain_pythia/gpt-neox` is the official
[GPT-NeoX](https://github.com/EleutherAI/gpt-neox) (Apache-2.0) and
`pretrain_pythia/patches/` modify it.
