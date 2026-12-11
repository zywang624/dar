# Effective dimensionality across token distance (Figure 1, Appendix C)

For every query position `i` and distance bin `b` (64 tokens wide; 29 bins covering
distances 1-1,856) we form the attention-weighted value aggregate
`m_i(b) = sum_{j: i-j in b} a_ij v_j` of each head. Per layer, head and bin we run PCA
on 24,000 such vectors and report `d90 / d_head` (components needed for 90% of the
variance), averaged over the heads of a layer.

```bash
pip install torch transformers matplotlib
python effective_dim.py --model EleutherAI/pythia-2.8b-deduped --jsonl fineweb_edu_valid.jsonl \
    --out results/pythia-2.8b-deduped.fineweb.json          # ~3 min on one A100 (40 GB)
python plot_effective_dim.py results/pythia-2.8b-deduped.fineweb.json --title Pythia-2.8B --out fig1.pdf
```

- Any GPT-NeoX / Pythia checkpoint in Hugging Face format works (`--revision stepN` for
  intermediate Pythia checkpoints).
- Text: `--jsonl` (documents with at least 2,048 tokens; the paper uses the FineWeb-Edu
  evaluation subset, `fineweb_edu_valid.jsonl` from
  [mississippiu/DAR-fineweb-edu-eval](https://huggingface.co/datasets/mississippiu/DAR-fineweb-edu-eval)) or `--pile-bin` (random 2,048-token windows of a pre-tokenized Pile
  `.bin`, uint16).
- Each 2,048-token sequence contributes 192 random queries to every bin (all valid
  queries of the farthest bin), so 125 sequences give exactly 24,000 vectors per bin.
  Only queries whose whole bin lies inside the context are used.
- Means and covariances are accumulated on the fly; the raw sums are saved next to the
  JSON (`*.stats.pt`) so `d90` can be recomputed (e.g. for another variance threshold)
  without re-running the model.
- Pythia-70M-deduped runs in a few minutes on CPU.
