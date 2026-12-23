# 21m parameterGPT from scratch on a single H100 (gpt)

End-to-end reproduction of the modern LLM lifecycle at small scale:
character n-gram baselines → decoder-only transformer built up component by
component → BPE tokenization → scaling-law study → 264M-token pretraining on a
single H100 → supervised fine-tuning (ChatML) → honest evaluation → published
weights on Hugging Face.

No framework shortcuts — every component (attention, FFN, LayerNorm, residuals,
tokenizer, training loop) is implemented in raw PyTorch inside the notebooks.

## Trained models

| model | params | stage | link |
|---|---|---|---|
| `minigpt-21m-base` | 21.0M | pretrained on 264M web tokens | [HF](https://huggingface.co/OmegaVoyager/minigpt-21m-base) |
| `minigpt-21m-instruct` | 21.0M | + SFT on instruction/chat data | [HF](https://huggingface.co/OmegaVoyager/minigpt-21m-instruct) |

Both load via `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`
— custom config/modeling code lives in `hf/`.

## Project phases

### Phase 1 — Melville ladder (`minigpt/`)

Char-level → BPE models trained on public-domain Herman Melville texts
(Moby Dick + 6 novels, ~5.5MB). Five notebooks, one bottleneck fixed each:

| notebook | change | best bpb |
|---|---|---|
| `ngram_model.ipynb` (root) | classical + neural n-gram baselines | ~2.34 |
| `minigpt_v1.ipynb` | single-head attention + FFN | ~2.45 |
| `minigpt_v2.ipynb` | multi-head attention (4 heads) | ~2.42 |
| `minigpt_v3.ipynb` | pre-norm LayerNorm + n_layer stacking (full decoder) | ~2.04 |
| `minigpt_v4_bpe.ipynb` | BPE subword tokenizer | ~2.13 |
| `minigpt_v5_scaling_laws.ipynb` | data/param sweeps + Chinchilla analysis | **1.864** |

Key findings: BPE was the single biggest quality lever; honest 90/10 holdout
evaluation exposed a contaminated-val bug; data scaling beat capacity scaling
~10:1 at this scale; all runs were wildly Chinchilla-underfed yet over-
parameterization still won via dropout + early stopping.

### Phase 2 — scale-up (`gpt/`)

- `gpt_modal.ipynb` — Modal serverless pipeline: corpus prep (75% FineWeb-Edu /
  20% Wikipedia / 5% Cosmopedia → 263.8M tokens, BPE-8000), pretraining on H100
  (10L×6H, C=384, T=512, B=128, bf16, 14.5k steps, ~2.6M tok/s), checkpointing
  to a persistent Volume, generation + eval from any saved run.
- `gpt_sft.ipynb` — SFT pipeline: ChatML formatting (`<|im_start|>`/`<|im_end|>`,
  vocab 8000→8002), masked response-only loss, whole-example packing into
  T=512 rows, 33/33/33 data mix (TriviaQA / OpenHermes / chat corpora).
- `runs_manifest.json` — full record of all 11 runs: configs, data stats,
  val losses, bpb, throughput.

Best pretrain: val 4.0123 → **bpb 1.526**. SFT masked-val: 4.06 → **2.6725**.

### Honest eval

The instruct model learns ChatML format perfectly but holds essentially no
facts at 21M params: 1/5 strict factual QA (keyword-level partial credit 1/5).
Format and knowledge are separable — it can behave like an assistant while knowing nothing true (known for models below 100m params).

## Repo layout

| path | what it is |
|---|---|
| `ngram_model.ipynb` | n-gram baselines + neural n-gram sweep |
| `nn.ipynb` | early feed-forward / visualization experiments |
| `minigpt/` | v1–v5 transformer notebooks + Melville corpus (`md.txt`, `hm.txt` — gitignored) + `scaling_curves.png` |
| `gpt/` | Modal pretrain/SFT notebooks (data, checkpoints — gitignored) |
| `hf/` | HF export pipeline: `export_ckpt.py` (Modal), `configuration_minigpt.py`, `modeling_minigpt.py`, tokenizer files |
| `runs_manifest.json` | all run configs + results |
| `requirements.txt` | pinned dependencies |
| `attention_is_all_you_need.pdf` | reference paper |

## Reproducing

- `minigpt/` notebooks run on CPU or Colab (T4) — reduce `steps` on CPU.
- `gpt/` notebooks orchestrate Modal jobs (`modal run`); requires a Modal
  account + `modal token new`. Data/checkpoints live on the `gpt-data` Volume.
- HF models: `pip install transformers safetensors`, then
  `AutoModelForCausalLM.from_pretrained("OmegaVoyager/minigpt-21m-instruct", trust_remote_code=True)`.

## Notes

- Val protocol throughout: last 10% holdout, fixed crop, eval every 500 steps,
  best-val checkpointing. Metric is **bpb** = val_loss(nats) × 1.4427 ×
  tokens/byte — comparable across tokenizers.
- Known caveat: capacity-scaling points mix architectures — directional, not
  a clean sweep.
