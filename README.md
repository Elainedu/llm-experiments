# LLM Experiments — Chinese Dialogue Fine-Tuning

Five self-contained experiments on **BLOOM / BLOOMZ** Chinese language models,
covering both full supervised fine-tuning (SFT) and parameter-efficient
methods (QLoRA), on dialogue and sentiment-analysis tasks.

Each subfolder is a standalone project with its own README, requirements,
and (where applicable) Gradio demo.

## Experiment Index

| # | Folder | Task | Base Model | Method | Dataset |
|---|---|---|---|---|---|
| 01 | `01-dialog-finetuning-50k/` | Multi-turn dialog | `Langboat/bloom-389m-zh` | Full SFT | belle_dialog_50k |
| 02 | `02-dialog-multi-epoch/` | Multi-turn dialog | BLOOM (3 checkpoints) | Full SFT (3-epoch run kept in repo) | YeungNLP simplified Chinese |
| 03 | `03-pretrained-bloomz-demo/` | Interactive chat baseline | `YeungNLP/bloomz-396m-zh` | *No fine-tune* — pretrained baseline only | — |
| 04 | `04-qlora-dialog-100k/` | Multi-turn dialog | `YeungNLP/bloomz-396m-zh` | QLoRA (4-bit NF4 + LoRA r=64) | BELLE (48K rows) |
| 05 | `05-sentiment-absa/` | Aspect-based sentiment analysis | `Langboat/bloom-389m-zh` | Full SFT | 16K hotel reviews |

## Progression / Learning Journey

- **01 → 02**: fixed-epoch SFT vs. exploring the effect of epoch count on
  Chinese dialogue quality.
- **02 → 03**: value of fine-tuning vs. what the pretrained BLOOMZ already
  gives out-of-the-box for Chinese dialog.
- **01/02 → 04**: full-parameter SFT vs. QLoRA (train only ~6.7% of
  parameters; 4-bit base model ≈ 0.32 GB in memory).
- **01–04 → 05**: dialogue generation vs. structured aspect-based sentiment
  extraction — different task, same base architecture.

## Common Tech Stack

- **Language:** Python 3.10+
- **DL:** PyTorch 2.x, Transformers 4.40, PEFT 0.10 (QLoRA only), bitsandbytes (QLoRA only)
- **UI:** Gradio (03 & 04 have chat UIs; 01/02/05 have `demo.py` or notebooks)
- **Compute:** most experiments were tuned on Colab T4 (16 GB VRAM);
  QLoRA keeps memory low thanks to 4-bit NF4 quantization

## Running a Specific Experiment

Each subfolder has its own detailed README and `requirements.txt`. Typical
workflow:

```bash
cd 04-qlora-dialog-100k        # (or whichever)
pip install -r requirements.txt
# then follow that folder's README for training / inference commands
```

## Not in This Repo

Model weights, training-run outputs, and large datasets are `.gitignore`d
across every subfolder. See each subfolder's *"Files Not in Repo"* section
for how to obtain / re-generate them.

## Repo History

The five subfolders were originally five standalone GitHub repos
(`dialog-finetuning-50k`, `dialog-multi-epoch-experiments`, `pretrained-models`,
`qlora-dialog-100k`, `sentiment-analysis-absa`). They were merged into this
monorepo on 2026-09-22 for easier browsing and side-by-side comparison, and
the individual repos were subsequently deleted.

## License

Educational / research use. Please cite the underlying base models
(BLOOM / BLOOMZ) and datasets (YeungNLP, BELLE, etc.) when using this code.
