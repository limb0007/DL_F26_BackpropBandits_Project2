# Arithmetic Reasoning with LoRA and GRPO

**NYU Tandon | ECE-GY 7123 Deep Learning | Fall 2026 | Project 2**
## Project Summary

This project looks at how supervised fine‑tuning (SFT). Group Relative Policy Optimization (GRPO) can make Qwen2.5‑0.5B‑Instruct better at arithmetic reasoning, while keeping the number of trainable parameters to only one million.

The method uses Low‑Rank Adaptation (LoRA), structured arithmetic reasoning and reinforcement learning with rewards. Through a series of experiments, the validation accuracy grew from 46.67 % to 99.33 %.

The final model, V3, achieved:

- **Public Kaggle score:** 0.98888

- **Overall validation accuracy:** 99.33 %

- ** accuracy:** 100 %

- **Medium accuracy:** 100 %

- **Hard accuracy:** 98 %

- **Trainable parameters:** 946,176

- **Training hardware:** NVIDIA Tesla T4

The biggest boost came from reasoning supervision. After that, GRPO training kept the accuracy of the SFT checkpoint. The repository holds the training pipeline, experimental results, model checkpoints, figures and instructions to reproduce the submission.

This repository documents our V1 through V3 experiments on the course arithmetic reasoning dataset using Qwen2.5-0.5B-Instruct. V3 is the chosen candidate. The repository keeps the checkpoint and the exact inference script unchanged.

## Results

| Model | Overall validation | Easy | Medium | Hard | Public Kaggle |
|---|---:|---:|---:|---:|---:|
| Frozen base (V1 prompt) | 46.67% | 95% | 42% | 3% | — |
| Course GRPO baseline | 47.00% | 96% | 43% | 2% | — |
| V1 SFT | 55.00% | 98% | 62% | 5% | — |
| V1 selected GRPO | 57.33% | 98% | 65% | 9% | 0.53333 |
| V2 selected GRPO | 98.67% | 100% | 100% | 96% | 0.96666 |
| V3 SFT | 99.33% | 100% | 100% | 98% | — |
| **V3 selected GRPO (step 50)** | **99.33%** | **100%** | **100%** | **98%** | **0.98888** |

Public Kaggle scores are reported by teams; the private leaderboard remains unknown. V3s measured SFT-to-GRPO validation change was zero percentage points. V3 validation accuracy reached 298 out of 300. This does not mean perfect generalization. Repeated validation selection can make these scores look more optimistic.

## Final model

- Base: `Qwen/Qwen2.5-0.5B-Instruct` (frozen).

- LoRA rank 14, alpha 28, query/value projections, 946,176 trainable parameters (cap: 1 million).

- V3 initializes from the V2 exact-reward GRPO step-200 adapter.

- SFT: 3 epochs, LR 5e-5, seed 42; original training questions with worked annotations and train- weighting.

- GRPO: 150 total optimizer steps, group size 8, LR 5e-6, temperature 0.9, KL beta 0.02; checkpoints every 50 steps. Step 50 selected on validation.

- Recorded GPU: Tesla T4. V3 SFT 425.68 s; V3 GRPO 820.99 s (training only, excluding evaluation and earlier stages).

- Fixed expression- prompt original answer parser, one greedy completion, at most 128 new tokens; no solver, answer retrieval, reranking or ensemble at inference.

**Training-data interpretation:** V2 and V3 use derived intermediate worked annotations of the original supplied training questions, not additional questions. The archived V3 configuration records that the approval flag was enabled,. That is not independent evidence of instructor approval. Confirm that this methodology is permitted before submitting or publishing these results. Do not claim approval unless it was actually received. If disallowed, V3 is not a submission and the method must be replaced with an approved run.
## Repository contents

- `v1/`: baseline, initial SFT/GRPO experiments, notebook, logged metrics and plots.
- `v2/`: reasoning-oriented SFT/GRPO, LoRA layout and reward comparison, notebook, logged metrics and plots.
- `v3/`: final method, original inference script and prompt, V2 initialization checkpoint, final V3 checkpoint, final submission CSV, logs, plots and validation predictions.
- `results_review.ipynb`: executed CPU-side analysis of archived results; not a new GPU training run.
- `prepare_data.py`, `data_manifest.json`: verify and stage course-supplied data locally.
- `provenance.json`: hashes of source archives, parser, final checkpoint and final submission.

The supplied course CSVs are not redistributed here. Obtain the original `project2_data.zip` from the course/Kaggle source. The final submission and model are included as required by the assignment; confirm course and competition publication rules before making this repository public.

## Reproduce the final submission

From the repository root, using a CUDA-enabled environment with PyTorch installed:

```bash
python prepare_data.py /path/to/project2_data.zip
cd v3
python -m pip install -r requirements.txt
python inference_v3.py --data test.csv --adapter final_adapter --output reproduced_submission.csv --batch 8
python inference_v3.py --data validation.csv --adapter final_adapter --output reproduced_validation.csv --batch 8
```

The original submission is `v3/submission_v3.csv`; the original completions are `v3/submission_v3.jsonl`. Compare reproduced predictions with the archived submission (CSV line endings may differ). The original scripts load the base model without a pinned repository revision and do not pin the CUDA/PyTorch version; exact bitwise reproduction across environments is therefore not guaranteed. Use a T4 and the listed dependencies when feasible. No new GPU run was performed during repository assembly.

## Reproduce training and controlled comparisons

```bash
python prepare_data.py /path/to/project2_data.zip --packages
```

Open the original notebooks in Colab using a CUDA GPU and upload the corresponding ZIP from `reproduction_packages/`. Use a fresh runtime/working directory for each version. The notebooks contain the original commands, hyperparameters, seeds, validation and export logic. The packages exclude archived metrics/runs so they cannot silently skip training. V2 includes the earlier V1 metrics as context. V3 includes the original V2 adapter to reproduce the continuation; use the V2 notebook for end-to-end provenance. For V2/V3 worked mode, instructor permission is required. The notebooks shipped in the results archives have no saved cell outputs; raw training logs and the separately executed results review notebook preserve the evidence available.

## Citations and attribution

- NYU ECE-GY 7123 Fall 2026 Project 2 specification and course starter code (`reward.py`, baseline and dependencies).
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, https://arxiv.org/abs/2106.09685.
- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, https://arxiv.org/abs/2402.03300.
- Qwen base model: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct.
- TRL GRPO documentation: https://huggingface.co/docs/trl/v0.18.1/grpo_trainer.
- OpenAI ChatGPT, coding assistance and repository organization, December 2026. See `v2/V2_README.md` and `v3/V3_README.md` for additional attribution and training details.
