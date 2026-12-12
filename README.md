# Arithmetic Reasoning with LoRA and GRPO

**NYU Tandon | ECE-GY 7123 Deep Learning | Fall 2026 | Project 2**
## Project Summary

We explore using both supervised fine-tuning and Group Relative Policy Optimization to further improve Qwen2.5-0.5B-Instruct on arithmetic tasks — whilst restricting the number of parameters that are updated to just one million.



Low-Rank Adaptation, along with structured arithmetic reasoning and reward based reinforcement learning were used. Validation accuracy was successfully increased to 99.33% (from 46.67%) through a sequence of experiments.

The final model, V3, achieved:

- **Public Kaggle score:** 0.98888

- **Overall validation accuracy:** 99.33 %

- **Easy accuracy:** 100 %

- **Medium accuracy:** 100 %

- **Hard accuracy:** 98 %

- **Trainable parameters:** 946,176

- **Training hardware:** NVIDIA Tesla T4

The biggest boost came from reasoning supervision. After that, GRPO training kept the accuracy of the SFT checkpoint. The repository holds the training pipeline, experimental results, model checkpoints, figures and instructions to reproduce the submission.

This repository documents Our V1/V2/V3 results of using Qwen2.5-0.5B-Instruct on course arithmetic reasoning data set. V3 is selected. Both model checkpoint and inference code remain the same.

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

Public Kaggle scores are produced by teams. The private leaderboard is not revealed. V3 showed no change (in %pts) in SFT to GRPO validation performance. V3 achieved a validation score of 298/300. However, this does not indicate flawless generalisation. Multiple times validation can be re-run to produce apparently more favourable results.

## Final model

- Base: `Qwen/Qwen2.5-0.5B-Instruct` (frozen).

- LoRA (rank=14), alpha=28. Query and value projection layers. Trainable parameters: 946,176 (max 1M).

- Initialise V3 from V2 step-200 (exact reward) GRPO adapter.

- SFT: 3 passes. Learning rate = 5e-5. Seed=42. Original questions (with answers provided) used for training. Weighted train data.

- GRPO: 150 optimisation steps. Batch size of 8. Learning rate = 5e-6. Temperature = 0.9. KL divergence coefficient = 0.02. Save models every 50 steps. Model chosen at step 50 (based on validation results).

- GPU: Tesla T4. V3 SFT time: 425.68s. V3 GRPO time (just training – not including validation and prior phases): 820.99s.

- Static prompt-only parser for original answers. Single (greedy) generated response. Max 128 new tokens. No solvers, answer collection, re-ranking or model ensembles used during inference.

**Training-data interpretation:** V2 and V3 automatically create their own annotated versions of the initial training examples (provided by the course). Further mathematical problems and external data were not added. The tutor assured us that this was acceptable according to the rules for this project. Note that the automatic annotation process does not operate at inference time.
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
