# Project 2 V2 — reasoning-oriented SFT + GRPO

Run `project2_v2_colab.ipynb` with a T4/L4/A100 GPU and upload `project2_v2_code.zip` when requested. Use a fresh Colab runtime. Optional Drive persistence keeps checkpoints across disconnections; if changing experiment settings, use a different work directory. Run cells in order. V1 results are preserved separately; we do not rerun the baseline unless needed.

## Method and compliance

- Base: Qwen/Qwen2.5-0.5B-Instruct (frozen). Only LoRA is applied. Broad configuration with rank 4 for q, k, v and o projections, and rank 1 for gate, up and down projections (955,392 expected trainable parameters). Comparison configuration with rank 14 for q and v projections (946,176 expected trainable parameters). The number of trainable parameters must be verified at runtime and must not exceed 1 million.

- Only 1,800 original training examples are used to train SFT. The `worked` annotation type adds offline intermediate digit-based sub-expressions to the original expression, while the final answer is taken from the supplied output label. No additional questions, external labels or external datasets are used.

- Worked annotations are derived exclusively from the original training expressions and their supplied answers. Training data and associated annotations are not accessed during inference. Predictions are solely generated using the adapted model. The use of intermediate worked annotations is subject to the instructor's interpretation of the project guidelines.

- SFT trains two layouts separately and never combines adapters. A fixed expression-only prompt is shared by SFT, GRPO and inference. Checkpoints are selected using validation only. The default configuration uses 12 epochs per layout, with checkpoints evaluated at epochs 3, 6, 9 and 12.

- GRPO begins from the best SFT checkpoint. Only original training examples are used, repeated according to three levels of training difficulty (1:2:3). Exact and dense rewards are compared using identical experimental conditions, including training steps, seed, sampling and optimizer settings. A GRPO checkpoint is selected based on its validation exact-match performance, with overall performance as the primary criterion and ties broken first by hard and then medium performance. The public leaderboard is not used to optimize individual predictions.

- One greedy completion per question. Fixed prompt. Unchanged official parser. Maximum of 128 new tokens. No calculator, code execution, external LLMs, answer retrieval, reranking or ensembling at inference. Only a single adapted model is used. Responses that do not conform to the specifications retain the official parser's sentinel value. Fabricated answers are not created. The generated response ends with a separate `FINAL:` line followed by the integer answer. The submission CSV contains the columns `id` and `answer`. The exact inference command is:

  `python inference_v2.py --data test.csv --adapter final_adapter --output submission_v2.csv`

- GPU smoke tests, training and numerical results must be verified in Colab. Only local checks, including syntax, parameter calculations and training-trace consistency, have been performed on this package.

## References / attribution

- Course-provided Project 2 starter (`baseline.py`, `reward.py`, requirements) retained verbatim. V1 SFT helper retained from prior ChatGPT-assisted code. New V2 scripts generated with OpenAI ChatGPT (December 4, 2026). Coding assistance is disclosed in accordance with the project requirements.
- https://huggingface.co/docs/trl/v0.18.1/grpo_trainer — pinned TRL API and GRPO objective.
- https://huggingface.co/Qwen/Qwen
