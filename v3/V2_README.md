# Project 2 V2 — reasoning-oriented SFT + GRPO

Run `project2_v2_colab.ipynb` with a T4/L4/A100 GPU and upload `project2_v2_code.zip` when requested. Use a fresh Colab runtime. Optional Drive persistence keeps checkpoints across disconnections; if changing experiment settings use a different work directory. Run cells in order. V1 results are preserved separately; we do not rerun the baseline unless needed.

## Method and compliance
- Base: Qwen/Qwen2.5-0.5B-Instruct, frozen, LoRA only. Broad layout rank 4 on q/k/v/o, rank 1 on gate/up/down (955,392 parameters expected); comparison q/v rank 14 (946,176). Runtime cap check is mandatory.
- SFT uses 1,800 original training rows only, verified via SHA-256. `worked` targets annotate the original expression with intermediate place-value equations derived offline from that same provided expression; final answer copied from supplied label. There are no new questions, external labels, or extra datasets. **Interpretation to confirm with instructor if uncertain:** project permits SFT on supplied training questions and answers; worked annotations of those same rows are assumed permitted. If instructor requires literal labels only, set TARGETS='labels' and use a fresh work directory. No training annotation code is imported by inference. Do not use worked targets if instructed otherwise.
- SFT trains two layouts separately, never combines adapters. A fixed expression-only prompt is shared by SFT, GRPO, and inference. Checkpoints selected using validation only. Default 12 epochs per layout with checkpoints evaluated at 3, 6, 9, final.
- GRPO starts from best SFT checkpoint, uses only original training rows, repeated by training difficulty (1:2:3). Exact vs dense reward is a controlled comparison with matched steps, seed, sampling and optimizer settings. Select a GRPO checkpoint by validation exact-match (overall, then hard, then medium as fixed tie break). Do not use public leaderboard to tune individual predictions.
- One greedy completion per test question, fixed prompt, official parser unchanged, 128 new tokens at most. No calculator, code execution, external LLM, answer retrieval, reranking, or ensemble at inference. Invalid responses retain the official sentinel; no fabricated answers. Exact inference command: `python inference_v2.py --data test.csv --adapter final_adapter --output submission_v2.csv`.
- GPU smoke tests, actual training and numerical results must be verified in Colab. This package has passed local syntax, parameter arithmetic and training-trace consistency checks only.

## References / attribution
- Course-provided Project 2 starter (`baseline.py`, `reward.py`, requirements) retained verbatim. V1 SFT helper retained from prior ChatGPT-assisted code. New V2 scripts generated with OpenAI ChatGPT (December 4, 2026); inspect and cite coding assistance as required by project.
- https://huggingface.co/docs/trl/v0.18.1/grpo_trainer — pinned TRL API and GRPO objective.
- https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct — base configuration.
- https://github.com/naumov-alex/reasoning — conceptual inspiration: checkpoint evaluation and reward audit; no code, weights or data copied.
- https://github.com/towardtype1/grade-school-math — conceptual inspiration: SFT then GRPO and stable KL/learning rates; no code, weights or data copied.
