# Project 2 — run instructions

1. In Google Colab, select a single GPU (A100 preferred; L4/T4 also supported by the starter).
2. Open `project2_colab.ipynb` and upload `project2_code.zip` when asked.
3. Run cells in order. Smoke tests are required to verify the GPU setup; do not interpret them as results. Default full run is 900 GRPO steps; the 150-step controlled exact-reward run is separate. If compute is tight, reduce `MAIN_STEPS` to 300 or 450 before starting. Do not change settings mid-run when resuming. Notebook sections can be run independently after their dependencies finish.
4. Download `submission.csv` and `project2_results.zip` at the end. Upload only the former to Kaggle. Save the executed notebook separately (File > Download > Download .ipynb), because the archived notebook is the original unexecuted template.
5. Use validation accuracy only to select the checkpoint. No model has been trained in the code-generation environment, so accuracy and runtime are not established.

The course `baseline.py`, `reward.py` and `requirements.txt` are unchanged. The exact final inference command is:

```bash
python baseline.py predict --adapter final_adapter --data test.csv --output submission.csv --batch 8
```

The improved training code uses the original train.csv only, with a SHA-256 integrity check. Rank 14 q/v is expected to have 946,176 trainable parameters; the actual count is asserted at runtime. SFT learns only from supplied final answers. GRPO uses either the starter reward or a bounded relative-error reward. With PEFT, the KL reference is the frozen original base, not a separate trained model. Validation labels are used only for evaluation and checkpoint selection. Test rows are read only at final inference, one greedy completion of at most 64 tokens. Invalid predictions keep the official sentinel.

Citations: Fall 2026 Deep Learning Project 2 handout and supplied starter code; OpenAI ChatGPT, coding assistance, December 4, 2026; Hugging Face TRL 0.18.1 GRPO documentation, https://huggingface.co/docs/trl/v0.18.1/en/grpo_trainer . Retain these citations in the eventual report/repository, as required by the project.
