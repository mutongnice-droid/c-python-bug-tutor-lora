# Results 目录说明

本目录用于存放**真实 GPU 运行后**生成的轻量实验产物：
- `training_loss.png`：LoRA 训练 Loss 曲线图（由 `configs/train_lora_qwen3.yaml` 中 `plot_loss: true` 自动生成）
- `eval_comparison.md`：微调前后在 15 道独立测试题上的格式合规率对比报告（由 `scripts/eval_compare.py` 生成）

> 当前状态：**待在 GPU 环境运行**。请运行 `notebooks/colab_t4_run.ipynb` 或本地 `llamafactory-cli train` 后回填这两个文件。
>
> 注意：原始推理输出 `results/raw_outputs/` 与模型权重 `saves/` 已加入 `.gitignore`，请勿提交到 GitHub。
