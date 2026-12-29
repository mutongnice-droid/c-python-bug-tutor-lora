# C/Python 编程报错与语法答疑小助教（LoRA 微调）

一个面向计算机大一学生的轻量大模型微调作品集项目：基于 **`Qwen/Qwen3-0.6B`** 与 **LLaMA-Factory**，使用 LoRA 对 C 语言和 Python 高频入门报错进行监督微调（SFT），使模型稳定输出 **【报错原因】→【定位提示】→【最小修改示例】** 三段式结构化答疑。

> **项目状态说明**：本仓库已完成全部数据构建、自动化校验脚本、训练/推理 YAML 配置与 Colab T4 一键复现 Notebook。当前环境未安装 `llamafactory-cli` 与 PyTorch，因此**尚未执行真实 GPU 训练**；所有评估指标与 Loss 曲线均标记为「待在 GPU 环境运行」，绝无编造数据。

---

## 为什么选 LoRA？（大一也能懂的低秩分解）

假设大模型里有一个权重矩阵 $W \in \mathbb{R}^{d \times k}$（例如 $1024 \times 1024 \approx 100$ 万个参数）。如果做全参数微调，需要为所有权重计算梯度并保存优化器状态，显存开销很大，而且在小数据集上容易忘掉原本的通用能力。

**LoRA（Low-Rank Adaptation）** 的想法很直观：**冻结原始权重 $W$ 不动**，只在旁边挂两个很瘦的小矩阵 $A \in \mathbb{R}^{d \times r}$ 和 $B \in \mathbb{R}^{r \times k}$，用它们的乘积来近似权重变化量：

$$W' = W + \Delta W = W + B A \quad (r \ll \min(d, k))$$

例如在本项目中设置 `lora_rank: 8`，当 $d = k = 1024$ 时：
- 全量更新需要 $1024 \times 1024 = 1{,}048{,}576$ 个参数；
- LoRA 只需要 $1024 \times 8 + 8 \times 1024 = 16{,}384$ 个参数，**参数量降到约 1.5%**！

---

## 项目目录结构

```text
c-python-bug-tutor-lora/
├── README.md                    # 面向新手与面试官的项目说明
├── requirements.txt             # 依赖清单
├── .gitignore                   # 严格排除模型权重、缓存、凭证
├── data/
│   ├── bug_tutor_train.json     # 训练集：130 条（65 C + 65 Python，Alpaca 格式）
│   ├── bug_tutor_eval.json      # 独立测试集：15 条（8 C + 7 Python，与训练集无重复）
│   └── dataset_info.json        # LlamaFactory 数据集注册文件
├── configs/
│   ├── train_lora_qwen3.yaml    # LoRA 训练配置（含逐项中文注释）
│   ├── infer_base.yaml          # 原始模型推理配置
│   └── infer_lora.yaml          # 微调后 LoRA 推理配置
├── scripts/
│   ├── validate_dataset.py      # 校验 JSON 格式、三段式标题与数据泄漏
│   └── eval_compare.py          # 统计格式合规率并导出 Markdown 对比报告
├── notebooks/
│   └── colab_t4_run.ipynb       # 免费 Colab T4 一键复现 Notebook
└── results/                     # 真实运行后存放 training_loss.png 与 eval_comparison.md
```

---

## 数据集格式与示例

数据集采用 LLaMA-Factory 的 **Alpaca 格式**，已在 [`data/dataset_info.json`](data/dataset_info.json) 完成映射（`prompt: instruction`、`query: input`、`response: output`）：

```json
{
  "instruction": "你是耐心的计算机系 C 语言助教。请分析学生的代码和报错信息，严格按照【报错原因】【定位提示】【最小修改示例】三段结构作答，修改尽量最小化。",
  "input": "【代码】\n```c\nint x;\nscanf(\"%d\", x);\n```\n\n【报错/现象】\nSegmentation fault (core dumped) / warning: format '%d' expects argument of type 'int *', but argument 2 has type 'int'",
  "output": "【报错原因】\n`scanf` 需要变量的地址才能把输入写入内存，这里直接传了 `x` 的值而不是地址 `&x`。\n\n【定位提示】\n检查 `scanf` 中每个非数组/非指针变量前是否加上了取地址符 `&`。\n\n【最小修改示例】\n```c\nint x;\nscanf(\"%d\", &x);\n```"
}
```

### 已执行的数据校验结果（真实终端输出）

运行 `python scripts/validate_dataset.py`：
- 训练集：`data/bug_tutor_train.json`（**130 条**）
- 独立测试集：`data/bug_tutor_eval.json`（**15 条**）
- 训练集与测试集最大文本相似度：**0.840**（阈值 `0.85`，无数据泄漏）
- 状态：**PASSED**（JSON 格式、字段完整性、三段式标题、去重与泄漏检测全部通过）

---

## 一键复现步骤

### 方案 A：Google Colab 免费 T4（最推荐、零本地配置）

1. 打开 Google Colab，上传或导入 [`notebooks/colab_t4_run.ipynb`](notebooks/colab_t4_run.ipynb)。
2. 选择菜单：**运行时 → 更改运行时类型 → T4 GPU**。
3. 依次运行 Notebook 中的单元格，自动完成基线推理、LoRA 训练、微调后推理与格式合规率对比。
4. 将生成的 `results/training_loss.png` 和 `results/eval_comparison.md` 下载并放回本地仓库 `results/` 目录（**不要**上传 `saves/` 权重目录）。

### 方案 B：本地 GPU 环境（CLI）

```bash
# 1. 创建虚拟环境并安装依赖（请先按你的 CUDA 版本安装 PyTorch）
pip install -r requirements.txt

# 2. 校验数据集
python scripts/validate_dataset.py

# 3. 执行 LoRA 微调训练
llamafactory-cli train configs/train_lora_qwen3.yaml

# 4. 交互体验微调前 / 微调后效果
llamafactory-cli chat configs/infer_base.yaml
llamafactory-cli chat configs/infer_lora.yaml

# 5. 对推理结果生成三段式格式合规率对比报告
python scripts/eval_compare.py \
  --eval data/bug_tutor_eval.json \
  --base results/raw_outputs/base_preds.json \
  --lora results/raw_outputs/lora_preds.json \
  --out results/eval_comparison.md
```

---

## 评估方法与实验结果

评估指标为**三段式格式完全合规率**：模型输出是否同时包含 `【报错原因】`、`【定位提示】`、`【最小修改示例】` 三个固定标题（基于独立留出测试集 `data/bug_tutor_eval.json` 共 15 题）。

| 模型 | 三段式格式完全合规数 | 合规率 | Loss 曲线 |
| --- | :---: | :---: | :---: |
| Base (`Qwen/Qwen3-0.6B`) | 待在 GPU 环境运行 | 待在 GPU 环境运行 | — |
| LoRA 微调后 (`r=8, target=all`) | 待在 GPU 环境运行 | 待在 GPU 环境运行 | 待回填 `results/training_loss.png` |

> 回填指南：在 GPU 环境跑完后，只需把真实的 `training_loss.png` 与 `eval_comparison.md` 放入 `results/` 并更新本表即可。

---

## 训练参数调优思考

1. **为什么训练和推理必须统一使用 `template: qwen3_nothink`？**
   Qwen3 系列默认可能输出 `<think>...</think>` 思考过程，如果训练时用了 `qwen3_nothink`（关闭思考标签）而推理时用了其他模板，输入输出特殊 Token 边界不一致，会导致答非所问、格式错位或生成过长停不下来。
2. **如何排查过拟合？**
   本项目训练集只有 130 条，属于典型的小样本格式对齐微调：
   - 如果 `training_loss` 快速降到接近 `0.05` 以下，且在留出测试集上出现“背诵训练题变量名”或回答僵化，说明过拟合了；
   - 可优先尝试：降低 `num_train_epochs`（3.0 → 2.0）、调小 `lora_rank`（8 → 4），或继续扩充更多样化的报错样本。
3. **Windows 环境避坑**
   在 [`configs/train_lora_qwen3.yaml`](configs/train_lora_qwen3.yaml) 中已设置 `dataloader_num_workers: 0`，避免 Windows 下 PyTorch DataLoader 多进程 `spawn` 报错。如果使用 RTX 40/50 系显卡，可把 `fp16: true` 改为 `bf16: true` 获得更稳的数值范围。
