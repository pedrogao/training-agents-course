# Unit 2 学习笔记与实验结论：Supervised Fine-Tuning on Agent Traces

> 对应课程目录：[units/en/unit2/](../units/en/unit2/introduction.mdx) | 核心脚本：[generate_traces.py](../scripts/unit2/generate_traces.py)、[train_sft.py](../scripts/unit2/train_sft.py)
> 记录日期：2026-12-10

---

## 1. 核心原理：如何用“老师轨迹”微调 Agent

普通聊天 SFT 是给模型看“一问一答”，而 Agent SFT 是给模型看**从读题 → 调工具 → 读工具返回 → 最终作答的完整多轮轨迹（Trace）**。

### 1.1 轨迹收集三步法（Teacher + 同款 Harness + Rejection Sampling）
1. **选择更强的教师模型**：课程使用 `Qwen/Qwen3-32B`（Apache 2.0，输出允许用于训练；商业 API 需检查条款）。在同款 harness 下单次尝试得分 **0.873**（基座 `Qwen3-1.7B` 约 **0.49**）。
2. **在完全相同的 Harness 里跑训练题**：
   - 使用与学生推理完全一致的 `TASK_TEMPLATE`、`run_python` 工具描述、6 轮上限和 `enable_thinking=False`。
   - **严格隔离训练/评测集**：训练题取自 MBPP `full` 的 `train + validation`（**464 题**），与评测集 `sanitized` 的 `test`（**257 题**）零重叠。
3. **拒绝采样（Rejection Sampling）**：每题采样 4 次（`temperature=1.0`，共 **1,856 次尝试**），**只保留隐藏测试全部通过（`reward == 1.0`）的轨迹**。
   - SFT 只消费老师的**文本**（不依赖老师的概率分布），因此不要求教师和学生共享 tokenizer，甚至可用协议允许的外部 API。

### 1.2 Trace 数据集结构与两大工程细节
TRL 的 `SFTTrainer` 直接消费包含 `messages` 和 `tools` 两列的数据集（`training-agents-course/mbpp-teacher-traces`），训练时通过模型的 Chat Template 渲染为文本：
- **`tool_calls.arguments` 必须存为 dict**：vLLM / OpenAI 接口返回 JSON 字符串，但 Transformers 的 Chat Template 普遍要求字典，存盘前需用 `json.loads` 转换以保证跨模板兼容。
- **严防密钥泄露进轨迹**：执行模型代码的沙箱进程必须剥离所有敏感环境变量（`env_without_secrets()`），存盘前正则脱敏（`redact()`），推送 Hub 前二次扫描拦停。

### 1.3 Completion-Only Loss（`assistant_only_loss=True`）
Agent 轨迹中大部分 token 并非模型生成（本数据集老师 token 仅占 **34%**；Unit 6 的 OpenCode 真实轨迹仅占 **4%–8%**）。通过 `SFTConfig(assistant_only_loss=True)`，TRL 会基于训练模板中的 `{% generation %} ... {% endgeneration %}` 标记构建 **Loss Mask**：
- **不计入 Loss（Mask=0，仅作上下文）**：System prompt（含 `<tools>`）、User prompt、`<tool_response>`（在 Qwen3 中包在 `user` 轮次里）、`<|im_start|>assistant` 角色头，以及 `enable_thinking=False` 时的空 `<think>\n\n</think>\n\n` 块。
- **计入 Loss（Mask=1）**：Assistant 正文、`<tool_call>...</tool_call>`（**包括保留轨迹中前期报错但后续修复的失败工具调用**），以及轮次结束符 **`<|im_end|>`**（保证模型学会停下来）。
- **Loss 聚合方式**：对 batch 内所有计入 token 求平均交叉熵（长轨迹权重高于短轨迹）。

### 1.4 SFT 的先天天花板与两大代价
1. **报错恢复率（Recovery）反而下降**：老师太强，保留的 1,380 条轨迹里 **80.3%** 只调用一次工具就通过，仅有 **65 条（4.7%）** 出现过工具报错。学生几乎没见过“看报错 → 排查 → 修复”，更从未见过**自己**会犯的错（外加 SFT 剩下的报错多落在最难的题上）。
2. **非训练领域遗忘（Catastrophic Forgetting）**：针对代码轨迹做全参 SFT 后，模型在未训练的数学推理（GSM8K）上出现显著退化。

---

## 2. Unit 2 实操实验记录（Colab NVIDIA L4 全参 SFT 复现）

### 2.1 算力探测与实验配置
- **GPU 探测**：尝试申请 `gpu_a100` 与 `gpu_h100` 均返回 `Precondition check failed.`；**`gpu_l4` 申请成功**（`NVIDIA L4`, `23,034 MiB` 显存, `sm_89` 原生 `bf16`, `52 GiB` CPU 内存, `236 GiB` 磁盘，与课程官方评测卡 `l4x1` 完全同款）。
- **数据集实测体检**（`training-agents-course/mbpp-teacher-traces`）：
  - `1,380` 条轨迹 / `385` 道唯一题 / 平均 `1.25` 次工具调用 / `1,108` 条单次调用（`80.3%`）/ 仅 `65` 条含工具报错（`4.7%`）。
- **训练配置（全参 SFT，超参与官方完全对齐）**：
  - 基座模型：`Qwen/Qwen3-1.7B`
  - 核心超参：`assistant_only_loss=True`、`enable_thinking=False`、`num_train_epochs=2`（`174` steps）、`learning_rate=1e-5`、`lr_scheduler_type="cosine"`、`warmup_steps=0.05`、`max_length=4096`、`bf16=True`、`gradient_checkpointing=True`
  - L4 24GB 显存适配：`per_device_train_batch_size=2` × `gradient_accumulation_steps=8`（等效 batch size = **16**，与官方 `8 × 2` 一致）+ `optim="paged_adamw_8bit"`（保留 fp32 master 权重精度同时防 24GB 显存溢出）。
  - 本地落盘适配：训练结束后转为 `bf16` 保存至 `/content/models/qwen3-1.7b-sft`，补齐 `Qwen/Qwen3-1.7B` 的 tokenizer 文件并在 `config.json` 补写顶层 `rope_theta=1000000` 以兼容 vLLM。

### 2.2 训练曲线对比（几乎完美复现官方）
- **总耗时**：`19.0 min`（`1,140 s`，`174` 步），**峰值显存 `17.60 GiB`**（零 OOM）。

| 节点 | 本次 Colab L4 实测（Full SFT） | 课程官方参考（A100 Full SFT） |
| :--- | :---: | :---: |
| Step 5 起始 Loss | `1.131`（`token_acc = 85.5%`） | `1.1 ~ 1.3` |
| Step 20（1/4 Epoch 1） | `0.3308`（`token_acc = 90.0%`） | `~0.3` |
| Step 85（Epoch 1 末） | `0.2537`（`token_acc = 91.1%`） | `~0.25` |
| Step 90（Epoch 2 起点） | `0.2172`（`token_acc = 92.3%`） | 明显小幅跃降 |
| Step 170（Epoch 2 末） | **`0.1783`**（`token_acc = 93.5%`） | **`0.17 ~ 0.18`** |

---

### 2.3 主任务同 Job 配对评测（MBPP `sanitized-test`，257 题 × 3 = 771 次/模型）

使用官方原版 `scripts/unit1/evaluate.py`，统一参数 `--tokenizer Qwen/Qwen3-1.7B --max-model-len 8192 --num-samples 3 --print-samples 1`（全程 **0 次 400 报错、0 次重试**）：

| 模型 | 耗时 | 平均得分 (`RESULT`) | 每轮均长 / 截断 | 触发工具报错 | 报错恢复率 (`recovery`) | 官方参考对比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen/Qwen3-1.7B`（Base）** | `10.2 min` | **`0.4808`** | `104` tok / `4` 次 | `384 / 771` (`49.8%`) | **`32.0%`** (`123/384`) | 官方 Base：`0.4803`，恢复率 `25.7%–32.6%` |
| **Full SFT（本次训练）** | `10.6 min` | **`0.7114`** | `113` tok / `1` 次 | `266 / 771` (`34.5%`) | **`21.4%`** (`57/266`) | 官方 SFT：`0.7189`（区间 `0.695–0.728`），恢复率 `13.2%–22.2%` |

- **配对 `[compare]` 结果**：
  ```text
  [compare] /content/models/qwen3-1.7b-sft - Qwen/Qwen3-1.7B: +0.2307 [+0.1822, +0.2782], share of draws above 0 1.000, problems better/worse/tied 131/30/96
  ```
  - 净提升 **`+0.2307`**，95% Bootstrap 置信区间 `[+0.1822, +0.2782]` 远高于 0（5,000 次重抽 100% 胜出），与官方 **`+0.2385 [+0.1939, +0.2832]`** 高度一致！
  - 追回了基座（`0.4808`）与 32B 老师（`0.873`）之间 **~58.8%** 的差距。
  - **同时证实了 Unit 1 的排查结论**：在 L4 + `--max-model-len 8192` 下，基座回归干净基准 **`0.4808`**（彻底消除了 Unit 1 T4 `--max-model-len 4096` 引发的 +0.05 重试偏差）。
  - **清晰复现了“报错变少、但报错恢复率下降”现象**：报错占比从 `49.8%` 降至 `34.5%`，但报错后的修复成功率从 **`32.0%` 跌至 `21.4%`**（下降 `10.6` 个百分点）。
  - **行为变化抽样观察**：SFT 样本（`square_perimeter`）在**第一轮 `run_python`** 里就主动把函数定义和 `assert square_perimeter(10) == 40` 一起执行验证，精准遵循函数名与测试习惯。

---

### 2.4 通用能力保持 / 遗忘评测（GSM8K 前 500 题 × 3 = 1,500 次/模型）

在同一台 L4 上紧接运行官方原版 `scripts/unit1/evaluate_retention.py`：

| 模型 | 耗时 | GSM8K 准确率 | 平均回答长度 / 截断 | 官方参考 |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-1.7B`（Base）** | `5.6 min` | **`0.8360`** | `300` tok / `11` 次 | `0.838` |
| **Full SFT（本次训练）** | `4.9 min` | **`0.7827`** | `267` tok / `12` 次 | `0.796` |

- **配对 `[compare]` 结果**：
  ```text
  [compare] /content/models/qwen3-1.7b-sft - Qwen/Qwen3-1.7B: -0.0533 [-0.0747, -0.0327], share of draws above 0 0.000, problems better/worse/tied 36/101/363
  ```
  - 数学推理出现统计显著退步 **`-0.0533 [-0.0747, -0.0327]`**（与官方 **`-0.042 [-0.061, -0.023]`** 高度一致；101 题变差 vs 36 题变好）。
  - 一个直观副现象：GSM8K 平均输出长度从 `300` tokens 缩水到 `267` tokens——在简短代码轨迹上做全参 SFT，把模型的整体输出风格也拉短了，从而损失了部分逐步数学推理能力。

---

## 3. 进阶对照实验：LoRA SFT vs Full SFT 全维度实测（Colab T4）

为了验证 `units/en/unit2/advanced.mdx` 中的 LoRA 方案，并回答课程未公布的悬念（**“LoRA 冻结原权重，能否减轻 GSM8K 遗忘？”**），我们在 **Colab Tesla T4（16GB VRAM）** 上完成了端到端 **LoRA SFT → GSM8K 配对评测 → MBPP 配对评测** 全流程。

### 3.1 LoRA 配置（与官方 `--lora` 对齐 + T4 fp16 适配）
- **LoRA 参数**：`r=16`、`lora_alpha=32`、`target_modules="all-linear"`、`learning_rate=1e-4`（全参的 10 倍）、`epochs=2`、`batch=2×8=16`、`assistant_only_loss=True`。
- **可训练参数量**：`17,432,576 / 1,738,007,552`（正好 **`1.003%`**）。
- **T4 适配**：冻结基座权重以 `float16` 加载 + `fp16=True` 混合精度（`bf16=False`），训练结束后 `merge_and_unload()` 转 `fp16` 落盘并补齐 base tokenizer 与 `rope_theta=1000000`；评测统一 `--dtype half --gpu-memory-utilization 0.85 --max-model-len 8192 --tokenizer Qwen/Qwen3-1.7B`（零 400 报错、零重试）。

### 3.2 Full SFT（L4）vs LoRA SFT（T4）全维度对比表

| 维度 | Full SFT（L4 `bf16`, `lr=1e-5`） | LoRA SFT（T4 `fp16`, `r=16, lr=1e-4`） | 课程官方参考 |
| :--- | :---: | :---: | :--- |
| **可训练参数** | `100%`（~1.72B） | **`1.003%`**（`17.43M`） | — |
| **训练峰值显存** | `17.60 GiB` | **`5.47 GiB`**（**省 3.2 倍显存**） | — |
| **训练耗时（174 步）** | `19.0 min`（L4） | `23.7 min`（T4） | — |
| **Epoch 1 末 → 2 末 Loss** | `0.2537 → 0.1783`（`acc 93.5%`） | `0.2759 → 0.2420`（`acc 92.0%`） | Full：`~0.25 → 0.17–0.18` |
| **MBPP 配对分数（Base → SFT）** | `0.4808 → 0.7114` | `0.5058 → 0.6605` | Full：`+0.239` / LoRA：`+0.154` |
| **MBPP 净提升 `[compare]`** | **`+0.2307 [+0.1822, +0.2782]`** (`131/30/96`) | **`+0.1547 [+0.1167, +0.1943]`** (`112/34/111`) | **精准复现官方 `+0.154`（全参 2/3）** |
| **MBPP 报错占比（Base → SFT）** | `49.8% → 34.5%` (`266/771`) | `47.1% → 36.7%` (`283/771`) | — |
| **MBPP 报错恢复率（Base → SFT）** | `32.0% → 21.4%` (`-10.6 pp`) | `33.3% → 11.7%` (`33/283`, **`-21.6 pp`**) | — |
| **GSM8K 准确率（Base → SFT）** | `0.8360 → 0.7827`（均长 `300→267`） | `0.8440 → 0.7913`（均长 `301→276`） | Full：`-0.042` / LoRA：课程未测 |
| **GSM8K 遗忘 `[compare]`** | **`-0.0533 [-0.0747, -0.0327]`** (`36/101/363`) | **`-0.0527 [-0.0720, -0.0340]`** (`32/92/376`) | **两者遗忘完全同一量级！** |

### 3.3 核心实战结论（超出课程正文的一手发现）
1. **显存与主任务权衡高度可预测**：LoRA 仅用 **`5.47 GiB`** 显存（8GB 消费级显卡也能跑），在默认超参下稳定拿到了全参 SFT **约 2/3 的主任务增益**（`+0.1547` vs `+0.2307`，与官方 `+0.154` 精确到小数点后三位）。
2. **推翻直觉：“LoRA 冻结原权重 ≠ 不会灾难性遗忘”**：在同样 1,380 条代码轨迹上做 Off-policy SFT，LoRA（`all-linear, lr=1e-4`）的 GSM8K 退步为 **`-0.0527`**，与 Full SFT 的 **`-0.0533`** 几乎一模一样。这说明 SFT 遗忘的根因是**训练目标与单一数据分布偏移**，而非参数更新比例。
3. **LoRA 的报错恢复率（Recovery）降幅甚至更大**：从 `33.3%` 跌至 `11.7%`（Full SFT 为 `21.4%`），同样印证“只模仿几乎无错的老师轨迹，无法教会小模型修复自己的错”。

---

## 4. 待办事项（TODO）与下一步

- [ ] **【待办】A100-80GB / H100 可申请后，使用 `Qwen/Qwen3-32B` 自建轨迹数据集做双数据集对照实验**：
  - 说明：原生 `bf16` 的 `Qwen/Qwen3-32B` 仅权重就需要 ~65.6 GB，L4（24GB）和 A100-40GB 均放不下；实测当前 Colab 账号下 `A100 SHAPE_HIGHMEM` / `H100` / `G4` 均报 `Precondition check failed.`（已验证 `A100 SHAPE_STANDARD` 为 40GB）。需等 80GB+ 卡放开后再补做此对照。
  - 计划流程：
    1. 运行 `scripts/unit2/generate_traces.py --teacher Qwen/Qwen3-32B --samples-per-problem 4` 生成自建数据集，统计保留条数、覆盖题数与含报错轨迹比例；
    2. 使用与本次完全一致的 Full SFT 超参分别训练 `sft-official` 与 `sft-selfgen`；
    3. 同 Job 三模型配对评测（`Base` vs `sft-official` vs `sft-selfgen`），对比 `RESULT`、`[compare]` 95% CI、`recovery` 与 GSM8K 保持率。
- [ ] **下一步课程**：继续深入理解 Unit 2 的 5 道自测题或 `1 epoch vs 2 epochs` / 报错轨迹过采样消融，或准备进入后续 **Unit 3（On-policy Distillation）** / **Unit 4（RL / GRPO）**。
