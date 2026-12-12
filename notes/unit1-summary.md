# Unit 1 学习笔记与实验结论：Foundations（训练 Agent 的基础）

> 对应课程目录：[units/en/unit1/](../units/en/unit1/introduction.mdx) | 核心脚本：[evaluate.py](../scripts/unit1/evaluate.py)、[evaluate_retention.py](../scripts/unit1/evaluate_retention.py)
> 记录日期：2026-12-10

---

## 1. 核心认知：从“单轮回答”到“多轮轨迹”

后训练（Post-training）是指在预训练（及可选的 mid-training）之后，让模型学会遵循指令、调用工具和解决任务的所有训练阶段，三大主流方法依次是 **SFT（监督微调）**、**Distillation（蒸馏）** 和 **RL（强化学习）**。

普通聊天模型微调是一问一答（单条回复就是一个训练样本），而 Agent 是在**循环（Loop）**里工作：
1. 模型读题并输出一轮内容（文本 + 工具调用，如 `run_python`）；
2. 环境执行工具调用并返回结果或报错；
3. 模型读取结果决定下一步（修 bug、补测试或直接作答）；
4. 直到不再调用工具，或达到最大轮数（课程中为 6 轮）。

把训练对象从“单轮回答”变成“多轮轨迹”，会直接引入 **3 个新问题**：
- **部分文本不是模型写的**：工具返回（stdout / stderr）来自外部环境，模型应当“学会读”，而不是“学着生成它”。因此计算 loss 时必须通过 **Loss Mask** 跳过这些 token。
- **中间犯错与纠错很关键**：如果训练数据里全是“一把过”的完美轨迹，模型就学不会看懂报错并修复；如果从模型自己的 rollout 学，它才会遇到并学会修正自己的错。
- **结果往往最后才揭晓（Credit Assignment / 信用分配）**：单元测试只在最后一轮结束后运行，单一最终得分不会告诉你前面哪一步写得好、哪一步埋了雷。

---

## 2. 课程统一术语表

### 运行 Agent 相关（Agent = Model + Harness）
| 术语 | 含义 | 本课程代码对应 |
| :--- | :--- | :--- |
| **Model** | 纯 LLM，输入文本、输出文本，本身不能执行代码也没有跨轮记忆 | `Qwen/Qwen3-1.7B` |
| **Scaffolding** | 喂给模型的上下文脚手架：系统/任务提示词、工具描述、输出格式要求 | `TASK_TEMPLATE` 和 `TOOLS` |
| **Harness** | 驱动模型循环的外壳代码：调模型、派发工具、拼接上下文、控制终止 | `evaluate.py` 中的 `solve_one()` |
| **Environment** | Agent 交互的世界：维护状态、真正执行代码、最后运行隐藏测试判分 | 本地 `openenv` 的 `coding_env` 沙箱服务 |
| **Agent** | 模型加上让它能行动的一切（广义上 *Model + Harness*） | 整个代码求解系统 |

- **白盒 vs 黑盒 Harness**：Unit 2~5 用自己写的**白盒**循环（完全可见并控制每个 prompt/token）；Unit 6 涉及在 OpenCode 等**黑盒**产品 harness 里通过代理拦截请求做训练。
- **训练 Agent 的本质**：保持 Scaffolding、Harness 和 Environment 不变，**只更新 Model 的权重**，让它在同一个 Harness 里表现更好。

### 训练 Agent 相关
- **Rollout**：让 Agent 在一道题上从头跑到尾的一次完整执行。
- **Trajectory（轨迹）**：一次 Rollout 的完整记录（题目 + 每轮模型消息 + 每轮工具结果）。
- **Trace**：存盘/记录下来、准备用作训练数据的 Trajectory。
- **Reward（奖励）**：评价一次 Rollout 好坏的数值（本课程里即隐藏测试通过比例）。
- **Trainer**：消费轨迹（以及奖励或教师概率分布）并更新模型权重的训练代码（本课程基于 `TRL`）。

### 三大后训练方法在统一框架下的区别
- **SFT（Unit 2）**：由**更强教师模型**提前跑 rollout，筛选全通过的轨迹作为固定数据集，训练学生模仿助手轮次（训练时无 reward）。
- **Distillation（Unit 3）**：由学生写文本，教师模型对每个 token 给出概率分布，训练学生向教师分布靠拢。
- **RL / GRPO（Unit 4~6）**：由学生自己生成 rollout，环境给 reward，提高高分轨迹的概率并持续循环迭代。

---

## 3. Agent Trace 解剖与 Loss Mask

代码眼里看到的是结构化的 `messages`（`user` / `assistant` / `tool`）和 `tools` 列表；模型眼里看到的只是经 **Chat Template**（`tokenizer.apply_chat_template(..., enable_thinking=False)`）拼出的一整段纯文本：

1. **工具定义会被塞进 `system` prompt**，包裹在 `<tools></tools>` 里。
2. **工具调用本质就是普通文本**：模型输出 `<tool_call>{JSON}</tool_call>`，格式写错就会解析失败。
3. **工具返回会塞进一个 `user` 轮次**，包裹在 `<tool_response></tool_response>` 中。
4. **模板在不同轮次并不完全对称（Template Mismatch）**：Qwen3 关闭 thinking 时，推理阶段会在最新 prompt 末尾补空 `<think></think>`，而多轮历史渲染时可能只在最后一条或每条 assistant 轮次补。训练与推理必须保持 `enable_thinking=False`、系统提示和工具描述完全一致。

**Loss Mask 核心原则**：
- 只对 **assistant 轮次中模型自己生成的文本和工具调用**计算交叉熵 loss；
- 系统提示、用户输入、`<tool_response>`、角色标签和模板自动插入的空 `<think>` 块**全部 mask 掉**（它们仍保留在序列里作为上下文让模型读，但不算 loss）。

---

## 4. Agent 评测方法论（Evaluating Agents）

### 4.1 评测基本原则
- **Held-out 测试集**：使用 MBPP `sanitized` 的 257 道 `test` 题（训练绝不触碰）。
- **同款 Harness 控制变量**：换一个 harness 同一个模型得分可能从 62% 掉到 33%，因此评测时只能换模型。
- **主指标**：每道题隐藏测试通过比例的平均值（单题通常为 `0 / 0.33 / 0.67 / 1.0`）。

### 4.2 噪声（Noise）与降噪习惯
- 评测使用 `temperature=1.0`（与 RL 训练一致），随机性很大：官方对同一个未训练 `Qwen3-1.7B` 多次完整评测（257 题 × 3 遍），分数在 **`0.465 ~ 0.511`** 间波动（跨 Job 差到 **`0.05`** 都可能是纯噪声）。
- **降噪三板斧**：
  1. 题目数量要够多（257 题）；
  2. 每题多次采样取平均（`--num-samples 3`，共 771 次 rollout）；
  3. **同 Job 配对对比**：用 `--models Base Trained` 在同一次任务中评测两个模型，消除环境和批次噪声。

### 4.3 第二个指标：Recovery（报错恢复率）与统计陷阱
- 定义：在所有至少触发过一次工具报错（工具输出含 `Error` 或 `Traceback`）的 rollout 中，最终依然**全部通过隐藏测试**的比例。
- **两大注意事项**：
  1. **样本更少、波动更大**：训练后模型出错变少（分母可从 ~385 降到 ~200），二项标准误 $\sqrt{p(1-p)/n}$ 增大，不同 Job 间差 5~10 个百分点都可能是噪声。
  2. **难度选择偏差**：出错少的新模型，剩下的报错往往集中在最难的题上，本来就更难修好。因此 Recovery 必须和报错占比一起看。

### 4.4 如何解读 `[compare]` 行（配对差值 + Bootstrap 95% 置信区间）
```text
[compare] /models/grpo - Qwen/Qwen3-1.7B: +0.1582 [+0.1219, +0.1958], share of draws above 0 1.000, problems better/worse/tied 111/31/115
```
- **`+0.1582`**：逐题计算 `后模型分 - 前模型分`，再对 257 题求平均。
- **`[+0.1219, +0.1958]`**：对 257 道题的差值做 **5,000 次有放回重抽（Bootstrap）** 得到的 95% 置信区间。**判别规则只看是否包含 `0`**：
  - 整个区间 `> 0` → 显著变强；
  - 区间跨过 `0` → 无法区分（可能是噪声）；
  - 整个区间 `< 0` → 显著变差。
- **`share of draws above 0`**：5,000 次重抽中后模型胜出的比例（`1.000` 表示全胜，`0.500` 表示抛硬币）。
- **`problems better/worse/tied`**：逐题统计赢 / 输 / 平的题数。

### 4.5 遗忘检测（Retention vs Forgetting）
- 专项训练可能让模型在未训练领域退化（灾难性遗忘）。
- [`evaluate.py`](../scripts/unit1/evaluate.py) 测**主任务**（MBPP 多轮代码 + `run_python` 沙箱）；[`evaluate_retention.py`](../scripts/unit1/evaluate_retention.py) 测**通用能力保持**（GSM8K 前 500 道小学数学题，纯文本单轮无工具，同样用配对 Bootstrap 对比）。
- 官方对照示例：Unit 2 SFT 在数学上显著退步 `-0.042 [-0.061, -0.023]`，而 Unit 4 GRPO 为 `+0.004 [-0.010, +0.018]`（几乎无遗忘）。

### 4.6 进阶补充概念
- **Contamination（数据污染）**：公开老基准（如 MBPP 2021）可能被预训练见过，因此不要横向和别的论文直接比绝对分，只和自己的 Base 模型比相对增益。
- **`pass@k` vs `pass^k`**：`pass@k` 是 $k$ 次尝试里**至少 1 次**成功的概率（衡量上限）；`pass^k` 是 $k$ 次尝试**全部**成功的概率（衡量 Agent 线上可靠性）。
- **LLM-as-judge**：没有自动单元测试的任务可用裁判模型按明确 Rubric 打分，但需抽样人工核查并避免“自己判自己”。

---

## 5. Unit 1 实操实验记录（Colab T4 实测）

### 5.1 实验配置
- **目标模型**：`Qwen/Qwen3-1.7B`（未训练基座模型，`enable_thinking=False`）
- **运行环境**：Google Colab **Tesla T4 (16GB VRAM / 12GB RAM)**（尝试申请 A100 / L4 时返回 `Precondition check failed.`，自动回退至 T4）
- **T4 适配参数**（评测题目、prompt、工具、temperature=1.0、max_turns=6、max_tokens=2048 均与官方完全一致）：
  - `vllm serve` 增加 `--dtype half --gpu-memory-utilization 0.85 --max-model-len 4096`（T4 不支持原生 `bf16`）
  - 本地 `coding_env` uvicorn worker 由 `4` 调为 `2`，评测并发 `--concurrency 8`（防 12GB CPU RAM OOM）
  - 采样参数：`--num-samples 3 --print-samples 1`（257 题 × 3 = 771 次 rollout）

### 5.2 实测结果与官方基线对比
| 指标 | 本次 Colab T4 实测 | 官方 L4 参考基准 |
| :--- | :--- | :--- |
| **总评测耗时** | `35.1 min` | `10 ~ 15 min` |
| **显存占用（权重）** | `3.22 GiB`（fp16） | — |
| **平均得分 (`RESULT`)** | **`0.5426`** | `0.465 ~ 0.511`（均值 `0.490`） |
| **平均每轮长度** | `101` tokens（共 3,313 轮，截断 2 次） | `~104` tokens（截断 ~3 次） |
| **报错恢复率 (`recovery`)** | **`44.8%`**（`139 / 310`，有效记录 `741` 次） | `25.7% ~ 35.0%` |

### 5.3 两次核心实战发现（极佳的踩坑复盘）

#### 发现 1：`--max-model-len 4096` 意外触发重试机制导致分数偏高（+0.05 偏差）
- **现象**：日志中大量出现 `BadRequestError 400: maximum context length is 4096, requested 2048 output tokens and prompt has >= 2049 input tokens`，且 771 次 rollout 中有 30 次 3 轮重试全失败记为 0 分（故 recovery 统计总数为 `741` 而非 `771`）。
- **根因**：`evaluate.py` 的 `solve_with_retries()` 本意是捕获沙箱断连并从头重试最多 3 次；当某条多轮报错的轨迹上下文滚雪球超过 2048 token 时，触发 400 异常反而**意外获得了“清空上下文重新作答”的复活机会**，从而把本该得 0 分的死循环救活，系统性抬高了 `RESULT`（`0.5426` vs 官方 `0.490`）和 `recovery`（`44.8%` vs 官方 `~30%`）。
- **后续改进**：
  - `Qwen3-1.7B` 在 T4 上权重仅占 `3.22 GiB`，后续在 T4 上评测应将 **`--max-model-len` 设为 `8192`**，彻底消除 400 超长异常；
  - 严格遵守 Unit 1 评测原则：在 Unit 2 比较 `Base vs SFT` 时，必须在**同一个 Job、完全相同的参数（`--max-model-len 8192`）**下配对重跑两者。

#### 发现 2：真实失败轨迹剖析（算法对，但无视函数签名约束 → 0 分）
本次 `--print-samples 1` 抓到的真实 `score=0.00` 轨迹：
- **题目**：判断整数数组中是否存在重复元素；
- **Example test**：`assert test_duplicate(([1,2,3,4,5]))==False`（明确指定函数名为 **`test_duplicate`**）；
- **Qwen3-1.7B 实际行为**：
  1. 调用 `run_python` 定义了 **`def has_duplicate(arr): return len(arr) != len(set(arr))`**，并自行把测试改成 `assert has_duplicate([1,2,3,4,5]) == False`；
  2. 沙箱返回 `(no output, exit_code=0)`，模型误以为已完成并结束回答；
  3. 隐藏测试调用 `test_duplicate(...)` 全部失败，最终得 **`0.00`**。
- **启示**：未经过 Agent 后训练的小模型虽然具备基础写代码和调用工具的能力，但非常容易忽视 harness 规则和函数签名约定——这也正是 **Unit 2（SFT on agent traces）** 要解决的首要问题。

---

## 6. 下一步（进入 Unit 2）

- 阅读 [Unit 2: Supervised fine-tuning on agent traces](../units/en/unit2/introduction.mdx)；
- 在 Colab 上验证使用官方轨迹数据集 `training-agents-course/mbpp-teacher-traces` 做 SFT（T4 上使用 `--lora` + `fp16`，或有 A100 时跑全参），再用统一的 `--max-model-len 8192` 在同一任务中对比 `Base` 与 `SFT` 的 `[compare]` 配对结果。
