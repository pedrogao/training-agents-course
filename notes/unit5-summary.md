# Unit 5 学习笔记与实验结论：RL Environments（多轮真实环境与 OpenEnv）

> 对应课程目录：[units/en/unit5/](../units/en/unit5/introduction.mdx) | 核心脚本：[train_grpo_data.py](../scripts/unit5/train_grpo_data.py)、[evaluate_data.py](../scripts/unit5/evaluate_data.py)、[table_env/](../scripts/unit5/table_env/)
> 记录日期：2026-12-12

---

## 1. 核心原理：从“单轮打分函数”到“多轮真实环境”

Unit 1–4 的 MBPP 任务靠第 1 轮基本定胜负，因此单轮 RL/蒸馏就能拿高分；Unit 5 切换为真实 Kaggle 文件数据分析任务 **[SmolDataEnvs](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs)**（底座切换为 **`Qwen/Qwen3.5-2B`**），文件列名带星号、含缺失值或脏格式，Agent 必须**先探查数据 → 读 traceback 修正 → 调 `submit_answer` 交卷**（最多 10 轮）。

### 1.1 Environment 相比 Reward Function 多了什么？
1. **持久状态（State）**：整个 episode 内 Python/pandas 会话持续存活（第 1 轮加载的 `df` 第 4 轮仍在）。
2. **多工具动作（Tools）**：通过 MCP 暴露 `run_python` 和 `submit_answer`，每次调用返回观测（stdout/stderr）。
3. **环境内置隐蔽奖励（Reward）**：标准答案永远锁在服务端进程中，不进 prompt、日志或模型进程内存，提交后由确定性 grader 判 `1.0 / 0.0`。

### 1.2 OpenEnv 架构与真实 CPython 沙箱的 4 层防线
OpenEnv 用统一的 `reset()` / `step(action)` / `state()` WebSocket 协议解耦训练循环与环境服务（最小自定义示例见 `scripts/unit5/table_env`，仅 ~70 行代码）。由于 `pandas` 无法在受限解释器里正常运行，`data_analysis_env` 运行**真 CPython**，并靠 4 层纵深隔离防作弊与密钥泄露：
1. **每会话独立无特权 Linux 用户（`uid 61000+`）**：服务端以 root 启动并降权到独立 uid，隔离 `/proc`、训练进程 `HF_TOKEN` 和其他会话文件；
2. **网络隔离（Network Namespace + Seccomp 禁 Socket）**：断绝模型代码联网查 Kaggle 原题答案；
3. **超时与内存硬上限 + 环境变量白名单**（单次调用 30s 超时）；
4. **Python Audit Hook** 额外拦截越权文件访问与子进程。

### 1.3 `environment_factory` 接入 `GRPOTrainer` 与 3 个关键工程细节
- **协议映射**：`reset(**row)` 接收数据列启动会话，其余公开方法自动生成工具 Schema（由类型注解 + docstring 构建），`get_reward()` 在 episode 结束时判分并在 `finally` 关闭会话回收 worker 进程。
- **3 个极易踩的 Harness 对齐坑**：
  1. **`max_completion_length` 限的是整条多轮 episode**（模型轮次 + 工具输出总长，官方设 `8192`，单次工具输出截断 `2000` 字符）；
  2. **第 10 轮 `submit_answer` 陷阱**：TRL 到 `max_tool_calling_iterations=9` 后不再执行第 10 轮工具调用，需用一个权重为 `0` 的 `record_final_reply()` 在 `get_reward()` 之前捞出第 10 轮未执行的 `submit_answer` 或纯文本作答；
  3. **TITO（Token-In, Token-Out）与前缀保持模板**：多轮训练必须缓存采样出的原始 token ID 并追加 `tool-response delta`，绝不能把历史消息转回字符串再重新 tokenize。

### 1.4 官方对照结论与同步多轮瓶颈
- 在人工复核的 `eval_verified`（61 题 × 8 = 488 次/模型）上：
  - **Base `Qwen3.5-2B`**：`0.205`（`submit_answer` `34%`，纯文本 `8%`，超 10 轮未交卷 `58%`，报错 `84%`）；
  - **多轮 Episodes GRPO（40 步 / 1,280 episodes）**：Seed 42 **`0.279`（`+0.074 [+0.029, +0.121]`）**、Seed 43 **`0.264`（`+0.059 [+0.014, +0.105]`）**——双种子均显著胜出且纯文本作答降至 `0–0.4%`；
  - **单轮 First-Turn 对照**：Seed 42 `+0.072`，但 Seed 43 崩盘跌至 **`0.125`（`-0.080`）**（退化成 34% 纯文本短回复瞎猜）。
- **最大工程痛点**：同步多轮 GRPO 每步要死等 batch 里最慢的长尾巴 10 轮 episode，A100 跑 40 步就要 93–128 分钟 → 直接引出 **Unit 6（Async RL）**。

---

## 2. Unit 5 实操实验记录（Colab Tesla T4 16GB 多轮环境 GRPO 全链路）

### 2.1 沙箱验证与 T4 16GB 适配排坑复盘
1. **Colab 沙箱全通过**：`evaluate_data.py --check-env 2` 验证 Colab Linux 容器不仅支持 `uid 61000+` 多用户隔离，还原生具备完整的 **`network: isolated (namespace and seccomp)`**（比 HF Jobs 更高一级），所有逃逸探针全部被拦死。
2. **四个关键 T4 工程适配点**：
   - **LoRA + `fp16`**：`Qwen/Qwen3.5-2B`（Gated DeltaNet + Attention 混合架构）加载 `float16` + LoRA（`r=16, alpha=32, all-linear, lr=1e-5`）+ `flash-linear-attention==0.6.0` Triton 核；
   - **同进程 `vLLM colocate` + `sleep_mode` 显存精确卡位**：PyTorch 加载后剩余 `10.23 / 14.56 GiB`，`0.45` 导致 KV Cache 为 0、`0.82` 超出剩余显存，**`vllm_gpu_memory_utilization=0.65`（`9.46 GiB`）+ `vllm_enable_sleep_mode=True`** 完美通过 CUDA Graph 捕获与 KV Cache 分配，反向传播时 vLLM 休眠换出显存，全程零 OOM；
   - **跳过慢速 `in-loop eval`**：T4 上 `per_device_eval_batch_size=2` 串行评估单次耗 ~30 分钟，关闭 `in-loop eval` 直接改由 Stage 2 并行 `evaluate_data_t4.py` 评估，立省 ~90 分钟；
   - **匿名 429 绕过**：`eval_verified@v1.1` 已通过 `EVAL_VERIFIED_SHA256` 校验，跳过无 token 重复列桶，避免匿名限流报错。

### 2.2 Stage 1 训练日志（7 步完整多轮 GRPO，`80.0 min` 触发 `70 min` 时间预算安全收尾）
配置：`2 题/步 × 8 采样 = 16 条完整多轮 episode/步`，`max_completion_length=6144`，`max_tool_calling_iterations=9`：

| 步数 | `reward` | `zero_std` | `ended_submit` | `ended_text` | `out_of_turns` | 工具调用数 | 触发报错 | 均长 (tok) | 单步耗时 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `0.000` | `1.0` | `12.5%` | `6.3%` | `81.3%` | `4.94` | `81.3%` | `2,406` | `843s`（含 Triton 调优） |
| 2 | `0.188` | `0.5` | `37.5%` | `0.0%` | `62.5%` | `5.94` | `75.0%` | `2,380` | `603s` |
| 3 | `0.313` | `0.5` | `12.5%` | `37.5%` | `50.0%` | `5.19` | `75.0%` | `2,067` | `638s` |
| 4 | `0.313` | `0.5` | `31.3%` | `12.5%` | `56.3%` | `4.19` | `50.0%` | `2,515` | `666s` |
| 5 | `0.313` | `0.5` | `37.5%` | `6.3%` | `56.3%` | `5.31` | `75.0%` | `1,873` | `548s` |
| 6 | `0.000` | `1.0` | `43.8%` | `0.0%` | `56.3%` | `6.69` | `81.3%` | `2,452` | `665s` |
| 7 | `0.250` | `0.5` | `18.8%` | `12.5%` | `68.8%` | `5.94` | `93.8%` | `3,082` | `729s` |

- 7 步共跑了 `112` 条多轮 episode（`14` 道 Kaggle 题，其中 2 步 `zero_std=1.0`，实际有效梯度更新仅 **5 步**，约为官方 1,280 条 episode 的 **1/11**），训练结束后顺利 `merge_and_unload()` 落盘。

### 2.3 Stage 2 同 Job 配对评测（`eval_verified` 61 题 × 4 = 244 次/模型，`--dtype half --max-model-len 12288`）

| 模型（`Qwen/Qwen3.5-2B`） | 耗时 | 总得分 (95% CI) | Easy / Med / Hard | `submit_answer` | 纯文本作答 | 超 10 轮未交卷 | 触发报错 / 恢复率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base`（未训练）** | `65.9 min` | **`0.1598`** `[0.0984, 0.2295]` | `0.500 / 0.136 / 0.029` | `76/244` (`31.1%`) | `25` (`10.2%`) | `142` (`58.2%`) | `85.2%` / `12.5%` |
| **`episodes`（T4 仅 7 步）** | `64.1 min` | **`0.1721`** `[0.1066, 0.2418]` | `0.528 / 0.157 / 0.015` | **`100/244` (`41.0%`)** | `30` (`12.3%`) | **`114` (`46.7%`)** | **`81.1%` / `13.6%`** |

```text
[compare] episodes - base: +0.0123 [-0.0492, +0.0697], share of draws above 0 0.632, tasks better/worse/tied 13/11/37
```

### 2.4 三条极其真实的实战洞察
1. **哪怕只更新 5 个有效步，多轮交卷习惯已立竿见影改变**：
   - `submit_answer` 提交率从 `31.1%` 猛涨到 **`41.0%`**（直接追平官方 40 步 A100 的 `41%`！），超 10 轮未交卷比例从 `58.2%` 降到 **`46.7%`**（减少 11.5 个百分点），平均轮数从 `8.0` 降到 `7.4`。
2. **为什么总分净增 `+0.0123` 置信区间跨 0（没有达到显著）？**
   - 仅仅 5 个有效梯度步（112 条 episode，官方的 1/11）能迅速教会**“别超时、记得交卷”的浅层行为习惯**，但还来不及显著提升**深层 pandas 数据分析正确率**（`miss` 从 `59` 涨到 `87`；抽样日志里模型用 `value_counts().sort_index()` 按字母排序错把 `'3DO'` 当成游戏最多的发行商交了上去，而正确答案是 `'Electronic Arts'`）。这也直观验证了 Unit 5 评测方法论：**看懂配对 95% CI 与“如何结束的（`ended_by`）”比单看一个点估计重要得多！**
3. **切身体会同步多轮 RL 的最大痛点**：
   - 每步 16 条长多轮 episode 在 T4 上耗 ~10–11 分钟，大部分时间都在等最后 1~2 条打满 10 轮的长尾巴 episode，GPU 大量空转——这正是 **Unit 6：Harnesses and Scale（异步 RL + 黑盒 Harness 训练）** 要彻底解决的核心问题！
