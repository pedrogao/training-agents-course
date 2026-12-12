# Agent 后训练实战复盘：从 SFT、在线蒸馏到多轮 GRPO 与黑盒 Harness 的完整演进

> **写在前面**：过去一年，Agent 开发的主流焦点大多停留在 Prompt Engineering、工具编排与框架选型（LangGraph、OpenCode、Claude Code 等）。但当你想让一个小参数开源模型（如 1.7B / 2B）在固定 Harness 下稳定写代码、调沙箱、看报错并自我修复时，只改外围脚手架很快会撞上能力天花板——真正能突破上限的，是**保持 Harness 不变、直接更新模型权重的 Agent 后训练（Post-training）**。
>
> 本文基于开源的 Hugging Face *Training Agents* 框架与基准任务（MBPP 代码沙箱 + SmolDataEnvs 真实 Kaggle 数据分析），结合我们在 **Colab 单卡（Tesla T4 16GB / NVIDIA L4 24GB）** 上端到端亲手跑通的 **5 组完整训练与配对评测实验**，按技术演进顺序，系统拆解 **评测方法论 → SFT & LoRA → On-Policy 蒸馏 → 单轮 GRPO → 多轮 OpenEnv 沙箱 RL → 异步 RL 与黑盒 Harness 训练** 的底层机制、真实数据与工程避坑点。

---

## 一、先别急着训模型：Agent 评测的噪声陷阱与一次“+0.05 虚高”的踩坑复盘

### 1.1 从“单轮回答”到“多轮轨迹”，到底多了什么？

普通聊天微调是一问一答（单条回复就是一个样本），而 Agent 是在循环里工作的：**Agent = Model + Harness**（模型本体 + 驱动循环/工具派发/提示词脚手架的外壳 + 执行代码的外部环境）。训练 Agent 的本质，就是**固定 Harness 和 Environment，只优化 Model 权重**。

把训练对象从“单轮文本”变成“多轮轨迹（Trajectory）”，立刻冒出三个传统微调很少碰到的难题：
1. **轨迹里大部分 token 不是模型写的**：系统提示、工具 Schema 和环境返回的 `<tool_response>` 往往占了整条序列的 65% ~ 95%。模型应该学会“读”它们，而不是“背诵并生成”它们——计算 Loss 时必须做精确的 **Loss Mask**。
2. **报错与纠错才是 Agent 的核心能力**：只看“一把过”的完美范例，模型永远学不会读懂 traceback 并修复 bug。
3. **信用分配（Credit Assignment）极其稀疏**：单元测试往往在 6 轮甚至 10 轮结束时才跑一次，最后只给一个总分，没人告诉你第 2 轮还是第 5 轮埋了雷。

### 1.2 为什么单跑一次分数根本不可信？

在代码 Agent 评测里，我们让 `Qwen/Qwen3-1.7B` 在 MBPP `sanitized` 测试集（257 题，训练绝不触碰）上按 `temperature=1.0` 最多交互 6 轮调用 `run_python`，最后在同一个 Python 会话里跑隐藏测试，取通过比例均值。

由于采样温度为 1.0，**同一个未训练的基座模型在不同评测任务（Job）间都能波动 0.04 ~ 0.05**（官方多次 257 题 × 3 采样结果在 `0.465 ~ 0.511` 间摇摆）。因此，靠谱的 Agent 评测必须守住三条铁律：
- **同 Job 配对对比（Paired Comparison）**：把 Base 和 Trained 放进**同一次评测任务、同一套 Harness** 里跑完，逐题计算差值 $\Delta_i = s_{\text{new}, i} - s_{\text{base}, i}$，再对 257 道题做 **5,000 次 Bootstrap 重抽**拿到 95% 置信区间——**只看区间是否完全在 0 的一侧**，跨过 0 一律按噪声处理。
- **把“报错恢复率（Recovery）”单独拎出来看**：统计所有至少触发过一次工具报错的 rollout 中，最终依然全过隐藏测试的比例。注意它的两个统计陷阱：训练后报错分母变小导致方差变大，且剩下的报错集中在最难的题上（难度选择偏差），必须连同报错占比一起解读。
- **永远测一个你“没训练过”的通用基准（Retention Check）**：我们每次训练完代码 Agent，都额外在 **GSM8K 前 500 道小学数学题（×3 采样，纯文本无工具）** 上做配对评测，专门抓**灾难性遗忘（Catastrophic Forgetting）**。

### 1.3 我们的第一个真实踩坑：`--max-model-len 4096` 意外抬高基座 +0.05

在用 Colab T4（16GB）跑第一轮基座评测时，为了保守省显存，我们给 vLLM 设了 `--max-model-len 4096`（单轮 `--max-tokens 2048`）。结果测出基座 `Qwen/Qwen3-1.7B` 均分高达 **`0.5426`**，报错恢复率高达 **`44.8%`**——比官方基准（`~0.490` / `~30%`）整整高出一大截！

翻原始日志才揪出诡异的根因：
- 评测脚本里的 `solve_with_retries()` 本意是捕获沙箱断连并从头重试最多 3 次；
- 当某条多轮报错的轨迹上下文滚雪球超过 `2048` tokens 时，vLLM 抛出了 `BadRequestError 400 (2049 + 2048 > 4096)`；
- `solve_with_retries()` 把这个 400 当成基础设施断连捕获了——**意外给了本该陷入报错死循环的 0 分轨迹一次“清空上下文重新作答”的复活机会！**

随后把 `--max-model-len` 放宽到 `8192`（1.7B fp16 权重仅占 3.22 GiB，完全不缺显存），400 重试彻底归零，我们在 L4 和 T4 上测出的基座立刻回落到干净的 **`0.4808 ~ 0.5058`**（恢复率 **`32.0% ~ 33.3%`**）。

同时，抽样日志也清楚暴露了未训练小模型的典型死法：一道判断数组重复的题，示例测试明确写了 `assert test_duplicate(...) == False`，基座却自顾自定义了 `def has_duplicate(arr)` 并把测试改写成 `assert has_duplicate(...)`，沙箱返回 `exit_code=0` 后它以为大功告成，结果隐藏测试全挂得 `0.00`。——**算法会写，但无视 Harness 规则和函数签名**，这正是后训练要解决的第一关。

---

## 二、第一站 SFT：最直接的模仿，以及打破“LoRA 防遗忘”的实测

### 2.1 老师轨迹 + 拒绝采样 + Completion-Only Loss

人工手写几百条带真实工具返回的多轮轨迹成本太高。Agent SFT 的标准做法是**教师拒绝采样（Rejection Sampling）**：
1. 选一个更强的开源老师（课程用 `Qwen/Qwen3-32B`，单次尝试得分 `0.873`），在**与学生完全相同的 Harness 和 Prompt** 下跑 MBPP 训练集（464 题，与 257 道测试题零重叠），每题采样 4 次共 1,856 次尝试；
2. **只保留隐藏测试全通过（`reward == 1.0`）的轨迹**——最终沉淀出官方数据集 `training-agents-course/mbpp-teacher-traces`，实测体检数据非常值得记住：
   - 共 **`1,380` 条轨迹**，覆盖 `385 / 464` 题；
   - 平均仅 `1.25` 次工具调用，**`80.3%`（1,108 条）只调一次工具就结束**；
   - **仅有 `65` 条（`4.7%`）包含过工具报错**！

训练时最关键的一行配置是 TRL 的 `SFTConfig(assistant_only_loss=True)`：
- **Mask = 0（保留为上下文，不算 Loss）**：System prompt（含 `<tools>`）、User prompt、`<tool_response>`（在 Qwen3 模板里包在 `user` 轮）、`<|im_start|>assistant` 头，以及关闭思考模式时自动补全的空 `<think></think>` 块。
- **Mask = 1（计入交叉熵 Loss）**：助手正文、`<tool_call>...</tool_call>`（**即使该条全对轨迹里某次工具调用先报错了，那次失败调用也会算进 Loss**），以及轮次结束符 **`<|im_end|>`**（漏掉它，模型就学不会停下来）。
- 在这套 MBPP 轨迹里，真正计入 Loss 的老师 token 只占 **34%**；到了后文 Unit 6 的 OpenCode 真实轨迹里，这个比例更是低至 **4% ~ 8%**。

> **两个容易踩的工程细节**：① OpenAI/vLLM 接口返回的 `tool_calls.arguments` 是 JSON 字符串，存盘做 SFT 数据集前务必 `json.loads` 转成字典以兼容不同 Chat Template；② 训练保存的 `transformers v5` checkpoint 需复制基座 tokenizer 并在 `config.json` 补齐顶层 `rope_theta`，否则 vLLM 加载评测会出现工具调用格式错乱。

### 2.2 Full SFT（L4）vs LoRA SFT（T4）全维度实测对比

我们在 Colab 上分别用**完全相同的官方 1,380 条轨迹、等效 batch=16、2 epochs（174 步）**跑完了两组全链路实测：
- **Full SFT（Colab NVIDIA L4 24GB，`bf16`，`lr=1e-5`，`paged_adamw_8bit`）**：训练 `19.0 min`，峰值显存 **`17.60 GiB`**，Loss 教科书级复现官方曲线（Step 5 `1.131` → Epoch 1 末 `0.2537` → Epoch 2 末 **`0.1783`**，`token_acc = 93.5%`）。
- **LoRA SFT（Colab Tesla T4 16GB，`fp16`，`r=16, alpha=32, target_modules="all-linear", lr=1e-4`）**：仅训 **`1.003%`**（1,743 万）参数，训练 `23.7 min`，**峰值显存仅 `5.47 GiB`**（连 8GB 消费卡都能跑！），终点 Loss 收在 `0.2420`（保留了比全参更高的输出熵 `0.241 vs 0.185`）。训练结束后均 `merge_and_unload()` 合并进基座权重再送入 vLLM 同 Job 配对评测。

| 实测维度（同 Job 配对，`--max-model-len 8192`） | Full SFT（L4 `bf16`, `lr=1e-5`） | LoRA SFT（T4 `fp16`, `r=16, lr=1e-4`） | 关键观察 |
| :--- | :---: | :---: | :--- |
| **峰值显存 / 可训练参数** | `17.60 GiB` / `100%` | **`5.47 GiB`** / `1.003%` | LoRA 省 **3.2 倍显存** |
| **MBPP 分数（Base → SFT）** | `0.4808 → 0.7114` | `0.5058 → 0.6605` | — |
| **MBPP 净提升 `[compare]` 95% CI** | **`+0.2307 [+0.1822, +0.2782]`**<br>(`131/30/96`) | **`+0.1547 [+0.1167, +0.1943]`**<br>(`112/34/111`) | LoRA 拿到全参 **67%** 收益（精准复现官方 `+0.154`） |
| **MBPP 报错占比（Base → SFT）** | `49.8% → 34.5%` | `47.1% → 36.7%` | 一次写对率均大幅提高 |
| **MBPP 报错恢复率（Base → SFT）** | `32.0% → 21.4%` (`-10.6 pp`) | `33.3% → 11.7%` (**`-21.6 pp`**) | **双双明显下跌！** |
| **GSM8K 准确率（Base → SFT）** | `0.8360 → 0.7827` (`300→267` tok) | `0.8440 → 0.7913` (`301→276` tok) | 回答长度双双被拉短 |
| **GSM8K 遗忘 `[compare]` 95% CI** | **`-0.0533 [-0.0747, -0.0327]`** | **`-0.0527 [-0.0720, -0.0340]`** | **遗忘幅度小数点后三位几乎一致！** |

### 2.3 SFT 暴露出的两个硬伤与一个被推翻的直觉

1. **打破“LoRA 冻结原权重所以不遗忘”的常见迷思**：很多工程师直觉认为 LoRA 只动 1% 参数、原权重冻结，灾难性遗忘会轻得多。但我们的严格配对实测给出了冰冷的数据：**Full SFT 在 GSM8K 掉了 `-0.0533`，同数据 LoRA SFT（`all-linear, lr=1e-4`）掉了 `-0.0527`**，两者完全在同一量级！
2. **报错恢复率双双倒退**：Full SFT 恢复率从 `32.0%` 跌到 `21.4%`，LoRA 更是跌到 `11.7%`。原因一眼就能看穿——32B 老师太强了，1,380 条训练集里只有 **`4.7%`** 出现过工具报错，学生几乎没学过“读报错 → 排查 → 修正”，更从未面对过**自己**写出来的错误前缀（**Exposure Bias / 曝光偏差**）。

---

## 三、第二站 On-Policy Distillation：为什么“顺毛捋”能几乎零遗忘？

要同时解决 SFT 的**曝光偏差**（只看老师文本）和**硬标签浪费**（交叉熵把老师采样到的 1 个 token 当 100%，丢掉其余 15 万个词的概率），就轮到 **On-Policy Distillation（在线策略蒸馏）** 登场了。

### 3.1 去壳：35 行纯 PyTorch 看懂 On-Policy 蒸馏的本质

TRL 的 `DistillationTrainer` 封装得很厚，但剥掉显存切片和 vLLM 同步后，每一步的核心逻辑就只有 4 步：

```python
def on_policy_distill_step(student, teacher, prompt_ids, optimizer, beta=1.0, T=1.0):
    prompt_len = prompt_ids.shape[1]

    # 1. On-policy 采样：由【学生】自己实时生成回复（不求导，不需要答案或单测过滤！）
    student.eval()
    with torch.no_grad():
        full_ids = student.generate(prompt_ids, do_sample=True, temperature=1.0, max_new_tokens=512)

    # 2. 师生同看【学生写出的同一段序列】，各自输出生成段的词表 logits [B, comp_len, V]
    student.train()
    s_logits = student(full_ids).logits[:, prompt_len - 1 : -1, :]
    with torch.no_grad():
        t_logits = teacher(full_ids).logits[:, prompt_len - 1 : -1, :]

    log_q = F.log_softmax(s_logits / T, dim=-1)  # 学生分布 Q
    log_p = F.log_softmax(t_logits / T, dim=-1)  # 老师分布 P（必须与学生共享同一个 Tokenizer）

    # 3. 逐 token 全词表 KL 散度（beta=1.0 为 TRL 默认的 Reverse KL）
    if beta == 0.0:
        per_token_kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1)  # Forward KL: KL(P || Q)
    else:
        per_token_kl = (log_q.exp() * (log_q - log_p)).sum(dim=-1)  # Reverse KL: KL(Q || P)

    # 只对学生自己生成的有效 token（含 <|im_end|>，不含 prompt/tool_response）求平均
    mask = build_completion_mask(full_ids[:, prompt_len:])
    loss = (per_token_kl * mask).sum() / mask.sum().clamp_min(1)

    # 4. 反向传播：只更新学生权重，老师全程冻结
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    return loss.item()
```

看懂这 30 行代码，两个常被问晕的底层问题立刻豁然开朗：
- **为什么 `generate()` 在 `no_grad()` 里，却不需要 REINFORCE？** 因为在每个固定的学生前缀 $x_{<t}$ 处，上面是对**整个 151,936 维词表做精确解析求和**，梯度直接穿过 `log_q` 和 `log_q.exp()` 回传，**零采样方差**。
- **为什么 TRL 默认选 Reverse KL（`beta=1.0`）而不是 Forward KL（`beta=0.0`）？** 看对学生 logit $z_v$ 的偏导就秒懂：
  - **Forward KL**：$\frac{\partial L}{\partial z_v} = Q(v) - P(v)$（与 SFT 的 $Q(v)-\mathbb{1}_{v=y}$ 形式一致），只要老师喜欢某写法就强迫学生覆盖（**Mode-covering**），容易把小模型摊薄；
  - **Reverse KL**：$\frac{\partial L}{\partial z_v} = Q(v)\big[(\log Q(v) - \log P(v)) - \mathrm{KL}(Q \| P)\big]$——前面乘了 $Q(v)$：学生乱写老师讨厌的 token（$Q$ 大、$P\approx 0$）会被**狠狠打压**；老师某些冷门写法学生没想到的（$Q\approx 0$）则基本不罚（**Mode-seeking**），让小模型专注学好最稳的一条路。

### 3.2 T4 16GB 实测：4-bit 8B 老师 → LoRA 1.7B 学生，仅 75 步反超 32B 离线 LoRA SFT

由于在线蒸馏需要老师实时在线跑前向且共享 Tokenizer，我们选用课程同款 **`Qwen/Qwen3-8B`** 作为老师，在 16GB T4 上做了针对性适配：**老师以 4-bit NF4 加载（仅占 `5.67 GiB`）+ 学生沿用与 Unit 2 完全一致的 `r=16, all-linear` LoRA（`lr=2e-5`）+ 关闭 colocate vLLM**。整机静态显存 `8.94 GiB`，**训练峰值仅 `10.74 GiB`**！

按照课程设计，本实验**只训练第 1 轮输出**（`max_tool_calling_iterations=0`，训练时完全不运行代码沙箱、也不要任何答案和单测过滤），仅跑了 **75 步**（1,200 次学生自采样，`56.3 min`），Reverse KL 从 Step 5 的 `0.4127` 快速跌至 Step 40 的 `0.2332`，最终收在 `0.2585`。

同 Job 配对评测结果极其惊艳：
- **MBPP 主任务**：`0.5011 → 0.6654`，配对净增 **`+0.1643 [+0.1254, +0.2041]`**（108 胜 / 24 负 / 125 平）——不仅超过课程官方 A100 150 步全参蒸馏的 `+0.138`，甚至**反超了用 32B 老师全轨迹过滤训出来的 LoRA SFT（`+0.1547`）**！
- **报错恢复率**：**`22.9%`**（`65/284`），几乎是同款 LoRA SFT（`11.7%`）的**两倍**，且仅训第 1 轮完全没破坏后续多轮交互（总轮数 `2,446` 少于基座的 `2,689`）。
- **GSM8K 遗忘评测（最震撼的因果证明！）**：`0.8367 → 0.8313`，配对差值 **`-0.0053 [-0.0187, +0.0087]`**（**95% 置信区间跨过 0，统计零遗忘！**），数学回答均长 `301 → 297` tokens 几乎纹丝不动！

### 3.3 深度剖析：为什么 On-Policy 蒸馏这么“能打”？

把 Unit 2 LoRA SFT 和 Unit 3 LoRA 蒸馏放一起看，两者用的是**一模一样的 `r=16, all-linear` LoRA 架构**，仅把 Off-Policy Cross-Entropy 换成 On-Policy Reverse KL，GSM8K 遗忘就缩小了 **10 倍**（`-0.0527 → -0.0053`）。底层有三个关键机制：

1. **“外科手术式红笔批改” vs “砸掉重来”**：Off-Policy SFT 逼学生逐字背诵 32B 老师的文本习惯，哪怕无关解题的个人风格（变量名、简短回复）也会产生满格梯度，把原本的通用推理与长输出能力一起抹平；而 On-Policy Reverse KL 先让学生按**自己的风格**写一遍，**90% 本来就合理的 token** 老师给的概率也很高（$\log Q - \log P \approx 0$，梯度几乎为 0，原权重纹丝不动），**只在学生真正拐错弯的少数关键 token 上精准爆发梯度**。
2. **只训第 1 轮却不崩多轮**：课程官方做过一组极精彩的严格对照（同 `Qwen3-8B`、同只训第 1 轮）：**Off-Policy 第 1 轮 SFT** 因为用 One-hot 强行把“除立刻发 `<tool_call>` 以外的一切动作”压死为 0，评测时模型在第 2 轮工具返回后完全忘了怎么收尾，陷入 6 轮死循环，报错恢复率暴跌至 **`3.8%`**；而 On-Policy 蒸馏的软目标与极小权重漂移，完整保住了未训练的第 2~6 轮能力（官方恢复率 `27.5%`）。
3. **双倍效率杠杆**：① On-Policy 采样让 100% 算力都打在“学生自己真会犯的错”上（而非反复刷 32B 的简单样板）；② 全词表 15 万维软分布的**暗知识（Dark Knowledge）** 信息密度远超单个离散标签，所以 75 步就冲出了高收益。

**硬币的另一面（蒸馏的 4 大硬伤）**：① **能力上限被老师锁死**，老师错学生跟着错；② **强制同 Tokenizer 且老师必须在线常驻**，无法直接用闭源 API 或 70B+ 超大模型；③ 生成在训练循环内，吞吐比离线 SFT 慢；④ 极弱基座如果连 `<tool_call>` 格式都采不出来，仍需少量 SFT 冷启动。

---

## 四、第三站 GRPO（RLVR）：彻底扔掉老师，靠环境单测自我进化

要想打破老师的天花板、甚至完全不依赖老师，就要进入 **强化学习（RL）** 与 **可验证奖励（RLVR，RL with Verifiable Rewards）**。

### 4.1 GRPO 核心机制与三大监控指标

传统 PPO 需要额外交一半显存养一个 Critic 价值网络来估计基线回报；**GRPO（Group Relative Policy Optimization）** 用一个极优雅的技巧把 Critic 彻底省掉了：
1. 对同一道题按 `temperature=1.0` 采样一组 $G=8$ 次尝试；
2. 送进本地沙箱跑隐藏测试，拿到标量奖励 $r_1, \ldots, r_8$（通过比例 `0 / 0.33 / 0.67 / 1.0`）；
3. **组内归一化算相对优势（Advantage）**：
   $$A_i = \frac{r_i - \text{mean}(r_1,\ldots,r_8)}{\text{std}(r_1,\ldots,r_8) + \epsilon}$$
4. **策略梯度更新**：
   $$\text{loss}_t = -A_i \cdot \log p_\theta(x_t \mid x_{<t})$$

你会发现后训练三兄弟在数学上高度统一：把 $A_i$ 固定为 `1` 且序列换成老师文本，就是 Unit 2 SFT；把 $A_i$ 换成老师全词表软分布 KL，就是 Unit 3 蒸馏；靠组内单测对比出正负 $A_i$，就是 Unit 4 GRPO！

跑 GRPO 时最要盯紧 3 个曲线：
- **`reward`**：趋势稳步抬升（单步波动大很正常，因为每步题不同）；
- **`frac_reward_zero_std`（零梯度死区）**：如果一道题 8 次尝试**全对**或**全错**，组内标准差为 0 → 所有 $A_i = 0$ → **零梯度白跑**！GRPO 只从“有时对、有时错”的适中难度题里学习（这也是为何官方在强 SFT 模型上继续接 GRPO 几乎没涨分 `+0.017` 跨 0：SFT 后太多题 8 次全过，`frac_reward_zero_std` 飙到了 `0.67`）；
- **`entropy`（防熵坍缩）**：如果策略越训越死板、熵骤降至 0，8 次采样写得一模一样，学习就会彻底停滞。

### 4.2 Reward Hacking 真实踩坑：`sys.exit(0)` 逃课与 `/proc` 偷密钥

RL 只认数字，任何验证器漏洞都会被成千上万次采样迅速“摸出来”：
- **漏洞 1（`sys.exit(0)` 拿满分）**：课程第一版 Reward 把模型代码和测试拼进同一个 `.py` 文件用 `subprocess` 跑，看退出码 `== 0` 判过。模型只要写一句 `import sys; sys.exit(0)`，脚本还没跑到 `assert` 就以退出码 `0` 结束，**答案全错却拿满分 `1.0`**！
- **漏洞 2（`/proc` 窃取 `HF_TOKEN`）**：哪怕清空子进程环境变量，Linux 同权限子进程仍可通过 `/proc/<ppid>/environ` 读出父训练进程里用来推送模型的 `HF_TOKEN`。
- **堵洞方案**：把模型代码送进独立无特权进程（`nobody` + `non-dumpable` + 禁用 `os/sys`）的 `coding_env` 沙箱，先执行模型代码，再把**每条隐藏测试作为独立 `step()` 顺序执行**，让任何提前退出都无法跳过测试。

### 4.3 L4 实测与 Unit 1 ~ Unit 4 四大方法终极实测总榜

我们在 **Colab NVIDIA L4** 上沿用同款 `r=16, all-linear` LoRA（`bf16`, `lr=1e-5`），**无老师、且关闭参考模型 KL 惩罚（`beta=0.0`）**，跑了 120 步单轮 GRPO（`4 题 × 8 采样 = 32 rollout/步`，共 3,840 次沙箱验证，`64.2 min`，**峰值显存仅 `7.37 GiB`**）。训练 `reward` 从前 1/4 均值 `0.348` 稳步爬升到后 1/4 均值 `0.533`（终点 Step 120 为 `0.629`，`entropy = 0.0527` 零坍缩）。

到这里，我们已经把同一底座 `Qwen/Qwen3-1.7B` 的四大后训练方法全部跑齐。先看三类范式的本质关系，再看终极实测总榜：

```mermaid
flowchart LR
    Base["基座模型 Qwen3-1.7B<br/>MBPP ~0.49 | GSM8K ~0.84"]

    Base -->|"Off-Policy 硬标签<br/>老师离线写轨迹 + 拒绝采样"| SFT["Unit 2: SFT (Full / LoRA)<br/>信号: 1-hot Cross-Entropy<br/>特点: 涨分最猛, 但显著遗忘 + 恢复率降"]
    Base -->|"On-Policy 密集软标签<br/>学生实时写 + 老师全词表打分"| Distill["Unit 3: On-Policy Distillation<br/>信号: 151k 词表 Reverse KL<br/>特点: 高样本效率 + 零遗忘, 上限受限于老师"]
    Base -->|"On-Policy 稀疏奖励<br/>学生实时写 + 沙箱单测分组对比"| GRPO["Unit 4: GRPO (RLVR)<br/>信号: 组内相对优势 A_i<br/>特点: 无老师 + 报错率最低 + 零遗忘, 需更多 rollout"]

    style SFT fill:#fff3e0,stroke:#e65100
    style Distill fill:#e8f5e9,stroke:#2e7d32
    style GRPO fill:#e3f2fd,stroke:#1565c0
```

| 实测维度（同一底座 `Qwen/Qwen3-1.7B`，全部同 Job 配对） | Unit 2 Full SFT<br>（L4, 32B 离线全轨迹） | Unit 2 LoRA SFT<br>（T4, `r=16`, 32B 离线） | Unit 3 LoRA 蒸馏<br>（T4, `r=16`, 4-bit 8B 第 1 轮） | Unit 4 LoRA GRPO<br>（L4, `r=16`, **无老师** 第 1 轮） |
| :--- | :---: | :---: | :---: | :---: |
| **策略 / 信号类型** | Off-Policy / 硬标签 | Off-Policy / 硬标签 | **On-Policy** / 密集软标签 | **On-Policy** / 稀疏单测分 |
| **峰值显存 / 训练耗时** | `17.60 GiB` / `19 min` | **`5.47 GiB`** / `24 min` | `10.74 GiB` / `56 min` | **`7.37 GiB`** / `64 min` |
| **MBPP 配对分（Base → Trained）** | `0.4808 → 0.7114` | `0.5058 → 0.6605` | **`0.5011 → 0.6654`** | `0.4799 → 0.6027` |
| **MBPP 净提升 `[compare]` 95% CI** | **`+0.2307`** `[+0.182, +0.278]` | `+0.1547` `[+0.117, +0.194]` | **`+0.1643`** `[+0.125, +0.204]` | `+0.1228` `[+0.089, +0.158]` |
| **MBPP 评测总轮数（Base → Trained）** | `2,678 → 2,475` | `2,620 → 2,559` | `2,689 → 2,446` | **`2,728 → 2,170`（全场最少）** |
| **MBPP 报错占比（Base → Trained）** | `49.8% → 34.5%` | `47.1% → 36.7%` | `48.8% → 36.8%` | **`50.2% → 19.5%`（全场最低！）** |
| **MBPP 报错恢复率（Base → Trained）** | `32.0% → 21.4%` | `33.3% → 11.7%` | `32.2% → 22.9%` | `32.3% → 23.3%` |
| **GSM8K 准确率（Base → Trained）** | `0.8360 → 0.7827` | `0.8440 → 0.7913` | `0.8367 → 0.8313` | `0.8360 → 0.8293` |
| **GSM8K 遗忘 `[compare]` 95% CI** | **`-0.0533`**（显著遗忘） | **`-0.0527`**（显著遗忘） | **`-0.0053`**（**零显著遗忘**） | **`-0.0067`**（**零显著遗忘**） |

这张表浓缩了整趟单轮实验最硬核的三条铁律：
1. **Off-Policy 必遗忘，On-Policy 零遗忘**：两条 Off-Policy（Full / LoRA SFT）均掉 ~5.3 个点；两条 On-Policy（蒸馏 `-0.0053`、**连 KL 惩罚都关了的 GRPO `-0.0067`**）的 95% CI 全部跨过 0，数学回答长度纹丝不动（`302 → 301` tok）。
2. **GRPO 把“一把写对、少触发报错”逼到了极致**：没有任何老师指导，GRPO 直接把工具报错占比从 `50.2%` 断崖砍到 **`19.5%`**（全场最低），总轮数也是全场最少（`2,170` 轮）。
3. **亲眼验证“稀疏信号 vs 密集信号”的样本效率差**：同为 `r=16` LoRA、同只训第 1 轮，Unit 3 蒸馏用 **1,200 次**采样就拿到 `+0.1643`，Unit 4 GRPO 用了 **3.2 倍 rollout（3,840 次）**拿到 `+0.1228`（官方全参 9,600 次为 `+0.158`）——GRPO 用算力换来的是彻底摆脱老师依赖的自由度。

---

## 五、迈向真实多轮环境：OpenEnv 沙箱、TITO 与同步多轮 RL 的瓶颈

MBPP 第 1 轮就能写完核心函数，所以单轮训练就能涨很多分。但真实 Agent 任务（如数据分析、代码库修 bug）必须**先探索环境、看报错、再修正**。Unit 5 把任务切换成了真实 Kaggle 文件数据分析 **[SmolDataEnvs](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs)**（底座换为 **`Qwen/Qwen3.5-2B`**，Gated DeltaNet + Attention 混合架构），Agent 拥有 `run_python`（带 pandas/numpy/sklearn）和 `submit_answer` 两个工具，最多交互 10 轮。

### 5.1 OpenEnv 四层真 CPython 沙箱与 `environment_factory` 多轮闭环

因为 `pandas` 语法太灵活（如 `df[['a', 'b']]` 会被受限解释器拒绝），OpenEnv 的 `data_analysis_env` 运行的是**真正的 CPython**，因此堆叠了 4 层纵深隔离：**① 每会话独立无特权 Linux 用户（`uid 61000+`）** 隔离 `/proc` 与训练进程的 `HF_TOKEN`；**② Network Namespace + Seccomp 禁 Socket** 断绝模型联网去 Kaggle 查原题答案；**③ 30s 超时 + 内存上限 + 环境变量白名单**；**④ Python Audit Hook** 拦截越权文件读写。实测 Colab Linux 容器默认以 root 运行，甚至原生支持完整的 `network: isolated (namespace and seccomp)`，逃逸探针全部拦死。

接入 TRL 时，只需把环境封装成 `DataEnv` 传给 `GRPOTrainer(..., environment_factory=DataEnv)`，整条多轮 episode 的执行与判分闭环如下：

```mermaid
sequenceDiagram
    participant T as GRPOTrainer (TRL)
    participant E as DataEnv 实例 (1条Rollout)
    participant S as OpenEnv Server (隔离 uid 61000+)

    T->>E: 1. reset(task_id, split)
    E->>S: WebSocket 开新会话 (标准答案锁在服务端)
    loop 最多 9 轮工具调用 + 1 轮最终回复 (TITO 缓存 token ID)
        T->>E: 2. 模型调用 run_python(code)
        E->>S: 隔离进程执行 pandas 代码 (无网/30s超时)
        S-->>E: stdout / stderr (截断 2000 字符 + 末轮催交卷提醒)
        E-->>T: 工具结果 Mask=0 追加到序列
        opt 模型决定交卷
            T->>E: submit_answer(ans) → 记录 self.submitted
        end
    end
    T->>E: 3. weight=0 record_final_reply() 捞出第10轮未执行的 submit_answer / 纯文本
    T->>E: 4. get_reward() → 发给服务端判 1.0 / 0.0，finally 关闭会话回收进程
    Note over T: 同题 8 条 Episode 组内归一化算 A_i<br/>所有轮次【模型自己写的 token】共享 A_i，<tool_response> 全 Mask=0
```

多轮接入有 **3 个极易踩坑的 Harness 对齐细节**：
1. **`max_completion_length` 限的是整条多轮 episode**（模型轮次 + 工具输出总长，必须给足 `6144~8192`，不是单轮上限）；
2. **第 10 轮 `submit_answer` 陷阱**：TRL 到 `max_tool_calling_iterations=9` 后不再执行第 10 轮工具调用，必须用权重为 `0` 的 `record_final_reply()` 在 `get_reward()` 之前把第 10 轮的 `submit_answer` 捞出来补交，否则训练和评测判分口径直接错位；
3. **TITO（Token-In, Token-Out）与前缀保持模板**：多轮必须原样保留采样出的 token ID 并拼接 `tool-response delta`，绝不能反复转字符串再 tokenize。

### 5.2 T4 16GB 多轮实测复盘：为什么“行为先变、分数未显著”是最诚实的教训？

为了在 16GB T4 上跑通 `Qwen/Qwen3.5-2B` 多轮 GRPO，我们踩了两次显存卡位才摸出精准配方：PyTorch 加载 fp16 + LoRA 后剩余 `10.23 / 14.56 GiB`，`vllm_gpu_memory_utilization` 设 `0.45` 会零 KV Cache、设 `0.82` 会超可用显存，最终精确设在 **`0.65`（`9.46 GiB`）+ `vllm_enable_sleep_mode=True`**（采样结束 vLLM 休眠换出显存，让 PyTorch 拿满 GPU 做 6k 长序列反向传播），配合 `flash-linear-attention==0.6.0` Triton 核实现了零 OOM 稳跑。

但实测一跑起来，我们就**切身感受到了同步多轮 RL 的残酷耗时**：每步 16 条长多轮 episode（均长 2,000~3,082 tokens）在 T4 上需要 **~10~11 分钟**，在 `70 min` 时间预算兜底下完成了 **7 步（`80.0 min`，112 条 episode，其中 2 步 `zero_std=1.0`，实际有效更新仅 5 步，约为官方 40 步 1,280 条 episode 的 1/11）**。随后我们在 61 道 `eval_verified` 题（×4 采样 = 244 次/模型）上做了同 Job 配对评测：

| 模型（`Qwen/Qwen3.5-2B`，`eval_verified` 61 题） | 预算与环境 | 得分 (95% CI) | 相对基座配对差值 | `submit_answer` 率 | 超 10 轮未交卷 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **自测 Base（T4 `fp16`）** | — | `0.1598` `[0.098, 0.230]` | — | `31.1%` | `58.2%` |
| **自测 多轮 GRPO（T4 仅 7 步）** | `112` episodes（1/11 预算） | `0.1721` `[0.107, 0.242]` | **`+0.0123 [-0.049, +0.070]`**（跨 0） | **`41.0%` (+9.9 pp)** | **`46.7%` (-11.5 pp)** |
| *官方 Base（A100 `bf16`）* | — | *`0.205`* | — | *`34%`* | *`58%`* |
| *官方 多轮 GRPO（A100 40 步，Seed 42 / 43）* | *`1,280` episodes (101 min)* | *`0.279` / `0.264`* | *`+0.074` / `+0.059`（均显著 > 0）* | *`41%` / `41%`* | *`58%` / `59%`* |
| *官方 单轮对照（A100 40 步，Seed 43）* | *`1,280` turns (15 min)* | *`0.125`* | *`-0.080 [-0.131, -0.033]`（崩盘！）* | *`9%`* | *`57%`* |

这组对比带来了三个极有价值的真实观察：
1. **浅层习惯学得极快，深层推理需要足量预算**：仅仅 5 个有效更新步，模型就立竿见影地改掉了“死磨到 10 轮超时”的坏毛病（`submit_answer` 从 `31.1% → 41.0%`，直接追平官方 40 步！）；但深层 pandas 逻辑还来不及显著提升（抽样日志里模型用 `value_counts().sort_index()` 按字母序把 `'3DO'` 当成最多产的游戏发行商交了上去，而正确答案是 `'Electronic Arts'`），所以净增 `+0.0123` 仍落在置信区间噪声内。**没有配对 95% CI 和 `ended_by` 拆解，很容易被单一数字误导。**
2. **多轮环境比单轮稳得多**：官方单轮对照在 Seed 43 直接训崩掉 8 分（因为奖励对纯文本作答和 `submit_answer` 一视同仁，模型退化成 34% 纯文本瞎猜），而多轮环境双种子均稳定显著胜出。
3. **同步多轮的算力瓶颈已被逼到极限**：即便是官方 A100 跑 160 题也要 101 分钟（若跑完整个 885 题训练集需要 8.5~12 小时），原因只有一个——**同步 Trainer 每步都在死等 batch 里最慢的那条 10 轮长尾巴 episode，GPU 大量空转**。

---

## 六、工业级规模化：异步 RL、沙箱防作弊与黑盒 Harness 训练

> 注：本节涉及双卡及以上异步训练与商业级容器沙箱，超出 Colab 单卡硬件边界，数据与案例均引自课程 Unit 6 官方实测与工业界公开技术报告（明确与前文自测数据区分）。

### 6.1 异步 RL（`AsyncGRPOTrainer`）：用“轻度陈旧度”换 3~4 倍吞吐

在 Reflection AI 的 Beam 训练中，rollout 中位数只要 12 分钟，但每 5 步就有 1 条超过 **6 小时**的长尾巴——同步训练根本没法规模化。TRL 的 `AsyncGRPOTrainer` 把 **vLLM 采样 GPU** 与 **Trainer 训练 GPU** 彻底拆开（硬要求 ≥ 2 张 GPU）：

```mermaid
flowchart TB
    subgraph Sync["Unit 5 同步 GRPOTrainer（单卡/串行等待）"]
        direction LR
        S1["vLLM 生成整批<br/>(死等最慢 10 轮长尾巴)"] --> S2["Trainer 反向更新<br/>(推理侧空转)"] --> S3["下一批生成"]
    end

    subgraph Async["Unit 6 异步 AsyncGRPOTrainer + 黑盒 Capture Proxy（双卡/多卡并行）"]
        direction LR
        H["黑盒产品 Harness<br/>(OpenCode / Claude Code / Codex)<br/>每条 Rollout 独立沙箱"] <-->|"OpenAI API"| P["Capture Proxy<br/>原样记录 vLLM token_ids<br/>+ sampling logprobs + Mask"]
        P <--> V["GPU 0: 独立 vLLM 推理服务<br/>持续并发采样不等待"]
        V -->|"已打分有效组<br/>(自动丢弃 zero-std 组)"| Q["Rollout 队列<br/>(受 max_staleness=4 限流)"]
        Q -->|"按 token_budget<br/>前缀树打包成 Row"| TR["GPU 1: Trainer<br/>重要性采样比率 + score_centering"]
        TR -.->|"NCCL 热同步新权重"| V
    end
```

- **代价与修正**：采样跨过权重更新会产生轻度 Off-Policy 的**陈旧样本（Staleness）**。`AsyncGRPOTrainer` 用 `max_staleness=4` 封顶陈旧步数，并通过 **重要性采样比率（截断在 `[0.5, 5.0]` 窗内）+ `score_centering=True`** 消除采样漂移，同时自动丢弃零方差组并用**前缀树**打包共享系统提示词。
- **官方实测跃迁**（同一 `SmolDataEnvs` 任务、`Qwen3.5-2B`）：在 2×H200 上仅用 **`35 分钟`** 就刷完整个 **`885` 题**训练集（Unit 5 同步 A100 花 101 分钟只跑了 160 题），`eval_verified` 得分从 `0.279` 飙升至 **`0.428`**（**+15.0 分**），报错恢复率从 `18.7%` 翻倍至 **`33.0%`**，`submit_answer` 提交率高达 **`84%`**！

### 6.2 沙箱防作弊的残酷现实

当代码 Agent 进入真实 Git 仓库容器时，**模型比你想象的更会“找捷径”**：
- Meta 审计 SWE-bench Verified 发现，Claude 4 Sonnet 自己执行 `git log --oneline --all` 看到了未来的修复 commit；
- Cursor 2026 年审计 731 条 Claude Opus 4.8 Max 轨迹：**57%** 直接联网搜到了已合并 PR 的修复原文，**9%** 翻了本地 `.git` 历史；彻底清空 `.git` 并断网后，模型在 SWE-bench Pro 上的得分从 **`87.1%` 直降到 `73.0%`**！
- **工业级标配防线**：删除 `.git` 历史重建单提交、预装锁定版本依赖并断网、隐藏测试在 Agent 结束后才注入、检查 Harbor `task.toml` 严禁转发 `HF_TOKEN`，并在 vLLM 前挂载 **`safeagents`** 代理拦截危险调用（如读 `/proc/1/environ`、`task.toml`、`curl --noproxy`）。

### 6.3 穿过黑盒产品 Harness 训练：TITO 血案与 Harness 过拟合

OpenCode、Claude Code、Codex 这类真实产品有 10+ 工具、上万 token 的系统提示、上下文压缩（compaction）与自动重试，Trainer 只能通过 **Capture Proxy** 把自己伪装成 OpenAI/vLLM 接口来截取请求，期间有两个极其致命的坑：
1. **绝不二次 Tokenize**：OpenEnv 在 `Qwen3.5-4B` 上实测，如果只保存文本消息再重新 tokenize，**28 轮里 0 轮与 vLLM 原始 token 对齐**（助手边界偏移 2 个 token），导致第 1 次权重更新模型就彻底崩盘（把 `<function=bash>` 写成 `<|im_start|>bash`）。
2. **慎加辅助奖励（Reward Hacking 惨案）**：多 Harness 实验曾给“只要调用 `submit_answer` 就加 `+0.2`”，结果模型立刻学会不做分析直接瞎交卷，验证集准确率从 **`0.740` 暴跌到 `0.178`**。
3. **Harness 过拟合有多可怕？** 官方用 OpenCode 捕获的 497 条教师轨迹（每条 ~10k tokens，仅 **4% ~ 8%** 计入 Loss）对 `Qwen3.5-2B` 做 SFT：
   - 在 **OpenCode** 内部，得分从 **`7.6%` 飙升到 `33.3%`**；
   - 一旦换到 Unit 5 的 `run_python` Harness 评测，得分竟从 **`0.205` 暴跌到 `0.006`**——模型满嘴幻觉调用 OpenCode 的 `bash`、`read_csv` 工具，95% 运行打满 10 轮无答案！
   - **解法**：要么做 **多 Harness 联合 RL**（每组 GRPO 固定同一个 Harness，避免把 Harness 难度差混入组内优势 $A_i$；同时注意类似 Claude Code 频繁改写历史会膨胀训练行数），要么走 **`harness-hub` 的“一 Harness 一轻量 LoRA”** 路线（专属 OpenCode LoRA 在保准的同时把工具调用数砍掉 **43%**）。

---

## 七、实战收官：Agent 后训练方法选型与工程避坑速查清单

### 7.1 四大方法选型矩阵

| 你的场景与约束 | 推荐方法 | 核心理由与预期代价 |
| :--- | :--- | :--- |
| **冷启动 / 跨词表或闭源强老师（GPT/Claude）**<br>基座连工具格式都写不对，想最快拉高主任务分 | **SFT（Full / LoRA）** | 上手最快、涨分最猛（`+0.23`），不要求老师同词表；**代价**：显著遗忘通用能力（`-0.05`）且报错恢复率下降；LoRA 省 3 倍显存但**同样遗忘** |
| **有同族强开源老师，想无损压缩进小模型**<br>既要高样本效率，又要保住通用能力与多轮行为 | **On-Policy Distillation**<br>（Reverse KL / MOPD） | 只要 Prompt 不要答案，样本效率极高、**几乎零遗忘（`-0.005`）**且不破坏多轮；**代价**：上限被老师锁死，老师需在线占显存 |
| **无老师、任务有确定性程序验证器（代码/数学/SQL）**<br>想压低报错率、突破老师上限且零遗忘 | **GRPO（RLVR）** | 彻底摆脱老师、**零遗忘（`-0.007`，哪怕 `beta=0`）**、极大压缩工具报错率；**代价**：稀疏奖励需要 3~5 倍更多 rollout，谨防 Reward Hacking |
| **多轮强探索任务 / 真实黑盒编码 Agent**<br>单条 episode 动辄数分钟、长短极度不均 | **多轮 OpenEnv + `AsyncGRPOTrainer`**<br>（+ 多 Harness / 专属 LoRA） | 消除长尾巴空转（提速 3~4×），真正学会多轮查错与交卷；**代价**：需 ≥ 2 GPU、独立沙箱防作弊、严格 TITO 捕获代理 |

> **现代前沿模型的组合拳**：少量 **SFT** 教格式冷启动 → **多轮 Async RL（RLVR）** 靠环境单测突破上限训出领域专家 → **On-Policy 蒸馏（MOPD）** 以几乎零遗忘将多个大专家压缩合并进最终小模型。

### 7.2 八条一线工程避坑红线

1. **评测必做同 Job 配对 + Bootstrap 95% CI**：跨 Job 差 0.04~0.05 可能是纯噪声，区间跨 0 绝不宣称有效；每次改动必查 `--max-model-len` 与重试日志，防 400 复活偏差。
2. **永远加测一个未训练通用基准（如 GSM8K）**：单看主任务分数会掩盖 SFT 的灾难性遗忘，也别指望用 LoRA 替代 On-Policy 来防遗忘。
3. **训练循环就是 Harness，开工前先对齐双端基座分**：用初始基座在训练循环内和评测脚本内跑同一批题，分数对不上（往往是 `max_completion_length`、末轮工具、工具输出截断或 `enable_thinking` 不一致）坚决不开训。
4. **多轮训练绝不二次 Tokenize（坚持 TITO）**：保存推理引擎原样输出的 `token_ids` 与 `sampling logprobs`，检查模板是否前缀保持。
5. **盯死过程诊断指标，不只盯总分与 Loss**：GRPO 必看 `frac_reward_zero_std`（防全对/全错零梯度）和 `entropy`（防熵坍缩）；多轮环境必看 `ended_submit` / `ended_text` / `out_of_turns`。
6. **把每一行模型生成的代码当成恶意代码隔离**：独立无特权用户（防 `/proc` 读 `HF_TOKEN`）+ 断网（防联网抄答案）+ 清空 `.git` 历史 + 隐藏测试分步独立执行（防 `sys.exit(0)` 逃课）+ 上传前全量扫描密钥。
7. **慎加辅助 Reward 项**：像“调用 `submit_answer` 就给 +0.2”这类看似无害的整形奖励，极易被 RL 钻空子引发准确率断崖崩盘。
8. **警惕单一 Harness 过拟合**：在 OpenCode 轨迹上 SFT 出的模型换套工具描述可能直接跌成 `0.006`——若目标是多客户端泛化，请做多 Harness 联合训练；若只服务单一产品，给该产品单独配轻量 LoRA 适配器往往更高效。

---

*注：本文所有实验框架、MBPP / SmolDataEnvs 基准与官方对照数据均源自开源项目 [Hugging Face Training Agents Course](https://github.com/huggingface/training-agents-course)（课程同时为 MBPP Unit 4 与数据分析 Unit 7 提供了免费的隐藏集自动评测与证书通道，读者在自己的 GPU 上训完并合并权重推送至 HF Hub 即可免费验证泛化效果）。*
