# 半决赛提交复现包（fuse 模式）

> **GitHub 公开版说明**
> - 未包含 `LoRA权重/`（4 个 adapter 共约 1.7GB）与基座模型。复现 `submission.json` 不需要它们。
> - 未包含比赛数据：半决赛 `queries.json` 和含查询文本的伪标签训练集（r1/r3/r5/cs1）已删除；
>   候选文件只保留框、采样框与判定结果，去掉了查询文本和模型原始输出。
> - 运行前请把赛方发布的半决赛 `queries/queries.json` 拷到 `数据与中间结果/queries.json`，
>   再执行 `python reproduce.py`，结果与提交版逐字节一致（md5 `5abf5b7658c38921f5459164c18fa062`）。


## 项目简介

面向"基于大模型的多模态视觉理解与推理"赛题：输入对齐的可见光/红外/深度图与英文指代表达，
输出归一化 RGB 框 `[x1, y1, x2, y2]`，评测指标 ACC@0.5。

方法要点：

- **自蒸馏螺旋进化闭环**：管线与规则选派产出的高把握答案作为伪标签回训 LoRA 学生
  （`build_selfdistill_set.py`），学生变强后管线答案随之变好，再蒸馏下一代学生
  （r1→r3→r5→…，理论可循环至收敛；实践在 r5 处早停以兼顾泛化性）。
- **解耦架构**：候选生成与答案选派完全解耦——每路候选源（学生/few-shot/双基座/
  采样投票/API 画框/thinking/重画）独立推理、独立替换，路由层只按推理期特征选派，
  任一路增删不影响其余环节。
- **API 与本地协同**：本地 27B 学生承担主体推理；API 大模型承担其不擅长的角色——
  Kimi 独立画框提供异质候选、GLM 对当前答案做校验/复审并产出文字反馈驱动重画，
  形成"本地产出→API 挑错→本地重画→API 复审"的协同闭环。
- **规则推理**：多条有序规则按各候选源在不同题型上的强弱选派答案
  （`rules_semi.json`，条件仅用类别/投票/背书等推理期特征）。

`python reproduce.py` 从 `数据与中间结果/` 重建 `结果文件/submission.json`。
零 GPU、零 API、仅 Python 3 标准库，全程约 2 秒。

## 测试命令

- `python reproduce.py` → 完整提交（规则全量）

## 运行配置

| 环节 | 硬件/环境 |
|---|---|
| 规则推理（reproduce.py） | CPU，Python ≥3.10，仅标准库 |
| 上游本地推理/训练（code/） | GPU（单卡 NVIDIA RTX PRO 6000 96GB，AutoDL），vLLM 批量推理 + PEFT LoRA 训练，依赖见 `requirements.txt` |
| 上游 API 候选（code/api_ground.py、vpatch.py） | SiliconFlow/OpenAI 兼容端点，密钥走环境变量 |

## 模型与权重

### 本地基座（不随包分发，下载后放到 `models/` 下）

| 本地目录 | 用途 | 下载链接 |
|---|---|---|
| `models/Qwen3.5-27B` | 全部 LoRA 学生的基座；`q35` 零样本、`lf` few-shot、A/Bv/M 补丁 | ModelScope：https://modelscope.cn/models/Qwen/Qwen3.5-27B ；HuggingFace：https://huggingface.co/Qwen/Qwen3.5-27B |
| `models/Qwen3.6-27B-FP8` | `q36` 零样本候选源 | ModelScope：https://modelscope.cn/models/Qwen/Qwen3.6-27B-FP8 ；HuggingFace：https://huggingface.co/Qwen/Qwen3.6-27B-FP8 |

```bash
pip install modelscope
modelscope download --model Qwen/Qwen3.5-27B --local_dir models/Qwen3.5-27B
modelscope download --model Qwen/Qwen3.6-27B-FP8 --local_dir models/Qwen3.6-27B-FP8
```

### LoRA 学生（原始提交包随附 `LoRA权重/`；GitHub 存档版未包含）

均为 Qwen3.5-27B 上的 all-linear LoRA（r=16，α=32，PEFT 格式：`adapter_config.json` + `adapter_model.safetensors`，每个约 415MB），
vLLM 可直接 `--adapter LoRA权重/<名称>` 挂载，无需合并。

| 目录 | 代际 | 训练命令 | 产出的中间结果 |
|---|---|---|---|
| `sd_r1_ck815` | 第 1 代 r1（step 815） | `train_lora.sh r1` | `st_semi_n8.jsonl`、V7 管线（`fused_semi_sd_r1_e_ABvM.jsonl`） |
| `sd_r3_ck1045` | 第 2 代 r3（step 1045） | `train_lora.sh r3` | `out_semi_sd_r3.jsonl`、V3 管线、`fb_semi_r3.jsonl`（V 补丁重画） |
| `sd_r5_ck1070` | 第 3 代 r5（step 1070） | `train_lora.sh r5` | `r5_semi_nothink.jsonl` |
| `think_cs1_ck100` | 慢思考冷启动 cs1（由 r3 续训，step 100） | `train_lora.sh cs1` | `cs1_semifinal_think.jsonl` |

`LoRA权重/SHA256SUMS` 为校验和（`sha256sum -c SHA256SUMS`）。

- **API 模型**（经硅基流动 SiliconFlow 的 OpenAI 兼容端点调用，密钥走环境变量，权重不可下载）：
  - `Kimi-K2.6`：独立画框候选源（`sg_Kimi-K2.6.jsonl`）
  - `GLM-5.3-Flash`：答案校验/复审与文字反馈（`v1_semi.jsonl`、`v2_semi.jsonl`、V 补丁）

## 项目文件介绍

```
复现提交/
├── reproduce.py / rules_semi.json   一键复现结果（规则推理脚本 + 规则表）
├── prompts.md           全部提示词汇编（本地推理/API/补丁各环节）
├── code/                上游管线代码（预处理/训练/推理/API/补丁，15 个脚本）
│   └── scripts/         实际使用的训练 / vLLM 推理 / V 补丁启动命令
├── LoRA权重/             提交版本用到的 4 个 LoRA adapter（公开版未包含）
├── 数据与中间结果/        16 个中间结果文件（queries.json 需自备）+ 808 集折划分 + few-shot 示例 + 困难题 id
├── 结果文件/             submission.json + submission.zip（排行榜结果文件）
├── requirements.txt    环境依赖
└── README.md           本文件
```

### code/ 上游管线脚本

| 环节 | 脚本 | 作用 |
|---|---|---|
| 数据预处理 | `build_selfdistill_set.py` | 双路独立推理一致（IoU≥阈值）的样本取均值框，构建自蒸馏伪标签训练集；仅消费模型输出 |
| 模型训练 | `train_lora_qwen35.py` | Qwen3.5-27B all-linear LoRA（序列分组 5 折 CV、贪心评估），产出 r 系列学生 |
| 本地推理 | `run_local_qwen35.py` | 基座/LoRA 的 RGB 零样本/few-shot 推理主脚本（HF 版；低分辨率升采样、0-1000 坐标解析） |
| 本地批量推理 | `vllm_probe.py` / `parsing.py` | vLLM 离线批量推理（复用 `run_local_qwen35.py` 的提示词与解析，LoRA 直接挂载；支持 n 路采样、thinking、分块断点续跑），全部本地候选源由它产出 |
| 启动命令 | `scripts/train_lora.sh` / `scripts/infer_semi_vllm.sh` / `scripts/vpatch_semi.sh` | 各代 LoRA 训练、半决赛各候选源 vLLM 推理、V 补丁全流程的实际参数 |
| 小目标补丁 | `two_stage.py` | Bv 补丁：先枚举同类实例再对 stage-1 小框裁剪重定位 |
| 多模态补丁 | `run_modality.py` / `apply_modality.py` | M 补丁：对热成像类题面用红外/深度图重新定位并应用 |
| 融合 | `fuse_exclusive.py` | e 融合：多路变体投票 + 同图互斥约束（同图不同题不共框） |
| API 推理 | `run_api_grounding.py` / `api_ground.py` | OpenAI 兼容端点 RGB-T-D 直接画框（Kimi/GLM/DeepSeek 等候选源） |
| API 校验补丁 | `vpatch.py` / `som_judge.py` / `k26_finish.py` | V 补丁：API 判定→反馈重画→复审→门控应用；批跑收尾工具 |
| 公共工具 | `evaluate_committee.py` | 多路融合共用的 IoU 计算与预测文件读取 |

## 注意事项

- 规则推理路径仅消费包内候选输出与推理期特征，零外部依赖。
- API 脚本从环境变量读密钥（如 `SILICONFLOW_API_KEY`），包内不含任何凭据。
- 包内只含提交版本实际用到的 4 个 LoRA adapter；27B 基座按上表链接下载，原始数据集与中间 checkpoint、优化器状态不入包；
  数据集的可见光/红外/深度图与 `queries.json` 由赛方发布，公开版不转载。

## 外部数据

- **808 条有标注 RGB-D-T 指代定位数据**：由开源数据集 [RGBDT500](https://xuefeng-zhu5.github.io/RGBDT500/) 处理得到（对齐的可见光/红外/深度帧 + 英文指代表达 + 框）。用途：r3/r5/cs1 训练时 fold0（162 条）作验证、其余 646 条与伪标签一起训练；r1 训练时整体留出只作验证；`lf` 的 3 条 few-shot 示例取自其中一张图；cs1 的思考链在其上采样筛选。

## 上游管线复现（GPU，可选）

`reproduce.py` 只做最后的规则选派。若要从模型重新生成中间结果，按以下目录约定准备（均相对复现包根目录）：

```
models/Qwen3.5-27B, models/Qwen3.6-27B-FP8      基座（见上表）
data/semifinal/   半决赛数据集（Images/{visible,infrared,depth}/ + queries/queries.json）
data/finals/      复赛数据集；data/initial_round/ 初赛数据集
data/external_808/  有标注训练集（808 条，由开源数据集 RGBDT500 处理得到，见下）
data/{semifinal,finals,initial_round}_os -> 对应目录的软链（伪标签中的过采样别名，图片路径不同即视为不同分组）
data/selfdistill/ 伪标签训练集（公开版未包含；可用 build_selfdistill_set.py 由各路模型输出重新构建）
数据与中间结果/fewshot_exemplars/Images/visible/001_00000001.png  从 808 集拷入（few-shot 示例图）
```

```bash
bash code/scripts/train_lora.sh r1          # 训练 r1 / r3 / r5 / cs1（HFPY 指向 PyTorch+PEFT 环境）
bash code/scripts/infer_semi_vllm.sh all    # 各本地候选源 vLLM 推理（VPY 指向 vLLM 环境）
bash code/scripts/vpatch_semi.sh            # V 补丁：GLM 初审 → 反馈 → r3 重画 → 复审 → 门控
```

环境：训练 `torch 2.8 + transformers 5.17 + peft 0.21 + flash-linear-attention 0.5.2`；推理 `vllm 0.32.0`（独立虚拟环境，自带 torch 2.13+cu130）。

## 文件清单（17 个中间文件 + 顶层脚本）

### 候选答案源（13 个 jsonl，`{id, bbox|raw4, src?}`）

| 文件 | 内容 | 在规则中的角色 |
|---|---|---|
| `patched_semi.jsonl` | V3：r3 学生 + e融合 + ABvM + 一轮 GLM 校验的完整答案 | 规则层基准答案（底） |
| `patched2_semi.jsonl` | V2：GLM 复审未过题换基座第二轮重画 | 规则 2、8 来源 |
| `fused_semi_sd_r1_e_ABvM.jsonl` | V7：r1 学生版老流水线 | vote6 成分 + support/kdiff 计数 |
| `fused_semi_sd_r3_e_ABvM.jsonl` | V3 的补丁前融合结果（含 `src` 字段） | `patch` 特征来源 |
| `out_semi_sd_r3.jsonl` | r3 学生直接推理 | vote6 成分 + 计数 |
| `r5_semi_nothink.jsonl` | r5 学生（R7 标签蒸馏） | 规则 11、12 来源 + 计数 |
| `out_semi_fewshot.jsonl` | 基座 + 3 条 few-shot | 规则 4 + vote6 + 计数 |
| `semi_q36_base.jsonl` | Qwen3.6-27B-FP8 零样本 | 规则 3 + 计数 |
| `semi_q35_base.jsonl` | Qwen3.5-27B 基座零样本 | 计数 |
| `fb_semi_r3.jsonl` | GLM 反馈驱动的 r3 重画候选 | 规则 10 来源 |
| `cs1_semifinal_think.jsonl` | 冷启动 thinking 模型输出（困难题子集 1892 条） | 规则 1、6、9 来源 + `think_done` |
| `st_semi_n8.jsonl` | r1 学生 n=8 采样 | st_vote 来源 + 计数 |
| `sg_Kimi-K2.6.jsonl` | Kimi-K2.6 API 独立画框（raw4，0-1 或 0-1000 自适应） | kdiff 特征 + 路由候选源 |

### 特征与元数据（4 个）

| 文件 | 内容 |
|---|---|
| `v1_semi.jsonl` | GLM-5.3-Flash 对当前答案的初审判定（5691 题，verdict=YES/NO） |
| `v2_semi.jsonl` | GLM 对重画候选的复审判定（1083 题） |
| `hard_meta_semifinal.json` | `enum`：序数题 id 列表（A 补丁产出） |
| `queries.json` | 题目 query 文本（qtype=relational 由方位词正则判定）。公开版未包含，需从赛方数据集拷入 |

### 上游复现辅助数据（不参与 reproduce.py）

| 文件 | 内容 |
|---|---|
| `伪标签训练集/r1_iou70.json` | （公开版未包含）r1 训练集：初赛+复赛 lf/lr 双路一致（IoU≥0.7）伪标签 |
| `伪标签训练集/r3_train.json` | （公开版未包含）r3 训练集：三赛段 V7 管线高共识伪标签 18172 条（半决赛 4912、复赛 4927、初赛 8333），半决赛与补丁来源样本经 `*_os` 别名过采样，共 27578 条 |
| `伪标签训练集/r5_train.json` | （公开版未包含）r5 训练集（30554 条）：半决赛 R7 规则选派输出 + 复赛 V3 + 初赛 r3 |
| `伪标签训练集/coldstart_think_v1.jsonl` | （公开版未包含）cs1 冷启动用 1202 条短思考链 |
| `伪标签训练集/cv5_808.json` | 808 集（RGBDT500 处理得到）按序列 5 折划分（r3/r5/cs1 训练时 fold0 作验证） |
| `fewshot_exemplars/queries/queries.json` | `lf` few-shot 的 3 条示例 |
| `hard_ids_semifinal.json` | `think` 路推理的困难题 id（1892 条） |

### 规则文件（顶层 3 个）

| 文件 | 内容 |
|---|---|
| `rules_semi.json` | 路由规则表，统一格式 `{"cond": [[特征, 比较符, 阈值]...], "src"}`，按序应用、后者覆盖：靠前的为类别等值条件（如 `glm2=NO → think`），其余为数值合取条件（`sup_n≤5.5 & peer_k_q36≤0.5 & … → 候选源`），条件均取自类别/投票/背书等语义特征 |
| `reproduce.py` | 本脚本：特征复算 → 规则应用 → 打包 |

## 说明

- 各 jsonl 的上游生成命令见 `code/scripts/`；`reproduce.py` 只负责从中间结果到提交的确定性重建。
- 规则条件特征：`patch/size/qtype/glm1/glm2/support/kdiff/think_done` 及各候选源的投票/背书量，全部在推理时由本包中间文件直接计算。
- `rules_semi.json` 中 `gen` 字段仅为规则来源标记，`--base-only` 表示只执行靠前的类别条件规则。
