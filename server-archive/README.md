# 云端训练机存档

AutoDL 云实例（RTX PRO 6000 96GB，赛后已释放）`/root/autodl-tmp/AIC_QWENVL` 目录下留存的过程文件，释放实例前打包抢救而来。

## 内容

- `scripts/`：65 个运行脚本与工具，涵盖初赛→复赛→半决赛全过程
  - `run_sd_r*.sh` / `run_r5*.sh` / `run_r6k*.sh`：各代自蒸馏学生的训练与评测发射脚本
  - `run_coldstart_cs1*.sh`：慢思考冷启动 cs1 的训练与评测
  - `run_ab*.sh` / `ab_*.log` 对应：A/B 对照实验（补丁、模态、裁剪、枚举等消融）
  - `download_*.sh` / `install_runtime35.sh`：基座模型下载与环境配置
  - `model_manifest.tsv`：服务器上全部模型与权重的清单
- `logs/`：233 份训练与评测日志，包含各代 LoRA 训练的 step-wise 验证精度、vLLM 推理吞吐、API 协同实验记录
- `analysis/`：56 份误差分析与消融中间结果（按样本的预测明细、提示词消融、低清升采样试点等）

## 说明

- 两份日志（`init_abm.log`、`semi_abm.log`）里回显的比赛查询文本已替换为 `<query>`。
- 模型权重与赛题数据未包含在内（基座模型见 `reproduction/README.md` 的公开链接；LoRA 权重可按 `reproduction/code/scripts/train_lora.sh` 重训得到）。
- 日志中形如 `acc50 0.9136` 的数值为在 808 集（由开源 RGBDT500 处理得到）留出折上的验证精度。
- 部分脚本为实验过程中的临时版本，参数以 `reproduction/code/scripts/` 下的最终版为准。
