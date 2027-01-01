#!/bin/bash
LOG=/root/autodl-tmp/AIC_QWENVL/logs/install_runtime35.log
PIP=/root/autodl-tmp/AIC_QWENVL/runtime35/bin/pip
{
echo "[$(date)] install start"
$PIP install 'https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.8.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl'
$PIP install 'https://mirrors.aliyun.com/pytorch-wheels/cu128/torchvision-0.23.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl'
$PIP install 'transformers==5.17.0' accelerate peft pillow modelscope qwen-vl-utils
echo "[$(date)] install done"
/root/autodl-tmp/AIC_QWENVL/runtime35/bin/python -c 'import torch, transformers, accelerate, peft, PIL, modelscope; print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available()); print("transformers", transformers.__version__); print("accelerate", accelerate.__version__); print("peft", peft.__version__); print("pillow", PIL.__version__); print("modelscope", modelscope.__version__)'
} >> "$LOG" 2>&1
