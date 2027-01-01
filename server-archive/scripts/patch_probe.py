p = "/root/autodl-tmp/AIC_QWENVL/p0/src/vllm_probe.py"
s = open(p).read()
old1 = 'help="LoRA adapter dir; enables enable_lora")'
new1 = old1 + '\n    p.add_argument("--max-lora-rank", type=int, default=16)'
assert old1 in s and "max_lora_rank=16," in s
s = s.replace(old1, new1, 1).replace("max_lora_rank=16,", "max_lora_rank=args.max_lora_rank,", 1)
open(p, "w").write(s)
print("patched")
