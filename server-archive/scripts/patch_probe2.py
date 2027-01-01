p = "/root/autodl-tmp/AIC_QWENVL/p0/src/vllm_probe.py"
s = open(p).read()
old = '    p.add_argument("--max-lora-rank", type=int, default=16)'
new = '    ap.add_argument("--max-lora-rank", type=int, default=16)'
assert old in s
open(p, "w").write(s.replace(old, new, 1))
print("fixed")
