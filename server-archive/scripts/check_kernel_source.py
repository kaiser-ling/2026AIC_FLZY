"""Report which implementation the Qwen3.5 kernel wrappers actually resolved."""
from transformers.models.qwen3_5 import modeling_qwen3_5 as m

NAMES = [
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "torch_chunk_gated_delta_rule",
    "torch_recurrent_gated_delta_rule",
]


def dig(fn, depth=0):
    """Walk wrapper chain; return (impl_module, impl_name, is_torch_fallback)."""
    freevars = getattr(fn, "__code__", None)
    freevars = freevars.co_freevars if freevars else ()
    cells = fn.__closure__ or ()
    impl = None
    for var, cell in zip(freevars, cells):
        if var == "implementation":
            impl = cell.cell_contents
        if var == "torch_function":
            torch_fn = cell.cell_contents
    if impl is not None:
        return impl
    inner = getattr(fn, "__wrapped__", None)
    if inner is not None and depth < 5:
        return dig(inner, depth + 1)
    return None


for name in NAMES:
    fn = getattr(m, name, None)
    if fn is None:
        print(f"{name}: NOT FOUND")
        continue
    impl = dig(fn)
    if impl is None:
        print(f"{name}: could not resolve implementation")
        continue
    origin = f"{impl.__module__}.{impl.__name__}"
    fallback = impl is getattr(fn, "__wrapped__", None)
    print(f"{name}: resolved -> {origin} (torch_fallback={fallback})")
