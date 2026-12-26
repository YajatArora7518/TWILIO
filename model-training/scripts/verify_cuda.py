"""Verify native Windows RTX 5050 (Blackwell sm_120) CUDA + bitsandbytes 4-bit NF4 forward/backward."""

import json
import sys
import torch

info = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "torch_cuda_version": torch.version.cuda,
}

if not torch.cuda.is_available():
    print(json.dumps(info, indent=2))
    raise SystemExit("CUDA NOT AVAILABLE")

dev = torch.device("cuda:0")
props = torch.cuda.get_device_properties(0)
info.update({
    "gpu_name": props.name,
    "capability": f"sm_{props.major}{props.minor}",
    "total_vram_gb": round(props.total_memory / 1024**3, 2),
    "bf16_supported": torch.cuda.is_bf16_supported(),
})

# Small bf16 matmul smoke test
a = torch.randn(512, 512, device=dev, dtype=torch.bfloat16)
b = torch.randn(512, 512, device=dev, dtype=torch.bfloat16)
c = a @ b
torch.cuda.synchronize()
info["bf16_matmul_ok"] = bool(torch.isfinite(c).all().item())

# Real bitsandbytes NF4 Linear4bit forward + backward test
try:
    import bitsandbytes as bnb
    info["bitsandbytes"] = bnb.__version__
    lin = bnb.nn.Linear4bit(256, 256, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4", compress_statistics=True)
    lin = lin.to(dev)
    x = torch.randn(2, 16, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    y = lin(x).sum()
    y.backward()
    torch.cuda.synchronize()
    info["bnb_4bit_nf4_fwd_bwd_ok"] = bool(x.grad is not None and torch.isfinite(x.grad).all().item())
except Exception as exc:
    info["bnb_4bit_nf4_fwd_bwd_ok"] = False
    info["bnb_error"] = f"{type(exc).__name__}: {exc}"

# Check other training packages
for pkg in ("transformers", "peft", "accelerate", "datasets", "safetensors", "yaml", "psutil"):
    try:
        mod = __import__(pkg)
        info[pkg] = getattr(mod, "__version__", "ok")
    except Exception as exc:
        info[pkg] = f"MISSING: {exc}"

print(json.dumps(info, indent=2))
