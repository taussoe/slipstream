"""Builds an NVFP4 MiniMax H3 diffusion model for ComfyUI with a LoRA merged in (run once, in ComfyUI's Python):

    python h3_nvfp4.py <ComfyUI dir> <bf16 diffusion model> <lora | -> <out.safetensors> [lora strength]

The 200 large linear layers of the 50 transformer blocks (attn.qkv_proj, attn.out_proj, mlp.fc1, mlp.fc2: the
layers Comfy-Org's own int8 checkpoint quantizes) become NVFP4 (ComfyUI's "nvfp4" format: e2m1 values, e4m3 scale
per 16, fp32 tensor scale), so that ComfyUI runs them as NVFP4 x NVFP4 matmuls (cuBLASLt, ~340 TFLOPS on GB10
against ~98 for bf16). Everything else stays as stored. The LoRA is merged into the bf16 weights first, so a start
needs no LoRA patching.
"""
import json
import re
import sys
import time

comfy_dir, src, lora_path, out = sys.argv[1:5]
strength = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
sys.path.insert(0, comfy_dir)

import torch  # noqa: E402
import comfy.model_management  # noqa: E402,F401
import comfy.quant_ops as qo  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

QUANT = re.compile(r"^blocks\.\d+\.(attn\.qkv_proj|attn\.out_proj|mlp\.fc1|mlp\.fc2)$")

t0 = time.time()
model = comfy.sd.load_diffusion_model(src)
if lora_path != "-":
    lora = comfy.utils.load_torch_file(lora_path, safe_load=True)
    model, _ = comfy.sd.load_lora_for_models(model, None, lora, strength, 0)
model.patch_model(device_to=torch.device("cuda"))   # bakes the LoRA into the weights
dm = model.model.diffusion_model
print(f"loaded + merged in {time.time() - t0:.0f} s", flush=True)

sd = {}
nq = 0
for name, mod in dm.named_modules():
    if not isinstance(mod, torch.nn.Linear) or not QUANT.match(name):
        continue
    w = mod.weight.detach()
    if isinstance(w, qo.QuantizedTensor):
        w = w.dequantize()
    qt = qo.QuantizedTensor.from_float(w.to(device="cuda", dtype=torch.bfloat16).contiguous(), "TensorCoreNVFP4Layout")
    for k, v in qt.state_dict(f"{name}.weight").items():
        sd[k] = v.detach().to("cpu").contiguous()
    sd[f"{name}.comfy_quant"] = torch.tensor(list(json.dumps({"format": "nvfp4"}).encode()), dtype=torch.uint8)
    if mod.bias is not None:
        sd[f"{name}.bias"] = mod.bias.detach().to("cpu", torch.bfloat16).contiguous()
    nq += 1
for k, v in dm.state_dict().items():   # everything not quantized above, as stored
    layer = k.rsplit(".", 1)[0]
    if QUANT.match(layer):
        continue
    if isinstance(v, qo.QuantizedTensor):
        v = v.dequantize()
    sd[k] = v.detach().to("cpu").contiguous()
print(f"{nq} layers NVFP4, {len(sd)} tensors; saving", flush=True)
save_file(sd, out, metadata={"slipstream": json.dumps({"source": src.rsplit("/", 1)[-1], "lora": lora_path.rsplit("/", 1)[-1],
                                                     "lora_strength": strength, "format": "nvfp4 blocks"})})
print(f"done in {time.time() - t0:.0f} s: {out}", flush=True)
