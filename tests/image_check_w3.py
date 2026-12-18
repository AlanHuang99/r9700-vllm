"""Check inside the pinned vLLM image (processor only): the plugin registers its 3-bit kernel first in vLLM's ROCm
mixed-precision list, the kernel accepts symmetric 3-bit configurations and declines 4-bit ones, and a loaded layer is
repacked to the gather-free layout and still gives the reference product (Triton interpreter).
Use: python3 /plugin/tests/image_check_w3.py (in the vLLM image with the plugin on the path)."""
import os

os.environ["TRITON_INTERPRET"] = "1"
import torch  # noqa: E402

import r9700_vllm  # noqa: E402

r9700_vllm.register()
from vllm.model_executor.kernels.linear import _POSSIBLE_KERNELS  # noqa: E402
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import MPLinearLayerConfig  # noqa: E402
from vllm.platforms import PlatformEnum  # noqa: E402
from vllm.scalar_type import scalar_types  # noqa: E402

first = _POSSIBLE_KERNELS[PlatformEnum.ROCM][0]
print({"first_rocm_kernel": first.__name__})
assert first.__name__ == "R9700W3A16LinearKernel"


def cfg(wt, group=64):
    return MPLinearLayerConfig(full_weight_shape=(5376, 16384), partition_weight_shape=(5376, 16384), weight_type=wt,
                               act_type=torch.bfloat16, group_size=group, zero_points=False)


import vllm.platforms as vp  # noqa: E402

orig = vp.current_platform
vp.current_platform = type("P", (), {"is_rocm": staticmethod(lambda: True)})
try:
    ok3 = first.can_implement(cfg(scalar_types.uint3b4))
    ok4 = first.can_implement(cfg(scalar_types.uint4b8))
finally:
    vp.current_platform = orig
print({"3bit": ok3, "4bit": ok4})
assert ok3[0] and not ok4[0]

# A loaded layer: dense compressed-tensors words in, repacked words stored, the product unchanged.
from r9700_vllm.kernels import w3a16  # noqa: E402

n, k, group = 40, 256, 64
g = torch.Generator().manual_seed(5)
q = torch.randint(-4, 4, (n, k), dtype=torch.int8, generator=g)
v = (q.to(torch.int64) + 4).reshape(n, k // 32, 32)
words = torch.zeros(n, k // 32, 3, dtype=torch.int64)
for i in range(32):
    w, off = divmod(3 * i, 32)
    words[:, :, w] |= (v[:, :, i] << off) & 0xFFFFFFFF
    if off + 3 > 32:
        words[:, :, w + 1] |= v[:, :, i] >> (32 - off)
words = words.reshape(n, k // 32 * 3)
dense = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
scales = (torch.rand(n, k // group, generator=g) * 0.05 + 0.001).half()
layer = torch.nn.Module()
layer.weight_packed = torch.nn.Parameter(dense.clone(), requires_grad=False)
layer.weight_scale = torch.nn.Parameter(scales.clone(), requires_grad=False)
c = MPLinearLayerConfig(full_weight_shape=(k, n), partition_weight_shape=(k, n), weight_type=scalar_types.uint3b4,
                        act_type=torch.float16, group_size=group, zero_points=False)
vp.current_platform = type("P", (), {"is_rocm": staticmethod(lambda: True)})
try:
    kern = first(c, w_q_param_name="weight_packed", w_s_param_name="weight_scale")
finally:
    vp.current_platform = orig
kern.process_weights_after_loading(layer)
stored_repacked = torch.equal(layer.weight_packed.data, w3a16.repack(dense, k))
x = torch.randn(3, k, generator=g).half()
ref = x.double() @ (q.double().reshape(n, -1, group) * scales.double()[:, :, None]).reshape(n, k).T
y = kern.apply_weights(layer, x)
err = ((y.double() - ref).abs().max() / ref.abs().max()).item()
print({"stored_repacked": stored_repacked, "rel_err": round(err, 6)})
assert stored_repacked
assert err < 2e-3
print("ok")
