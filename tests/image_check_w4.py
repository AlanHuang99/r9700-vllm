"""Check inside the pinned vLLM image (processor only): with R9700_W4=1 the plugin's registration routes vLLM's RDNA
hybrid int4 layers through r9700::w4a16_apply, and leaves them alone without the variable.
Use: python3 /plugin/tests/image_check_w4.py (in the vLLM image with the plugin on the path)."""
import os
import subprocess
import sys

CODE = """
import r9700_vllm
r9700_vllm.register()
import torch
from vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 import RDNAHybridW4A16LinearKernel
print(bool(getattr(RDNAHybridW4A16LinearKernel.apply_weights, "_r9700", False)), hasattr(torch.ops.r9700, "w4a16_apply"))
"""


def run(value):
    env = dict(os.environ)
    env.pop("R9700_W4", None)
    if value is not None:
        env["R9700_W4"] = value
    out = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True)
    return out.stdout.strip().splitlines()[-1] if out.returncode == 0 else "error: " + out.stderr.strip().splitlines()[-1]


with_var, without = run("1"), run(None)
print({"with": with_var, "without": without})
assert with_var == "True True", with_var
assert without.startswith("False"), without
print("ok")

# The routing rule: ours exactly where vLLM leaves its HIP kernel (Gemma 4 31B down projection, K = 21,504).
RULE = """
import os
os.environ["R9700_W4"] = "1"
from r9700_vllm import w4_dispatch as d
print([d.ours(m, 21504) for m in (1, 2, 3)], [d.ours(m, 5376) for m in (1, 5, 6, 64, 65)])
"""
out = subprocess.run([sys.executable, "-c", RULE], capture_output=True, text=True)
line = out.stdout.strip().splitlines()[-1] if out.returncode == 0 else "error: " + out.stderr.strip().splitlines()[-1]
print({"rule": line})
assert line == "[False, True, True] [False, False, True, True, False]", line
print("ok")
