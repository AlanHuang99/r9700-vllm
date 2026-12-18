"""Check inside the pinned vLLM image (processor only): with R9700_INT8_HEAD_ANY=1 the plugin's registration gives an unquantized output head of a compressed-tensors checkpoint the int8 head method, and leaves the method alone without the variable.
Use: python3 /plugin/tests/image_check_head.py (in the vLLM image with the plugin installed)."""
import os
import subprocess
import sys

CODE = """
import r9700_vllm
r9700_vllm.register()
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from r9700_vllm.int8_linear import R9700Int8HeadMethod
cfg = CompressedTensorsConfig.from_config({"config_groups": {"group_0": {"targets": ["Linear"], "weights": {"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": 32}}}, "format": "pack-quantized", "ignore": ["lm_head"], "quant_method": "compressed-tensors"})
head = ParallelLMHead.__new__(ParallelLMHead)
method = cfg.get_quant_method(head, "lm_head")
print(type(method).__name__)
"""


def run(env_value):
    env = dict(os.environ)
    env.pop("R9700_INT8_HEAD_ANY", None)
    if env_value is not None:
        env["R9700_INT8_HEAD_ANY"] = env_value
    out = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True)
    return out.stdout.strip().splitlines()[-1] if out.returncode == 0 else "error: " + out.stderr.strip().splitlines()[-1]


with_var, without = run("1"), run(None)
print({"with": with_var, "without": without})
assert with_var == "R9700Int8HeadMethod", with_var
assert without == "NoneType", without
print("ok")

# The screened head replaces the int8 head when R9700_HEAD_SCREEN=1.
env = dict(os.environ)
env.pop("R9700_INT8_HEAD_ANY", None)
env["R9700_HEAD_SCREEN"] = "1"
out = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True)
line = out.stdout.strip().splitlines()[-1] if out.returncode == 0 else "error: " + out.stderr.strip().splitlines()[-1]
print({"screen": line})
assert line == "R9700ScreenHeadMethod", line
print("ok")
