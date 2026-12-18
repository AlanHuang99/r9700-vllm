"""vLLM plugin with kernels for the AMD Radeon AI PRO R9700 (gfx1201).

vLLM calls register() in every process through the vllm.general_plugins entry point.
Set R9700_VLLM_DISABLE=1 to load nothing (for comparisons with stock vLLM in the same image).
"""
import os

__version__ = "0.4.0"


def register() -> None:
    # One HIP hardware queue: with the default of four, the queue a process's main stream lands on
    # is sometimes time-sliced on the R9700, and generation then runs 2 to 3 times slower at random
    # (measured December 17). vLLM's engine and worker processes start
    # after the plugins load, so they inherit this; set GPU_MAX_HW_QUEUES yourself to override.
    os.environ.setdefault("GPU_MAX_HW_QUEUES", "1")
    if os.environ.get("R9700_VLLM_DISABLE") == "1":
        return
    from r9700_vllm import int8_linear  # registers the "r9700_int8" quantization method

    # R9700_INT8_HEAD_ANY=1: an int8 output head also for checkpoints quantized elsewhere (compressed-tensors).
    # R9700_HEAD_SCREEN=1: the screened 16-bit head instead (greedy decoding only).
    if os.environ.get("R9700_INT8_HEAD_ANY") == "1" or os.environ.get("R9700_HEAD_SCREEN") == "1":
        int8_linear.patch_unquantized_heads()

    # 3-bit compressed-tensors checkpoints: no ROCm kernel in vLLM implements them; the plugin's does (only that type).
    from r9700_vllm import w3_kernel

    w3_kernel.install()

    # R9700_W4=1: the small batches vLLM would send to its slow Triton int4 path go to the plugin's int4 kernel.
    if os.environ.get("R9700_W4") == "1":
        from r9700_vllm import w4_dispatch

        w4_dispatch.install()
