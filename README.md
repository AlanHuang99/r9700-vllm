# r9700-vllm

A vLLM plugin with GPU kernels for the AMD Radeon AI PRO R9700 (gfx1201). It adds kernels for 4-bit (W4A16) compressed-tensors checkpoints in small batches and long prompts, an online int8 weight mode, support for 3-bit compressed-tensors checkpoints, and a screened output head for greedy decoding. A separate lab holds standalone decode engines for small models.

This project is not affiliated with AMD or with the vLLM project.

## Tested configuration

- One AMD Radeon AI PRO R9700 (32 GB) on Linux.
- The upstream image `vllm/vllm-openai-rocm:v0.35.0@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7` (vLLM 0.35.0, PyTorch 2.13, Triton 3.8).
- Models: Google's quantization-aware 4-bit Gemma 4 31B (`google/gemma-4-31B-it-qat-w4a16-ct`) with its drafter (`google/gemma-4-31B-it-qat-q4_0-unquantized-assistant`); Qwen3-0.6B and Qwen3-1.7B for the int8 mode and the lab.

The plugin calls vLLM internals of version 0.35.0 (the RDNA hybrid W4A16 kernel module and the mixed-precision kernel registry). Other vLLM versions and other gfx1201 cards are untested.

## Install

Build the wheel and install it inside the image before vLLM starts:

```sh
uv build --wheel --out-dir dist
```

```sh
pip install --no-deps dist/r9700_vllm-0.4.0-py3-none-any.whl
```

vLLM loads the plugin through the `vllm.general_plugins` entry point in every process.

## What it changes

File names below are under `src/r9700_vllm/`. The plugin always sets `GPU_MAX_HW_QUEUES=1` unless it is already set: with HIP's default of four hardware queues, generation on this card ran 2 to 3 times slower in a random share of runs. Everything else is opt-in:

| Switch | What it does |
|---|---|
| `quantization="r9700_int8"` | Online int8 quantization of 16-bit checkpoints: int8 weights with one float32 scale per output row, 16-bit activations. The output head keeps its 16-bit weight (it may be tied) and adds an int8 copy. Kernels in `kernels/w8a16.py`. |
| `R9700_W8A8_PROMPT=N` | With `r9700_int8`, prompt products of N or more tokens quantize the activations to int8 per row and multiply int8 by int8 on the matrix units (`kernels/w8a8.py`). |
| `R9700_W4=1` | For compressed-tensors int4 checkpoints served by vLLM's RDNA hybrid kernel: the small batches vLLM would send to its Triton fallback go to the plugin's int4 kernel on vLLM's own weight buffers (`kernels/w4a16.py`, routing in `w4_dispatch.py`). |
| `R9700_W4_HIP=1` | With `R9700_W4=1`: 2 and 3 such rows go to a HIP integer-dot kernel (`kernels/w4_hip.hip`). |
| `R9700_W4_WMMA=1` | With `R9700_W4=1`: products of `R9700_W4_WMMA_MIN_ROWS` (default 2) to 64 rows go to the matrix-unit kernel (`kernels/w4_wmma.hip`, `kernels/w4_wmma.py`), which serves a speculative decoder's verification passes. It needs input widths that are multiples of 256 and groups of 32. It is built with hipcc on first use and cached; `R9700_W4_WMMA_DEFINES` adds build switches for comparisons. |
| `R9700_W4_PREFILL=1` | With `R9700_W4=1`: prompt products of `R9700_W4_PREFILL_MIN_ROWS` (default 1,024) rows or more with groups of 32 launch vLLM's own Triton W4A16 kernel with 256 x 128 tiles, 8 warps and 3 stages instead of its gfx12 table; the results are the same bit for bit. |
| (always, ROCm) | 3-bit compressed-tensors checkpoints (symmetric, as llm-compressor writes them with `num_bits=3`): each weight is rewritten at load, at the same size, into a gather-free layout; up to 64 rows run the plugin's Triton kernel, longer prompts dequantize to 16 bits. |
| `R9700_W3_HIP=1` | With a 3-bit checkpoint: 1 to 8 rows go to a HIP integer-dot kernel (`kernels/w3_hip.hip`) instead of the Triton kernel; `R9700_W3_HIP=2` selects a second version that keeps the activations in shared memory for the whole input width and falls back to the first when they do not fit. |
| `R9700_INT8_HEAD_ANY=1` | An int8 copy of a compressed-tensors checkpoint's 16-bit output head. |
| `R9700_HEAD_SCREEN=1` | A screened output head for greedy decoding: a 1-bit copy ranks the vocabulary and the best `R9700_HEAD_SCREEN_CANDIDATES` words (default 1,024) get exact 16-bit scores, for up to `R9700_HEAD_SCREEN_MAX_ROWS` rows (default 16); other words get -inf (`screen_head.py`, `kernels/head_screen.py`). |
| `R9700_VLLM_DISABLE=1` | Load nothing. |

## Example: Gemma 4 31B with its drafter

The configuration used for Gemma 4 31B on one card, with the drafter proposing six tokens per step and its own weights in int8:

```sh
R9700_W4=1 R9700_W4_WMMA=1 R9700_W4_PREFILL=1 \
vllm serve google/gemma-4-31B-it-qat-w4a16-ct --language-model-only \
  --max-model-len 81920 --max-num-batched-tokens 2048 --max-num-seqs 4 --gpu-memory-utilization 0.92 \
  --kv-cache-dtype fp8 --enable-prefix-caching \
  --speculative-config '{"method": "mtp", "model": "google/gemma-4-31B-it-qat-q4_0-unquantized-assistant", "num_speculative_tokens": 6, "quantization": "r9700_int8"}' \
  --enable-auto-tool-choice --tool-call-parser gemma4
```

A dense 31B model keeps the card at its power limit while it generates; watch the junction temperature during long prompts.

## The decode lab (`src/r9700_vllm/lab/`)

- `qwen3_lab.py`: Qwen3 decode with fused Triton kernels (norm into the product, residual into its epilogue, SiLU gate into the down product, per-head norm and rotary in one kernel), one captured graph per token; `tune.py` finds tiles per weight shape.
- `qwen3_mk.hip` with `megakernel.py`: a persistent decode kernel, one cooperative launch per token. Workgroups synchronize with per-workgroup flags, load the next phase's weights while waiting, and can find the next token with a 1-bit screen of the output head (`MK_SCREEN=1`; `MK_SCREEN_CHECK=1` also runs the full head and counts disagreements). A timeout ends any synchronization that never completes, and a probe finds how many workgroups are resident.
- `qwen3_ref.py`: the plain PyTorch reference the lab is checked against.

```sh
python -m r9700_vllm.lab.megakernel MODEL_DIR --tokens 256 --variants pf1+MK_BARRIER=1+MK_SCREEN=1 --margins 8
```

## Checks

```sh
uv run --group dev pytest -q tests/    # processor checks: Triton interpreter, layouts, screen and integer arithmetic
```

On the card, inside the image with the wheel installed: `tests/gpu_w8a16.py`, `tests/gpu_w4a16.py`, `tests/gpu_w4a16_tune.py`, `tests/gpu_w4_hip.py`, `tests/gpu_w4_wmma.py`, `tests/gpu_w4_wmma_variants.py`, `tests/gpu_w8a8.py`, `tests/gpu_w3a16.py`, `tests/gpu_prefill_31b.py` and `tests/gpu_w4a16_prefill_tune.py` time the kernels on synthetic weights and report their differences from a reference. `tests/image_check_head.py`, `tests/image_check_w4.py` and `tests/image_check_w3.py` check the switches inside the image without the card. `tools/asm_loop_report.py` summarizes the instruction mix of a compiled kernel's main loop.

## License

Apache License 2.0; see `LICENSE`.
