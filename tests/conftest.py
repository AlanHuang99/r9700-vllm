"""Processor-only test session: Triton runs every kernel in its interpreter, so the variable must be set before any
test module imports Triton."""
import os

os.environ.setdefault("TRITON_INTERPRET", "1")
