"""Serving integrations: a batched engine for 32-token blocks and a vLLM plug-in for DiffusionGemma."""
from .block32_engine import Block32Engine, BlockModel, Generation, load_llada2, load_sdar
from .vllm_diffusiongemma import PagedRouter, build_llm

__all__ = ["Block32Engine", "BlockModel", "Generation", "PagedRouter", "build_llm", "load_llada2", "load_sdar"]
