"""
Experiment 03 — Configuration: Compute Profiles & Experiment Settings
=====================================================================

Three compute profiles to switch between hardware environments:

  laptop  — CPU-only, smallest model (Qwen2.5-0.5B-Instruct, ~1 GB)
            Use for development, debugging, quick sanity checks.

  home    — RTX 3070 Ti (8 GB VRAM), medium model (Llama-3.2-3B-Instruct)
            Use for full extraction runs on one dataset at a time.

  ucloud  — uCloud GPU (A100), Qwen2.5-7B-Instruct
            Use for multi-scale replication with both datasets.

Switching profiles:
    python extract_activations.py --profile laptop --quick   # dev
    python extract_activations.py --profile home             # home GPU
    python extract_activations.py --profile ucloud           # SDU uCloud

You can also override the model from the command line:
    python extract_activations.py --profile home --model Qwen/Qwen2.5-1.5B-Instruct
"""

import os
import sys


def model_safe_name(name: str) -> str:
    return name.replace("/", "_").replace("-", "_").replace(".", "_")

# ---------------------------------------------------------------------------
# Compute profiles
# ---------------------------------------------------------------------------
# Each profile specifies device, default model, and dtype.
# torch is imported lazily inside get_config() so that this module can be
# imported even when torch is not yet installed (e.g. for --help).
# ---------------------------------------------------------------------------

PROFILES = {
    "laptop": {
        "device": "cpu",
        "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "torch_dtype": "float32",          # CPU needs float32
        "max_new_tokens": 30,
        "description": "CPU-only, 0.5B model for testing & development",
    },
    "home": {
        "device": "cuda",
        "model_name": "Qwen/Qwen2.5-3B-Instruct",
        "torch_dtype": "float16",
        "max_new_tokens": 50,
        "description": "RTX 3070 Ti (8 GB VRAM), 3B model",
    },
    "ucloud": {
        "device": "cuda",
        "model_name": "Qwen/Qwen2.5-7B-Instruct",
        "torch_dtype": "float16",
        "max_new_tokens": 50,
        "description": "uCloud GPU (A100), 7B Qwen model for multi-scale replication",
    },
    "llama": {
        "device": "cuda",
        "model_name": "meta-llama/Llama-3.2-3B-Instruct",
        "torch_dtype": "float16",
        "max_new_tokens": 50,
        "description": "uCloud GPU (A100), Llama-3.2-3B for cross-architecture replication",
    },
    "llama_1b": {
        "device": "cuda",
        "model_name": "meta-llama/Llama-3.2-1B-Instruct",
        "torch_dtype": "float16",
        "max_new_tokens": 50,
        "description": "uCloud GPU (A100), Llama-3.2-1B — smallest Llama for cross-scale with 3B",
    },
    "qwen_72b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen2.5-72B-Instruct",
        "torch_dtype": "bfloat16",         # Qwen2.5-72B was trained in bfloat16
        "max_new_tokens": 50,
        "description": "uCloud B200 or multi-GPU A100, 72B Qwen — top of cross-scale range",
    },
    "qwen_32b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen2.5-32B-Instruct",
        # float16 (NOT bfloat16) for V100 compatibility: V100 (CC 7.0) has no
        # native bf16 Tensor Core support — bf16 falls back to software emulation
        # and is extremely slow / OOM-prone. Use fp16 on V100; switch to bfloat16
        # only on A100/H100 hardware.
        "torch_dtype": "float16",
        "max_new_tokens": 50,
        "description": "uCloud B200 or 3×V100-32GB, 32B Qwen — intermediate scale point",
    },
    "qwen3_30b_a3b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 50,
        "description": "uCloud B200, current Qwen3 MoE text-generation model — newest Qwen anchor",
    },
    "qwen3_235b_a22b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen3-235B-A22B-Instruct-2507",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 50,
        "description": "uCloud multi-B200, Qwen3 235B/A22B MoE — optional bigger-than-72B text-generation run",
    },
    "qwen3_1_7b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen3-1.7B",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 50,
        "description": "uCloud B200, Qwen3 dense 1.7B text model in answer-only chat mode",
    },
    "qwen3_4b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen3-4B",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 50,
        "description": "uCloud B200, Qwen3 dense 4B text model in answer-only chat mode",
    },
    "qwen3_8b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen3-8B",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 50,
        "description": "uCloud B200, Qwen3 dense 8B text model in answer-only chat mode",
    },
    "qwen3_14b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen3-14B",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 50,
        "description": "uCloud B200, Qwen3 dense 14B text model in answer-only chat mode",
    },
    "qwen3_32b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen3-32B",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 50,
        "description": "uCloud B200, Qwen3 dense 32B text model in answer-only chat mode",
    },
    "qwen_14b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen2.5-14B-Instruct",
        "torch_dtype": "float16",
        "max_new_tokens": 50,
        "description": "uCloud single or multi-GPU, 14B Qwen — probe coverage at scaling-law jump",
    },
    "qwen_1_5b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
        "torch_dtype": "float16",
        "max_new_tokens": 50,
        "description": "uCloud single GPU, 1.5B Qwen — small-scale probe anchor",
    },
    "qwen_0_5b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "torch_dtype": "float16",
        "max_new_tokens": 50,
        "description": "uCloud single GPU, 0.5B Qwen — smallest B200-scale probe anchor",
    },
    "qwen_3b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen2.5-3B-Instruct",
        "torch_dtype": "float16",
        "max_new_tokens": 50,
        "description": "uCloud single GPU, 3B Qwen — small dense scaling point",
    },
    "qwen_7b": {
        "device": "cuda",
        "model_name": "Qwen/Qwen2.5-7B-Instruct",
        "torch_dtype": "float16",
        "max_new_tokens": 50,
        "description": "uCloud single GPU, 7B Qwen — mid-small dense scaling point",
    },
    "llama_8b": {
        "device": "cuda",
        "model_name": "meta-llama/Llama-3.1-8B-Instruct",
        "model_safe": "meta_llama_Llama_3_1_8B_Instruct",
        "torch_dtype": "float16",
        "max_new_tokens": 50,
        "description": "uCloud single GPU, Llama-3.1-8B — probe cross-architecture replication at 8B",
    },
    "llama_70b": {
        "device": "cuda",
        "model_name": "meta-llama/Llama-3.1-70B-Instruct",
        "model_safe": "meta_llama_Llama_3_1_70B_Instruct",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 50,
        "description": "uCloud B200, Llama-3.1-70B — large Meta-family anchor aligned with 8B",
    },
    "llama_3_3_70b": {
        "device": "cuda",
        "model_name": "meta-llama/Llama-3.3-70B-Instruct",
        "model_safe": "meta_llama_Llama_3_3_70B_Instruct",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 50,
        "description": "uCloud B200, Llama-3.3-70B — optional newest-Meta 70B check",
    },
    "gemma_2_27b": {
        "device": "cuda",
        "model_name": "google/gemma-2-27b-it",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 50,
        "description": "uCloud B200, Gemma 2 27B — Google open-weight text-generation anchor",
    },
    "gemma_3_27b": {
        "device": "cuda",
        "model_name": "google/gemma-3-27b-it",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 50,
        "description": "uCloud B200, Gemma 3 27B — current Google open-weight text-only anchor",
    },
    "gpt_oss_120b": {
        "device": "cuda",
        "model_name": "openai/gpt-oss-120b",
        "torch_dtype": "auto",
        "max_new_tokens": 50,
        "description": "uCloud B200, OpenAI GPT-OSS 120B — open-weight sparse MoE text-generation anchor",
    },
    "gpt_oss_20b": {
        "device": "cuda",
        "model_name": "openai/gpt-oss-20b",
        "torch_dtype": "auto",
        "max_new_tokens": 50,
        "description": "uCloud B200, OpenAI GPT-OSS 20B — optional smaller OpenAI open-weight control",
    },
    "deepseek_r1_qwen_32b": {
        "device": "cuda",
        "model_name": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 80,
        "description": "uCloud B200, DeepSeek R1 distilled Qwen-32B — optional reasoning-style stress test",
    },
    "deepseek_r1_llama_70b": {
        "device": "cuda",
        "model_name": "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 80,
        "description": "uCloud B200, DeepSeek R1 distilled Llama-70B — optional reasoning-style stress test",
    },
}


def causal_lm_model_class(model_name: str):
    """Return the Transformers causal-LM class for text-only inference."""
    if "gemma-3" in model_name.lower():
        from transformers import Gemma3ForCausalLM
        return Gemma3ForCausalLM

    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM


def model_hidden_shape(model) -> tuple[int, int]:
    """Return (num_layers, hidden_dim) across standard and Gemma 3 configs."""
    config = model.config
    if hasattr(config, "num_hidden_layers") and hasattr(config, "hidden_size"):
        return config.num_hidden_layers, config.hidden_size
    if hasattr(config, "text_config"):
        text_config = config.text_config
        return text_config.num_hidden_layers, text_config.hidden_size
    raise AttributeError("Could not infer num_hidden_layers/hidden_size from model config")


def chat_template_kwargs(model_name: str) -> dict:
    """Return model-specific kwargs for tokenizer.apply_chat_template."""
    if "qwen3" in model_name.lower():
        return {"enable_thinking": False}
    return {}


def chat_template_messages(model_name: str, messages: list[dict]) -> list[dict]:
    """Return model-specific chat messages for tokenizer.apply_chat_template."""
    if "gemma" not in model_name.lower():
        return messages

    normalized = []
    pending_system = []
    for message in messages:
        role = message.get("role")
        content = message.get("content", "")
        if role == "system":
            pending_system.append(content)
        elif role == "user" and pending_system:
            normalized.append({
                "role": "user",
                "content": "\n\n".join(pending_system + [content]),
            })
            pending_system = []
        else:
            normalized.append(message)

    if pending_system:
        normalized.insert(0, {"role": "user", "content": "\n\n".join(pending_system)})
    return normalized

# ---------------------------------------------------------------------------
# Experiment settings
# ---------------------------------------------------------------------------

# Full experiment: all levels, 3 trials, both datasets
FULL_SETTINGS = {
    "corruption_levels": [0, 1, 2, 3, 5, 7, 10],
    "num_trials": 3,
    "seed": 42,
    "datasets": ["custom", "mquake"],
    "max_questions": None,          # None = use all questions
}

# Quick test: small subset, one trial, one dataset — validates the pipeline
QUICK_SETTINGS = {
    "corruption_levels": [0, 1, 3],
    "num_trials": 1,
    "seed": 42,
    "datasets": ["custom"],
    "max_questions": 5,             # first 5 questions only
}


def get_config(profile: str = "laptop", quick: bool = False) -> dict:
    """Return a merged config dict for the given profile.

    Parameters
    ----------
    profile : str
        One of "laptop", "home", "ucloud".
    quick : bool
        If True, use QUICK_SETTINGS for fast pipeline validation.

    Returns
    -------
    dict with keys from the selected profile + experiment settings.
    """
    import torch

    if profile not in PROFILES:
        print(f"ERROR: Unknown profile '{profile}'. "
              f"Choose from: {list(PROFILES.keys())}")
        sys.exit(1)

    cfg = dict(PROFILES[profile])               # shallow copy
    cfg["model_safe"] = cfg.get("model_safe", model_safe_name(cfg["model_name"]))

    # Resolve dtype string → torch dtype
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "auto": "auto",
    }
    cfg["torch_dtype"] = dtype_map[cfg["torch_dtype"]]

    # Merge experiment settings
    settings = QUICK_SETTINGS if quick else FULL_SETTINGS
    cfg.update(settings)

    # Auto-detect CUDA availability
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA requested but not available. Falling back to CPU.")
        cfg["device"] = "cpu"
        cfg["torch_dtype"] = torch.float32

    return cfg
