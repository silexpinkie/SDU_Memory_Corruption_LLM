"""
Same-family topical probe transfer.

Examples:
    python same_family_transfer.py --dataset custom --pair qwen14_qwen32
    python same_family_transfer.py --dataset mquake --pair llama70_llama33
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from cross_model_transfer import (  # type: ignore
    build_balanced_dataset,
    direct_transfer,
    load_activations,
)


SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "outputs" / "same_family_transfer"

MODEL_LABELS = {
    "Qwen_Qwen2_5_14B_Instruct": "Qwen2.5-14B",
    "Qwen_Qwen2_5_32B_Instruct": "Qwen2.5-32B",
    "meta_llama_Llama_3_1_70B_Instruct": "Llama-3.1-70B",
    "meta_llama_Llama_3_3_70B_Instruct": "Llama-3.3-70B",
}

PAIRS = {
    "qwen14_qwen32": (
        "Qwen_Qwen2_5_14B_Instruct",
        "Qwen_Qwen2_5_32B_Instruct",
    ),
    "llama70_llama33": (
        "meta_llama_Llama_3_1_70B_Instruct",
        "meta_llama_Llama_3_3_70B_Instruct",
    ),
}


def _label(model_safe: str) -> str:
    return MODEL_LABELS.get(model_safe, model_safe)


def _load_balanced(model_safe: str, dataset: str, control: str):
    loaded = load_activations(model_safe, dataset, control)
    if loaded is None:
        raise FileNotFoundError(
            f"Missing {control} activations for {model_safe}/{dataset}. "
            "Run extract_activations.py and the matching control extraction first."
        )
    treat_acts, ctrl_acts, treat_meta, ctrl_meta, _config = loaded
    return build_balanced_dataset(treat_acts, ctrl_acts, treat_meta, ctrl_meta)


def run_pair(pair_name: str, dataset: str, control: str) -> dict[str, object]:
    left, right = PAIRS[pair_name]
    print(f"\n=== Same-family transfer: {dataset} / {pair_name} ===")
    left_bal = _load_balanced(left, dataset, control)
    right_bal = _load_balanced(right, dataset, control)

    results = []
    for source, target, source_bal, target_bal in [
        (left, right, left_bal, right_bal),
        (right, left, right_bal, left_bal),
    ]:
        result = direct_transfer(source_bal, target_bal, _label(source), _label(target))
        if result is not None:
            result["family_transfer"] = True
            result["pair"] = pair_name
            results.append(result)

    return {
        "dataset": dataset,
        "control_type": control,
        "pair": pair_name,
        "models": [_label(left), _label(right)],
        "direct_transfer": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Same-family topical probe transfer")
    parser.add_argument("--dataset", choices=["custom", "mquake"], required=True)
    parser.add_argument("--pair", choices=sorted(PAIRS), required=True)
    parser.add_argument("--control", choices=["topical", "irrelevant"], default="topical")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = run_pair(args.pair, args.dataset, args.control)
    out_path = OUT_DIR / f"same_family_transfer_{args.pair}_{args.dataset}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nResults saved: {os.fspath(out_path)}")


if __name__ == "__main__":
    main()