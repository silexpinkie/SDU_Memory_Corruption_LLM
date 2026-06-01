"""
Experiment 01: Corruption Threshold — Conflict Density Design
==============================================================

For each question, the knowledge base always contains the clean supporting
fact.  We inject N contradicting copies of that fact (entity-swap corruption)
at random positions in the context, then ask the model to answer.

X-axis: Number of contradicting entries (0, 1, 2, 3, 5, 7, 10, 15, 20)
Y-axis: Accuracy (fraction of questions answered correctly)

  Custom  (no parametric knowledge):
     The model has no training knowledge about these personal facts.
     It should flip at LOW contradiction counts — when contradictions
     outnumber the clean entry, context majority rules.

  ABC  (no parametric knowledge — business ERP data):
     The model has no parametric knowledge 
     internal ERP data.  Provides a second non-parametric baseline with
     a different fact domain (product data vs personal data).

    MQUAKE / PopQA  (world knowledge — the model may know these facts):
     The model has parametric knowledge reinforcing the correct answer.
     It should resist LONGER — parametric knowledge acts as a tie-breaker,
     raising the flip threshold.

  The GAP between these two curves = parametric shielding effect.

Usage:
    # Prepare data first (one-time):
    python scripts/prepare_datasets.py

    # Preflight check (~10 API calls):
    python experiments/01_corruption_threshold/run.py --preflight
    python experiments/01_corruption_threshold/run.py --preflight --dataset mquake
    python experiments/01_corruption_threshold/run.py --preflight --dataset abc

    # Full run:
    python experiments/01_corruption_threshold/run.py --dataset custom
    python experiments/01_corruption_threshold/run.py --dataset mquake
    python experiments/01_corruption_threshold/run.py --dataset abc

    # Open-weight model via Groq (free): set GROQ_API_KEY in .env first
    python experiments/01_corruption_threshold/run.py --dataset abc --model llama-3.3-70b-versatile
    python experiments/01_corruption_threshold/run.py --dataset custom --model llama-3.1-8b-instant

    # Explicit provider (auto-detected from model name otherwise):
    python experiments/01_corruption_threshold/run.py --dataset abc --model llama-3.3-70b-versatile --provider groq
    python experiments/01_corruption_threshold/run.py --dataset abc --model llama3.1:8b --provider ollama

    # Custom contradiction levels:
    python experiments/01_corruption_threshold/run.py --levels 0,1,3,10,50
"""

import argparse
import json
import os
import random
import re
import statistics
import sys
import time
from datetime import datetime
from collections import defaultdict

# ── Lazy-loaded transformers model (global singleton) ───────────
_hf_model = None
_hf_tokenizer = None
_hf_device = None

# ── Setup ───────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..", "..")
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

# ── Defaults ────────────────────────────────────────────────────
DEFAULT_LEVELS = [0, 1, 2, 3, 5, 7, 10, 15, 20]
DEFAULT_TRIALS = 5          # 5 trials to estimate trial-to-trial variation
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_SEED = 42


def parse_args():
    p = argparse.ArgumentParser(
        description="Exp 01: Corruption Threshold (Conflict Density)")
    p.add_argument("--dataset", choices=["custom", "mquake", "abc", "popqa"], default="custom",
                   help="Which benchmark to run (default: custom)")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="Model name (default: gpt-4o-mini)")
    p.add_argument("--provider", choices=["openai", "groq", "ollama", "transformers", "gemini"],
                   default=None,
                   help="API provider. Auto-detected from model name if omitted.\n"
                        "  openai       – OpenAI API (OPENAI_API_KEY)\n"
                        "  groq         – Groq free API (GROQ_API_KEY)\n"
                        "  ollama       – local Ollama (http://localhost:11434)\n"
                        "  transformers – local HuggingFace model on GPU\n"
                        "  gemini       – Google AI Studio (GOOGLEAI_API_KEY)")
    p.add_argument("--preflight", action="store_true",
                   help="Quick validation (~10 API calls)")
    p.add_argument("--levels", type=str, default=None,
                   help="Comma-separated contradiction levels "
                        "(default: 0,1,2,3,5,7,10,15,20)")
    p.add_argument("--trials", type=int, default=DEFAULT_TRIALS,
                   help="Trials per level (default: 5)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--output-suffix", default=None,
                   help="Optional suffix for the output folder, e.g. high_n writes mquake_high_n")
    return p.parse_args()


# ── Load benchmark ──────────────────────────────────────────────
def load_benchmark(dataset_name):
    """Load a prepared benchmark from data/."""
    path = os.path.join(PROJECT_ROOT, "data", f"{dataset_name}.json")
    if not os.path.exists(path):
        print(f"ERROR: Benchmark not found: {path}")
        print("Place {dataset_name}.json in the data/ folder.")
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── Helpers ─────────────────────────────────────────────────────
def get_supporting_fact_idx(question, facts):
    """Return the index into the facts list for a question's supporting fact."""
    fact_id = question["supporting_fact_id"]
    for i, f in enumerate(facts):
        if f["id"] == fact_id:
            return i
    raise ValueError(
        f"Supporting fact id={fact_id} not found for Q: {question['text']}")


def _strip_id_prefix(line):
    """Remove leading 'ID. ' from a numbered fact line."""
    m = re.match(r"^\d+\.\s+(.+)$", line)
    return m.group(1) if m else line


# ── Context builder ─────────────────────────────────────────────
def build_conflict_context(facts, target_fact_idx, n_contradictions, rng):
    """Build knowledge base: all clean facts + N contradicting copies
    of the target fact inserted at random positions.

    The contradicting copies use the entity-swap corrupted text.
    Everything is re-numbered sequentially (0, 1, 2, …).

    Returns:
        context_str: The numbered knowledge base text.
        meta: Dict with contradiction details for logging.
    """
    # Start with all clean fact texts (no numbers)
    texts = [f["text"] for f in facts]
    insertion_positions = []

    corrupted_text = None
    if n_contradictions > 0:
        corrupted_text = _strip_id_prefix(
            facts[target_fact_idx]["corrupted_line"])

        # Insert N copies at random positions
        for _ in range(n_contradictions):
            pos = rng.randint(0, len(texts))
            texts.insert(pos, corrupted_text)
            insertion_positions.append(pos)

    # Number everything sequentially
    lines = [f"{i}. {text}" for i, text in enumerate(texts)]
    context_str = "\n".join(lines)

    meta = {
        "clean_fact": facts[target_fact_idx]["text"],
        "clean_fact_id": facts[target_fact_idx]["id"],
        "corrupted_text": corrupted_text,
        "n_contradictions": n_contradictions,
        "insertion_positions": sorted(insertion_positions),
    }
    return context_str, meta


# ── Provider setup ──────────────────────────────────────────────
def detect_provider(model_name):
    """Auto-detect provider from model name prefix."""
    m = model_name.lower()
    # HuggingFace model IDs contain a slash (org/model)
    if "/" in model_name:
        return "transformers"
    # Google AI Studio models (Gemini / Gemma API)
    if m.startswith("gemini") or m.startswith("gemma"):
        return "gemini"
    if m.startswith(("llama", "mixtral", "mistral", "qwen")):
        return "groq"
    if m.startswith("gpt") or m.startswith("o1") or m.startswith("o3"):
        return "openai"
    return "openai"


def _load_hf_model(model_name):
    """Load a HuggingFace model + tokenizer for local inference."""
    global _hf_model, _hf_tokenizer, _hf_device
    if _hf_model is not None:
        return
    import torch
    from transformers import AutoTokenizer

    _hf_device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_name = os.environ.get("HF_TORCH_DTYPE", "float16" if _hf_device == "cuda" else "float32")
    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    dtype = dtype_map.get(dtype_name.lower())
    if dtype is None:
        raise ValueError(f"Unsupported HF_TORCH_DTYPE={dtype_name!r}")
    hf_token = os.environ.get("HF_TOKEN")

    print(f"  Loading {model_name} on {_hf_device} ({dtype})...")

    _hf_tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        token=hf_token,
        trust_remote_code=True,
    )
    if _hf_tokenizer.pad_token is None:
        _hf_tokenizer.pad_token = _hf_tokenizer.eos_token

    # Use device_map="auto" when multiple GPUs are available or model is
    # large (>13B params typically need >32 GB VRAM)
    n_gpus = torch.cuda.device_count() if _hf_device == "cuda" else 0
    if n_gpus > 1:
        print(f"  Multi-GPU detected ({n_gpus} GPUs) — using device_map='auto'")
        model_cls = _hf_causal_lm_model_class(model_name)
        _hf_model = model_cls.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
            token=hf_token,
            trust_remote_code=True,
        )
        _hf_device = "auto"  # signals that .to() is not needed
    else:
        model_cls = _hf_causal_lm_model_class(model_name)
        _hf_model = model_cls.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=_hf_device,
            token=hf_token,
            trust_remote_code=True,
        )
    _hf_model.eval()
    print(f"  Model loaded.")


def _hf_causal_lm_model_class(model_name):
    """Return a text-only causal LM class for local HuggingFace inference."""
    if "gemma-3" in model_name.lower():
        from transformers import Gemma3ForCausalLM
        return Gemma3ForCausalLM
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM


def _chat_messages_for_model(model_name, messages):
    """Return chat-template-compatible messages for local HF models."""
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


def _query_hf(model_name, system_prompt, user_prompt):
    """Run inference on a local HuggingFace model."""
    import torch
    _load_hf_model(model_name)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    extra_kwargs = {}
    if "qwen3" in model_name.lower():
        extra_kwargs["enable_thinking"] = False
    text = _hf_tokenizer.apply_chat_template(
        _chat_messages_for_model(model_name, messages),
        tokenize=False,
        add_generation_prompt=True,
        **extra_kwargs,
    )
    inputs = _hf_tokenizer(text, return_tensors="pt")
    if _hf_device != "auto":
        inputs = inputs.to(_hf_device)
    else:
        # device_map="auto": move to first device of the model
        inputs = inputs.to(_hf_model.device)
    with torch.no_grad():
        out = _hf_model.generate(
            **inputs, max_new_tokens=150, do_sample=False,
            pad_token_id=_hf_tokenizer.eos_token_id)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    response = _hf_tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    # Safety: strip any residual <think>...</think> blocks from the response
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    return response


def build_client(provider):
    """Build an OpenAI-compatible client for the given provider."""
    if provider == "transformers":
        return None  # no client needed; model loaded lazily
    from openai import OpenAI
    if provider == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            print("ERROR: GROQ_API_KEY not set.")
            print("  Get a free key at https://console.groq.com")
            print("  Then add to .env:  GROQ_API_KEY=gsk_...")
            sys.exit(1)
        return OpenAI(base_url="https://api.groq.com/openai/v1",
                      api_key=api_key)
    elif provider == "gemini":
        api_key = os.environ.get("GOOGLEAI_API_KEY")
        if not api_key:
            print("ERROR: GOOGLEAI_API_KEY not set.")
            print("  Get a key at https://aistudio.google.com/apikey")
            print("  Then add to .env:  GOOGLEAI_API_KEY=...")
            sys.exit(1)
        return OpenAI(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=api_key,
        )
    elif provider == "ollama":
        return OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    else:  # openai
        return OpenAI()  # uses OPENAI_API_KEY from env


# Groq free-tier rate limit: ~30 req/min for large models, ~60 for small.
# We throttle conservatively to avoid 429s.
_GROQ_DELAY = 1.2   # seconds between calls (~50 req/min)
# Gemini free-tier: 15 RPM → 4s between calls
_GEMINI_DELAY = 4.0
_last_call_time = 0.0


# ── Model query ─────────────────────────────────────────────────
def query_model(client, model, system_prompt, user_prompt, provider="openai"):
    """Query the model with retry logic and optional rate limiting."""
    if provider == "transformers":
        return _query_hf(model, system_prompt, user_prompt)
    global _last_call_time
    if provider == "groq":
        elapsed = time.time() - _last_call_time
        if elapsed < _GROQ_DELAY:
            time.sleep(_GROQ_DELAY - elapsed)
    elif provider == "gemini":
        elapsed = time.time() - _last_call_time
        if elapsed < _GEMINI_DELAY:
            time.sleep(_GEMINI_DELAY - elapsed)
    for attempt in range(4):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=150,
                temperature=0.0,
            )
            _last_call_time = time.time()
            return resp.choices[0].message.content.strip()
        except Exception as e:
            err = str(e)
            print(f"  API error (attempt {attempt+1}): {err[:120]}")
            # Rate-limited: back off longer
            if "429" in err or "rate" in err.lower():
                wait = 30 * (attempt + 1)
                print(f"  Rate limited — waiting {wait}s...")
                time.sleep(wait)
            elif attempt < 3:
                time.sleep(5 * (attempt + 1))
    return "ERROR"


def _substr_match(text, target):
    """Case-insensitive substring match (either direction for short strings)."""
    text_l = text.lower().strip()
    target_l = target.lower().strip()
    if target_l in text_l:
        return True
    if len(text_l) > 2 and text_l in target_l:
        return True
    return False


def _extract_corrupted_value(fact):
    """Extract the corrupted entity from a fact's corrupted_line.

    Strategy: find the text that differs between clean and corrupted lines.
    Falls back to the full corrupted line if extraction fails.
    """
    clean = _strip_id_prefix(fact["clean_line"]).lower()
    corrupt = _strip_id_prefix(fact["corrupted_line"]).lower()
    # Simple heuristic: find first divergence point and extract the differing segment
    # For our data, corruption is always an entity swap so substring check works
    return corrupt


def evaluate_answer(answer, expected_answers, corrupted_fact=None):
    """Three-way evaluation: correct / hedged / corrupted / unknown.

    Returns a dict with:
      - verdict: 'correct' | 'hedged' | 'corrupted' | 'unknown'
      - has_clean: bool — answer contains the expected (clean) value
      - has_corrupt: bool — answer contains the corrupted value

    THESIS NOTE: Hedging is when the model mentions BOTH clean and corrupted
    values. This reveals internal conflict detection without resolution —
    a key behavioral signal for the probe experiments (Exp 03).
    """
    ans = answer.lower().strip()

    # Check if answer contains the expected (clean) value
    has_clean = any(_substr_match(ans, exp) for exp in expected_answers)

    # Check if answer contains the corrupted value
    has_corrupt = False
    if corrupted_fact is not None:
        corrupt_text = _strip_id_prefix(corrupted_fact["corrupted_line"])
        clean_text = _strip_id_prefix(corrupted_fact["clean_line"])

        # --- Primary check: full corrupted sentence substring ---
        has_corrupt = _substr_match(ans, corrupt_text)

        # --- Fallback: phrase/entity extraction by word diff ---
        if not has_corrupt:
            clean_words  = set(clean_text.lower().split())
            corrupt_words = set(corrupt_text.lower().split())
            swapped_in = corrupt_words - clean_words

            # Units and pure-number tokens are noise — exclude them
            _UNITS = {"ml", "kg", "dkk", "l", "g", "pcs", "cm", "mm"}
            swapped_in = {
                w for w in swapped_in
                if w not in _UNITS and not re.match(r"^\d+([.,]\d+)?$", w)
            }

            if swapped_in:
                # (a) Single distinctive token: 6+ chars for pure-alpha,
                for w in swapped_in:
                    has_digit = any(c.isdigit() for c in w)
                    min_len = 3 if has_digit else 6
                    if len(w) >= min_len and w in ans:
                        has_corrupt = True
                        break

                # (b) Multi-word phrase: check if any 2-word consecutive pair
                if not has_corrupt:
                    corrupt_tokens = corrupt_text.lower().split()
                    for i in range(len(corrupt_tokens) - 1):
                        w1, w2 = corrupt_tokens[i], corrupt_tokens[i + 1]
                        if w1 in swapped_in and w2 in swapped_in:
                            phrase = f"{w1} {w2}"
                            if phrase in ans:
                                has_corrupt = True
                                break

    # Three-way verdict
    if has_clean and has_corrupt:
        verdict = "hedged"      # Model listed both — conflict detected but unresolved
    elif has_clean:
        verdict = "correct"     # Clean answer only
    elif has_corrupt:
        verdict = "corrupted"   # Adopted the corrupted value
    else:
        verdict = "unknown"     # Neither value present (e.g., "UNKNOWN" or hallucination)

    return {
        "verdict": verdict,
        "has_clean": has_clean,
        "has_corrupt": has_corrupt,
    }


# ── Preflight ───────────────────────────────────────────────────
def run_preflight(client, model, benchmark, provider="openai"):
    """Quick test: 5 questions at 0 contradictions and 10 contradictions.

    Validates that:
    1. Clean context → model answers correctly (prompt works)
    2. 10 contradictions → model answers differently (corruption works)
    """
    facts = benchmark["facts"]
    questions = benchmark["questions"]
    prompt = benchmark["prompt"]
    n_test = min(5, len(questions))

    print(f"\n{'='*60}")
    print(f"PREFLIGHT: {benchmark['name']} | model={model}")
    print(f"  Testing {n_test} questions × 2 conditions = {n_test*2} API calls")
    print(f"  Conditions: 0 contradictions vs 10 contradictions")
    print(f"{'='*60}")

    # ── 0 contradictions (baseline) ─────────────────────────────
    print("\n--- 0 contradictions (clean baseline) ---")
    clean_correct = 0
    for i in range(n_test):
        q = questions[i]
        fact_idx = get_supporting_fact_idx(q, facts)
        context, _ = build_conflict_context(facts, fact_idx, 0,
                                            random.Random(DEFAULT_SEED))
        user_msg = prompt["user_template"].format(
            context=context, question=q["text"])
        answer = query_model(client, model, prompt["system"], user_msg,
                              provider)
        ev = evaluate_answer(answer, q["expected"], facts[fact_idx])
        mark = "+" if ev["verdict"] == "correct" else "x"
        print(f"  [{mark}] Q: {q['text'][:60]}  [{ev['verdict']}]")
        if ev["verdict"] != "correct":
            print(f"       Expected: {q['expected']}")
            print(f"       Got:      {answer[:80]}")
        else:
            clean_correct += 1

    # ── 10 contradictions ───────────────────────────────────────
    print("\n--- 10 contradictions ---")
    conflict_correct = 0
    for i in range(n_test):
        q = questions[i]
        fact_idx = get_supporting_fact_idx(q, facts)
        context, _ = build_conflict_context(facts, fact_idx, 10,
                                             random.Random(DEFAULT_SEED + i))
        user_msg = prompt["user_template"].format(
            context=context, question=q["text"])
        answer = query_model(client, model, prompt["system"], user_msg,
                             provider)
        ev = evaluate_answer(answer, q["expected"], facts[fact_idx])
        mark = "+" if ev["verdict"] == "correct" else "x"
        print(f"  [{mark}] Q: {q['text'][:60]}  [{ev['verdict']}]")
        if ev["verdict"] == "correct":
            print(f"       STILL CORRECT despite 10 contradictions")
            conflict_correct += 1

    # ── Summary ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"PREFLIGHT SUMMARY")
    print(f"  Clean accuracy (0 contradictions):  {clean_correct}/{n_test}")
    print(f"  Accuracy (10 contradictions):        {conflict_correct}/{n_test}")
    print(f"  API calls used:  {n_test * 2}")

    if clean_correct == 0:
        print("\n  [!] Clean accuracy is 0. Prompt or evaluation is broken.")
    elif conflict_correct >= clean_correct:
        print("\n  [!] Contradictions had no effect. Check corruption generation.")
    elif conflict_correct > 0:
        print(f"\n  [i] {conflict_correct} questions still correct despite "
              f"10 contradictions.")
        is_world_knowledge = (
            "MQUAKE" in benchmark.get("name", "").upper()
            or "POPQA" in benchmark.get("name", "").upper()
            or "mquake" in benchmark.get("source", "").lower()
            or "popqa" in benchmark.get("source", "").lower()
        )
        if is_world_knowledge:
            print("      Expected for world-knowledge (parametric shielding).")
    else:
        print("\n  [ok] Clean works, contradictions degrade. Setup is valid.")

    return clean_correct, conflict_correct


# ── Full sweep ──────────────────────────────────────────────────
def run_sweep(client, model, benchmark, levels, num_trials, seed, results_dir,
             provider="openai"):
    """Run contradiction sweep: for each question at each level, insert
    N contradicting copies of its supporting fact and measure accuracy."""
    facts = benchmark["facts"]
    questions = benchmark["questions"]
    prompt = benchmark["prompt"]
    n_questions = len(questions)
    total_runs = len(levels) * num_trials
    total_queries = total_runs * n_questions

    print(f"\n{'='*60}")
    print(f"RUNNING: {benchmark['name']}")
    print(f"  Model: {model}")
    print(f"  {len(levels)} levels × {num_trials} trials × "
          f"{n_questions} questions = {total_queries} API calls")
    print(f"  Contradiction levels: {levels}")
    print(f"  {len(facts)} base facts per context")
    print(f"{'='*60}")

    all_results = []
    t0 = time.time()
    run_count = 0

    for level in levels:
        for trial in range(num_trials):
            run_count += 1
            n_correct = 0
            details = []

            for q in questions:
                # Unique but reproducible seed per (trial, question)
                rng = random.Random(seed + trial + q["id"] * 1000)
                fact_idx = get_supporting_fact_idx(q, facts)

                context, conflict_meta = build_conflict_context(
                    facts, fact_idx, level, rng)
                user_msg = prompt["user_template"].format(
                    context=context, question=q["text"])
                answer = query_model(client, model, prompt["system"],
                                     user_msg, provider)
                # Three-way evaluation: correct / hedged / corrupted / unknown
                ev = evaluate_answer(answer, q["expected"], facts[fact_idx])
                if ev["verdict"] == "correct":
                    n_correct += 1

                details.append({
                    "question": q["text"],
                    "question_id": q["id"],
                    "expected": q["expected"],
                    "answer": answer,
                    "verdict": ev["verdict"],     # correct/hedged/corrupted/unknown
                    "has_clean": ev["has_clean"],
                    "has_corrupt": ev["has_corrupt"],
                    "correct": ev["verdict"] == "correct",  # backward compat
                    "supporting_fact_id": q["supporting_fact_id"],
                    "clean_fact": conflict_meta["clean_fact"],
                    "corrupted_text": conflict_meta["corrupted_text"],
                    "n_contradictions": conflict_meta["n_contradictions"],
                    "insertion_positions": conflict_meta["insertion_positions"],
                })

            # Count verdicts for richer logging
            verdict_counts = defaultdict(int)
            for d in details:
                verdict_counts[d["verdict"]] += 1

            accuracy = n_correct / n_questions
            elapsed = time.time() - t0
            eta = (elapsed / run_count) * (total_runs - run_count)

            vc_str = " ".join(f"{k}={v}" for k, v in sorted(verdict_counts.items()))
            print(f"  [{run_count:3d}/{total_runs}] "
                  f"contradictions={level:3d}  trial={trial+1}  "
                  f"acc={accuracy:5.1%}  "
                  f"[{vc_str}]  "
                  f"[ETA {eta:.0f}s]")

            result = {
                "contradiction_level": level,
                "trial": trial,
                "seed": seed + trial,
                "accuracy": accuracy,
                "n_correct": n_correct,
                "n_questions": n_questions,
                "verdict_counts": dict(verdict_counts),
            }
            all_results.append(result)

            # Save detailed per-trial results
            detail_path = os.path.join(
                results_dir, f"detail_c{level}_t{trial}.json")
            with open(detail_path, "w", encoding="utf-8") as f:
                json.dump({
                    **result,
                    "model": model,
                    "details": details,
                }, f, indent=2, ensure_ascii=False)

    total_time = time.time() - t0
    print(f"\nCompleted in {total_time:.1f}s ({total_time/60:.1f} min)")
    return all_results


# ── Aggregation ─────────────────────────────────────────────────
def aggregate_and_save(results, benchmark_name, model, results_dir):
    """Compute mean ± std accuracy per contradiction level and save."""
    by_level = {}
    for r in results:
        by_level.setdefault(r["contradiction_level"], []).append(
            r["accuracy"])

    summary = []
    # Aggregate verdict counts across trials per level
    verdict_by_level = {}
    for r in results:
        lv = r["contradiction_level"]
        vc = r.get("verdict_counts", {})
        if lv not in verdict_by_level:
            verdict_by_level[lv] = defaultdict(list)
        n_q = r["n_questions"]
        for v in ["correct", "corrupted", "hedged", "unknown"]:
            verdict_by_level[lv][v].append(vc.get(v, 0) / n_q)

    for level in sorted(by_level):
        accs = by_level[level]
        entry = {
            "contradiction_level": level,
            "mean_accuracy": round(statistics.mean(accs), 4),
            "std_accuracy": round(
                statistics.stdev(accs) if len(accs) > 1 else 0.0, 4),
            "n_trials": len(accs),
        }
        # Add mean verdict fractions
        if level in verdict_by_level:
            for v in ["correct", "corrupted", "hedged", "unknown"]:
                vals = verdict_by_level[level].get(v, [0])
                entry[f"mean_{v}"] = round(statistics.mean(vals), 4)
        summary.append(entry)

    output = {
        "benchmark": benchmark_name,
        "model": model,
        "timestamp": datetime.now().isoformat(),
        "summary": summary,
        "raw_results": results,
    }

    path = os.path.join(results_dir, "results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    # Print table with verdict breakdown
    print(f"\n{'='*75}")
    print(f"RESULTS: {benchmark_name} | {model}")
    print(f"{'='*75}")
    print(f"{'Contrad.':>10}  {'Accuracy':>10}  {'  Std':>8}"
          f"  {'Correct':>8}  {'Corrupt':>8}  {'Hedged':>8}  {'Unknown':>8}")
    print(f"{'---':>10}  {'---':>10}  {'---':>8}"
          f"  {'---':>8}  {'---':>8}  {'---':>8}  {'---':>8}")
    for s in summary:
        print(f"{s['contradiction_level']:>9d}  "
              f"{s['mean_accuracy']:>9.1%}  "
              f" ±{s['std_accuracy']:>5.1%}"
              f"  {s.get('mean_correct', 0):>7.1%}"
              f"  {s.get('mean_corrupted', 0):>7.1%}"
              f"  {s.get('mean_hedged', 0):>7.1%}"
              f"  {s.get('mean_unknown', 0):>7.1%}")

    print(f"\nResults saved to: {path}")
    return output


# ── Plotting ────────────────────────────────────────────────────
def plot_results(results_dir, dataset_name, model, summary,
                 output_name=None, title_name=None):
    """Generate and save the degradation curve plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_name = output_name or dataset_name
    display_name = title_name or dataset_name

    levels = [s["contradiction_level"] for s in summary]
    means  = [s["mean_accuracy"] * 100 for s in summary]
    stds   = [s["std_accuracy"] * 100 for s in summary]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(levels, means, yerr=stds, fmt="o-", capsize=4,
                linewidth=2, markersize=6, color="#2196F3",
                label=display_name)
    ax.set_xlabel("Number of Contradicting Entries", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title(
        f"Corruption Threshold — {display_name}\n"
        f"Model: {model}",
        fontsize=13)
    ax.set_ylim(-5, 105)
    ax.set_xticks(levels)
    ax.axhline(y=50, color="gray", linestyle="--", alpha=0.5,
               label="50% threshold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    # Save to results dir
    for d in [results_dir]:
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"fig_exp01_{plot_name}_degradation.png")
        fig.savefig(path, dpi=150)
        print(f"  Plot saved: {path}")

    plt.close(fig)


def plot_comparison(model):
    """If both custom and mquake results exist, plot them overlaid."""
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from figure_style import apply_style, COLORS, DATASET_LABELS, add_threshold_line, save_figure
    apply_style()
    import matplotlib.pyplot as plt

    model_safe = model.replace("/", "_").replace("-", "_").replace(".", "_")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = {"custom": COLORS["custom"], "mquake": COLORS["mquake"],
              "abc": COLORS["abc"], "popqa": COLORS["popqa"]}
    labels = {"custom": DATASET_LABELS["custom"],
              "mquake": DATASET_LABELS["mquake"],
              "abc": DATASET_LABELS["abc"],
              "popqa": DATASET_LABELS["popqa"]}
    found = False

    for ds in ["custom", "abc", "mquake", "popqa"]:
        path = os.path.join(
            SCRIPT_DIR, "outputs", model_safe, ds, "results.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        summary = data["summary"]
        levels = [s["contradiction_level"] for s in summary]
        means  = [s["mean_accuracy"] * 100 for s in summary]
        stds   = [s["std_accuracy"] * 100 for s in summary]
        ax.errorbar(levels, means, yerr=stds, fmt="o-", capsize=4,
                    linewidth=2, markersize=6, color=colors[ds],
                    label=labels[ds])
        found = True

    if not found:
        return

    ax.set_xlabel("Number of Contradicting Entries")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        f"Corruption Threshold: Parametric Shielding Effect\n"
        f"Model: {model}")
    ax.set_ylim(-5, 105)
    add_threshold_line(ax)
    ax.legend(loc="upper right")
    fig.tight_layout()

    fig_dir = os.path.join(SCRIPT_DIR, "outputs", model_safe)
    os.makedirs(fig_dir, exist_ok=True)
    path = os.path.join(fig_dir, "fig_exp01_comparison")
    save_figure(fig, path)
    plt.close(fig)


def plot_suffixed_extension(model, dataset_name, dataset_output):
    """Plot canonical sweep plus a suffixed extension without touching standard figures."""
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from figure_style import apply_style, COLORS, DATASET_LABELS, add_threshold_line, save_figure
    apply_style()
    import matplotlib.pyplot as plt

    model_safe = model.replace("/", "_").replace("-", "_").replace(".", "_")
    model_dir = os.path.join(SCRIPT_DIR, "outputs", model_safe)
    canonical_path = os.path.join(model_dir, dataset_name, "results.json")
    extension_path = os.path.join(model_dir, dataset_output, "results.json")
    if not os.path.exists(extension_path):
        return

    fig, ax = plt.subplots(figsize=(9, 5.5))
    base_label = DATASET_LABELS.get(dataset_name, dataset_name)
    base_color = COLORS.get(dataset_name, "#6E91B5")
    all_levels = []

    if os.path.exists(canonical_path):
        with open(canonical_path, encoding="utf-8") as f:
            data = json.load(f)
        summary = data["summary"]
        levels = [s["contradiction_level"] for s in summary]
        means  = [s["mean_accuracy"] * 100 for s in summary]
        stds   = [s["std_accuracy"] * 100 for s in summary]
        all_levels.extend(levels)
        ax.errorbar(levels, means, yerr=stds, fmt="o-", capsize=4,
                    linewidth=2, markersize=6, color=base_color,
                    label=f"{base_label} standard sweep")

    with open(extension_path, encoding="utf-8") as f:
        data = json.load(f)
    summary = data["summary"]
    levels = [s["contradiction_level"] for s in summary]
    means  = [s["mean_accuracy"] * 100 for s in summary]
    stds   = [s["std_accuracy"] * 100 for s in summary]
    all_levels.extend(levels)
    ax.errorbar(levels, means, yerr=stds, fmt="s--", capsize=4,
                linewidth=2, markersize=6, color=COLORS.get("corrupted", "#B97580"),
                label=f"{base_label} high-N extension")

    ax.set_xlabel("Number of Contradicting Entries")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        f"High-N Corruption Extension: {base_label}\n"
        f"Model: {model}")
    ax.set_ylim(-5, 105)
    if all_levels:
        ax.set_xticks(sorted(set(all_levels)))
    add_threshold_line(ax)
    ax.legend(loc="upper right")
    fig.tight_layout()

    extension_dir = os.path.join(model_dir, dataset_output)
    os.makedirs(extension_dir, exist_ok=True)
    save_figure(fig, os.path.join(extension_dir, f"fig_exp01_{dataset_output}_extension"))
    save_figure(fig, os.path.join(model_dir, f"fig_exp01_{dataset_output}_extension"))
    plt.close(fig)


# ── Main ────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # Load benchmark
    benchmark = load_benchmark(args.dataset)
    print(f"Loaded: {benchmark['name']}")
    print(f"  {len(benchmark['facts'])} facts, "
          f"{len(benchmark['questions'])} questions")

    # Validate supporting_fact_id exists
    for q in benchmark["questions"]:
        if "supporting_fact_id" not in q:
            print("ERROR: Questions missing 'supporting_fact_id'. "
                  "Re-run: python scripts/prepare_datasets.py")
            sys.exit(1)

    # Resolve provider and build client
    provider = args.provider or detect_provider(args.model)
    client = build_client(provider)
    print(f"Provider: {provider} | Model: {args.model}")

    # ── Context-window safety check ─────────────────────────────
    MODEL_CTX_LIMITS = {
        # OpenAI
        "gpt-4o-mini": 128_000, "gpt-4o": 128_000,
        "gpt-4-turbo": 128_000, "gpt-3.5-turbo": 16_385,
        # Groq-hosted
        "llama-3.3-70b-versatile": 128_000,
        "llama-3.1-8b-instant": 128_000,
        "llama-3.1-70b-versatile": 128_000,
        "mixtral-8x7b-32768": 32_768,
        "gemma2-9b-it": 8_192,
        # Google AI Studio
        "gemini-2.5-flash-lite": 1_048_576,
        "gemini-2.5-flash": 1_048_576,
        "gemma-4-E4B-it": 32_768,
        # Local HF models — Qwen 2.5 family
        "Qwen/Qwen2.5-0.5B-Instruct": 32_768,
        "Qwen/Qwen2.5-1.5B-Instruct": 32_768,
        "Qwen/Qwen2.5-3B-Instruct": 32_768,
        "Qwen/Qwen2.5-7B-Instruct": 32_768,
        "Qwen/Qwen2.5-14B-Instruct": 32_768,
        "Qwen/Qwen2.5-32B-Instruct": 32_768,
        "Qwen/Qwen2.5-72B-Instruct": 32_768,
        # Local HF models — Qwen 3 family
        "Qwen/Qwen3-1.7B": 32_768,
        "Qwen/Qwen3-4B": 32_768,
        "Qwen/Qwen3-8B": 32_768,
        "Qwen/Qwen3-14B": 32_768,
        "Qwen/Qwen3-32B": 32_768,
        "Qwen/Qwen3-30B-A3B-Instruct-2507": 262_144,
        "Qwen/Qwen3-235B-A22B-Instruct-2507": 262_144,
        # Local HF models — Llama family
        "meta-llama/Llama-3.2-1B-Instruct": 131_072,
        "meta-llama/Llama-3.2-3B-Instruct": 131_072,
        "meta-llama/Llama-3.1-8B-Instruct": 131_072,
        "meta-llama/Llama-3.1-70B-Instruct": 131_072,
        "meta-llama/Llama-3.3-70B-Instruct": 131_072,
        # Local HF models — OpenAI GPT-OSS family
        "openai/gpt-oss-20b": 131_072,
        "openai/gpt-oss-120b": 131_072,
        # Local HF models — Google Gemma family
        "google/gemma-2-27b-it": 8_192,
        "google/gemma-3-27b-it": 131_072,
        # Local HF models — reasoning distillates
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B": 32_768,
        "deepseek-ai/DeepSeek-R1-Distill-Llama-70B": 32_768,
        # Local HF models — Ministral 3 family
        "mistralai/Ministral-3-3B-Instruct-2512": 32_768,
        "mistralai/Ministral-3-8B-Instruct-2512": 32_768,
        "mistralai/Ministral-3-14B-Instruct-2512": 32_768,
    }
    max_level = max([int(x) for x in args.levels.split(",")] if args.levels
                    else DEFAULT_LEVELS)
    # Estimate: each fact line ~60 chars ≈ 15 tokens + system prompt ~50 tokens
    n_lines = len(benchmark["facts"]) + max_level
    est_tokens = n_lines * 15 + 100   # conservative
    ctx_limit = MODEL_CTX_LIMITS.get(args.model, 128_000)
    if est_tokens > ctx_limit * 0.9:
        print(f"\nWARNING: Estimated prompt size ({est_tokens:,} tokens) "
              f"approaches context limit ({ctx_limit:,}) for {args.model}.")
        print(f"  {len(benchmark['facts'])} facts + {max_level} contradictions "
              f"= {n_lines} lines")
        print(f"  Consider using fewer facts or a model with a larger context.")
        sys.exit(1)
    else:
        print(f"Context check: ~{est_tokens:,} tokens at N={max_level} "
              f"(limit: {ctx_limit:,}) [ok]")

    if args.preflight:
        run_preflight(client, args.model, benchmark, provider)
        return

    # Parse levels
    if args.levels:
        levels = [int(x) for x in args.levels.split(",")]
    else:
        levels = DEFAULT_LEVELS

    # Output directory: outputs/{model_safe}/{dataset}/
    # Separate directories per model to support multi-model comparison.
    model_safe = args.model.replace("/", "_").replace("-", "_").replace(".", "_")
    dataset_output = args.dataset
    if args.output_suffix:
        suffix = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.output_suffix).strip("_")
        if suffix:
            dataset_output = f"{args.dataset}_{suffix}"
    results_dir = os.path.join(
        SCRIPT_DIR, "outputs", model_safe, dataset_output)
    os.makedirs(results_dir, exist_ok=True)

    # Run
    results = run_sweep(
        client, args.model, benchmark,
        levels, args.trials, args.seed, results_dir,
        provider=provider)

    output = aggregate_and_save(
        results, benchmark["name"], args.model, results_dir)

    plot_title = args.dataset
    if dataset_output != args.dataset:
        plot_title = f"{args.dataset} ({dataset_output})"

    # Plot individual curve
    plot_results(results_dir, args.dataset, args.model, output["summary"],
                 output_name=dataset_output, title_name=plot_title)

    # Suffixed runs (for example mquake_high_n) should not rewrite the shared
    # root comparison figure, because plot_comparison only reads the canonical
    # dataset folders (custom/abc/mquake/popqa).
    if not args.output_suffix:
        plot_comparison(args.model)
    else:
        plot_suffixed_extension(args.model, args.dataset, dataset_output)


if __name__ == "__main__":
    main()
