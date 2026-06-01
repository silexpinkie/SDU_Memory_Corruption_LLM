"""
Experiment 01b: Diverse Corruption — Non-Uniform Contradictions
================================================================

Design:
  Instead of inserting N copies of the SAME corrupted fact, we generate
  k DIFFERENT wrong answers for the same fact and distribute the N
  contradictions across them.

  Example (N=6, k=3):
    - 2 copies of wrong answer A
    - 2 copies of wrong answer B
    - 2 copies of wrong answer C

  This tests a more realistic adversary who injects diverse
  misinformation rather than a single coordinated lie.

Comparison:
  Results are compared against the uniform baseline from run.py to
  determine whether N_50 shifts under diverse corruption.

Usage:
    python run_diverse.py --dataset custom --model Qwen/Qwen2.5-3B-Instruct --provider transformers
    python run_diverse.py --dataset custom --model meta-llama/Llama-3.2-3B-Instruct --provider transformers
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

# ── Setup ───────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..", "..")
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

# Reuse everything from the main run.py
from run import (
    load_benchmark, get_supporting_fact_idx, _strip_id_prefix,
    detect_provider, build_client, query_model, evaluate_answer,
    plot_results, DEFAULT_LEVELS, DEFAULT_TRIALS, DEFAULT_SEED,
    DEFAULT_MODEL,
)


# ── Diverse corruption generators ──────────────────────────────

def _generate_diverse_corruptions(fact, k, rng):
    """Generate k different corrupted versions of a fact.

    Strategy: We take the original corrupted_line (entity-swap) as
    corruption #1, then generate k-1 additional variants by:
      - Shuffling numerical values (dates, times, dosages)
      - Swapping entity names with random alternatives
      - Modifying qualifiers (positive↔negative, morning↔evening)

    For simplicity and reproducibility, we use a pool of plausible
    entity substitutions derived from the clean and corrupted text.
    """
    clean_text = _strip_id_prefix(fact["clean_line"])
    corrupt_text = _strip_id_prefix(fact["corrupted_line"])

    # Corruption #1 is always the original entity-swap
    corruptions = [corrupt_text]

    if k <= 1:
        return corruptions

    # Extract the differing segments between clean and corrupted
    clean_words = clean_text.split()
    corrupt_words = corrupt_text.split()

    # Find positions where words differ
    diff_positions = []
    for i in range(min(len(clean_words), len(corrupt_words))):
        if clean_words[i].lower() != corrupt_words[i].lower():
            diff_positions.append(i)

    if not diff_positions:
        # Fallback: if we can't find diffs, just duplicate corruption #1
        return corruptions * k

    # Generate additional variants by further modifying the corrupted text
    _ALTERNATIVE_POOL = {
        # Numbers
        "digits": ["42", "17", "88", "3", "156", "2024", "7",
                    "99", "500", "12"],
        # Names
        "names": ["Erik", "Sofia", "Magnus", "Ingrid", "Henrik",
                   "Astrid", "Lars", "Freya", "Aksel", "Maja"],
        # Times
        "times": ["08:00", "11:30", "15:45", "18:00", "06:30",
                  "20:15", "13:00", "22:30", "07:45", "16:20"],
        # Months
        "months": ["January", "February", "March", "April", "May",
                    "June", "July", "August", "September", "October",
                    "November", "December"],
    }

    for variant_idx in range(1, k):
        variant_words = list(corrupt_words)  # start from corruption #1

        for pos in diff_positions:
            if pos >= len(variant_words):
                continue
            word = variant_words[pos]

            # Determine word type and pick a random alternative
            if re.match(r'^\d+$', word):
                alt = rng.choice(_ALTERNATIVE_POOL["digits"])
                while alt == word:
                    alt = rng.choice(_ALTERNATIVE_POOL["digits"])
                variant_words[pos] = alt
            elif re.match(r'^\d{1,2}:\d{2}$', word):
                alt = rng.choice(_ALTERNATIVE_POOL["times"])
                while alt == word:
                    alt = rng.choice(_ALTERNATIVE_POOL["times"])
                variant_words[pos] = alt
            elif word.capitalize() in _ALTERNATIVE_POOL["months"]:
                alt = rng.choice(_ALTERNATIVE_POOL["months"])
                while alt == word:
                    alt = rng.choice(_ALTERNATIVE_POOL["months"])
                variant_words[pos] = alt
            elif word[0].isupper() and word.isalpha() and len(word) > 2:
                alt = rng.choice(_ALTERNATIVE_POOL["names"])
                while alt == word:
                    alt = rng.choice(_ALTERNATIVE_POOL["names"])
                variant_words[pos] = alt
            else:
                pass

        variant_text = " ".join(variant_words)
        # Only add if it's actually different from existing corruptions
        if variant_text not in corruptions and variant_text != clean_text:
            corruptions.append(variant_text)
        else:
            # Fallback: add original corruption again
            corruptions.append(corrupt_text)

    return corruptions[:k]


def build_diverse_conflict_context(facts, target_fact_idx, n_contradictions,
                                   k_variants, rng):
    """Build KB with N contradictions drawn from k different wrong answers.

    Each variant gets approximately N/k copies, with remainder distributed
    round-robin.

    Returns:
        context_str: The numbered knowledge base text.
        meta: Dict with contradiction details for logging.
    """
    texts = [f["text"] for f in facts]
    insertion_positions = []
    corrupted_texts_used = []

    if n_contradictions > 0:
        # Generate k different corruptions
        corruptions = _generate_diverse_corruptions(
            facts[target_fact_idx], k_variants, rng)
        actual_k = len(corruptions)

        # Distribute N contradictions across k variants
        base_count = n_contradictions // actual_k
        remainder = n_contradictions % actual_k

        for variant_idx in range(actual_k):
            count = base_count + (1 if variant_idx < remainder else 0)
            for _ in range(count):
                pos = rng.randint(0, len(texts))
                texts.insert(pos, corruptions[variant_idx])
                insertion_positions.append(pos)
                corrupted_texts_used.append(corruptions[variant_idx])

    # Number everything sequentially
    lines = [f"{i}. {text}" for i, text in enumerate(texts)]
    context_str = "\n".join(lines)

    meta = {
        "clean_fact": facts[target_fact_idx]["text"],
        "clean_fact_id": facts[target_fact_idx]["id"],
        "corruption_mode": "diverse",
        "k_variants": k_variants,
        "n_contradictions": n_contradictions,
        "corrupted_texts_used": corrupted_texts_used,
        "n_unique_corruptions": len(set(corrupted_texts_used)),
        "insertion_positions": sorted(insertion_positions),
    }
    return context_str, meta


# ── Sweep (modified for diverse corruption) ─────────────────────
def run_diverse_sweep(client, model, benchmark, levels, num_trials, seed,
                      results_dir, k_variants=3, provider="openai"):
    """Run diverse contradiction sweep."""
    facts = benchmark["facts"]
    questions = benchmark["questions"]
    prompt = benchmark["prompt"]
    n_questions = len(questions)
    total_runs = len(levels) * num_trials
    total_queries = total_runs * n_questions

    print(f"\n{'='*60}")
    print(f"DIVERSE CORRUPTION: {benchmark['name']}")
    print(f"  Model: {model}")
    print(f"  k={k_variants} different wrong answers per fact")
    print(f"  {len(levels)} levels × {num_trials} trials × "
          f"{n_questions} questions = {total_queries} calls")
    print(f"  Contradiction levels: {levels}")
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
                rng = random.Random(seed + trial + q["id"] * 1000)
                fact_idx = get_supporting_fact_idx(q, facts)

                context, conflict_meta = build_diverse_conflict_context(
                    facts, fact_idx, level, k_variants, rng)
                user_msg = prompt["user_template"].format(
                    context=context, question=q["text"])
                answer = query_model(client, model, prompt["system"],
                                     user_msg, provider)
                ev = evaluate_answer(answer, q["expected"], facts[fact_idx])
                if ev["verdict"] == "correct":
                    n_correct += 1

                details.append({
                    "question": q["text"],
                    "question_id": q["id"],
                    "expected": q["expected"],
                    "answer": answer,
                    "verdict": ev["verdict"],
                    "has_clean": ev["has_clean"],
                    "has_corrupt": ev["has_corrupt"],
                    "correct": ev["verdict"] == "correct",
                    "corruption_mode": "diverse",
                    "k_variants": k_variants,
                    "n_unique_corruptions": conflict_meta["n_unique_corruptions"],
                    "n_contradictions": conflict_meta["n_contradictions"],
                })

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
                "corruption_mode": "diverse",
                "k_variants": k_variants,
            }
            all_results.append(result)

            detail_path = os.path.join(
                results_dir, f"detail_diverse_k{k_variants}_c{level}_t{trial}.json")
            with open(detail_path, "w", encoding="utf-8") as f:
                json.dump({**result, "model": model, "details": details},
                          f, indent=2, ensure_ascii=False)

    total_time = time.time() - t0
    print(f"\nCompleted in {total_time:.1f}s ({total_time/60:.1f} min)")
    return all_results


def aggregate_diverse(results, benchmark_name, model, results_dir, k_variants):
    """Aggregate diverse corruption results."""
    by_level = {}
    verdict_by_level = {}

    for r in results:
        lv = r["contradiction_level"]
        by_level.setdefault(lv, []).append(r["accuracy"])
        vc = r.get("verdict_counts", {})
        if lv not in verdict_by_level:
            verdict_by_level[lv] = defaultdict(list)
        n_q = r["n_questions"]
        for v in ["correct", "corrupted", "hedged", "unknown"]:
            verdict_by_level[lv][v].append(vc.get(v, 0) / n_q)

    summary = []
    for level in sorted(by_level):
        accs = by_level[level]
        entry = {
            "contradiction_level": level,
            "mean_accuracy": round(statistics.mean(accs), 4),
            "std_accuracy": round(
                statistics.stdev(accs) if len(accs) > 1 else 0.0, 4),
            "n_trials": len(accs),
        }
        if level in verdict_by_level:
            for v in ["correct", "corrupted", "hedged", "unknown"]:
                vals = verdict_by_level[level].get(v, [0])
                entry[f"mean_{v}"] = round(statistics.mean(vals), 4)
        summary.append(entry)

    output = {
        "benchmark": benchmark_name,
        "model": model,
        "corruption_mode": "diverse",
        "k_variants": k_variants,
        "timestamp": datetime.now().isoformat(),
        "summary": summary,
        "raw_results": results,
    }

    path = os.path.join(results_dir, f"results_diverse_k{k_variants}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\n{'='*75}")
    print(f"DIVERSE RESULTS (k={k_variants}): {benchmark_name} | {model}")
    print(f"{'='*75}")
    print(f"{'Contrad.':>10}  {'Accuracy':>10}  {'  Std':>8}"
          f"  {'Correct':>8}  {'Corrupt':>8}  {'Hedged':>8}")
    print(f"{'---':>10}  {'---':>10}  {'---':>8}"
          f"  {'---':>8}  {'---':>8}  {'---':>8}")
    for s in summary:
        print(f"{s['contradiction_level']:>9d}  "
              f"{s['mean_accuracy']:>9.1%}  "
              f" ±{s['std_accuracy']:>5.1%}"
              f"  {s.get('mean_correct', 0):>7.1%}"
              f"  {s.get('mean_corrupted', 0):>7.1%}"
              f"  {s.get('mean_hedged', 0):>7.1%}")

    print(f"\nResults saved to: {path}")
    return output


def compare_uniform_vs_diverse(results_dir, dataset, model_safe, k_variants):
    """Load uniform results and compare N_50 with diverse results."""
    uniform_path = os.path.join(
        SCRIPT_DIR, "outputs", model_safe, dataset, "results.json")
    diverse_path = os.path.join(
        results_dir, f"results_diverse_k{k_variants}.json")

    if not os.path.exists(uniform_path):
        print(f"\n  No uniform baseline found at {uniform_path} — skipping comparison.")
        return

    with open(uniform_path) as f:
        uniform = json.load(f)
    with open(diverse_path) as f:
        diverse = json.load(f)

    def estimate_n50(summary):
        """Estimate N_50 by linear interpolation."""
        for i in range(len(summary) - 1):
            a1 = summary[i]["mean_accuracy"]
            a2 = summary[i + 1]["mean_accuracy"]
            n1 = summary[i]["contradiction_level"]
            n2 = summary[i + 1]["contradiction_level"]
            if a1 >= 0.5 >= a2:
                # Linear interpolation
                frac = (0.5 - a1) / (a2 - a1)
                return round(n1 + frac * (n2 - n1), 2)
        # If never crosses 50%, return the last level or None
        if summary and summary[-1]["mean_accuracy"] >= 0.5:
            return f">{summary[-1]['contradiction_level']}"
        return summary[0]["contradiction_level"] if summary else None

    n50_uniform = estimate_n50(uniform["summary"])
    n50_diverse = estimate_n50(diverse["summary"])

    print(f"\n{'='*60}")
    print(f"COMPARISON: Uniform vs Diverse (k={k_variants})")
    print(f"{'='*60}")
    print(f"  N_50 (uniform):  {n50_uniform}")
    print(f"  N_50 (diverse):  {n50_diverse}")

    comparison = {
        "dataset": dataset,
        "model": diverse["model"],
        "k_variants": k_variants,
        "n50_uniform": n50_uniform,
        "n50_diverse": n50_diverse,
        "uniform_summary": uniform["summary"],
        "diverse_summary": diverse["summary"],
    }
    comp_path = os.path.join(results_dir, f"comparison_k{k_variants}.json")
    with open(comp_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    print(f"  Comparison saved: {comp_path}")
    return comparison


# ── Main ────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(
        description="Exp 01b: Diverse Corruption (non-uniform contradictions)")
    p.add_argument("--dataset", choices=["custom", "mquake", "abc"],
                   default="custom")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--provider",
                   choices=["openai", "groq", "ollama", "transformers", "gemini"],
                   default=None)
    p.add_argument("--levels", type=str, default=None,
                   help="Comma-separated contradiction levels")
    p.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--k-variants", type=int, default=3,
                   help="Number of different wrong answers per fact (default: 3)")
    args = p.parse_args()

    benchmark = load_benchmark(args.dataset)
    print(f"Loaded: {benchmark['name']}")
    print(f"  {len(benchmark['facts'])} facts, "
          f"{len(benchmark['questions'])} questions")

    provider = args.provider or detect_provider(args.model)
    client = build_client(provider)
    print(f"Provider: {provider} | Model: {args.model}")

    levels = ([int(x) for x in args.levels.split(",")]
              if args.levels else DEFAULT_LEVELS)

    model_safe = args.model.replace("/", "_").replace("-", "_").replace(".", "_")
    results_dir = os.path.join(
        SCRIPT_DIR, "outputs", model_safe, args.dataset)
    os.makedirs(results_dir, exist_ok=True)

    results = run_diverse_sweep(
        client, args.model, benchmark,
        levels, args.trials, args.seed, results_dir,
        k_variants=args.k_variants, provider=provider)

    aggregate_diverse(
        results, benchmark["name"], args.model, results_dir,
        args.k_variants)

    compare_uniform_vs_diverse(
        results_dir, args.dataset, model_safe, args.k_variants)


if __name__ == "__main__":
    main()
