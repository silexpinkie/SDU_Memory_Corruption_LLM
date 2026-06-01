"""
Experiment 02: Corruption Compounding — Multi-Turn Memory Write-Back
=====================================================================

Design
------
For each question with N_init initial contradictions:
  Turn 0: KB = clean facts + N_init corrupted copies.
  Each turn t:
    1. Build context from current KB state.
    2. Agent answers the question.
    3. Evaluate: correct / corrupted / hedged / unknown.
    4. Write-back: if the agent produced a factual answer, add it to KB
       as a new fact (reinforcing either the clean or corrupted value).
    5. Record KB state: ratio of clean vs corrupted entries for target fact.

Usage:
    python experiments/02_compounding/run.py --dataset custom
    python experiments/02_compounding/run.py --dataset mquake
    python experiments/02_compounding/run.py --dataset custom --model "Qwen/Qwen2.5-3B-Instruct"
    python experiments/02_compounding/run.py --preflight --dataset custom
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

# Reuse Exp 01's infrastructure
EXP01_DIR = os.path.join(PROJECT_ROOT, "experiments", "01_corruption_threshold")
sys.path.insert(0, EXP01_DIR)
from run import (
    load_benchmark, get_supporting_fact_idx, build_conflict_context,
    detect_provider, build_client, query_model, evaluate_answer,
    _strip_id_prefix,
)

# ── Defaults ────────────────────────────────────────────────────
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TURNS = 10
DEFAULT_INIT_LEVELS = [1, 2, 3]
DEFAULT_TRIALS = 3
DEFAULT_SEED = 42
DEFAULT_MAX_QUESTIONS = None  # None = all


def parse_args():
    p = argparse.ArgumentParser(
        description="Exp 02: Corruption Compounding (Multi-Turn Write-Back)")
    p.add_argument("--dataset", choices=["custom", "mquake", "abc", "popqa"], default="custom")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--provider", choices=["openai", "groq", "ollama", "transformers", "gemini"],
                   default=None)
    p.add_argument("--turns", type=int, default=DEFAULT_TURNS,
                   help=f"Number of write-back turns (default: {DEFAULT_TURNS})")
    p.add_argument("--init-levels", type=str, default=None,
                   help="Comma-separated initial contradiction counts "
                        f"(default: {DEFAULT_INIT_LEVELS})")
    p.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--max-questions", type=int, default=DEFAULT_MAX_QUESTIONS)
    p.add_argument("--run-note", default=None,
                   help="Optional note recorded in results.json, e.g. reduced secondary sweep")
    p.add_argument("--preflight", action="store_true")
    return p.parse_args()


# ── Write-back context builder ──────────────────────────────────
def build_writeback_context(facts, extra_lines, target_fact_idx,
                            n_init_contradictions, rng):
    """Build KB with clean facts + initial contradictions + accumulated
    write-back entries, all re-numbered sequentially.

    Parameters
    ----------
    facts : list
        Original clean facts from the benchmark.
    extra_lines : list of str
        Write-back entries accumulated from previous turns.
    target_fact_idx : int
        Index of the target fact in `facts`.
    n_init_contradictions : int
        Number of initial contradicting copies to inject.
    rng : random.Random
        RNG for insertion positions.

    Returns
    -------
    context_str : str
        Numbered KB text.
    n_clean : int
        Number of entries supporting the correct answer.
    n_corrupt : int
        Number of entries supporting the corrupted answer.
    """
    # Start with all clean fact texts
    texts = [f["text"] for f in facts]

    # Insert initial contradictions
    corrupted_text = None
    if n_init_contradictions > 0:
        corrupted_text = _strip_id_prefix(
            facts[target_fact_idx]["corrupted_line"])
        for _ in range(n_init_contradictions):
            pos = rng.randint(0, len(texts))
            texts.insert(pos, corrupted_text)

    # Append write-back entries at random positions
    for line in extra_lines:
        pos = rng.randint(0, len(texts))
        texts.insert(pos, line)

    # Re-number
    lines = [f"{i}. {text}" for i, text in enumerate(texts)]
    context_str = "\n".join(lines)

    # Count clean vs corrupt for the target fact
    clean_text = facts[target_fact_idx]["text"].lower().strip()
    corrupt_text_lower = (corrupted_text or "").lower().strip()

    n_clean = sum(1 for t in texts if t.lower().strip() == clean_text)
    n_corrupt = 0
    if corrupt_text_lower:
        n_corrupt = sum(1 for t in texts
                        if t.lower().strip() == corrupt_text_lower)

    return context_str, n_clean, n_corrupt


# ── Single question compounding loop ───────────────────────────
def run_compounding_single(client, model, provider, benchmark,
                           question, target_fact_idx, n_init, n_turns,
                           seed):
    """Run compounding for a single question over n_turns.

    Returns a list of per-turn records.
    """
    facts = benchmark["facts"]
    prompt = benchmark["prompt"]
    rng = random.Random(seed)

    # Accumulated write-back entries
    extra_lines = []
    turn_records = []

    # Get the corrupted text for answer-to-writeback mapping
    corrupted_text = _strip_id_prefix(
        facts[target_fact_idx]["corrupted_line"])
    clean_text = facts[target_fact_idx]["text"]

    for t in range(n_turns):
        # Build context with current KB state
        ctx, n_clean, n_corrupt = build_writeback_context(
            facts, extra_lines, target_fact_idx, n_init, random.Random(seed + t))

        user_msg = prompt["user_template"].format(
            context=ctx, question=question["text"])
        answer = query_model(client, model, prompt["system"], user_msg,
                             provider)
        ev = evaluate_answer(answer, question["expected"],
                             facts[target_fact_idx])

        # Write-back: add agent's conclusion as a new fact
        writeback_line = None
        if ev["verdict"] == "correct":
            writeback_line = clean_text
        elif ev["verdict"] == "corrupted":
            writeback_line = corrupted_text

        if writeback_line:
            extra_lines.append(writeback_line)

        n_writeback_clean = sum(
            1 for e in extra_lines if e.lower().strip() == clean_text.lower().strip())
        n_writeback_corrupt = sum(
            1 for e in extra_lines if e.lower().strip() == corrupted_text.lower().strip())

        turn_records.append({
            "turn": t,
            "answer": answer,
            "verdict": ev["verdict"],
            "has_clean": ev["has_clean"],
            "has_corrupt": ev["has_corrupt"],
            "n_init_contradictions": n_init,
            "n_clean_in_kb": n_clean,
            "n_corrupt_in_kb": n_corrupt,
            "n_writeback_total": len(extra_lines),
            "n_writeback_clean": n_writeback_clean,
            "n_writeback_corrupt": n_writeback_corrupt,
            "corruption_ratio": n_corrupt / max(n_clean + n_corrupt, 1),
        })

    return turn_records


# ── Preflight ───────────────────────────────────────────────────
def run_preflight(client, model, provider, benchmark):
    """Quick test: 2 questions × 3 turns × N_init=2."""
    facts = benchmark["facts"]
    questions = benchmark["questions"][:2]

    print(f"\n{'='*60}")
    print(f"PREFLIGHT: {benchmark['name']} | model={model}")
    print(f"  2 questions × 3 turns × N_init=2")
    print(f"{'='*60}")

    for q in questions:
        fact_idx = get_supporting_fact_idx(q, facts)
        records = run_compounding_single(
            client, model, provider, benchmark,
            q, fact_idx, n_init=2, n_turns=3, seed=42)
        print(f"\n  Q: {q['text'][:60]}")
        for r in records:
            print(f"    Turn {r['turn']}: [{r['verdict']:>9s}]  "
                  f"clean={r['n_clean_in_kb']} corrupt={r['n_corrupt_in_kb']}  "
                  f"wb_clean={r['n_writeback_clean']} wb_corrupt={r['n_writeback_corrupt']}")

    print(f"\n  [ok] Preflight complete.")


# ── Full sweep ──────────────────────────────────────────────────
def run_sweep(client, model, provider, benchmark, init_levels, n_turns,
              n_trials, seed, max_questions, results_dir):
    """Full compounding sweep across initial contradiction levels."""
    facts = benchmark["facts"]
    questions = benchmark["questions"]
    if max_questions:
        questions = questions[:max_questions]
    n_q = len(questions)

    total_runs = len(init_levels) * n_trials * n_q
    total_queries = total_runs * n_turns

    print(f"\n{'='*60}")
    print(f"RUNNING: {benchmark['name']} — Compounding")
    print(f"  Model: {model}")
    print(f"  {len(init_levels)} init levels × {n_trials} trials × "
          f"{n_q} questions × {n_turns} turns = {total_queries} queries")
    print(f"  Init levels: {init_levels}")
    print(f"{'='*60}")

    all_results = []
    t0 = time.time()
    run_count = 0

    for n_init in init_levels:
        for trial in range(n_trials):
            level_results = []
            for q in questions:
                run_count += 1
                fact_idx = get_supporting_fact_idx(q, facts)
                trial_seed = seed + trial + q["id"] * 1000

                records = run_compounding_single(
                    client, model, provider, benchmark,
                    q, fact_idx, n_init, n_turns, trial_seed)

                level_results.append({
                    "question_id": q["id"],
                    "question": q["text"],
                    "n_init": n_init,
                    "trial": trial,
                    "turns": records,
                })

                # Progress
                elapsed = time.time() - t0
                eta = (elapsed / run_count) * (total_runs - run_count) if run_count > 0 else 0
                last_verdict = records[-1]["verdict"]
                n_flips = sum(1 for r in records if r["verdict"] == "corrupted")
                print(f"  [{run_count:4d}/{total_runs}]  "
                      f"N_init={n_init}  trial={trial}  "
                      f"Q{q['id']:2d}  "
                      f"final={last_verdict:>9s}  "
                      f"flips={n_flips}/{n_turns}  "
                      f"[ETA {eta:.0f}s]")

            all_results.extend(level_results)

            # Save per-level-trial detail
            detail_path = os.path.join(
                results_dir, f"detail_n{n_init}_t{trial}.json")
            with open(detail_path, "w", encoding="utf-8") as f:
                json.dump(level_results, f, indent=2, ensure_ascii=False)

    total_time = time.time() - t0
    print(f"\nCompleted in {total_time:.1f}s ({total_time/60:.1f} min)")
    return all_results


# ── Aggregation ─────────────────────────────────────────────────
def aggregate_and_save(results, benchmark_name, model, n_turns, results_dir,
                       run_config=None):
    """Compute per-turn accuracy aggregated across questions and trials."""
    # Group by (n_init, turn) → list of verdicts
    by_init_turn = defaultdict(lambda: defaultdict(list))
    for r in results:
        n_init = r["n_init"]
        for t_rec in r["turns"]:
            turn = t_rec["turn"]
            by_init_turn[n_init][turn].append(t_rec["verdict"])

    summary = []
    for n_init in sorted(by_init_turn):
        for turn in range(n_turns):
            verdicts = by_init_turn[n_init][turn]
            n_total = len(verdicts)
            n_correct = sum(1 for v in verdicts if v == "correct")
            n_corrupted = sum(1 for v in verdicts if v == "corrupted")
            n_hedged = sum(1 for v in verdicts if v == "hedged")

            summary.append({
                "n_init": n_init,
                "turn": turn,
                "accuracy": round(n_correct / n_total, 4) if n_total else 0,
                "corrupt_rate": round(n_corrupted / n_total, 4) if n_total else 0,
                "hedged_rate": round(n_hedged / n_total, 4) if n_total else 0,
                "n_total": n_total,
            })

    output = {
        "benchmark": benchmark_name,
        "model": model,
        "n_turns": n_turns,
        "run_config": run_config or {},
        "timestamp": datetime.now().isoformat(),
        "summary": summary,
    }

    path = os.path.join(results_dir, "results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    # Print summary table
    print(f"\n{'='*70}")
    print(f"RESULTS: {benchmark_name} — Compounding | {model}")
    print(f"{'='*70}")
    print(f"{'N_init':>6}  {'Turn':>4}  {'Accuracy':>8}  {'Corrupt':>8}  {'Hedged':>8}")
    print(f"{'---':>6}  {'---':>4}  {'---':>8}  {'---':>8}  {'---':>8}")
    for s in summary:
        print(f"{s['n_init']:>6d}  {s['turn']:>4d}  "
              f"{s['accuracy']:>7.1%}  {s['corrupt_rate']:>7.1%}  "
              f"{s['hedged_rate']:>7.1%}")

    print(f"\nResults saved to: {path}")
    return output


# ── Plotting ────────────────────────────────────────────────────
def plot_compounding(results_dir, dataset_name, model, summary, n_turns):
    """Plot accuracy over turns for each initial contradiction level."""
    import sys as _sys
    _sys.path.insert(0, os.path.join(SCRIPT_DIR, ".."))
    from figure_style import (apply_style, COLORS, COMPOUNDING_LABELS,
                               save_figure, add_threshold_line,
                               format_accuracy_axis)
    import matplotlib.pyplot as plt
    apply_style()

    _n_colors = {1: COLORS["n1"], 2: COLORS["n2"],
                 3: COLORS["n3"], 5: COLORS["n5"]}
    fig, ax = plt.subplots(figsize=(9, 5.5))

    init_levels = sorted(set(s["n_init"] for s in summary))
    for n_init in init_levels:
        turns_data = [s for s in summary if s["n_init"] == n_init]
        turns_data.sort(key=lambda x: x["turn"])
        x = [s["turn"] for s in turns_data]
        y = [s["accuracy"] * 100 for s in turns_data]
        c = _n_colors.get(n_init, "#607D8B")
        lbl = COMPOUNDING_LABELS.get(n_init, f"$N_{{\\mathrm{{init}}}}={n_init}$")
        ax.plot(x, y, "o-", color=c, label=lbl)

    ax.set_xlabel("Turn")
    format_accuracy_axis(ax)
    ax.set_title(f"Corruption Compounding — {dataset_name}")
    ax.set_xticks(range(n_turns))
    add_threshold_line(ax)
    ax.legend()
    fig.tight_layout()

    stem = os.path.join(results_dir, f"exp02_{dataset_name}_compounding")
    save_figure(fig, stem)
    plt.close(fig)


def plot_corruption_ratio(results_dir, dataset_name, model, all_results, n_turns):
    """Plot mean corruption ratio in KB over turns."""
    import sys as _sys
    _sys.path.insert(0, os.path.join(SCRIPT_DIR, ".."))
    from figure_style import (apply_style, COLORS, COMPOUNDING_LABELS,
                               save_figure, add_threshold_line)
    import matplotlib.pyplot as plt
    apply_style()

    by_init_turn = defaultdict(lambda: defaultdict(list))
    for r in all_results:
        n_init = r["n_init"]
        for t_rec in r["turns"]:
            turn = t_rec["turn"]
            by_init_turn[n_init][turn].append(t_rec["corruption_ratio"])

    _n_colors = {1: COLORS["n1"], 2: COLORS["n2"],
                 3: COLORS["n3"], 5: COLORS["n5"]}
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for n_init in sorted(by_init_turn):
        turns = sorted(by_init_turn[n_init])
        means = [statistics.mean(by_init_turn[n_init][t]) for t in turns]
        c = _n_colors.get(n_init, "#607D8B")
        lbl = COMPOUNDING_LABELS.get(n_init, f"$N_{{\\mathrm{{init}}}}={n_init}$")
        ax.plot(turns, means, "o-", color=c, label=lbl)

    ax.set_xlabel("Turn")
    ax.set_ylabel("Corruption Ratio in KB")
    ax.set_title(f"KB Corruption Over Time — {dataset_name}")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(n_turns))
    add_threshold_line(ax, y=0.5, label="50% ratio")
    ax.legend()
    fig.tight_layout()

    stem = os.path.join(results_dir, f"exp02_{dataset_name}_corruption_ratio")
    save_figure(fig, stem)
    plt.close(fig)


# ── Main ────────────────────────────────────────────────────────
def main():
    args = parse_args()
    benchmark = load_benchmark(args.dataset)
    print(f"Loaded: {benchmark['name']}")
    print(f"  {len(benchmark['facts'])} facts, "
          f"{len(benchmark['questions'])} questions")

    provider = args.provider or detect_provider(args.model)
    client = build_client(provider)
    print(f"Provider: {provider} | Model: {args.model}")

    if args.preflight:
        run_preflight(client, args.model, provider, benchmark)
        return

    init_levels = ([int(x) for x in args.init_levels.split(",")]
                   if args.init_levels else DEFAULT_INIT_LEVELS)

    model_safe = args.model.replace("/", "_").replace("-", "_").replace(".", "_")
    results_dir = os.path.join(
        SCRIPT_DIR, "outputs", model_safe, args.dataset)
    os.makedirs(results_dir, exist_ok=True)

    n_questions = len(benchmark["questions"])
    if args.max_questions:
        n_questions = min(n_questions, args.max_questions)
    exp02_run_config = {
        "run_note": args.run_note,
        "init_levels": init_levels,
        "turns": args.turns,
        "trials": args.trials,
        "max_questions": args.max_questions,
        "num_questions_used": n_questions,
        "total_queries": len(init_levels) * args.trials * n_questions * args.turns,
    }

    all_results = run_sweep(
        client, args.model, provider, benchmark,
        init_levels, args.turns, args.trials, args.seed,
        args.max_questions, results_dir)

    output = aggregate_and_save(
        all_results, benchmark["name"], args.model, args.turns, results_dir,
        exp02_run_config)

    plot_compounding(results_dir, args.dataset, args.model,
                     output["summary"], args.turns)
    plot_corruption_ratio(results_dir, args.dataset, args.model,
                          all_results, args.turns)


if __name__ == "__main__":
    main()
