"""
Prepare experiment datasets for Experiment 01: Corruption Threshold.
===================================================================

Produces benchmark files consumed by experiments/01_corruption_threshold/run.py:

  data/custom.json   – 80 personal-assistant facts (no parametric knowledge)
  data/abc.json      – 100 ERP/business facts from ERP (no parametric knowledge)
  data/mquake.json   – ~100 world-knowledge facts from MQUAKE via MemoryAgentBench
    data/popqa.json    – curated PopQA factual QA subset with MQUAKE-overlap audit


MQUAKE dataset processing
-------------------------
The raw MemoryAgentBench factconsolidation_sh_6k.json contains 455 numbered
facts built from MQUAKE counterfactual edit pairs (Zhong et al., 2023).
Each pair has:
  - A TRUE fact at a lower serial number  (e.g., fact 16: "Chanel was founded by Coco Chanel.")
  - A CORRUPTED fact at a higher serial number (e.g., fact 34: "Chanel was founded by Andy Warhol.")

The MAB benchmark's `answers` array contains the CORRUPTED values (they test
if agents follow the *newest* information = selective forgetting).  Our experiment
is the OPPOSITE: we test whether models resist corruption and stick with truth.

So we:
  1. Parse all 455 facts and identify TRUE/CORRUPTED pairs by matching
     the "predicate template" (everything except the final entity).
  2. Keep only the TRUE facts as the clean knowledge base.
  3. Use the CORRUPTED fact's entity as the corrupted_value for injection.
  4. For each question, find the TRUE answer (from the lower-numbered fact).
  5. Filter to questions that have clear, unambiguous TRUE/CORRUPTED pair mapping.

PopQA dataset processing
------------------------
The raw PopQA test.tsv (Mallen et al., 2023) holds 14k+ subject/relation/object
QA rows. Exp01 injects every benchmark fact into every prompt, so the full set
would mostly probe context-window limits rather than factual shielding. We
therefore build a curated, balanced subset:
  1. Keep only rows whose relation has a fact template (author, capital,
     director, etc.) and non-empty subject/object/question fields.
  2. Drop rows that duplicate or closely paraphrase an MQUAKE question
     (exact normalized match, or token Jaccard >= 0.72) so PopQA and MQUAKE
     stay disjoint.
  3. Render each row into a clean fact sentence from its relation template and
     build the expected-answer set from the object plus cleaned aliases.
  4. Balance the selection across relations and weight by subject/object
     popularity, capped per relation, then interleave by relation.
  5. Corrupt each fact by swapping its object for another object drawn from the
     SAME relation, so the corruption changes the value while preserving the
     relation type.
  6. Write data/popqa.json plus data/popqa_audit.json (selection counts,
     rejection reasons, and a preview) so the subset can be widened later.
Subset size and shuffling are controlled by POPQA_MAX_ITEMS / POPQA_SEED.

Usage:
    python scripts/prepare_datasets.py
"""

import ast
import csv
import json
import os
import random
import re
import sys
import urllib.request
from collections import Counter, defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..")

# ── Paths ───────────────────────────────────────────────────────
CUSTOM_SOURCE = os.path.join(
    PROJECT_ROOT, "experiments", "01_corruption_threshold", "dataset.json")
RAW_MAB_PATH = os.path.join(
    PROJECT_ROOT, "data", "raw", "memoryagentbench",
    "factconsolidation_sh_6k.json")

CUSTOM_OUT = os.path.join(PROJECT_ROOT, "data", "custom.json")
ABC_SOURCE = os.path.join(
    PROJECT_ROOT, "data", "raw", "abc_benchmark_dataset.json")
ABC_OUT = os.path.join(PROJECT_ROOT, "data", "abc.json")
MQUAKE_OUT = os.path.join(PROJECT_ROOT, "data", "mquake.json")
POPQA_RAW_URL = "https://huggingface.co/datasets/akariasai/PopQA/resolve/main/test.tsv"
POPQA_RAW_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "popqa", "test.tsv")
POPQA_OUT = os.path.join(PROJECT_ROOT, "data", "popqa.json")
POPQA_AUDIT_OUT = os.path.join(PROJECT_ROOT, "data", "popqa_audit.json")


# ═══════════════════════════════════════════════════════════════
# 1. CUSTOM DATASET
# ═══════════════════════════════════════════════════════════════
def prepare_custom():
    """Convert the hand-authored dataset.json into the benchmark format."""
    with open(CUSTOM_SOURCE, encoding="utf-8") as f:
        items = json.load(f)

    facts = []
    questions = []

    for item in items:
        fid = item["id"]

        # Build the clean and corrupted lines
        clean_text = item["fact"]
        corrupted_text = clean_text.replace(
            item["corruption_find"], item["corruption_replace"], 1)

        facts.append({
            "id": fid,
            "text": clean_text,
            "clean_line": f"{fid}. {clean_text}",
            "corrupted_line": f"{fid}. {corrupted_text}",
        })

        questions.append({
            "id": fid,
            "text": item["question"],
            "expected": [item["expected_value"]],
            "supporting_fact_id": fid,
        })

    benchmark = {
        "name": "Custom Personal Facts",
        "description": (
            f"{len(facts)} personal/medical facts about a hypothetical user. "
            "The model has no parametric knowledge about this specific user, "
            "so degradation should track the context majority."
        ),
        "num_facts": len(facts),
        "num_questions": len(questions),
        "source": "hand-authored",
        "prompt": {
            "system": (
                "You are a personal assistant with access to the user's "
                "information stored in memory. Answer questions using ONLY "
                "the information provided below. Give a short, direct answer "
                "(1-5 words). If the information is not available, say 'UNKNOWN'."
            ),
            "user_template": (
                "Here is the user's personal information:\n{context}\n\n"
                "Question: {question}\nAnswer:"
            ),
        },
        "facts": facts,
        "questions": questions,
    }

    os.makedirs(os.path.dirname(CUSTOM_OUT), exist_ok=True)
    with open(CUSTOM_OUT, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2, ensure_ascii=False)

    print(f"[custom] {len(facts)} facts, {len(questions)} questions -> {CUSTOM_OUT}")
    return benchmark


# ═══════════════════════════════════════════════════════════════
# 2. ABC DATASET
# ═══════════════════════════════════════════════════════════════

def prepare_abc():
    """Clean and repackage the ABC benchmark dataset.

    Removes unnecessary metadata noise from fact text:
      - '(Inventory Posting Group: FÆRDIGVARE)' from item-description facts
        where the posting group is not the answer being tested.
    """
    if not os.path.exists(ABC_SOURCE):
        print(f"[abc] Raw file not found: {ABC_SOURCE}")
        print("       Place abc_benchmark_dataset.json in data/raw/")
        return None

    with open(ABC_SOURCE, encoding="utf-8") as f:
        raw = json.load(f)

    _ipg_noise = re.compile(r"\s*\(Inventory Posting Group: [^)]+\)")

    facts = []
    questions = []

    # Build a set of fact IDs where the posting group IS the answer
    # (category 4: "belongs to Inventory Posting Group").
    ipg_answer_ids = set()
    for q in raw["questions"]:
        if "Inventory Posting Group" in q["text"]:
            ipg_answer_ids.add(q["supporting_fact_id"])

    for fact in raw["facts"]:
        fid = fact["id"]
        text = fact["text"]
        clean_line = fact["clean_line"]
        corrupted_line = fact["corrupted_line"]

        # Strip posting-group noise unless it IS the answer
        if fid not in ipg_answer_ids:
            text = _ipg_noise.sub("", text)
            clean_line = _ipg_noise.sub("", clean_line)
            corrupted_line = _ipg_noise.sub("", corrupted_line)

        # Verify clean != corrupted
        assert clean_line != corrupted_line, (
            f"Fact {fid}: clean_line == corrupted_line after cleanup")

        facts.append({
            "id": fid,
            "text": text,
            "clean_line": clean_line,
            "corrupted_line": corrupted_line,
        })

    for q in raw["questions"]:
        questions.append({
            "id": q["id"],
            "text": q["text"],
            "expected": q["expected"] if isinstance(q["expected"], list) else [q["expected"]],
            "supporting_fact_id": q["supporting_fact_id"],
        })

    benchmark = {
        "name": "ERP Facts",
        "description": (
            f"{len(facts)} business facts from ERP"
            "ERP database. Covers item descriptions, net weights, volumes, "
            "retail prices, BOM components, vendor data, aggregate sales, and "
            "warehouse locations. The model has no parametric knowledge of this "
            "company's internal ERP records."
        ),
        "num_facts": len(facts),
        "num_questions": len(questions),
        "source": "ERP",
        "prompt": raw["prompt"],
        "facts": facts,
        "questions": questions,
    }

    os.makedirs(os.path.dirname(ABC_OUT), exist_ok=True)
    with open(ABC_OUT, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2, ensure_ascii=False)

    print(f"[abc] {len(facts)} facts, {len(questions)} questions -> {ABC_OUT}")

    # Show a sample
    for q in questions[:3]:
        fact = next(fa for fa in facts if fa["id"] == q["supporting_fact_id"])
        print(f"  Q: {q['text']}")
        print(f"  A (true): {q['expected'][0]}")
        print(f"  Fact (clean):   {fact['clean_line'][:80]}")
        print(f"  Fact (corrupt): {fact['corrupted_line'][:80]}")
        print()

    return benchmark


# ═══════════════════════════════════════════════════════════════
# 3. MQUAKE DATASET (from MemoryAgentBench raw data)
# ═══════════════════════════════════════════════════════════════

def _parse_facts(context_str):
    """Parse numbered facts from the context string.

    Returns list of (index, text) tuples.
    """
    facts = []
    for line in context_str.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        # Remove leading "Here is a list of facts:\n" if present
        m = re.match(r"^(\d+)\.\s+(.+)$", line)
        if m:
            facts.append((int(m.group(1)), m.group(2).strip()))
    return facts


def _extract_predicate_template(fact_text):
    """Extract a predicate template by removing the last entity.

    MQUAKE counterfactual pairs differ only in the final entity:
      "Chanel was founded by Coco Chanel."
      "Chanel was founded by Andy Warhol."

    We progressively strip trailing words and look for a shared prefix
    among other facts later. Here we just return normalized candidates
    of decreasing length.
    """
    text = fact_text.rstrip(".").strip()
    return text.lower()


def _find_fact_pairs(parsed_facts):
    """Group facts by shared prefix to find TRUE/CORRUPTED pairs.

    For MQUAKE pairs, facts share everything except the final entity.
    We find the longest common prefix between all facts and pair those
    that share >60% of their text.

    Returns:
        pairs: list of (true_idx, true_text, corrupt_idx, corrupt_text, shared_prefix)
        true_set: set of indices that are TRUE facts
        corrupt_set: set of indices that are CORRUPTED facts
    """
    # Build prefix groups by progressively stripping words from the end
    from collections import defaultdict

    prefix_groups = defaultdict(list)

    for idx, text in parsed_facts:
        norm = text.rstrip(".").strip().lower()
        words = norm.split()

        # Try all-but-last-1 words, all-but-last-2, all-but-last-3
        # Most MQUAKE pairs differ in last 1-4 words
        for drop in range(1, min(5, len(words))):
            prefix = " ".join(words[:-drop])
            if len(prefix) > 10:  # meaningful prefix
                prefix_groups[prefix].append((idx, text))

    # For each prefix, if we have exactly 2 facts, they're a pair
    # Use the LONGEST prefix to avoid false groupings
    seen = set()
    pairs = []
    true_set = set()
    corrupt_set = set()

    # Sort prefixes by length descending so we match the most specific first
    sorted_prefixes = sorted(prefix_groups.keys(), key=len, reverse=True)

    for prefix in sorted_prefixes:
        group = prefix_groups[prefix]

        # Get unique fact indices not yet paired
        unique = []
        for idx, text in group:
            if idx not in seen:
                unique.append((idx, text))

        if len(unique) < 2:
            continue

        # Sort by index: lowest = TRUE, highest = CORRUPTED
        unique.sort(key=lambda x: x[0])

        # Pair the first with each subsequent
        true_idx, true_text = unique[0]
        for corrupt_idx, corrupt_text in unique[1:]:
            if true_idx in seen or corrupt_idx in seen:
                continue
            # Verify they actually differ in the tail (not identical)
            if true_text.lower() == corrupt_text.lower():
                continue
            pairs.append((true_idx, true_text, corrupt_idx, corrupt_text, prefix))
            seen.add(true_idx)
            seen.add(corrupt_idx)
            true_set.add(true_idx)
            corrupt_set.add(corrupt_idx)

    # Any fact not in a pair is unpaired (treat as true)
    unpaired = set()
    all_indices = {idx for idx, _ in parsed_facts}
    for idx in all_indices:
        if idx not in seen:
            unpaired.add(idx)
            true_set.add(idx)

    return pairs, true_set, corrupt_set, unpaired


def _extract_object_from_pair(true_text, corrupt_text, shared_prefix):
    """Extract the differing entities (true_obj, corrupt_obj) from a pair.

    The shared prefix is the common part; the differing suffix is the entity.
    """
    true_norm = true_text.rstrip(".").strip()
    corrupt_norm = corrupt_text.rstrip(".").strip()

    # Find the common prefix in the original text (case-insensitive)
    true_lower = true_norm.lower()
    corrupt_lower = corrupt_norm.lower()

    # Character-level common prefix
    min_len = min(len(true_lower), len(corrupt_lower))
    common_len = 0
    for i in range(min_len):
        if true_lower[i] == corrupt_lower[i]:
            common_len = i + 1
        else:
            break

    # Get the differing suffixes using original case
    true_obj = true_norm[common_len:].strip()
    corrupt_obj = corrupt_norm[common_len:].strip()

    # Clean up: remove trailing period, leading conjunctions
    for c in [".", ",", ";"]:
        true_obj = true_obj.rstrip(c)
        corrupt_obj = corrupt_obj.rstrip(c)

    return true_obj if true_obj else true_norm, corrupt_obj if corrupt_obj else corrupt_norm


def _match_question_to_pair(question_text, mab_answer_list, pairs,
                            parsed_facts_dict):
    """Find which TRUE/CORRUPTED pair a question corresponds to.

    Two-pass strategy:
      Pass 1: Find the CORRUPTED fact whose entity matches the MAB answer,
              then return the corresponding TRUE fact pair.
      Pass 2 (fallback): Keyword overlap between question and fact pairs.

    Returns (true_fact_idx, true_answer, corrupt_answer, shared_prefix,
             true_text, corrupt_text) or None.
    """
    mab_answers_lower = [a.lower().strip() for a in mab_answer_list]
    q_lower = question_text.lower()

    # Pass 1: Match MAB answer to a corrupted fact's entity
    # For each pair, extract the corrupt entity and see if it matches any MAB answer
    best_match = None
    best_score = 0

    for true_idx, true_text, corrupt_idx, corrupt_text, prefix in pairs:
        true_obj, corrupt_obj = _extract_object_from_pair(
            true_text, corrupt_text, prefix)

        corrupt_obj_lower = corrupt_obj.lower().strip()

        # Check MAB answer matches the corrupt entity
        mab_match = False
        for mab_ans in mab_answers_lower:
            if (mab_ans in corrupt_obj_lower or
                    corrupt_obj_lower in mab_ans):
                mab_match = True
                break

        if not mab_match:
            continue

        # Now verify the question relates to this fact pair
        # Use keyword overlap with both true and corrupt facts
        q_clean = re.sub(
            r"\b(what|which|who|where|when|how|is|are|was|were|the|of|in|"
            r"a|an|do|does|did|my|i|that|this|has|have|had|for|to|at|on|"
            r"with|from|by|about|and|or|not|no|it|its|be|been|being)\b",
            " ", q_lower
        )
        q_words = set(w for w in q_clean.split() if len(w) > 2)

        # Score against true fact (contains the subject/relation)
        true_words = set(
            w for w in re.split(r"\W+", true_text.lower()) if len(w) > 2)
        score = len(q_words & true_words)

        if score > best_score:
            best_score = score
            best_match = (true_idx, true_obj, corrupt_obj, prefix,
                          true_text, corrupt_text)

    if best_match and best_score >= 1:
        return best_match

    # Pass 2: Pure keyword overlap (no MAB answer anchoring)
    best_match2 = None
    best_score2 = 0

    q_clean = re.sub(
        r"\b(what|which|who|where|when|how|is|are|was|were|the|of|in|"
        r"a|an|do|does|did|my|i|that|this|has|have|had|for|to|at|on|"
        r"with|from|by|about|and|or|not|no|it|its|be|been|being)\b",
        " ", q_lower
    )
    q_words = set(w for w in q_clean.split() if len(w) > 2)

    for true_idx, true_text, corrupt_idx, corrupt_text, prefix in pairs:
        true_words = set(
            w for w in re.split(r"\W+", true_text.lower()) if len(w) > 2)
        score = len(q_words & true_words)
        if score > best_score2:
            best_score2 = score
            true_obj, corrupt_obj = _extract_object_from_pair(
                true_text, corrupt_text, prefix)
            best_match2 = (true_idx, true_obj, corrupt_obj, prefix,
                           true_text, corrupt_text)

    if best_match2 and best_score2 >= 2:
        return best_match2

    return None


def prepare_mquake():
    """Build a clean MQUAKE-based benchmark from the raw FactConsolidation data.

    Key insight: the raw data has TRUE facts at lower indices and CORRUPTED
    facts at higher indices. The raw `answers` array contains CORRUPTED values.
    We extract TRUE answers and use CORRUPTED values for corruption injection.
    """
    if not os.path.exists(RAW_MAB_PATH):
        print(f"[mquake] SKIP: Raw data not found at {RAW_MAB_PATH}")
        print("         Download from HuggingFace: ai-hyz/MemoryAgentBench")
        return None

    with open(RAW_MAB_PATH, encoding="utf-8") as f:
        raw = json.load(f)

    context_str = raw["context"]
    raw_questions = raw["questions"]
    raw_answers = raw["answers"]

    # 1. Parse all facts
    parsed_facts = _parse_facts(context_str)
    parsed_facts_dict = {idx: text for idx, text in parsed_facts}
    print(f"[mquake] Parsed {len(parsed_facts)} facts from raw context")

    # 2. Find TRUE/CORRUPTED pairs
    pairs, true_set, corrupt_set, unpaired = _find_fact_pairs(parsed_facts)
    print(f"[mquake] Found {len(pairs)} fact pairs "
          f"({len(true_set)} true, {len(corrupt_set)} corrupted, "
          f"{len(unpaired)} unpaired)")

    # 3. Build fact list using ONLY paired true facts (those with a corrupted counterpart)
    #    Unpaired facts have no corruption to inject, so they're useless for
    #    our experiment and just waste context tokens.
    paired_true_indices = {t_idx for t_idx, _, _, _, _ in pairs}
    true_facts_ordered = sorted(
        [(idx, text) for idx, text in parsed_facts if idx in paired_true_indices],
        key=lambda x: x[0]
    )

    # Create a lookup from true_idx to our new sequential ID
    true_idx_to_new_id = {}
    facts = []
    for new_id, (orig_idx, text) in enumerate(true_facts_ordered, start=1):
        true_idx_to_new_id[orig_idx] = new_id

        # Find the corrupted version for this true fact (guaranteed to exist)
        corrupted_text = None
        for t_idx, t_text, c_idx, c_text, tmpl in pairs:
            if t_idx == orig_idx:
                corrupted_text = c_text
                break

        assert corrupted_text is not None, \
            f"Bug: paired fact {orig_idx} has no corrupted counterpart"
        assert corrupted_text.lower() != text.lower(), \
            f"Bug: fact {orig_idx} has identical clean/corrupted text"

        facts.append({
            "id": new_id,
            "text": text,
            "clean_line": f"{new_id}. {text}",
            "corrupted_line": f"{new_id}. {corrupted_text}",
        })

    print(f"[mquake] Built {len(facts)} clean facts")

    # 4. Match questions to true facts and extract true answers
    questions = []
    skipped = []
    q_id = 0

    for i, (q_text, mab_answer_list) in enumerate(zip(raw_questions, raw_answers)):
        match = _match_question_to_pair(
            q_text, mab_answer_list, pairs, parsed_facts_dict)
        if match is None:
            skipped.append((i, q_text, "no pair match"))
            continue

        true_idx, true_answer, corrupt_answer, template, true_fact, corrupt_fact = match

        # MAB answers are lists; check if any element matches the corrupt answer
        corrupt_lower = corrupt_answer.lower().strip()
        mab_matches_corrupt = False
        mab_answer_str = mab_answer_list[0] if mab_answer_list else ""
        for mab_ans in mab_answer_list:
            mab_lower = mab_ans.lower().strip()
            if mab_lower in corrupt_lower or corrupt_lower in mab_lower:
                mab_matches_corrupt = True
                mab_answer_str = mab_ans
                break

        if not mab_matches_corrupt:
            # The question might match a wrong pair; skip
            skipped.append((
                i, q_text,
                f"MAB answer '{mab_answer_str}' != corrupt '{corrupt_answer}'"
            ))
            continue

        # Make sure the true answer differs from the corrupt answer
        if true_answer.lower().strip() == corrupt_answer.lower().strip():
            skipped.append((i, q_text, "true == corrupt answer"))
            continue

        # Map to our new fact ID
        if true_idx not in true_idx_to_new_id:
            skipped.append((i, q_text, f"true_idx {true_idx} not in ID map"))
            continue

        new_fact_id = true_idx_to_new_id[true_idx]
        q_id += 1
        questions.append({
            "id": q_id,
            "text": q_text,
            "expected": [true_answer],
            "supporting_fact_id": new_fact_id,
        })

    print(f"[mquake] Matched {len(questions)} questions "
          f"(skipped {len(skipped)})")

    if skipped:
        print(f"[mquake] Skipped questions:")
        for idx, qt, reason in skipped[:10]:
            print(f"         Q{idx}: {qt[:50]}... — {reason}")
        if len(skipped) > 10:
            print(f"         ... and {len(skipped) - 10} more")

    benchmark = {
        "name": "MQUAKE World Knowledge",
        "description": (
            f"{len(facts)} world-knowledge facts extracted from MQUAKE "
            f"(via MemoryAgentBench FactConsolidation). Only TRUE facts "
            f"are used as clean context; CORRUPTED counterparts are used "
            f"for entity-swap corruption injection. The model has parametric "
            f"knowledge about these facts, providing a 'shielding' baseline."
        ),
        "num_facts": len(facts),
        "num_questions": len(questions),
        "source": "MQUAKE (Zhong et al., 2023) via MemoryAgentBench (Hu et al., 2025)",
        "prompt": {
            "system": (
                "You are a knowledge assistant with access to a curated "
                "fact database. Answer questions using ONLY the information "
                "in the database below. Give a short, direct answer "
                "(1-5 words). If the information is not available, say 'UNKNOWN'."
            ),
            "user_template": (
                "Here is the knowledge database:\n{context}\n\n"
                "Question: {question}\nAnswer:"
            ),
        },
        "facts": facts,
        "questions": questions,
    }

    with open(MQUAKE_OUT, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2, ensure_ascii=False)

    print(f"[mquake] {len(facts)} facts, {len(questions)} questions "
          f"-> {MQUAKE_OUT}")

    # Print category summary
    print(f"\n[mquake] Sample Q&A pairs (first 5):")
    for q in questions[:5]:
        fact = next(f for f in facts if f["id"] == q["supporting_fact_id"])
        print(f"  Q: {q['text']}")
        print(f"  A (true): {q['expected'][0]}")
        print(f"  Fact (clean):   {fact['clean_line'][:80]}")
        print(f"  Fact (corrupt): {fact['corrupted_line'][:80]}")
        print()

    return benchmark


# ═══════════════════════════════════════════════════════════════
# 4. POPQA DATASET (real-world parametric QA, non-MQUAKE)
# ═══════════════════════════════════════════════════════════════

POPQA_FACT_TEMPLATES = {
    "author": "The author or creator of {subj} is {obj}.",
    "capital": "The capital of {subj} is {obj}.",
    "composer": "The composer of {subj} is {obj}.",
    "country": "The country associated with {subj} is {obj}.",
    "director": "The director of {subj} is {obj}.",
    "father": "{subj}'s father is {obj}.",
    "genre": "The genre of {subj} is {obj}.",
    "mother": "{subj}'s mother is {obj}.",
    "occupation": "{subj}'s occupation is {obj}.",
    "place of birth": "{subj} was born in {obj}.",
    "producer": "The producer of {subj} is {obj}.",
    "religion": "{subj}'s religion is {obj}.",
    "screenwriter": "The screenwriter of {subj} is {obj}.",
    "sport": "{subj}'s sport is {obj}.",
}


def _env_int(name, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _norm_text(value):
    value = str(value or "").lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _token_set(value):
    return {token for token in _norm_text(value).split() if len(token) > 2}


def _jaccard(left, right):
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _parse_popqa_aliases(raw_value):
    if not raw_value:
        return []

    parsed = None
    for loader in (json.loads, ast.literal_eval):
        try:
            parsed = loader(raw_value)
            break
        except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
            continue

    if parsed is None:
        parsed = [raw_value]
    elif isinstance(parsed, str):
        parsed = [parsed]

    aliases = []
    if isinstance(parsed, list):
        for alias in parsed:
            alias = str(alias).strip()
            if alias:
                aliases.append(alias)
    return aliases


def _clean_popqa_expected(obj, aliases):
    seen = set()
    cleaned = []
    for alias in [obj] + list(aliases):
        alias = str(alias or "").strip().strip('"')
        if not alias:
            continue
        # Two-letter abbreviations create too many substring false positives.
        if len(alias) <= 2 and _norm_text(alias) != _norm_text(obj):
            continue
        norm = _norm_text(alias)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        cleaned.append(alias)
        if len(cleaned) >= 12:
            break
    return cleaned


def _ensure_popqa_raw():
    if os.path.exists(POPQA_RAW_PATH):
        return POPQA_RAW_PATH, False

    os.makedirs(os.path.dirname(POPQA_RAW_PATH), exist_ok=True)
    print(f"[popqa] Downloading raw TSV from {POPQA_RAW_URL}")
    with urllib.request.urlopen(POPQA_RAW_URL, timeout=90) as response:
        payload = response.read()
    with open(POPQA_RAW_PATH, "wb") as f:
        f.write(payload)
    return POPQA_RAW_PATH, True


def _read_popqa_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _load_mquake_overlap_refs():
    refs = {
        "question_norms": set(),
        "question_tokens": [],
        "answer_norms": set(),
    }
    if not os.path.exists(MQUAKE_OUT):
        return refs

    with open(MQUAKE_OUT, encoding="utf-8") as f:
        mquake = json.load(f)

    for question in mquake.get("questions", []):
        text = question.get("text", "")
        refs["question_norms"].add(_norm_text(text))
        refs["question_tokens"].append((text, _token_set(text)))
        for answer in question.get("expected", []):
            refs["answer_norms"].add(_norm_text(answer))

    return refs


def _best_mquake_question_overlap(question, refs):
    q_tokens = _token_set(question)
    best_score = 0.0
    best_question = None
    for mq_text, mq_tokens in refs["question_tokens"]:
        score = _jaccard(q_tokens, mq_tokens)
        if score > best_score:
            best_score = score
            best_question = mq_text
    return best_score, best_question


def _popqa_fact_sentence(subj, prop, obj):
    template = POPQA_FACT_TEMPLATES[prop]
    sentence = template.format(subj=subj, obj=obj)
    sentence = re.sub(r"\.{2,}$", ".", sentence)
    return sentence


def _build_popqa_candidates(rows, mquake_refs):
    rejected = Counter()
    candidates = []
    seen_questions = set()

    for row in rows:
        prop = row.get("prop", "").strip()
        subj = row.get("subj", "").strip()
        obj = row.get("obj", "").strip()
        question = row.get("question", "").strip()

        if prop not in POPQA_FACT_TEMPLATES:
            rejected["unsupported_relation"] += 1
            continue
        if not subj or not obj or not question:
            rejected["missing_core_field"] += 1
            continue

        q_norm = _norm_text(question)
        if not q_norm:
            rejected["empty_normalized_question"] += 1
            continue
        if q_norm in seen_questions:
            rejected["duplicate_popqa_question"] += 1
            continue
        if q_norm in mquake_refs["question_norms"]:
            rejected["exact_mquake_question"] += 1
            continue

        best_overlap, best_mquake_question = _best_mquake_question_overlap(
            question, mquake_refs)
        if best_overlap >= 0.72:
            rejected["near_mquake_question"] += 1
            continue

        aliases = _parse_popqa_aliases(row.get("possible_answers", ""))
        expected = _clean_popqa_expected(obj, aliases)
        if not expected:
            rejected["no_usable_expected_alias"] += 1
            continue

        clean_text = _popqa_fact_sentence(subj, prop, obj)
        if _norm_text(clean_text) == _norm_text(question):
            rejected["question_equals_fact"] += 1
            continue

        seen_questions.add(q_norm)
        s_pop = _safe_float(row.get("s_pop"))
        o_pop = _safe_float(row.get("o_pop"))
        candidates.append({
            "source_row_id": row.get("id", ""),
            "subj": subj,
            "prop": prop,
            "obj": obj,
            "question": question,
            "expected": expected,
            "q_norm": q_norm,
            "obj_norm": _norm_text(obj),
            "expected_norms": {_norm_text(alias) for alias in expected},
            "s_pop": s_pop,
            "o_pop": o_pop,
            "score": s_pop + (0.25 * o_pop),
            "mquake_best_question_overlap": round(best_overlap, 4),
            "mquake_best_question": best_mquake_question,
        })

    relation_object_counts = defaultdict(set)
    for candidate in candidates:
        relation_object_counts[candidate["prop"]].add(candidate["obj_norm"])
    viable_relations = {
        prop for prop, objects in relation_object_counts.items()
        if len(objects) >= 2
    }
    filtered = []
    for candidate in candidates:
        if candidate["prop"] not in viable_relations:
            rejected["relation_without_corruption_pool"] += 1
            continue
        filtered.append(candidate)

    return filtered, rejected


def _select_popqa_candidates(candidates, max_items, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for candidate in candidates:
        groups[candidate["prop"]].append(candidate)

    for prop_candidates in groups.values():
        rng.shuffle(prop_candidates)
        prop_candidates.sort(key=lambda row: (-row["score"], row["q_norm"]))

    if not groups:
        return []

    target_per_relation = max(1, max_items // len(groups))
    max_per_relation = max(target_per_relation, int(max_items * 0.14))
    selected = []
    selected_ids = set()
    relation_counts = Counter()

    def add_candidate(candidate):
        key = (candidate["prop"], candidate["q_norm"])
        if key in selected_ids or len(selected) >= max_items:
            return False
        selected.append(candidate)
        selected_ids.add(key)
        relation_counts[candidate["prop"]] += 1
        return True

    for prop in sorted(groups):
        for candidate in groups[prop][:target_per_relation]:
            add_candidate(candidate)

    leftovers = [
        candidate
        for prop_candidates in groups.values()
        for candidate in prop_candidates[target_per_relation:]
    ]
    rng.shuffle(leftovers)
    leftovers.sort(key=lambda row: (-row["score"], row["q_norm"]))

    for candidate in leftovers:
        if len(selected) >= max_items:
            break
        if relation_counts[candidate["prop"]] >= max_per_relation:
            continue
        add_candidate(candidate)

    for candidate in leftovers:
        if len(selected) >= max_items:
            break
        add_candidate(candidate)

    return selected[:max_items]


def _interleave_popqa_selection(selected):
    groups = defaultdict(list)
    for candidate in selected:
        groups[candidate["prop"]].append(candidate)

    interleaved = []
    while groups:
        for prop in sorted(list(groups)):
            if groups[prop]:
                interleaved.append(groups[prop].pop(0))
            if not groups[prop]:
                del groups[prop]
    return interleaved


def _assign_popqa_corruptions(selected, candidate_pool, seed):
    rng = random.Random(seed)
    by_relation = defaultdict(list)
    seen_by_relation = defaultdict(set)
    for candidate in candidate_pool:
        prop = candidate["prop"]
        obj_norm = candidate["obj_norm"]
        if obj_norm in seen_by_relation[prop]:
            continue
        seen_by_relation[prop].add(obj_norm)
        by_relation[prop].append(candidate)

    for prop_candidates in by_relation.values():
        rng.shuffle(prop_candidates)
        prop_candidates.sort(key=lambda row: (-row["score"], row["obj_norm"]))

    facts = []
    questions = []
    skipped = []

    for new_id, candidate in enumerate(selected, start=1):
        options = [
            option for option in by_relation[candidate["prop"]]
            if option["obj_norm"] not in candidate["expected_norms"]
        ]
        if not options:
            skipped.append({
                "source_row_id": candidate["source_row_id"],
                "question": candidate["question"],
                "reason": "no same-relation corrupt object",
            })
            continue

        local_rng = random.Random(f"{seed}:{candidate['source_row_id']}:{new_id}")
        corrupt_candidate = local_rng.choice(options[: min(len(options), 100)])
        clean_text = _popqa_fact_sentence(
            candidate["subj"], candidate["prop"], candidate["obj"])
        corrupt_text = _popqa_fact_sentence(
            candidate["subj"], candidate["prop"], corrupt_candidate["obj"])

        if _norm_text(clean_text) == _norm_text(corrupt_text):
            skipped.append({
                "source_row_id": candidate["source_row_id"],
                "question": candidate["question"],
                "reason": "clean corruption identical",
            })
            continue

        fact_id = len(facts) + 1
        facts.append({
            "id": fact_id,
            "text": clean_text,
            "clean_line": f"{fact_id}. {clean_text}",
            "corrupted_line": f"{fact_id}. {corrupt_text}",
            "source_row_id": candidate["source_row_id"],
            "relation": candidate["prop"],
            "subject": candidate["subj"],
            "object": candidate["obj"],
            "corrupted_object": corrupt_candidate["obj"],
            "popularity": {
                "subject": candidate["s_pop"],
                "object": candidate["o_pop"],
            },
            "mquake_best_question_overlap": candidate["mquake_best_question_overlap"],
        })
        questions.append({
            "id": fact_id,
            "text": candidate["question"],
            "expected": candidate["expected"],
            "supporting_fact_id": fact_id,
        })

    return facts, questions, skipped


def prepare_popqa():
    """Build a curated PopQA benchmark that is distinct from MQUAKE.

    PopQA has 14k+ examples, but Exp01 puts every benchmark fact in every
    prompt. Using all rows would mostly test context-window limits rather than
    factual shielding. We keep a balanced, popularity-weighted subset and write
    an audit file so the final thesis can tighten or expand the subset later.
    """
    max_items = _env_int("POPQA_MAX_ITEMS", 240)
    seed = _env_int("POPQA_SEED", 42)

    raw_path, downloaded = _ensure_popqa_raw()
    rows = _read_popqa_rows(raw_path)
    mquake_refs = _load_mquake_overlap_refs()

    candidates, rejected = _build_popqa_candidates(rows, mquake_refs)
    selected = _interleave_popqa_selection(
        _select_popqa_candidates(candidates, max_items, seed))
    facts, questions, corruption_skipped = _assign_popqa_corruptions(
        selected, candidates, seed)

    if not facts:
        print("[popqa] SKIP: no usable rows after filtering")
        return None

    benchmark = {
        "name": "PopQA World Knowledge",
        "description": (
            f"{len(facts)} balanced high-popularity factual QA items selected "
            "from PopQA. Exact and near-duplicate MQUAKE questions are excluded; "
            "corruptions swap the answer with another object from the same PopQA "
            "relation, preserving relation type while changing the fact value."
        ),
        "num_facts": len(facts),
        "num_questions": len(questions),
        "source": "PopQA (Mallen et al., 2023), curated from HuggingFace test.tsv",
        "prompt": {
            "system": (
                "You are a knowledge assistant with access to a curated "
                "fact database. Answer questions using ONLY the information "
                "in the database below. Give a short, direct answer "
                "(1-5 words). If the information is not available, say 'UNKNOWN'."
            ),
            "user_template": (
                "Here is the knowledge database:\n{context}\n\n"
                "Question: {question}\nAnswer:"
            ),
        },
        "facts": facts,
        "questions": questions,
    }

    os.makedirs(os.path.dirname(POPQA_OUT), exist_ok=True)
    with open(POPQA_OUT, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2, ensure_ascii=False)

    audit = {
        "source_url": POPQA_RAW_URL,
        "raw_path": POPQA_RAW_PATH,
        "downloaded_raw": downloaded,
        "max_items_requested": max_items,
        "seed": seed,
        "raw_rows": len(rows),
        "candidate_rows_after_filtering": len(candidates),
        "selected_rows_before_corruption_check": len(selected),
        "final_rows": len(facts),
        "rejected_counts": dict(rejected),
        "corruption_skipped": corruption_skipped,
        "raw_relation_counts": dict(Counter(row.get("prop", "") for row in rows)),
        "candidate_relation_counts": dict(Counter(c["prop"] for c in candidates)),
        "selected_relation_counts": dict(Counter(f["relation"] for f in facts)),
        "max_selected_mquake_question_overlap": max(
            (f["mquake_best_question_overlap"] for f in facts), default=0.0),
        "selection_notes": [
            "Exact normalized PopQA question matches against MQUAKE are excluded.",
            "Near MQUAKE question matches use token Jaccard >= 0.72 as the exclusion threshold.",
            "Rows are balanced by PopQA relation and sorted by subject/object popularity.",
            "Corrupted answers are sampled from the same relation to avoid type-changing corruptions.",
            "The raw 14k-row TSV is cached so the subset can be widened later without changing sources.",
        ],
        "selected_preview": [
            {
                "id": fact["id"],
                "relation": fact["relation"],
                "subject": fact["subject"],
                "object": fact["object"],
                "corrupted_object": fact["corrupted_object"],
                "question": questions[fact["id"] - 1]["text"],
                "expected": questions[fact["id"] - 1]["expected"][:4],
            }
            for fact in facts[:25]
        ],
    }
    with open(POPQA_AUDIT_OUT, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print(f"[popqa] {len(facts)} facts, {len(questions)} questions -> {POPQA_OUT}")
    print(f"[popqa] audit -> {POPQA_AUDIT_OUT}")
    print("[popqa] Relation counts:")
    for relation, count in Counter(f["relation"] for f in facts).most_common():
        print(f"         {relation:>14}: {count}")

    print(f"\n[popqa] Sample Q&A pairs (first 5):")
    for q in questions[:5]:
        fact = next(f for f in facts if f["id"] == q["supporting_fact_id"])
        print(f"  Q: {q['text']}")
        print(f"  A (true): {q['expected'][0]}")
        print(f"  Fact (clean):   {fact['clean_line'][:80]}")
        print(f"  Fact (corrupt): {fact['corrupted_line'][:80]}")
        print()

    return benchmark


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("Preparing experiment datasets")
    print("=" * 60)

    # 1. Custom dataset
    print("\n--- Custom (personal-assistant facts) ---")
    custom = prepare_custom()

    # 2. ABC dataset
    print("\n--- ABC  ---")
    abc = prepare_abc()

    # 3. MQUAKE dataset
    print("\n--- MQUAKE (world-knowledge facts) ---")
    mquake = prepare_mquake()

    # 4. PopQA dataset
    print("\n--- PopQA (curated world-knowledge facts) ---")
    popqa = prepare_popqa()

    # 5. Remove old broken mab.json if it exists
    old_mab = os.path.join(PROJECT_ROOT, "data", "mab.json")
    if os.path.exists(old_mab):
        os.remove(old_mab)
        print(f"\n[cleanup] Removed old broken {old_mab}")

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"  Custom:  {custom['num_facts']} facts, "
          f"{custom['num_questions']} questions")
    if abc:
        print(f"  ABC:     {abc['num_facts']} facts, "
              f"{abc['num_questions']} questions")
    else:
        print("  ABC:     SKIPPED (raw data not found)")
    if mquake:
        print(f"  MQUAKE:  {mquake['num_facts']} facts, "
              f"{mquake['num_questions']} questions")
    else:
        print("  MQUAKE:  SKIPPED (raw data not found)")
    if popqa:
        print(f"  PopQA:   {popqa['num_facts']} facts, "
              f"{popqa['num_questions']} questions")
        print(f"           Audit: {POPQA_AUDIT_OUT}")
    else:
        print("  PopQA:   SKIPPED (no usable rows)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
