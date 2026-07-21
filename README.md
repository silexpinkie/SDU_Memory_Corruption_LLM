GRADE 12

Average grade master in Data Science: 11.45

# LLM Context Corruption

Code and data for the master's thesis *Memory Corruption in LLM Agents: Degradation Thresholds and Early Detection* (Mads Kande, SDU 2026).

Three experiments study what happens when a language model's retrieved context contains corrupted or contradicting facts: how accuracy degrades with corruption density, how corruption compounds across multi-turn interactions, and whether internal activations encode a detectable corruption signal before behavioural symptoms appear.

---

## Repository layout

```
data/                          Benchmark datasets (JSON)
experiments/
  01_corruption_threshold/     Experiment 1 – conflict-density sweep
  02_compounding/              Experiment 2 – multi-turn write-back
  03_activation_probes/        Experiment 3 – activation probe pipeline
scripts/
  prepare_datasets.py          Rebuild all benchmark JSON files from source
  ucloud_init.sh               GPU node initialisation (uCloud / any cluster)
  ucloud_run_b200_models.sh    Batch launcher showing the toggle pattern
  example_run.sh               Annotated example showing how to configure and run each experiment
requirements.txt
```

---

## Datasets

All four benchmarks are included under `data/`:

| File | Domain | Facts | Questions |
|---|---|---|---|
| `custom.json` | Synthetic personal facts (no parametric knowledge) | 80 | 80 |
| `abc.json` | ERP / business records (no parametric knowledge) | 100 | 100 |
| `mquake.json` | World-knowledge facts (model has parametric knowledge) | 160 | 76 |
| `popqa.json` | Curated PopQA subset | 240 | 240 |

All four datasets are included pre-built. MQuAKE and PopQA can additionally be rebuilt from their public sources using:

```bash
python scripts/prepare_datasets.py
```

The ABC dataset is included pre-built; the raw source is proprietary and cannot be redistributed, so `prepare_datasets.py` will skip it if the raw file is not present. See the script for MQuAKE and PopQA source attribution.

---

## Running the experiments

`scripts/example_run.sh` is the main reference — it shows every flag and explains what each does. The short version:
