# Do Neurons Dream of Primitive Operators?

**Wake-Sleep Compression Rediscovers Schank's Event Semantics**

This repository contains code and data for reproducing the experiments in our paper.

## Overview

We apply DreamCoder-style wake-sleep library learning to event state transformations, showing that Minimum Description Length (MDL) pressure recovers Schank's core semantic primitives (ATRANS, PTRANS, MTRANS, INGEST) from data alone. When applied to real-world commonsense data from the ATOMIC knowledge graph, the system reveals that mental and emotional state changes — not physical actions — dominate naturalistic event semantics.

## Key Results

- **Synthetic data**: 4 of Schank's core primitives emerge from compression alone
- **ATOMIC data**: Schank's primitives cover only ~10% of real events; mental/emotional operators (CHANGE_wants, CHANGE_feels, CHANGE_is) dominate at 56%
- **Robustness**: Core primitives emerge with as few as 50 events, across all hyperparameter settings tested
- **Generalization**: Operators learned on 1,600 events explain 400 held-out events with 100% coverage

## Repository Structure

```
code/
  operators.py          # Operator DSL: templates, instances, programs, libraries
  wake_sleep.py         # Wake-sleep library learning loop
  bayesian_mdl.py       # Bayesian MDL scoring with Bayes factors
  atomic_adapter.py     # Convert ATOMIC knowledge graph to Event objects
  run_atomic_experiment.py   # Full ATOMIC experiment
  run_ablations.py      # Ablation studies (seed size, k, beam width, dataset size)
  run_generalization.py # Train/test split generalization experiment
  validate_adapter.py   # Adapter validation on 100 hand-labeled samples

results/
  atomic_experiment.json      # ATOMIC results (2000 events, improved adapter)
  ablations_*.json            # Ablation study results
  generalization_*.json       # Train/test split results
  adapter_validation.json     # Adapter accuracy metrics

data/
  (ATOMIC data not included — see instructions below)
```

## Requirements

```
Python 3.10+
No external dependencies beyond the standard library.
```

## Reproducing Experiments

### 1. Get ATOMIC data

Download `v4_atomic_trn.csv` from the [ATOMIC dataset](https://allenai.org/data/atomic-2020) and place it in `data/`.

### 2. Run synthetic experiment

```bash
cd code
python3 run_atomic_experiment.py --events 500
```

### 3. Run ATOMIC experiment

```bash
python3 run_atomic_experiment.py --events 2000
```

### 4. Run ablation studies

```bash
python3 run_ablations.py
```

### 5. Run generalization experiment

```bash
python3 run_generalization.py
```

## Discovered Operators (ATOMIC)

| Operator | Usage | Schank Equivalent |
|---|---|---|
| CHANGE_wants | 405 (20%) | *not in Schank* |
| CHANGE_feels | 357 (18%) | *not in Schank* |
| CHANGE_is | 355 (18%) | *not in Schank* |
| CHANGE_state | 271 (14%) | *generic* |
| CHANGE_needs | 193 (10%) | *not in Schank* |
| SET_has | 160 (8%) | ATRANS |
| CHANGE_intends | 132 (7%) | ≈ MBUILD |
| CHANGE_status | 82 (4%) | *not in Schank* |
| SET_knows | 23 (1%) | MTRANS |
| CHANGE_location | 15 (<1%) | PTRANS |
| UNSET_has | 7 (<1%) | ATRANS (loss) |

## License

MIT
