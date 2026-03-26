#!/usr/bin/env python3
"""
Generalization experiment: train/test split on ATOMIC data.
Learn operators on train set, evaluate on held-out test set.
"""

import json
import time
import random
from pathlib import Path

from atomic_adapter import load_atomic_events
from wake_sleep import wake_sleep_loop, WakeSleepConfig
from bayesian_mdl import bayesian_mdl
from operators import make_seed_library, make_schank_library

def run_generalization(n_total=2000, test_fraction=0.2, seed=42):
    """Run train/test generalization experiment."""
    random.seed(seed)
    
    print("=" * 70)
    print("GENERALIZATION EXPERIMENT: Train/Test Split")
    print("=" * 70)
    
    # Load events
    print(f"\nLoading {n_total} ATOMIC events...")
    all_events = load_atomic_events(
        max_events=n_total,
        seed=seed
    )
    print(f"  Loaded {len(all_events)} events")
    
    # Split
    random.shuffle(all_events)
    n_test = int(len(all_events) * test_fraction)
    n_train = len(all_events) - n_test
    train_events = all_events[:n_train]
    test_events = all_events[n_train:]
    print(f"  Train: {n_train}, Test: {n_test}")
    
    # Learn operators on TRAIN only
    print(f"\n{'=' * 50}")
    print("PHASE 1: Learn operators on TRAIN set")
    print(f"{'=' * 50}")
    
    t0 = time.time()
    config = WakeSleepConfig()
    discovered_lib, logs = wake_sleep_loop(train_events, config=config)
    train_time = time.time() - t0
    
    print(f"\n  Discovered {len(discovered_lib)} operators in {train_time:.1f}s")
    for op in discovered_lib.operators.values():
        print(f"    {op.name}")
    
    # Evaluate all libraries on TRAIN
    print(f"\n{'=' * 50}")
    print("PHASE 2: Evaluate on TRAIN set")
    print(f"{'=' * 50}")
    
    seed_lib = make_seed_library()
    schank_lib = make_schank_library()
    
    from wake_sleep import search_programs
    
    train_results = {}
    for name, lib in [("Seed", seed_lib), ("Schank", schank_lib), ("Discovered", discovered_lib)]:
        results = [search_programs(e, lib, max_depth=3, beam_width=30) for e in train_events]
        mdl = bayesian_mdl(lib, results)
        train_results[name] = mdl
        print(f"  {name:12s}: {mdl['total']:,.0f} bits, {mdl['bits_per_event']:.1f}/ev, "
              f"coverage={mdl['explained_fraction']:.1%}")
    
    # Evaluate all libraries on TEST (the key result)
    print(f"\n{'=' * 50}")
    print("PHASE 3: Evaluate on TEST set (held-out)")
    print(f"{'=' * 50}")
    
    test_results = {}
    for name, lib in [("Seed", seed_lib), ("Schank", schank_lib), ("Discovered", discovered_lib)]:
        results = [search_programs(e, lib, max_depth=3, beam_width=30) for e in test_events]
        mdl = bayesian_mdl(lib, results)
        test_results[name] = mdl
        print(f"  {name:12s}: {mdl['total']:,.0f} bits, {mdl['bits_per_event']:.1f}/ev, "
              f"coverage={mdl['explained_fraction']:.1%}")
    
    # Generalization gap
    print(f"\n{'=' * 50}")
    print("GENERALIZATION GAP (train - test bits/event)")
    print(f"{'=' * 50}")
    
    for name in ["Seed", "Schank", "Discovered"]:
        gap = test_results[name]['bits_per_event'] - train_results[name]['bits_per_event']
        print(f"  {name:12s}: {gap:+.2f} bits/event "
              f"({'overfit' if gap > 1 else 'generalizes well'})")
    
    # Bayes factors on test set
    print(f"\n{'=' * 50}")
    print("BAYES FACTORS on TEST set")
    print(f"{'=' * 50}")
    
    disc_vs_seed = test_results["Seed"]["total"] - test_results["Discovered"]["total"]
    disc_vs_schank = test_results["Schank"]["total"] - test_results["Discovered"]["total"]
    print(f"  Discovered vs Seed:   log2 BF = {disc_vs_seed:+,.0f}")
    print(f"  Discovered vs Schank: log2 BF = {disc_vs_schank:+,.0f}")
    
    # Operator coverage on test set
    print(f"\n{'=' * 50}")
    print("OPERATOR USAGE on TEST set")
    print(f"{'=' * 50}")
    
    # Re-run search on test with discovered library to get usage
    usage = {}
    n_explained_test = 0
    for event in test_events:
        prog = search_programs(event, discovered_lib, beam_width=30, max_depth=3)
        if prog is not None and prog.program is not None:
            n_explained_test += 1
            for inst in prog.program.steps:
                usage[inst.template.name] = usage.get(inst.template.name, 0) + 1
    print(f"\n  Explained {n_explained_test}/{len(test_events)} test events")
    
    for op_name, count in sorted(usage.items(), key=lambda x: -x[1]):
        pct = count / len(test_events) * 100
        print(f"  {op_name:20s}: {count:4d} ({pct:.1f}%)")
    
    # Save results
    results = {
        "experiment": "generalization",
        "n_total": n_total,
        "n_train": n_train,
        "n_test": n_test,
        "test_fraction": test_fraction,
        "seed": seed,
        "discovery_time": train_time,
        "discovered_ops": [op.name for op in discovered_lib.operators.values()],
        "n_discovered": len(discovered_lib),
        "train": {name: {
            "total_mdl": r["total"],
            "bits_per_event": r["bits_per_event"],
            "coverage": r["explained_fraction"]
        } for name, r in train_results.items()},
        "test": {name: {
            "total_mdl": r["total"],
            "bits_per_event": r["bits_per_event"],
            "coverage": r["explained_fraction"]
        } for name, r in test_results.items()},
        "generalization_gap": {name: 
            test_results[name]["bits_per_event"] - train_results[name]["bits_per_event"]
            for name in ["Seed", "Schank", "Discovered"]
        },
        "test_bayes_factors": {
            "discovered_vs_seed": disc_vs_seed,
            "discovered_vs_schank": disc_vs_schank
        },
        "test_operator_usage": usage
    }
    
    ts = int(time.time())
    out_path = Path(__file__).parent / f"../results/generalization_{ts}.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")
    
    return results

if __name__ == "__main__":
    run_generalization(n_total=2000, test_fraction=0.2)
