"""
Ablation studies for the operator discovery paper.

Tests sensitivity to:
1. Seed library size (2 vs 4 operators)
2. Frequency threshold k
3. Beam width
4. Dataset size
"""

import json
import time
from pathlib import Path
from collections import Counter

from world_state import Event
from operators import (
    OperatorTemplate, Slot, SlotType, Library,
    make_seed_library, make_schank_library,
    ENTITY, LOCATION, INFORMATION, PROPERTY, VALUE,
)
from wake_sleep import wake_sleep_loop, WakeSleepConfig, search_programs
from bayesian_mdl import bayesian_mdl, bayes_factor
from data_pipeline import generate_dataset, load_dataset_file


def make_minimal_seed():
    """Minimal seed: only SET and UNSET (2 operators)."""
    lib = Library()
    lib.add(OperatorTemplate(
        name="SET",
        slots=[Slot("entity", ENTITY), 
               Slot("property", PROPERTY),
               Slot("value", VALUE)],
        add_patterns=frozenset({("$entity", "$property", "$value")}),
        remove_patterns=frozenset(),
    ))
    lib.add(OperatorTemplate(
        name="UNSET",
        slots=[Slot("entity", ENTITY),
               Slot("property", PROPERTY),
               Slot("value", VALUE)],
        add_patterns=frozenset(),
        remove_patterns=frozenset({("$entity", "$property", "$value")}),
    ))
    return lib


def run_ablation(name, events, config, seed_lib=None):
    """Run one ablation and return results."""
    if seed_lib is None:
        seed_lib = make_seed_library()
    
    t0 = time.time()
    lib, logs = wake_sleep_loop(events, config=config, initial_library=seed_lib)
    elapsed = time.time() - t0
    
    results = [search_programs(e, lib, max_depth=3, beam_width=30) for e in events]
    mdl = bayesian_mdl(lib, results)
    
    return {
        "name": name,
        "n_ops": len(lib),
        "operators": sorted(lib.operators.keys()),
        "mdl_total": mdl["total"],
        "bits_per_event": mdl["bits_per_event"],
        "coverage": mdl["explained_fraction"],
        "time": elapsed,
    }


def run_all_ablations():
    """Run all ablation studies."""
    print("=" * 70)
    print("ABLATION STUDIES")
    print("=" * 70)
    
    # Load medium dataset
    data_path = Path("../data/synthetic_medium.json")
    if not data_path.exists():
        events, meta = generate_dataset(500, seed=42)
        from data_pipeline import save_dataset
        save_dataset(events, meta, str(data_path))
    events = load_dataset_file(str(data_path))
    print(f"Dataset: {len(events)} events")
    
    all_results = []
    
    # ---- Baseline ----
    print(f"\n{'='*50}")
    print("BASELINE (default settings)")
    print(f"{'='*50}")
    
    baseline_config = WakeSleepConfig(
        max_iterations=15, max_search_depth=3, beam_width=30,
        min_pattern_frequency=10, max_new_operators_per_iteration=5,
        verbose=False
    )
    baseline = run_ablation("Baseline (4 seeds, k=10, B=30)", events, baseline_config)
    all_results.append(baseline)
    print(f"  {baseline['n_ops']} ops, {baseline['mdl_total']:.0f} bits, {baseline['coverage']:.0%}")
    
    # ---- Ablation 1: Seed library size ----
    print(f"\n{'='*50}")
    print("ABLATION 1: Seed library size")
    print(f"{'='*50}")
    
    minimal = run_ablation("Minimal seed (2 ops: SET, UNSET)", events, baseline_config, 
                           seed_lib=make_minimal_seed())
    all_results.append(minimal)
    print(f"  Minimal (2 seeds): {minimal['n_ops']} ops, {minimal['mdl_total']:.0f} bits, {minimal['coverage']:.0%}")
    print(f"  Baseline (4 seeds): {baseline['n_ops']} ops, {baseline['mdl_total']:.0f} bits")
    
    # ---- Ablation 2: Frequency threshold ----
    print(f"\n{'='*50}")
    print("ABLATION 2: Frequency threshold k")
    print(f"{'='*50}")
    
    for k in [3, 5, 10, 20, 50]:
        config = WakeSleepConfig(
            max_iterations=15, max_search_depth=3, beam_width=30,
            min_pattern_frequency=k, max_new_operators_per_iteration=5,
            verbose=False
        )
        r = run_ablation(f"k={k}", events, config)
        all_results.append(r)
        print(f"  k={k}: {r['n_ops']} ops, {r['mdl_total']:.0f} bits, {r['coverage']:.0%}")
    
    # ---- Ablation 3: Beam width ----
    print(f"\n{'='*50}")
    print("ABLATION 3: Beam width")
    print(f"{'='*50}")
    
    for b in [5, 10, 30, 50]:
        config = WakeSleepConfig(
            max_iterations=15, max_search_depth=3, beam_width=b,
            min_pattern_frequency=10, max_new_operators_per_iteration=5,
            verbose=False
        )
        r = run_ablation(f"B={b}", events, config)
        all_results.append(r)
        print(f"  B={b}: {r['n_ops']} ops, {r['mdl_total']:.0f} bits, {r['time']:.1f}s")
    
    # ---- Ablation 4: Dataset size ----
    print(f"\n{'='*50}")
    print("ABLATION 4: Dataset size")
    print(f"{'='*50}")
    
    for size in [50, 100, 200, 500]:
        sub_events = events[:size]
        config = WakeSleepConfig(
            max_iterations=15, max_search_depth=3, beam_width=30,
            min_pattern_frequency=max(3, size // 50),
            max_new_operators_per_iteration=5, verbose=False
        )
        r = run_ablation(f"N={size}", sub_events, config)
        all_results.append(r)
        
        # Check which core operators appear
        has_atrans = any("has" in op for op in r["operators"])
        has_ptrans = any("location" in op for op in r["operators"])
        has_mtrans = any("knows" in op for op in r["operators"])
        core = f"ATRANS={'✓' if has_atrans else '✗'} PTRANS={'✓' if has_ptrans else '✗'} MTRANS={'✓' if has_mtrans else '✗'}"
        
        print(f"  N={size}: {r['n_ops']} ops, {r['bits_per_event']:.1f} bits/event — {core}")
    
    # ---- Summary table ----
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Condition':<35} {'Ops':>4} {'Total MDL':>10} {'bits/ev':>8} {'Coverage':>9}")
    print(f"  {'─'*35} {'─'*4} {'─'*10} {'─'*8} {'─'*9}")
    for r in all_results:
        print(f"  {r['name']:<35} {r['n_ops']:>4} {r['mdl_total']:>10.0f} {r['bits_per_event']:>7.1f} {r['coverage']:>8.0%}")
    
    # Save
    result_path = f"../results/ablations_{int(time.time())}.json"
    with open(result_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {result_path}")


if __name__ == "__main__":
    run_all_ablations()
