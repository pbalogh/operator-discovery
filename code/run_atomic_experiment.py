"""
Run operator discovery on REAL ATOMIC data.
The critical test: do Schank-like primitives emerge from naturalistic data?
"""

import json
import time
from pathlib import Path
from collections import Counter

from atomic_adapter import load_atomic_events, analyze_atomic_events
from operators import make_seed_library, make_schank_library
from wake_sleep import wake_sleep_loop, WakeSleepConfig, search_programs
from bayesian_mdl import bayesian_mdl, bayes_factor, jeffreys_interpretation


def run_atomic_experiment(max_events: int = 2000, seed: int = 42):
    """Run the full experiment on ATOMIC data."""
    
    print("=" * 70)
    print(f"OPERATOR DISCOVERY ON ATOMIC ({max_events} events)")
    print("=" * 70)
    
    # Load ATOMIC
    events = load_atomic_events(max_events=max_events, seed=seed)
    analysis = analyze_atomic_events(events)
    
    print(f"\nData profile:")
    print(f"  Events: {analysis['n_events']}")
    print(f"  Avg changes/event: {analysis['avg_changes_per_event']:.1f}")
    print(f"  Top relations: {list(analysis['relations'].items())[:5]}")
    
    # Phase 1: Wake-sleep discovery
    print(f"\n{'='*70}")
    print("PHASE 1: WAKE-SLEEP DISCOVERY")
    print(f"{'='*70}")
    
    config = WakeSleepConfig(
        max_iterations=15,
        max_search_depth=3,
        beam_width=30,
        min_pattern_frequency=max(3, len(events) // 50),
        max_new_operators_per_iteration=5,
        verbose=True
    )
    
    t0 = time.time()
    discovered_lib, logs = wake_sleep_loop(events, config=config)
    discovery_time = time.time() - t0
    
    print(f"\nDiscovered {len(discovered_lib)} operators in {discovery_time:.1f}s")
    print("Operators:")
    for name, op in discovered_lib.operators.items():
        n_slots = len(op.slots)
        n_add = len(op.add_patterns)
        n_rem = len(op.remove_patterns)
        print(f"  {name}: {n_slots} slots, +{n_add}/-{n_rem} patterns")
    
    # Phase 2: Bayesian MDL comparison
    print(f"\n{'='*70}")
    print("PHASE 2: BAYESIAN MDL COMPARISON")
    print(f"{'='*70}")
    
    libraries = {
        "Seed": make_seed_library(),
        "Discovered": discovered_lib,
        "Schank": make_schank_library(),
    }
    
    all_mdl = {}
    for name, lib in libraries.items():
        results = [search_programs(e, lib, max_depth=3, beam_width=30) for e in events]
        mdl = bayesian_mdl(lib, results)
        all_mdl[name] = mdl
        
        print(f"\n{name} ({len(lib)} ops):")
        print(f"  Library:     {mdl['library_cost']:>8.1f} bits")
        print(f"  Programs:    {mdl['program_cost']:>8.1f} bits")
        print(f"  Unexplained: {mdl['unexplained_cost']:>8.1f} bits")
        print(f"  TOTAL:       {mdl['total']:>8.1f} bits  ({mdl['bits_per_event']:.2f}/event)")
        print(f"  Explained:   {mdl['n_explained']}/{mdl['n_total']} ({mdl['explained_fraction']:.0%})")
    
    # Phase 3: Analysis
    print(f"\n{'='*70}")
    print("PHASE 3: OPERATOR ANALYSIS")
    print(f"{'='*70}")
    
    # Map discovered operators to semantic categories
    disc_results = [search_programs(e, discovered_lib, max_depth=3, beam_width=30) for e in events]
    
    usage = Counter()
    op_to_relations = {}
    for r, e in zip(disc_results, events):
        if r.program and r.score < 0.5:
            for step in r.program.steps:
                name = step.template.name
                usage[name] += 1
                if name not in op_to_relations:
                    op_to_relations[name] = Counter()
                for s, rel, o in e.diff.added | e.diff.removed:
                    op_to_relations[name][rel] += 1
    
    print("\nDiscovered operators and their semantic profiles:")
    for name, count in usage.most_common():
        rels = op_to_relations.get(name, {})
        top_rels = rels.most_common(3)
        rels_str = ", ".join(f"{r}:{c}" for r, c in top_rels)
        print(f"  {name}: {count}× → [{rels_str}]")
    
    # Schank mapping attempt
    print("\nSchank mapping (by dominant relation):")
    schank_map = {
        "has": "ATRANS (possession transfer)",
        "location": "PTRANS (physical transfer)",
        "knows": "MTRANS (mental transfer)",
        "feels": "~CHANGE_feels (emotional state — NOT in Schank!)",
        "wants": "~GOAL_CHANGE (desire state — NOT in Schank!)",
        "intends": "~MBUILD (mental construction)",
        "needs": "~PRECONDITION (requirement — NOT a primitive)",
        "status": "~STATE_CHANGE (generic)",
        "is": "~ATTRIBUTE (property — NOT in Schank!)",
    }
    
    for name, count in usage.most_common():
        rels = op_to_relations.get(name, {})
        if rels:
            top_rel = rels.most_common(1)[0][0]
            schank = schank_map.get(top_rel, "?")
            print(f"  {name} → {schank}")
    
    # Bayes factors
    print(f"\n{'='*70}")
    print("BAYES FACTORS")
    print(f"{'='*70}")
    
    comparisons = [
        ("Discovered", "Seed"),
        ("Discovered", "Schank"),
        ("Schank", "Seed"),
    ]
    for m1, m2 in comparisons:
        log2_bf, bf = bayes_factor(all_mdl[m1], all_mdl[m2])
        print(f"  {m1} vs {m2}: Δ={log2_bf:+.1f} bits → {jeffreys_interpretation(log2_bf)}")
    
    # Save results
    result = {
        "dataset": "ATOMIC",
        "n_events": len(events),
        "discovery_time": discovery_time,
        "data_profile": analysis,
        "libraries": {
            name: {
                "n_ops": len(lib),
                "operators": list(lib.operators.keys()),
                "mdl": mdl,
            }
            for (name, lib), (_, mdl) in zip(libraries.items(), all_mdl.items())
        },
        "operator_usage": dict(usage.most_common()),
        "operator_relations": {
            name: dict(rels.most_common(5))
            for name, rels in op_to_relations.items()
        },
    }
    
    result_path = f"../results/atomic_experiment_{int(time.time())}.json"
    Path("../results").mkdir(exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\nResults saved to {result_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    run_atomic_experiment(args.events, args.seed)
