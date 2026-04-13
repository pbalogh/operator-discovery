"""
Run operator discovery on GLUCOSE data.
Cross-corpus validation: do the same primitives emerge from a different dataset?
"""

import json
import time
from pathlib import Path
from collections import Counter

from atomic_adapter import load_glucose_events, load_atomic_events, analyze_atomic_events
from operators import make_seed_library, make_schank_library
from wake_sleep import wake_sleep_loop, WakeSleepConfig, search_programs
from bayesian_mdl import bayesian_mdl, bayes_factor, jeffreys_interpretation


def run_glucose_experiment(max_events: int = 2000, seed: int = 42):
    """Run the full experiment on GLUCOSE data."""
    
    print("=" * 70)
    print(f"OPERATOR DISCOVERY ON GLUCOSE ({max_events} events)")
    print("=" * 70)
    
    # Load GLUCOSE
    events = load_glucose_events(max_events=max_events, seed=seed)
    if not events:
        print("ERROR: No GLUCOSE events loaded!")
        return None
    
    analysis = analyze_atomic_events(events)  # reuse analyzer
    
    print(f"\nData profile:")
    print(f"  Events: {analysis['n_events']}")
    print(f"  Avg changes/event: {analysis['avg_changes_per_event']:.1f}")
    print(f"  Top relations: {list(analysis['relations'].items())[:8]}")
    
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
    
    print(f"\nDiscovery completed in {discovery_time:.1f}s")
    print(f"Discovered {len(discovered_lib)} operators")
    
    # Phase 2: Evaluate all three libraries
    print(f"\n{'='*70}")
    print("PHASE 2: BAYESIAN MDL EVALUATION")
    print(f"{'='*70}")
    
    seed_lib = make_seed_library()
    schank_lib = make_schank_library()
    
    libraries = {
        "Seed (generic)": seed_lib,
        "Schank (hand-coded)": schank_lib,
        "Discovered": discovered_lib,
    }
    
    results = {}
    for name, lib in libraries.items():
        programs = [search_programs(e, lib, beam_width=30, max_depth=3) for e in events]
        coverage = sum(1 for p in programs if p is not None) / len(events)
        bmdl = bayesian_mdl(lib, programs)
        
        results[name] = {
            "operators": len(lib),
            "total_bits": bmdl["total"],
            "bits_per_event": bmdl["bits_per_event"],
            "coverage": bmdl["explained_fraction"],
        }
        
        print(f"\n{name}:")
        print(f"  Operators: {len(lib)}")
        print(f"  Total bits: {bmdl['total']:.0f}")
        print(f"  Bits/event: {bmdl['bits_per_event']:.1f}")
        print(f"  Coverage: {bmdl['explained_fraction']:.1%}")
    
    # Bayes factors
    seed_bits = results["Seed (generic)"]["total_bits"]
    for name in ["Schank (hand-coded)", "Discovered"]:
        bf = seed_bits - results[name]["total_bits"]
        results[name]["log2_bf_vs_seed"] = bf
        print(f"\n{name} vs Seed: log2 BF = {bf:+.0f} ({jeffreys_interpretation(bf)})")
    
    # Operator usage analysis
    print(f"\n{'='*70}")
    print("PHASE 3: OPERATOR USAGE ANALYSIS")
    print(f"{'='*70}")
    
    programs = [search_programs(e, discovered_lib, beam_width=30, max_depth=3) for e in events]
    op_usage = Counter()
    for result in programs:
        if result and result.program:
            for step in result.program.steps:
                op_usage[step.template.name] += 1
    
    total_ops = sum(op_usage.values())
    print(f"\nOperator usage (discovered library on GLUCOSE):")
    for op_name, count in op_usage.most_common(15):
        pct = count / total_ops * 100
        print(f"  {op_name:30s} {count:5d} ({pct:.1f}%)")
    
    # Phase 4: Cross-corpus comparison
    print(f"\n{'='*70}")
    print("PHASE 4: CROSS-CORPUS COMPARISON")
    print(f"{'='*70}")
    
    # Load ATOMIC for comparison
    atomic_events = load_atomic_events(max_events=2000, seed=seed)
    if atomic_events:
        # Test GLUCOSE-discovered library on ATOMIC
        atomic_progs = [search_programs(e, discovered_lib, beam_width=30, max_depth=3) for e in atomic_events]
        atomic_bmdl = bayesian_mdl(discovered_lib, atomic_progs)
        
        print(f"\nGLUCOSE-discovered library applied to ATOMIC:")
        print(f"  Coverage: {atomic_bmdl['explained_fraction']:.1%}")
        print(f"  Bits/event: {atomic_bmdl['bits_per_event']:.1f}")
        
        results["cross_corpus"] = {
            "glucose_lib_on_atomic": {
                "coverage": atomic_bmdl["explained_fraction"],
                "bits_per_event": atomic_bmdl["bits_per_event"],
            }
        }
    
    # Save results
    output = {
        "timestamp": time.time(),
        "dataset": "GLUCOSE",
        "n_events": len(events),
        "discovery_time_s": discovery_time,
        "libraries": results,
        "operator_usage": dict(op_usage.most_common(20)),
        "data_profile": analysis,
    }
    
    outpath = Path(__file__).parent.parent / "results" / f"glucose_experiment_{int(time.time())}.json"
    outpath.write_text(json.dumps(output, indent=2, default=str))
    print(f"\nResults saved to {outpath}")
    
    return output


def run_scaled_atomic(max_events: int = 5000, seed: int = 42):
    """Run ATOMIC at larger scale (5K events instead of 2K)."""
    
    print("=" * 70)
    print(f"SCALED ATOMIC EXPERIMENT ({max_events} events)")
    print("=" * 70)
    
    events = load_atomic_events(max_events=max_events, seed=seed)
    analysis = analyze_atomic_events(events)
    
    print(f"\nData profile:")
    print(f"  Events: {analysis['n_events']}")
    print(f"  Top relations: {list(analysis['relations'].items())[:8]}")
    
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
    
    # Evaluate
    seed_lib = make_seed_library()
    schank_lib = make_schank_library()
    
    results = {}
    for name, lib in [("Seed", seed_lib), ("Schank", schank_lib), ("Discovered", discovered_lib)]:
        programs = [search_programs(e, lib, beam_width=30, max_depth=3) for e in events]
        bmdl = bayesian_mdl(lib, programs)
        results[name] = {
            "operators": len(lib),
            "bits_per_event": bmdl["bits_per_event"],
            "coverage": bmdl["explained_fraction"],
            "total_bits": bmdl["total"],
        }
        print(f"\n{name}: {len(lib)} ops, {bmdl['bits_per_event']:.1f} bits/ev, {bmdl['explained_fraction']:.1%} cov")
    
    # Operator usage
    programs = [search_programs(e, discovered_lib, beam_width=30, max_depth=3) for e in events]
    op_usage = Counter()
    for result in programs:
        if result and result.program:
            for step in result.program.steps:
                op_usage[step.template.name] += 1
    
    total = sum(op_usage.values())
    print(f"\nTop operators at scale:")
    for name, count in op_usage.most_common(12):
        print(f"  {name:30s} {count:5d} ({count/total*100:.1f}%)")
    
    output = {
        "timestamp": time.time(),
        "dataset": "ATOMIC_scaled",
        "n_events": len(events),
        "discovery_time_s": discovery_time,
        "libraries": results,
        "operator_usage": dict(op_usage.most_common(20)),
    }
    
    outpath = Path(__file__).parent.parent / "results" / f"atomic_scaled_{int(time.time())}.json"
    outpath.write_text(json.dumps(output, indent=2, default=str))
    print(f"\nSaved to {outpath}")
    
    return output


if __name__ == "__main__":
    import sys
    
    if "--scaled-atomic" in sys.argv:
        run_scaled_atomic(max_events=5000)
    else:
        run_glucose_experiment(max_events=2000)
