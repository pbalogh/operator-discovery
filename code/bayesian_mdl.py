"""
Bayesian Minimum Description Length for operator libraries.

Replaces the simplified bit-counting MDL with a proper probabilistic model:

  MDL = -log₂ P(Library) - Σᵢ log₂ P(Programᵢ | Library)

Where:
  P(Library) = prior over operator templates (penalizes complexity)
  P(Program | Library) = probability of generating the program under the library's grammar

This gives us REAL bits, enables proper Bayes factors between libraries,
and makes the "information-theoretically optimal" claim rigorous.
"""

from __future__ import annotations
import math
from typing import Dict, List, Optional, Set, Tuple
from collections import Counter
from dataclasses import dataclass

from world_state import WorldState, StateDiff, Triple, Event
from operators import (
    OperatorTemplate, OperatorInstance, Program, Library,
    Slot, SlotType
)


# ---- Constants ----

# Universal prior: cost of specifying an integer n is log*(n) ≈ log₂(n) + log₂(log₂(n)) + ...
# We use a simplified version: log₂(n + 1) for small n
def universal_integer_cost(n: int) -> float:
    """Cost in bits of specifying a non-negative integer under the universal prior."""
    if n <= 0:
        return 1.0  # 1 bit for zero/negative
    return math.log2(n + 1)


# ---- Library Prior ----

def library_prior_cost(library: Library) -> float:
    """
    -log₂ P(Library): cost of describing the library itself.
    
    Each operator template costs:
      - log₂(|name|) bits for the name (approximated by string length)
      - For each slot: log₂(|slot_types|) bits for the type
      - For each pattern (add/remove): slot reference costs
      - log₂(k+1) for number of slots k
      - log₂(a+1) + log₂(r+1) for number of add/remove patterns
    """
    total = 0.0
    
    # Cost of specifying the number of operators
    total += universal_integer_cost(len(library))
    
    for name, op in library.operators.items():
        # Number of slots
        total += universal_integer_cost(len(op.slots))
        
        # Each slot: type specification (~2.5 bits for 5 types)
        n_types = 5  # ENTITY, LOCATION, INFORMATION, PROPERTY, VALUE
        total += len(op.slots) * math.log2(n_types)
        
        # Number of add/remove patterns
        total += universal_integer_cost(len(op.add_patterns))
        total += universal_integer_cost(len(op.remove_patterns))
        
        # Each pattern: 3 elements, each either a $-variable or a constant
        # $-variable: log₂(n_slots) to specify which slot
        # constant: more expensive — log₂(|vocabulary|)
        n_slots = max(len(op.slots), 1)
        for pattern in list(op.add_patterns) + list(op.remove_patterns):
            for element in pattern:
                if element.startswith("$"):
                    # Reference to a slot: log₂(n_slots) bits
                    total += math.log2(n_slots)
                else:
                    # Hardcoded constant: more expensive
                    # Approximate as log₂(100) ≈ 6.6 bits (assume ~100 possible constants)
                    total += 6.6
    
    return total


# ---- Program Likelihood ----

@dataclass
class ProgramContext:
    """Context for computing program probabilities."""
    op_frequencies: Dict[str, float]  # operator name → usage frequency (0-1)
    entity_pool_size: int  # how many candidate entities exist
    relation_pool_size: int  # how many candidate relations exist
    value_pool_size: int  # how many candidate values exist


def compute_program_context(library: Library, results: list) -> ProgramContext:
    """
    Compute the probability context from successful programs.
    
    Operator frequencies are estimated from usage counts (add-one smoothing).
    Entity pool size estimated from the data.
    """
    # Count operator usage
    op_counts = Counter()
    all_entities = set()
    all_relations = set()
    all_values = set()
    
    for result in results:
        if result.program is None or result.score > 0.5:
            continue
        for step in result.program.steps:
            op_counts[step.template.name] += 1
            for slot_name, val in step.bindings.items():
                all_entities.add(val)
            diff = step.compute_diff()
            for s, r, o in diff.added | diff.removed:
                all_entities.add(s)
                all_relations.add(r)
                all_values.add(o)
    
    # Add-one smoothing for operator frequencies
    total = sum(op_counts.values()) + len(library)
    op_freq = {}
    for name in library.operators:
        op_freq[name] = (op_counts.get(name, 0) + 1) / total
    
    return ProgramContext(
        op_frequencies=op_freq,
        entity_pool_size=max(len(all_entities), 10),
        relation_pool_size=max(len(all_relations), 5),
        value_pool_size=max(len(all_values), 10),
    )


def program_cost(program: Program, context: ProgramContext) -> float:
    """
    -log₂ P(Program | Library): cost of describing a program.
    
    For each step:
      - Operator choice: -log₂(freq(op)) bits
      - Each binding: -log₂(1/|candidates|) bits
        (candidates depend on slot type)
    
    Plus: cost of specifying program length.
    """
    if not program.steps:
        return 1.0  # empty program costs 1 bit
    
    total = 0.0
    
    # Program length
    total += universal_integer_cost(len(program.steps))
    
    for step in program.steps:
        # Operator choice
        freq = context.op_frequencies.get(step.template.name, 1e-6)
        total += -math.log2(max(freq, 1e-10))
        
        # Bindings
        for slot in step.template.slots:
            if slot.slot_type.name in ("entity", "location"):
                # Choose from entity pool
                total += math.log2(context.entity_pool_size)
            elif slot.slot_type.name == "property":
                # Choose from relation pool
                total += math.log2(context.relation_pool_size)
            elif slot.slot_type.name in ("value", "information"):
                # Choose from value pool
                total += math.log2(context.value_pool_size)
            else:
                total += math.log2(context.entity_pool_size)
    
    return total


def unexplained_event_cost(event: Event, context: ProgramContext) -> float:
    """
    Cost of failing to explain an event.
    
    Each unexplained triple must be described literally:
    entity + relation + value, each from their respective pools.
    """
    diff = event.diff
    n_changes = len(diff.added) + len(diff.removed)
    
    if n_changes == 0:
        return 0.0
    
    # Each triple: 3 elements from their pools
    cost_per_triple = (
        math.log2(context.entity_pool_size) +
        math.log2(context.relation_pool_size) +
        math.log2(context.value_pool_size)
    )
    
    # Plus 1 bit per triple for add vs remove
    return n_changes * (cost_per_triple + 1.0)


# ---- Total Bayesian MDL ----

def bayesian_mdl(library: Library, results: list) -> Dict[str, float]:
    """
    Compute full Bayesian MDL with breakdown.
    
    Returns dict with:
      - library_cost: -log₂ P(Library)
      - program_cost: Σ -log₂ P(Programᵢ | Library) for explained events
      - unexplained_cost: cost of unexplained events
      - total: sum of all three
      - bits_per_event: total / n_events
      - explained_fraction: fraction of events explained
    """
    context = compute_program_context(library, results)
    
    lib_cost = library_prior_cost(library)
    
    prog_cost = 0.0
    unexpl_cost = 0.0
    n_explained = 0
    n_total = len(results)
    
    for result in results:
        if result.program is not None and result.score < 0.5:
            prog_cost += program_cost(result.program, context)
            n_explained += 1
        else:
            unexpl_cost += unexplained_event_cost(result.event, context)
    
    total = lib_cost + prog_cost + unexpl_cost
    
    return {
        "library_cost": lib_cost,
        "program_cost": prog_cost,
        "unexplained_cost": unexpl_cost,
        "total": total,
        "bits_per_event": total / max(n_total, 1),
        "n_explained": n_explained,
        "n_total": n_total,
        "explained_fraction": n_explained / max(n_total, 1),
    }


def bayes_factor(mdl_model1: Dict, mdl_model2: Dict) -> Tuple[float, float]:
    """
    Compute Bayes factor between two models.
    
    BF = P(Data | Model1) / P(Data | Model2)
       = 2^(MDL2 - MDL1)
    
    BF > 1 means Model1 is better.
    BF > 100 is "decisive" evidence (Jeffreys' scale).
    
    Returns (log2_bf, bf) where bf may be inf for very large factors.
    """
    delta = mdl_model2["total"] - mdl_model1["total"]
    try:
        bf = 2 ** delta
    except OverflowError:
        bf = float('inf')
    return delta, bf


def jeffreys_interpretation(log2_bf: float) -> str:
    """Interpret a Bayes factor on Jeffreys' scale. Input is log₂(BF)."""
    bf = 2 ** min(log2_bf, 1000) if log2_bf < 1000 else float('inf')
    if bf > 100:
        return "Decisive evidence for Model 1"
    elif bf > 30:
        return "Very strong evidence for Model 1"
    elif bf > 10:
        return "Strong evidence for Model 1"
    elif bf > 3:
        return "Substantial evidence for Model 1"
    elif bf > 1:
        return "Weak evidence for Model 1"
    elif bf > 1/3:
        return "Weak evidence for Model 2"
    elif bf > 1/10:
        return "Substantial evidence for Model 2"
    elif bf > 1/30:
        return "Strong evidence for Model 2"
    elif bf > 1/100:
        return "Very strong evidence for Model 2"
    else:
        return "Decisive evidence for Model 2"


# ---- MDL-based abstraction scoring ----

def abstraction_mdl_savings(op: OperatorTemplate, 
                            frequency: int,
                            context: ProgramContext,
                            parent_op: Optional[OperatorTemplate] = None) -> float:
    """
    Compute MDL savings of adding an operator to the library.
    
    Savings = (frequency × old_cost_per_use) - (library_addition_cost + frequency × new_cost_per_use)
    
    Uses proper probabilistic costs instead of slot counting.
    """
    # Cost of adding this operator to the library
    # Approximate: just the template's prior cost
    lib_addition = universal_integer_cost(len(op.slots))
    lib_addition += len(op.slots) * math.log2(5)  # slot types
    lib_addition += sum(
        math.log2(max(len(op.slots), 1)) if e.startswith("$") else 6.6
        for pattern in list(op.add_patterns) + list(op.remove_patterns)
        for e in pattern
    )
    
    # Cost per use with new operator
    new_cost = 0.0
    # Operator choice: assume it would get frequency/total share
    # For now, use a flat estimate
    new_cost += 3.0  # ~bits for operator choice (conservative)
    for slot in op.slots:
        if slot.slot_type.name in ("entity", "location"):
            new_cost += math.log2(context.entity_pool_size)
        elif slot.slot_type.name == "property":
            new_cost += math.log2(context.relation_pool_size)
        else:
            new_cost += math.log2(context.value_pool_size)
    
    # Old cost: use parent operator if known
    if parent_op:
        old_cost = 3.0  # operator choice
        for slot in parent_op.slots:
            if slot.slot_type.name in ("entity", "location"):
                old_cost += math.log2(context.entity_pool_size)
            elif slot.slot_type.name == "property":
                old_cost += math.log2(context.relation_pool_size)
            else:
                old_cost += math.log2(context.value_pool_size)
    else:
        # Assume parent had one more slot
        old_cost = new_cost + math.log2(context.relation_pool_size)
    
    total_old = frequency * old_cost
    total_new = lib_addition + frequency * new_cost
    
    return total_old - total_new


# ---- Test ----

def test_bayesian_mdl():
    """Test the Bayesian MDL computation."""
    from operators import make_seed_library, make_schank_library
    from wake_sleep import search_programs, SearchResult
    from data_pipeline import generate_dataset
    
    print("=" * 70)
    print("BAYESIAN MDL TEST")
    print("=" * 70)
    
    # Generate small dataset
    events, _ = generate_dataset(100, seed=42)
    
    # Test with seed library
    seed_lib = make_seed_library()
    seed_results = [search_programs(e, seed_lib, max_depth=3, beam_width=30) for e in events]
    seed_mdl = bayesian_mdl(seed_lib, seed_results)
    
    print(f"\nSeed Library ({len(seed_lib)} ops):")
    print(f"  Library cost:     {seed_mdl['library_cost']:.1f} bits")
    print(f"  Program cost:     {seed_mdl['program_cost']:.1f} bits")
    print(f"  Unexplained cost: {seed_mdl['unexplained_cost']:.1f} bits")
    print(f"  TOTAL:            {seed_mdl['total']:.1f} bits")
    print(f"  Bits per event:   {seed_mdl['bits_per_event']:.2f}")
    print(f"  Explained:        {seed_mdl['n_explained']}/{seed_mdl['n_total']}")
    
    # Test with Schank library
    schank_lib = make_schank_library()
    schank_results = [search_programs(e, schank_lib, max_depth=3, beam_width=30) for e in events]
    schank_mdl = bayesian_mdl(schank_lib, schank_results)
    
    print(f"\nSchank Library ({len(schank_lib)} ops):")
    print(f"  Library cost:     {schank_mdl['library_cost']:.1f} bits")
    print(f"  Program cost:     {schank_mdl['program_cost']:.1f} bits")
    print(f"  Unexplained cost: {schank_mdl['unexplained_cost']:.1f} bits")
    print(f"  TOTAL:            {schank_mdl['total']:.1f} bits")
    print(f"  Bits per event:   {schank_mdl['bits_per_event']:.2f}")
    print(f"  Explained:        {schank_mdl['n_explained']}/{schank_mdl['n_total']}")
    
    # Bayes factor
    log2_bf, bf = bayes_factor(schank_mdl, seed_mdl)
    print(f"\nBayes Factor (Schank vs Seed): log₂(BF) = {log2_bf:+.1f}")
    print(f"  Interpretation: {jeffreys_interpretation(log2_bf)}")
    
    log2_bf_inv, bf_inv = bayes_factor(seed_mdl, schank_mdl)
    print(f"Bayes Factor (Seed vs Schank): log₂(BF) = {log2_bf_inv:+.1f}")
    print(f"  Interpretation: {jeffreys_interpretation(log2_bf_inv)}")


if __name__ == "__main__":
    test_bayesian_mdl()
