"""
Wake-Sleep Library Learning for Operator Discovery.

Core algorithm:
  Wake:  Given events, search for operator programs that explain each event's state change.
  Sleep: Extract common sub-programs, propose new library entries via MDL.
  Dream: Generate synthetic events from discovered operators for self-training.

Based on DreamCoder (Ellis et al., 2021) adapted for state-transformation operators.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from collections import Counter, defaultdict
import itertools
import math
import time
import json

from world_state import WorldState, StateDiff, Triple, Event
from operators import (
    OperatorTemplate, OperatorInstance, Program, Library,
    Slot, SlotType, ENTITY, LOCATION, INFORMATION, PROPERTY, VALUE,
    make_seed_library, make_schank_library
)


# ---- Search (Wake Phase) ----

@dataclass
class SearchResult:
    """Result of searching for a program to explain an event."""
    event: Event
    program: Optional[Program]
    score: float  # 0 = perfect match, higher = worse
    search_nodes: int  # how many programs were explored
    

def match_diff(target: StateDiff, candidate: StateDiff) -> float:
    """
    Score how well a candidate diff matches a target diff.
    0 = perfect match, 1 = no overlap.
    """
    if target.is_empty() and candidate.is_empty():
        return 0.0
    
    # Count matching adds and removes
    add_matches = len(target.added & candidate.added)
    add_total = max(len(target.added), len(candidate.added), 1)
    
    rem_matches = len(target.removed & candidate.removed)
    rem_total = max(len(target.removed), len(candidate.removed), 1)
    
    # Penalize extra changes not in target
    add_extra = len(candidate.added - target.added)
    rem_extra = len(candidate.removed - target.removed)
    
    # Score: fraction of target covered minus penalty for extras
    coverage = (add_matches + rem_matches) / (len(target.added) + len(target.removed) + 1e-10)
    penalty = (add_extra + rem_extra) / (add_total + rem_total + 1e-10) * 0.5
    
    return max(0, 1 - coverage + penalty)


def enumerate_bindings(op: OperatorTemplate, 
                       entities: Set[str],
                       target_diff: StateDiff) -> List[Dict[str, str]]:
    """
    Enumerate possible bindings for an operator given available entities.
    Uses target diff to constrain search.
    """
    # Collect all values mentioned in the target diff
    diff_values = set()
    for s, r, o in target_diff.added | target_diff.removed:
        diff_values.update([s, r, o])
    
    # Candidate values = entities + diff values
    candidates = entities | diff_values
    
    # For each slot, determine candidate values based on type
    slot_candidates = []
    for slot in op.slots:
        if slot.slot_type in (ENTITY, LOCATION, INFORMATION):
            slot_candidates.append(list(candidates))
        elif slot.slot_type == PROPERTY:
            # Properties are relations in triples
            props = {r for _, r, _ in target_diff.added | target_diff.removed}
            slot_candidates.append(list(props) if props else list(candidates))
        elif slot.slot_type == VALUE:
            vals = {o for _, _, o in target_diff.added | target_diff.removed}
            vals |= {s for s, _, _ in target_diff.added | target_diff.removed}
            slot_candidates.append(list(vals) if vals else list(candidates))
        else:
            slot_candidates.append(list(candidates))
    
    # Generate all combinations (with pruning)
    bindings = []
    slot_names = [s.name for s in op.slots]
    
    for combo in itertools.product(*slot_candidates):
        binding = dict(zip(slot_names, combo))
        # Quick check: instantiate and see if diff overlaps with target at all
        instance = op.instantiate(binding)
        diff = instance.compute_diff()
        
        # Keep only if at least one triple matches target
        if (diff.added & target_diff.added) or (diff.removed & target_diff.removed):
            bindings.append(binding)
        
        # Limit combinatorial explosion
        if len(bindings) > 100:
            break
    
    return bindings


def search_programs(event: Event, library: Library, 
                    max_depth: int = 3, beam_width: int = 50) -> SearchResult:
    """
    Beam search for operator programs that explain an event's state change.
    
    Args:
        event: Event with before/after states
        library: Current operator library
        max_depth: Maximum program length
        beam_width: Number of candidates to keep at each depth
    
    Returns:
        SearchResult with best program found
    """
    target_diff = event.diff
    
    if target_diff.is_empty():
        return SearchResult(event=event, program=Program([]), score=0.0, search_nodes=0)
    
    # Extract entities from the event
    entities = set()
    for s, _, o in event.before.triples | event.after.triples:
        entities.add(s)
        entities.add(o)
    entities.update(event.participants.values())
    
    # Beam search
    # Each beam entry: (program_so_far, current_state, score)
    beam = [(Program([]), event.before, 1.0)]  # start with empty program
    best_result = SearchResult(event=event, program=None, score=1.0, search_nodes=0)
    total_nodes = 0
    
    for depth in range(max_depth):
        candidates = []
        
        for prog, current_state, _ in beam:
            # What's left to explain?
            remaining_diff = current_state.diff(event.after)
            
            if remaining_diff.is_empty():
                # Perfect match found!
                score = 0.0
                if best_result.score > score or best_result.program is None:
                    best_result = SearchResult(event=event, program=prog, 
                                              score=score, search_nodes=total_nodes)
                continue
            
            # Try each operator (prefer specialized = fewer slots = shorter DL)
            sorted_ops = sorted(library.operators.items(), 
                              key=lambda x: x[1].arity)
            for op_name, op in sorted_ops:
                bindings_list = enumerate_bindings(op, entities, remaining_diff)
                
                for bindings in bindings_list:
                    total_nodes += 1
                    instance = op.instantiate(bindings)
                    new_state = instance.apply(current_state)
                    new_prog = Program(prog.steps + [instance])
                    
                    # Score: how close is new_state to target?
                    new_diff = new_state.diff(event.after)
                    new_score = match_diff(target_diff, 
                                          StateDiff.from_sets(
                                              target_diff.added - new_diff.added,
                                              target_diff.removed - new_diff.removed))
                    # Adjust: prefer fewer remaining changes
                    remaining = new_diff.complexity()
                    target_size = target_diff.complexity()
                    progress_score = remaining / max(target_size, 1)
                    
                    candidates.append((new_prog, new_state, progress_score))
                    
                    if progress_score == 0:
                        # Perfect!
                        if best_result.score > 0 or best_result.program is None:
                            best_result = SearchResult(
                                event=event, program=new_prog,
                                score=0.0, search_nodes=total_nodes
                            )
        
        if not candidates:
            break
        
        # Keep top beam_width candidates
        candidates.sort(key=lambda x: x[2])
        beam = candidates[:beam_width]
        
        # Update best if we found something better
        if beam and beam[0][2] < best_result.score:
            best_result = SearchResult(
                event=event, program=beam[0][0],
                score=beam[0][2], search_nodes=total_nodes
            )
        
        # Early exit if we found perfect match
        if best_result.score == 0:
            break
    
    best_result.search_nodes = total_nodes
    return best_result


# ---- Abstraction (Sleep Phase) ----

@dataclass
class AbstractionCandidate:
    """A potential new operator discovered from common program patterns."""
    name: str
    template: OperatorTemplate
    frequency: int  # how many programs use this pattern
    mdl_savings: float  # bits saved if we add this to library


def find_common_subprograms(results: List[SearchResult], 
                             min_frequency: int = 2) -> List[Tuple[str, int]]:
    """
    Find operator sequences that appear in multiple programs.
    Returns (pattern_key, frequency) pairs.
    """
    # Extract sub-sequences of length 1 and 2
    pattern_counts = Counter()
    
    for result in results:
        if result.program is None:
            continue
        
        seen_in_this_program = set()
        
        for step in result.program.steps:
            # Single operator patterns (operator + relation pattern)
            key = _operator_pattern_key(step)
            if key not in seen_in_this_program:
                pattern_counts[key] += 1
                seen_in_this_program.add(key)
        
        # Length-2 sub-sequences
        for i in range(len(result.program.steps) - 1):
            step1 = result.program.steps[i]
            step2 = result.program.steps[i + 1]
            key = f"{_operator_pattern_key(step1)} → {_operator_pattern_key(step2)}"
            if key not in seen_in_this_program:
                pattern_counts[key] += 1
                seen_in_this_program.add(key)
    
    return [(k, v) for k, v in pattern_counts.most_common() if v >= min_frequency]


def _operator_pattern_key(instance: OperatorInstance) -> str:
    """Create an abstract pattern key from an operator instance.
    
    Replaces specific entity names with their roles, keeping
    the structural pattern but abstracting over specific entities.
    """
    # Key = operator_name + relation patterns
    add_rels = sorted(set(r for _, r, _ in instance.template.add_patterns))
    rem_rels = sorted(set(r for _, r, _ in instance.template.remove_patterns))
    return f"{instance.template.name}(+{','.join(add_rels)}/-{','.join(rem_rels)})"


def propose_abstractions(results: List[SearchResult], 
                         library: Library) -> List[AbstractionCandidate]:
    """
    Analyze successful programs and propose new operator abstractions.
    
    Looks for:
    1. Common (op + specific_relation) patterns → specialized operators
    2. Common 2-step sequences → composed operators
    """
    candidates = []
    
    # Collect all successfully matched diff patterns
    diff_patterns = defaultdict(list)  # pattern → list of (bindings, event)
    
    for result in results:
        if result.program is None or result.score > 0.5:
            continue
        
        for step in result.program.steps:
            # Group by (operator_name, relation_used)
            diff = step.compute_diff()
            for _, rel, _ in diff.added:
                key = (step.template.name, "add", rel)
                diff_patterns[key].append((step.bindings, result.event))
            for _, rel, _ in diff.removed:
                key = (step.template.name, "rem", rel)
                diff_patterns[key].append((step.bindings, result.event))
    
    # Find patterns that recur with specific relations
    for (op_name, direction, relation), instances in diff_patterns.items():
        if len(instances) < 3:  # need at least 3 occurrences
            continue
        
        # This is a candidate for a specialized operator
        base_op = library.operators.get(op_name)
        if base_op is None:
            continue
        
        # Create specialized version with hardcoded relation
        spec_name = f"{op_name}_{relation}"
        if spec_name in library.operators:
            continue  # already exists
        
        # Build specialized template
        new_slots = []
        new_add = []
        new_rem = []
        
        for slot in base_op.slots:
            if slot.slot_type == PROPERTY:
                continue  # hardcode the property
            new_slots.append(slot)
        
        for pattern in base_op.add_patterns:
            new_pattern = tuple(
                relation if p.startswith("$") and any(
                    s.name == p[1:] and s.slot_type == PROPERTY 
                    for s in base_op.slots
                ) else p
                for p in pattern
            )
            new_add.append(new_pattern)
        
        for pattern in base_op.remove_patterns:
            new_pattern = tuple(
                relation if p.startswith("$") and any(
                    s.name == p[1:] and s.slot_type == PROPERTY 
                    for s in base_op.slots
                ) else p
                for p in pattern
            )
            new_rem.append(new_pattern)
        
        new_template = OperatorTemplate(
            name=spec_name,
            slots=tuple(new_slots),
            remove_patterns=tuple(new_rem),
            add_patterns=tuple(new_add),
            description=f"Specialized {op_name} for '{relation}' relation"
        )
        
        # Compute MDL savings
        # Old cost: N uses × (base_op_instance_DL)
        # New cost: library_addition + N uses × (new_op_instance_DL)
        old_cost = len(instances) * (1 + len(base_op.slots))
        new_cost = new_template.description_length() + len(instances) * (1 + len(new_slots))
        savings = old_cost - new_cost
        
        if savings > 0 and spec_name not in [c.name for c in candidates]:
            candidates.append(AbstractionCandidate(
                name=spec_name,
                template=new_template,
                frequency=len(instances),
                mdl_savings=savings
            ))
    
    # Sort by MDL savings
    candidates.sort(key=lambda c: -c.mdl_savings)
    return candidates


def propose_compositions(results: List[SearchResult],
                         library: Library,
                         min_frequency: int = 3) -> List[AbstractionCandidate]:
    """
    Discover compound operators from common multi-step program patterns.
    
    If MOVE_PROP_has + CHANGE_location appears in many programs,
    propose a compound "TRANSFER_AND_MOVE" operator that does both.
    This is how we discover that "mail" = ATRANS + PTRANS.
    """
    candidates = []
    
    # Collect 2-step patterns with their actual operator instances
    pair_patterns = defaultdict(list)  # (op1_name, op2_name) → list of (instance1, instance2, event)
    
    for result in results:
        if result.program is None or result.score > 0.5:
            continue
        if len(result.program.steps) < 2:
            continue
        
        for i in range(len(result.program.steps) - 1):
            step1 = result.program.steps[i]
            step2 = result.program.steps[i + 1]
            key = (step1.template.name, step2.template.name)
            pair_patterns[key].append((step1, step2, result.event))
    
    for (op1_name, op2_name), instances in pair_patterns.items():
        if len(instances) < min_frequency:
            continue
        
        # Skip if both are seed operators (we want specialized compositions)
        op1 = library.operators.get(op1_name)
        op2 = library.operators.get(op2_name)
        if op1 is None or op2 is None:
            continue
        
        # Build a compound operator
        comp_name = f"{op1_name}_THEN_{op2_name}"
        if comp_name in library.operators:
            continue
        
        # Merge the slots from both operators
        # Find shared entities (entities that appear in bindings of both steps)
        # This tells us which slots should be unified
        slot_usage = defaultdict(set)  # entity_value → set of (op_idx, slot_name)
        
        # Analyze binding patterns across instances to find shared roles
        shared_roles = defaultdict(int)  # (slot1, slot2) → count of times same entity
        
        for s1, s2, event in instances:
            for slot1_name, val1 in s1.bindings.items():
                for slot2_name, val2 in s2.bindings.items():
                    if val1 == val2:
                        shared_roles[(slot1_name, slot2_name)] += 1
        
        # Roles shared in >50% of instances are unified
        n = len(instances)
        unified = {}  # op2_slot → op1_slot (op2's slot maps to op1's)
        for (s1, s2), count in shared_roles.items():
            if count > n * 0.5:
                unified[s2] = s1
        
        # Build compound slot list: all of op1's slots + op2's non-unified slots
        compound_slots = list(op1.slots)
        slot_names_used = {s.name for s in op1.slots}
        
        for slot in op2.slots:
            if slot.name not in unified and slot.name not in slot_names_used:
                compound_slots.append(slot)
                slot_names_used.add(slot.name)
            elif slot.name not in unified:
                # Rename to avoid collision
                new_name = f"{slot.name}_2"
                compound_slots.append(Slot(new_name, slot.slot_type))
                unified[slot.name] = new_name  # reverse mapping for pattern rewriting
        
        # Build compound patterns: combine add/remove from both ops
        # But rewrite op2's patterns to use unified slot names
        def rewrite_pattern(pattern, mapping):
            result = []
            for p in pattern:
                if p.startswith("$"):
                    var = p[1:]
                    if var in mapping:
                        result.append(f"${mapping[var]}")
                    else:
                        result.append(p)
                else:
                    result.append(p)
            return tuple(result)
        
        compound_remove = list(op1.remove_patterns)
        compound_add = list(op1.add_patterns)
        
        # For op2: removes cancel op1 adds (net effect)
        # and op2 adds are just added
        for pattern in op2.remove_patterns:
            rewritten = rewrite_pattern(pattern, unified)
            # If this cancels an add from op1, remove it from adds instead
            if rewritten in compound_add:
                compound_add.remove(rewritten)
            else:
                compound_remove.append(rewritten)
        
        for pattern in op2.add_patterns:
            rewritten = rewrite_pattern(pattern, unified)
            # If this cancels a remove from op1, remove it from removes instead
            if rewritten in compound_remove:
                compound_remove.remove(rewritten)
            else:
                compound_add.append(rewritten)
        
        compound_template = OperatorTemplate(
            name=comp_name,
            slots=tuple(compound_slots),
            remove_patterns=tuple(compound_remove),
            add_patterns=tuple(compound_add),
            description=f"Compound: {op1_name} then {op2_name} ({len(instances)} occurrences)"
        )
        
        # MDL savings: N uses × 2-step cost vs N uses × 1-step compound cost + library addition
        old_cost = len(instances) * (op1.arity + 1 + op2.arity + 1)
        new_cost = compound_template.description_length() + len(instances) * (compound_template.arity + 1)
        savings = old_cost - new_cost
        
        if savings > 0:
            candidates.append(AbstractionCandidate(
                name=comp_name,
                template=compound_template,
                frequency=len(instances),
                mdl_savings=savings
            ))
    
    candidates.sort(key=lambda c: -c.mdl_savings)
    return candidates


# ---- MDL Scoring ----

def compute_mdl(library: Library, results: List[SearchResult]) -> float:
    """
    Compute total Minimum Description Length.
    MDL = library_cost + Σ program_costs + Σ failure_penalties
    """
    library_cost = library.description_length()
    
    program_cost = 0
    failure_cost = 0
    
    for result in results:
        if result.program is not None and result.score < 0.5:
            program_cost += result.program.description_length()
        else:
            # Failed to explain this event — penalty
            failure_cost += result.event.diff.complexity() * 2  # each unexplained triple costs 2 bits
    
    return library_cost + program_cost + failure_cost


def prune_library(library: Library, results: List[SearchResult],
                  seed_ops: Set[str] = None, verbose: bool = False) -> Library:
    """
    Fast usage-based pruning: remove operators that aren't used enough
    to justify their library cost.
    
    An operator earns its keep if: usage_count × savings_per_use > library_cost.
    savings_per_use = parent_arity - self_arity (fewer bindings needed).
    """
    if seed_ops is None:
        seed_ops = {"SET", "UNSET", "MOVE_PROP", "CHANGE"}
    
    # Count how often each operator is used in successful programs
    usage_counts = Counter()
    for result in results:
        if result.program is None or result.score > 0.5:
            continue
        for step in result.program.steps:
            usage_counts[step.template.name] += 1
    
    # Compute net MDL contribution for each non-seed operator
    to_remove = []
    for name, op in library.operators.items():
        if name in seed_ops:
            continue
        
        uses = usage_counts.get(name, 0)
        lib_cost = op.description_length()
        
        # How much does each use save vs using the generic parent?
        # Specialized ops save by having fewer slots (fewer binding bits)
        # Compound ops save by replacing 2 steps with 1
        if "_THEN_" in name:
            # Compound: saves 1 step overhead per use
            savings_per_use = 1.0
        else:
            # Specialized: saves 1 binding per use (hardcoded relation)
            savings_per_use = 1.0
        
        total_savings = uses * savings_per_use
        net = total_savings - lib_cost
        
        if net < 0:
            to_remove.append((name, uses, lib_cost, net))
            if verbose:
                print(f"  PRUNE: {name} (used {uses}×, lib_cost={lib_cost:.0f}, net={net:.0f})")
    
    for name, _, _, _ in to_remove:
        library.remove(name)
    
    if verbose and not to_remove:
        print("  No operators pruned — all earn their keep.")
    
    return library


# ---- Wake-Sleep Loop ----

@dataclass 
class WakeSleepConfig:
    """Configuration for the wake-sleep loop."""
    max_iterations: int = 10
    max_search_depth: int = 3
    beam_width: int = 50
    min_pattern_frequency: int = 3
    max_new_operators_per_iteration: int = 3
    verbose: bool = True


@dataclass
class IterationLog:
    """Log of one wake-sleep iteration."""
    iteration: int
    library_size: int
    library_ops: List[str]
    events_explained: int
    events_total: int
    avg_program_length: float
    mdl_score: float
    new_operators: List[str]
    elapsed_seconds: float


def wake_sleep_loop(events: List[Event], 
                    initial_library: Optional[Library] = None,
                    config: WakeSleepConfig = WakeSleepConfig()) -> Tuple[Library, List[IterationLog]]:
    """
    Run the full wake-sleep library learning loop.
    
    Args:
        events: Training events with before/after states
        initial_library: Starting library (default: seed library)
        config: Configuration
    
    Returns:
        (final_library, iteration_logs)
    """
    library = initial_library or make_seed_library()
    logs = []
    
    if config.verbose:
        print(f"Starting wake-sleep loop with {len(events)} events")
        print(f"Initial library: {library}")
        print(f"{'='*70}")
    
    for iteration in range(config.max_iterations):
        t0 = time.time()
        
        if config.verbose:
            print(f"\n--- Iteration {iteration + 1} ---")
        
        # === WAKE PHASE ===
        if config.verbose:
            print("Wake phase: searching for programs...")
        
        results = []
        for event in events:
            result = search_programs(
                event, library,
                max_depth=config.max_search_depth,
                beam_width=config.beam_width
            )
            results.append(result)
        
        # Count successes
        explained = sum(1 for r in results if r.program is not None and r.score < 0.5)
        avg_len = 0
        successful = [r for r in results if r.program is not None and r.score < 0.5]
        if successful:
            avg_len = sum(len(r.program) for r in successful) / len(successful)
        
        mdl = compute_mdl(library, results)
        
        if config.verbose:
            print(f"  Explained: {explained}/{len(events)} events")
            print(f"  Avg program length: {avg_len:.1f}")
            print(f"  MDL score: {mdl:.1f}")
        
        # === SLEEP PHASE ===
        if config.verbose:
            print("Sleep phase: discovering abstractions...")
        
        # Find common patterns
        common = find_common_subprograms(results, min_frequency=config.min_pattern_frequency)
        if config.verbose and common:
            print(f"  Common patterns found: {len(common)}")
            for pattern, freq in common[:5]:
                print(f"    '{pattern}' (×{freq})")
        
        # Propose new operators (specializations)
        candidates = propose_abstractions(results, library)
        
        # Also propose compound operators (compositions)
        compositions = propose_compositions(results, library, 
                                           min_frequency=config.min_pattern_frequency)
        if config.verbose and compositions:
            print(f"  Composition candidates: {len(compositions)}")
            for comp in compositions[:3]:
                print(f"    '{comp.name}' (×{comp.frequency}, saves={comp.mdl_savings:.0f})")
        
        # Merge both candidate lists, sorted by savings
        all_candidates = candidates + compositions
        all_candidates.sort(key=lambda c: -c.mdl_savings)
        
        new_ops = []
        for cand in all_candidates[:config.max_new_operators_per_iteration]:
            if cand.mdl_savings > 0:
                library.add(cand.template)
                new_ops.append(cand.name)
                tag = "COMPOUND" if "_THEN_" in cand.name else "SPECIALIZED"
                if config.verbose:
                    print(f"  NEW OP [{tag}]: {cand.name} (freq={cand.frequency}, "
                          f"MDL savings={cand.mdl_savings:.1f})")
        
        if not new_ops and config.verbose:
            print("  No new operators discovered this iteration.")
        
        elapsed = time.time() - t0
        
        log = IterationLog(
            iteration=iteration + 1,
            library_size=len(library),
            library_ops=list(library.operators.keys()),
            events_explained=explained,
            events_total=len(events),
            avg_program_length=avg_len,
            mdl_score=mdl,
            new_operators=new_ops,
            elapsed_seconds=elapsed
        )
        logs.append(log)
        
        if config.verbose:
            print(f"  Library now: {library}")
            print(f"  Iteration took {elapsed:.1f}s")
        
        # Convergence check
        if not new_ops and iteration > 0:
            if config.verbose:
                print("\nConverged — no new operators found.")
            
            # Prune phase: remove operators that don't pay for themselves
            if config.verbose:
                print(f"\n--- Pruning Phase ---")
                print(f"Library before pruning: {len(library)} operators")
            
            library = prune_library(library, results, verbose=config.verbose)
            
            if config.verbose:
                print(f"Library after pruning: {len(library)} operators")
            
            # Re-evaluate after pruning
            final_results = [search_programs(e, library, max_depth=3, beam_width=30) 
                            for e in events]
            final_mdl = compute_mdl(library, final_results)
            explained = sum(1 for r in final_results if r.program and r.score < 0.5)
            
            pruned_log = IterationLog(
                iteration=iteration + 2,
                library_size=len(library),
                library_ops=list(library.operators.keys()),
                events_explained=explained,
                events_total=len(events),
                avg_program_length=sum(len(r.program) for r in final_results 
                                      if r.program and r.score < 0.5) / max(explained, 1),
                mdl_score=final_mdl,
                new_operators=["PRUNED"],
                elapsed_seconds=time.time() - t0
            )
            logs.append(pruned_log)
            
            break
    
    return library, logs


# ---- Evaluation ----

def evaluate_vs_schank(discovered: Library, events: List[Event]) -> Dict:
    """
    Compare discovered operators against Schank's hand-coded primitives.
    """
    schank = make_schank_library()
    
    # Run search with each library
    disc_results = [search_programs(e, discovered, max_depth=3) for e in events]
    schank_results = [search_programs(e, schank, max_depth=3) for e in events]
    
    disc_explained = sum(1 for r in disc_results if r.program and r.score < 0.5)
    schank_explained = sum(1 for r in schank_results if r.program and r.score < 0.5)
    
    disc_mdl = compute_mdl(discovered, disc_results)
    schank_mdl = compute_mdl(schank, schank_results)
    
    return {
        "discovered": {
            "library_size": len(discovered),
            "operators": list(discovered.operators.keys()),
            "events_explained": disc_explained,
            "mdl": disc_mdl,
        },
        "schank": {
            "library_size": len(schank),
            "operators": list(schank.operators.keys()),
            "events_explained": schank_explained,
            "mdl": schank_mdl,
        },
        "events_total": len(events),
    }


# ---- Main ----

def make_test_events() -> List[Event]:
    """Create a small test dataset of events with before/after states."""
    events = []
    
    # Transfer events (should discover ATRANS-like operator)
    events.append(Event(
        text="John gave Mary the book",
        before=WorldState.from_triples([("John", "has", "book"), ("Mary", "has", "nothing")]),
        after=WorldState.from_triples([("Mary", "has", "book"), ("Mary", "has", "nothing")]),
        participants={"giver": "John", "receiver": "Mary", "object": "book"}
    ))
    
    events.append(Event(
        text="Alice sold Bob the car",
        before=WorldState.from_triples([("Alice", "has", "car")]),
        after=WorldState.from_triples([("Bob", "has", "car")]),
        participants={"giver": "Alice", "receiver": "Bob", "object": "car"}
    ))
    
    events.append(Event(
        text="The company donated money to charity",
        before=WorldState.from_triples([("company", "has", "money")]),
        after=WorldState.from_triples([("charity", "has", "money")]),
        participants={"giver": "company", "receiver": "charity", "object": "money"}
    ))
    
    events.append(Event(
        text="She lent him the umbrella",
        before=WorldState.from_triples([("she", "has", "umbrella")]),
        after=WorldState.from_triples([("he", "has", "umbrella")]),
        participants={"giver": "she", "receiver": "he", "object": "umbrella"}
    ))
    
    events.append(Event(
        text="The thief stole the painting",
        before=WorldState.from_triples([("museum", "has", "painting")]),
        after=WorldState.from_triples([("thief", "has", "painting")]),
        participants={"giver": "museum", "receiver": "thief", "object": "painting"}
    ))
    
    # Movement events (should discover PTRANS-like operator)
    events.append(Event(
        text="John walked to the store",
        before=WorldState.from_triples([("John", "location", "home")]),
        after=WorldState.from_triples([("John", "location", "store")]),
        participants={"mover": "John", "destination": "store"}
    ))
    
    events.append(Event(
        text="Alice drove to work",
        before=WorldState.from_triples([("Alice", "location", "home")]),
        after=WorldState.from_triples([("Alice", "location", "work")]),
        participants={"mover": "Alice", "destination": "work"}
    ))
    
    events.append(Event(
        text="The cat ran upstairs",
        before=WorldState.from_triples([("cat", "location", "downstairs")]),
        after=WorldState.from_triples([("cat", "location", "upstairs")]),
        participants={"mover": "cat", "destination": "upstairs"}
    ))
    
    events.append(Event(
        text="She flew to Paris",
        before=WorldState.from_triples([("she", "location", "NewYork")]),
        after=WorldState.from_triples([("she", "location", "Paris")]),
        participants={"mover": "she", "destination": "Paris"}
    ))
    
    # Information transfer (should discover MTRANS-like operator)
    events.append(Event(
        text="Bob told Carol the secret",
        before=WorldState.from_triples([("Bob", "knows", "secret")]),
        after=WorldState.from_triples([("Bob", "knows", "secret"), ("Carol", "knows", "secret")]),
        participants={"sender": "Bob", "receiver": "Carol", "content": "secret"}
    ))
    
    events.append(Event(
        text="The teacher taught the students math",
        before=WorldState.from_triples([("teacher", "knows", "math")]),
        after=WorldState.from_triples([("teacher", "knows", "math"), ("students", "knows", "math")]),
        participants={"sender": "teacher", "receiver": "students", "content": "math"}
    ))
    
    events.append(Event(
        text="She informed him of the decision",
        before=WorldState.from_triples([("she", "knows", "decision")]),
        after=WorldState.from_triples([("she", "knows", "decision"), ("he", "knows", "decision")]),
        participants={"sender": "she", "receiver": "he", "content": "decision"}
    ))
    
    # Compound events (should discover compositions)
    events.append(Event(
        text="John mailed Mary the package",
        before=WorldState.from_triples([
            ("John", "has", "package"), ("package", "location", "home")
        ]),
        after=WorldState.from_triples([
            ("Mary", "has", "package"), ("package", "location", "Mary_house")
        ]),
        participants={"giver": "John", "receiver": "Mary", "object": "package"}
    ))
    
    events.append(Event(
        text="He delivered the pizza to her door",
        before=WorldState.from_triples([
            ("he", "has", "pizza"), ("pizza", "location", "restaurant")
        ]),
        after=WorldState.from_triples([
            ("she", "has", "pizza"), ("pizza", "location", "her_door")
        ]),
        participants={"giver": "he", "receiver": "she", "object": "pizza"}
    ))
    
    return events


if __name__ == "__main__":
    print("=" * 70)
    print("OPERATOR DISCOVERY VIA WAKE-SLEEP LIBRARY LEARNING")
    print("=" * 70)
    
    events = make_test_events()
    print(f"\nLoaded {len(events)} test events:")
    for e in events:
        print(f"  '{e.text}' → {e.diff.complexity()} state changes")
    
    # Run wake-sleep loop
    config = WakeSleepConfig(
        max_iterations=10,
        max_search_depth=3,
        beam_width=50,
        min_pattern_frequency=2,
        max_new_operators_per_iteration=3,
        verbose=True
    )
    
    final_library, logs = wake_sleep_loop(events, config=config)
    
    print(f"\n{'='*70}")
    print("FINAL RESULTS")
    print(f"{'='*70}")
    print(f"Discovered library: {final_library}")
    for name, op in final_library.operators.items():
        print(f"  {op} — {op.description}")
    
    # Compare vs Schank
    print(f"\n{'='*70}")
    print("COMPARISON VS SCHANK'S PRIMITIVES")
    print(f"{'='*70}")
    
    eval_result = evaluate_vs_schank(final_library, events)
    
    print(f"\nDiscovered ({eval_result['discovered']['library_size']} ops):")
    print(f"  Operators: {eval_result['discovered']['operators']}")
    print(f"  Events explained: {eval_result['discovered']['events_explained']}/{eval_result['events_total']}")
    print(f"  MDL: {eval_result['discovered']['mdl']:.1f}")
    
    print(f"\nSchank ({eval_result['schank']['library_size']} ops):")
    print(f"  Operators: {eval_result['schank']['operators']}")
    print(f"  Events explained: {eval_result['schank']['events_explained']}/{eval_result['events_total']}")
    print(f"  MDL: {eval_result['schank']['mdl']:.1f}")
    
    # Save results
    results_path = "../results/run_001.json"
    with open(results_path, "w") as f:
        json.dump({
            "config": {
                "max_iterations": config.max_iterations,
                "max_search_depth": config.max_search_depth,
                "beam_width": config.beam_width,
            },
            "iterations": [
                {
                    "iteration": log.iteration,
                    "library_size": log.library_size,
                    "library_ops": log.library_ops,
                    "events_explained": log.events_explained,
                    "events_total": log.events_total,
                    "avg_program_length": log.avg_program_length,
                    "mdl_score": log.mdl_score,
                    "new_operators": log.new_operators,
                    "elapsed_seconds": log.elapsed_seconds,
                }
                for log in logs
            ],
            "evaluation": eval_result,
        }, f, indent=2)
    print(f"\nResults saved to {results_path}")
