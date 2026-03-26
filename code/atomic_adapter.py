"""
ATOMIC Dataset Adapter for Operator Discovery.

Converts ATOMIC's if-then commonsense tuples into Event objects
that our wake-sleep system can process.

ATOMIC relations (9 types):
  - oEffect: effect on others          → state change
  - oReact: others' emotional reaction  → emotional state change
  - oWant: what others want after       → goal/desire state
  - xAttr: attribute of person X        → property
  - xEffect: effect on X               → state change
  - xIntent: X's intent                → goal state
  - xNeed: what X needs before          → precondition
  - xReact: X's emotional reaction      → emotional state change
  - xWant: what X wants after           → goal/desire state

Each (event, relation, target) triple maps to a state change:
  Before state: depends on relation type
  After state: the target text
  
This gives us REAL events from crowd-sourced commonsense,
not synthetic data generated from a Schank-like model.
"""

from __future__ import annotations
import json
import re
import hashlib
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from world_state import WorldState, StateDiff, Triple, Event


# ---- ATOMIC Relation → State Change Mapping ----

RELATION_MAP = {
    # Effects → state changes (the core of what we care about)
    "xEffect": {
        "change_type": "effect",
        "target": "self",
        "relation": "state",
    },
    "oEffect": {
        "change_type": "effect", 
        "target": "other",
        "relation": "state",
    },
    # Emotional reactions → emotional state changes
    "xReact": {
        "change_type": "emotion",
        "target": "self",
        "relation": "feels",
    },
    "oReact": {
        "change_type": "emotion",
        "target": "other",
        "relation": "feels",
    },
    # Wants → goal state changes
    "xWant": {
        "change_type": "goal",
        "target": "self",
        "relation": "wants",
    },
    "oWant": {
        "change_type": "goal",
        "target": "other",
        "relation": "wants",
    },
    # Intent → mental state
    "xIntent": {
        "change_type": "intent",
        "target": "self",
        "relation": "intends",
    },
    # Need → precondition (before state)
    "xNeed": {
        "change_type": "precondition",
        "target": "self",
        "relation": "needs",
    },
    # Attribute → property
    "xAttr": {
        "change_type": "attribute",
        "target": "self",
        "relation": "is",
    },
}

# Categories of state changes (for analysis)
EFFECT_RELATIONS = {"xEffect", "oEffect"}
EMOTION_RELATIONS = {"xReact", "oReact"}
GOAL_RELATIONS = {"xWant", "oWant"}
MENTAL_RELATIONS = {"xIntent", "xNeed", "xAttr"}


def clean_text(text: str) -> str:
    """Clean ATOMIC text: remove 'PersonX/Y', normalize whitespace."""
    text = text.strip()
    if text.lower() in ("none", "none.", "", "n/a"):
        return ""
    # Normalize PersonX/Y to simpler names
    text = text.replace("PersonX", "X").replace("PersonY", "Y")
    text = text.replace("Person X", "X").replace("Person Y", "Y")
    # Remove leading "to " for effects
    if text.startswith("to "):
        text = text[3:]
    return text.strip()


def extract_entities(event_text: str) -> Tuple[str, Optional[str]]:
    """Extract agent and patient from event text."""
    agent = "X"
    patient = None
    if "PersonY" in event_text or " Y " in event_text or event_text.endswith(" Y"):
        patient = "Y"
    return agent, patient


def parse_effect_text(text: str) -> Dict[str, str]:
    """
    Parse an effect/reaction text into structured components.
    
    Returns dict with 'action', 'object', 'property', 'location' etc.
    """
    text = clean_text(text)
    if not text:
        return {}
    
    result = {"raw": text}
    
    # Common patterns:
    # "gets a promotion" → possession gain
    # "loses their job" → possession loss  
    # "feels happy" → emotional state
    # "goes to the store" → location change
    # "learns something new" → knowledge gain
    # "becomes angry" → state change
    
    text_lower = text.lower()
    
    # Location changes
    loc_patterns = [
        r"goes? to (.+)", r"travels? to (.+)", r"moves? to (.+)",
        r"walks? to (.+)", r"drives? to (.+)", r"arrives? at (.+)",
        r"leaves? (.+)", r"returns? to (.+)", r"visits? (.+)"
    ]
    for pat in loc_patterns:
        m = re.search(pat, text_lower)
        if m:
            result["type"] = "location_change"
            result["location"] = m.group(1)
            return result
    
    # Possession changes
    poss_patterns = [
        (r"gets? (.+)", "gain"), (r"receives? (.+)", "gain"),
        (r"buys? (.+)", "gain"), (r"obtains? (.+)", "gain"),
        (r"acquires? (.+)", "gain"), (r"earns? (.+)", "gain"),
        (r"loses? (.+)", "loss"), (r"gives? away (.+)", "loss"),
        (r"sells? (.+)", "loss"),
    ]
    for pat, direction in poss_patterns:
        m = re.search(pat, text_lower)
        if m:
            result["type"] = "possession_change"
            result["direction"] = direction
            result["object"] = m.group(1)
            return result
    
    # Knowledge/information changes
    know_patterns = [
        r"learns? (.+)", r"discovers? (.+)", r"finds? out (.+)",
        r"realizes? (.+)", r"understands? (.+)", r"knows? (.+)",
        r"tells? .+ about (.+)", r"teaches? .+ (.+)",
    ]
    for pat in know_patterns:
        m = re.search(pat, text_lower)
        if m:
            result["type"] = "knowledge_change"
            result["content"] = m.group(1)
            return result
    
    # Emotional states
    emotion_words = {
        "happy", "sad", "angry", "frustrated", "excited", "nervous",
        "grateful", "anxious", "relieved", "proud", "ashamed",
        "scared", "worried", "content", "satisfied", "upset",
        "annoyed", "delighted", "embarrassed", "confused",
        "hopeful", "disappointed", "jealous", "guilty",
    }
    for word in emotion_words:
        if word in text_lower:
            result["type"] = "emotion"
            result["emotion"] = word
            return result
    
    # State changes (becomes/is)
    state_patterns = [
        r"becomes? (.+)", r"turns? (.+)", r"gets? (.+)",
        r"is (.+)", r"are (.+)",
    ]
    for pat in state_patterns:
        m = re.search(pat, text_lower)
        if m:
            result["type"] = "state_change"
            result["new_state"] = m.group(1)
            return result
    
    # Default: treat as generic effect
    result["type"] = "generic"
    return result


def atomic_tuple_to_event(
    event_text: str,
    relation: str,
    target_text: str,
    event_id: str = None,
) -> Optional[Event]:
    """
    Convert one ATOMIC (event, relation, target) tuple to an Event.
    
    Returns None if the tuple can't be meaningfully converted.
    """
    target_clean = clean_text(target_text)
    if not target_clean:
        return None
    
    rel_info = RELATION_MAP.get(relation)
    if not rel_info:
        return None
    
    agent, patient = extract_entities(event_text)
    who = agent if rel_info["target"] == "self" else (patient or "other")
    
    # Parse the target text into structured state changes
    parsed = parse_effect_text(target_clean)
    if not parsed:
        return None
    
    # Override classification based on ATOMIC relation type
    # xReact/oReact are ALWAYS emotional reactions
    if relation in ("xReact", "oReact"):
        parsed["type"] = "emotion"
        parsed["emotion"] = target_clean.lower().split()[0] if target_clean else "unknown"
    # xAttr is ALWAYS an attribute
    elif relation == "xAttr":
        parsed["type"] = "attribute"
        parsed["attribute"] = target_clean
    
    # Build before/after states
    before_triples = set()
    after_triples = set()
    
    change_type = parsed.get("type", "generic")
    
    if change_type == "attribute":
        after_triples.add((who, "is", target_clean))
        before_triples.add((who, "is", "unknown"))
    elif change_type == "location_change":
        loc = parsed["location"]
        before_triples.add((who, "location", "somewhere"))
        after_triples.add((who, "location", loc))
        
    elif change_type == "possession_change":
        obj = parsed["object"]
        if parsed["direction"] == "gain":
            after_triples.add((who, "has", obj))
        else:
            before_triples.add((who, "has", obj))
            
    elif change_type == "knowledge_change":
        content = parsed["content"]
        after_triples.add((who, "knows", content))
        
    elif change_type == "emotion":
        emotion = parsed["emotion"]
        before_triples.add((who, "feels", "neutral"))
        after_triples.add((who, "feels", emotion))
        
    elif change_type == "state_change":
        new_state = parsed["new_state"]
        before_triples.add((who, "status", "normal"))
        after_triples.add((who, "status", new_state))
        
    else:
        # Generic: create a generic state change
        before_triples.add((who, rel_info["relation"], "none"))
        after_triples.add((who, rel_info["relation"], target_clean))
    
    # Compute diff
    added = after_triples - before_triples
    removed = before_triples - after_triples
    
    if not added and not removed:
        return None
    
    diff = StateDiff(added=frozenset(added), removed=frozenset(removed))
    
    if event_id is None:
        event_id = hashlib.md5(f"{event_text}:{relation}:{target_text}".encode()).hexdigest()[:8]
    
    return Event(
        text=f"{event_text} → {relation}: {target_clean}",
        before=WorldState(triples=frozenset(before_triples)),
        after=WorldState(triples=frozenset(after_triples)),
    )


def load_atomic_events(
    max_events: int = 5000,
    relations: Optional[set] = None,
    min_targets_per_event: int = 1,
    seed: int = 42,
) -> List[Event]:
    """
    Load ATOMIC dataset and convert to Events.
    
    Args:
        max_events: Maximum number of events to return
        relations: Set of relation types to include (None = all)
        min_targets_per_event: Minimum number of valid targets per event
        seed: Random seed for sampling
    """
    import random
    random.seed(seed)
    
    # Load from local CSV first, fall back to HuggingFace
    csv_path = Path("../data/v4_atomic_trn.csv")
    cache_path = Path("../data/atomic_cache.json")
    
    if csv_path.exists():
        import csv
        import ast
        print(f"Loading ATOMIC from {csv_path}...")
        ds = []
        with open(csv_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                item = {"event": row["event"]}
                for rel in RELATION_MAP:
                    raw = row.get(rel, "[]")
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, list):
                            item[rel] = [t for t in parsed if t and t.lower() != "none"]
                        else:
                            item[rel] = [str(parsed)] if parsed else []
                    except:
                        item[rel] = []
                ds.append(item)
        print(f"  Loaded {len(ds)} entries from CSV")
    elif cache_path.exists():
        print("Loading from cache...")
        with open(cache_path) as f:
            ds = json.load(f)
    else:
        try:
            from datasets import load_dataset
            print("Loading ATOMIC from HuggingFace...")
            ds = load_dataset("allenai/atomic", split="train")
            ds = list(ds)
        except Exception as e:
            raise RuntimeError(f"ATOMIC not available: {e}")
    
    if relations is None:
        relations = set(RELATION_MAP.keys())
    
    events = []
    skipped = 0
    type_counts = {}
    
    # Process each ATOMIC entry
    items = list(ds)
    random.shuffle(items)
    
    for item in items:
        if len(events) >= max_events:
            break
        
        event_text = item.get("event", item.get("head", ""))
        if not event_text:
            continue
        
        for rel in relations:
            targets = item.get(rel, [])
            if isinstance(targets, str):
                targets = [targets]
            
            for target in targets:
                if len(events) >= max_events:
                    break
                    
                event = atomic_tuple_to_event(event_text, rel, target)
                if event:
                    events.append(event)
                    # Track change types
                    parsed = parse_effect_text(clean_text(target))
                    ct = parsed.get("type", "generic")
                    type_counts[ct] = type_counts.get(ct, 0) + 1
                else:
                    skipped += 1
    
    print(f"\nLoaded {len(events)} events from ATOMIC ({skipped} skipped)")
    print(f"Change type distribution:")
    for ct, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {ct}: {count} ({count/len(events)*100:.1f}%)")
    
    return events


def load_glucose_events(
    max_events: int = 5000,
    seed: int = 42,
) -> List[Event]:
    """
    Load GLUCOSE dataset and convert to Events.
    
    GLUCOSE has 10 causal dimensions per sentence in a story.
    We focus on dimensions 1-4 (causes/enables) and 7-10 (effects/results).
    """
    import random
    random.seed(seed)
    
    try:
        from datasets import load_dataset
        print("Loading GLUCOSE from HuggingFace...")
        ds = load_dataset("glucose", split="train", trust_remote_code=True)
    except Exception as e:
        print(f"Failed to load GLUCOSE: {e}")
        return []
    
    events = []
    items = list(ds)
    random.shuffle(items)
    
    for item in items:
        if len(events) >= max_events:
            break
        
        # GLUCOSE has 10 dimensions of causal explanation
        # Dimensions 1-5: causes/enables
        # Dimensions 6-10: effects/results
        sentence = item.get("selected_sentence", "")
        
        for dim_key in ["1_specificNL", "2_specificNL", "7_specificNL", "8_specificNL"]:
            explanation = item.get(dim_key, "")
            if not explanation or explanation.lower() in ("none", "n/a", ""):
                continue
            
            # Parse as cause→effect
            parts = explanation.split(">Causes/Enables>") if ">Causes/Enables>" in explanation else None
            if not parts:
                parts = explanation.split(">Results/Enables>") if ">Results/Enables>" in explanation else None
            
            if parts and len(parts) == 2:
                cause, effect = parts[0].strip(), parts[1].strip()
                
                # Create event from the cause→effect
                parsed = parse_effect_text(effect)
                if parsed.get("type") and parsed["type"] != "generic":
                    event = atomic_tuple_to_event(cause, "xEffect", effect)
                    if event:
                        events.append(event)
                        if len(events) >= max_events:
                            break
    
    print(f"\nLoaded {len(events)} events from GLUCOSE")
    return events


# ---- Analysis ----

def analyze_atomic_events(events: List[Event]) -> Dict:
    """Analyze the distribution of event types in ATOMIC data."""
    from collections import Counter
    
    # Count change types from diffs
    n_adds = Counter()
    n_removes = Counter()
    relations_used = Counter()
    
    for e in events:
        for s, r, o in e.diff.added:
            n_adds[r] += 1
            relations_used[r] += 1
        for s, r, o in e.diff.removed:
            n_removes[r] += 1
            relations_used[r] += 1
    
    return {
        "n_events": len(events),
        "relations": dict(relations_used.most_common()),
        "adds": dict(n_adds.most_common()),
        "removes": dict(n_removes.most_common()),
        "avg_changes_per_event": sum(
            len(e.diff.added) + len(e.diff.removed) for e in events
        ) / max(len(events), 1),
    }


# ---- Test ----

def test_atomic_adapter():
    """Test loading and converting ATOMIC events."""
    print("=" * 70)
    print("ATOMIC ADAPTER TEST")
    print("=" * 70)
    
    # Load a small sample
    events = load_atomic_events(max_events=2000)
    
    print(f"\nSample events:")
    for e in events[:10]:
        print(f"  {e.text[:80]}")
        for s, r, o in e.diff.added:
            print(f"    + ({s}, {r}, {o})")
        for s, r, o in e.diff.removed:
            print(f"    - ({s}, {r}, {o})")
    
    # Analyze
    analysis = analyze_atomic_events(events)
    print(f"\nAnalysis:")
    print(f"  Events: {analysis['n_events']}")
    print(f"  Avg changes/event: {analysis['avg_changes_per_event']:.1f}")
    print(f"  Relations: {analysis['relations']}")
    
    # Save cache for fast reuse
    cache_path = Path("../data/atomic_events_cache.json")
    Path("../data").mkdir(exist_ok=True)
    
    events_json = []
    for e in events:
        events_json.append({
            "description": e.text,
            "added": [(s, r, o) for s, r, o in e.diff.added],
            "removed": [(s, r, o) for s, r, o in e.diff.removed],
        })
    
    with open(cache_path, "w") as f:
        json.dump(events_json, f)
    print(f"\nCached {len(events)} events to {cache_path}")
    
    return events


if __name__ == "__main__":
    test_atomic_adapter()
