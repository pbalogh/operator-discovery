"""
Data pipeline for operator discovery.

Three data sources:
1. Synthetic events (large, clean, programmatic state changes)
2. GLUCOSE (real causal knowledge, needs conversion)
3. Hand-curated events (small, carefully designed test cases)

The synthetic generator creates events from KNOWN operator types,
so we can measure whether the wake-sleep loop rediscovers them.
"""

from __future__ import annotations
import random
import json
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from pathlib import Path

from world_state import WorldState, StateDiff, Triple, Event


# ---- Synthetic Event Generator ----

# Entity pools
PEOPLE = ["John", "Mary", "Alice", "Bob", "Carol", "Dave", "Eve", "Frank",
          "Grace", "Hank", "Iris", "Jake", "Kate", "Leo", "Mia", "Nick",
          "Olive", "Pat", "Quinn", "Rose", "Sam", "Tina", "Uma", "Vic"]

OBJECTS = ["book", "car", "phone", "laptop", "key", "wallet", "ball",
           "guitar", "painting", "ring", "letter", "tool", "camera",
           "watch", "bag", "hat", "map", "coin", "box", "toy"]

LOCATIONS = ["home", "office", "store", "park", "school", "library",
             "hospital", "restaurant", "airport", "station", "gym",
             "church", "museum", "beach", "forest", "mountain"]

INFORMATION = ["secret", "news", "plan", "truth", "answer", "story",
               "joke", "warning", "recipe", "password", "address",
               "schedule", "theory", "idea", "rumor", "fact"]

EMOTIONS = ["happy", "sad", "angry", "scared", "excited", "calm",
            "frustrated", "grateful", "jealous", "proud", "anxious",
            "relieved", "confused", "hopeful", "lonely", "content"]

FOODS = ["apple", "bread", "soup", "cake", "pizza", "salad",
         "coffee", "water", "juice", "sandwich", "rice", "pasta"]


# ---- Event Templates (ground truth operators) ----

class EventTemplate:
    """Template for generating events of a specific type."""
    
    def __init__(self, name: str, category: str):
        self.name = name
        self.category = category  # e.g., "transfer", "movement", "mental"
    
    def generate(self, rng: random.Random) -> Event:
        raise NotImplementedError


class TransferEvent(EventTemplate):
    """Possession transfer: X gives Y object Z. (Ground truth: ATRANS)"""
    
    VERBS = ["gave", "handed", "passed", "donated", "lent", "sold",
             "offered", "returned", "delivered", "tossed", "sent",
             "awarded", "granted", "presented"]
    
    def __init__(self):
        super().__init__("transfer", "transfer")
    
    def generate(self, rng: random.Random) -> Event:
        giver, receiver = rng.sample(PEOPLE, 2)
        obj = rng.choice(OBJECTS)
        verb = rng.choice(self.VERBS)
        
        text = f"{giver} {verb} {receiver} the {obj}"
        before = WorldState.from_triples([
            (giver, "has", obj),
        ])
        after = WorldState.from_triples([
            (receiver, "has", obj),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"giver": giver, "receiver": receiver, "object": obj})


class TheftEvent(EventTemplate):
    """Involuntary transfer: X steals Z from Y. (Ground truth: ATRANS variant)"""
    
    VERBS = ["stole", "took", "snatched", "grabbed", "seized",
             "confiscated", "pilfered", "nabbed"]
    
    def __init__(self):
        super().__init__("theft", "transfer")
    
    def generate(self, rng: random.Random) -> Event:
        thief, victim = rng.sample(PEOPLE, 2)
        obj = rng.choice(OBJECTS)
        verb = rng.choice(self.VERBS)
        
        text = f"{thief} {verb} the {obj} from {victim}"
        before = WorldState.from_triples([
            (victim, "has", obj),
        ])
        after = WorldState.from_triples([
            (thief, "has", obj),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"giver": victim, "receiver": thief, "object": obj})


class MovementEvent(EventTemplate):
    """Physical movement: X goes to location Y. (Ground truth: PTRANS)"""
    
    VERBS = ["walked to", "went to", "ran to", "drove to", "flew to",
             "biked to", "hurried to", "traveled to", "returned to",
             "headed to", "moved to", "rushed to"]
    
    def __init__(self):
        super().__init__("movement", "movement")
    
    def generate(self, rng: random.Random) -> Event:
        mover = rng.choice(PEOPLE)
        origin, dest = rng.sample(LOCATIONS, 2)
        verb = rng.choice(self.VERBS)
        
        text = f"{mover} {verb} the {dest}"
        before = WorldState.from_triples([
            (mover, "location", origin),
        ])
        after = WorldState.from_triples([
            (mover, "location", dest),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"mover": mover, "origin": origin, "destination": dest})


class ObjectMovementEvent(EventTemplate):
    """Move an object to a location. (Ground truth: PTRANS for objects)"""
    
    VERBS = ["put", "placed", "moved", "set", "threw", "dropped", "stored"]
    
    def __init__(self):
        super().__init__("object_movement", "movement")
    
    def generate(self, rng: random.Random) -> Event:
        agent = rng.choice(PEOPLE)
        obj = rng.choice(OBJECTS)
        origin, dest = rng.sample(LOCATIONS, 2)
        verb = rng.choice(self.VERBS)
        
        text = f"{agent} {verb} the {obj} in the {dest}"
        before = WorldState.from_triples([
            (obj, "location", origin),
        ])
        after = WorldState.from_triples([
            (obj, "location", dest),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"agent": agent, "object": obj, "destination": dest})


class InformEvent(EventTemplate):
    """Information transfer: X tells Y about Z. (Ground truth: MTRANS)"""
    
    VERBS = ["told", "informed", "taught", "explained to", "revealed to",
             "mentioned to", "described to", "reported to", "showed",
             "demonstrated to", "whispered to", "announced to"]
    
    def __init__(self):
        super().__init__("inform", "mental_transfer")
    
    def generate(self, rng: random.Random) -> Event:
        sender, receiver = rng.sample(PEOPLE, 2)
        content = rng.choice(INFORMATION)
        verb = rng.choice(self.VERBS)
        
        text = f"{sender} {verb} {receiver} the {content}"
        before = WorldState.from_triples([
            (sender, "knows", content),
        ])
        after = WorldState.from_triples([
            (sender, "knows", content),
            (receiver, "knows", content),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"sender": sender, "receiver": receiver, "content": content})


class LearnEvent(EventTemplate):
    """Self-directed learning: X learns/discovers Z. (Ground truth: MBUILD)"""
    
    VERBS = ["learned", "discovered", "figured out", "realized",
             "understood", "grasped", "memorized", "noticed"]
    
    def __init__(self):
        super().__init__("learn", "mental_build")
    
    def generate(self, rng: random.Random) -> Event:
        learner = rng.choice(PEOPLE)
        content = rng.choice(INFORMATION)
        verb = rng.choice(self.VERBS)
        
        text = f"{learner} {verb} the {content}"
        before = WorldState.from_triples([])
        after = WorldState.from_triples([
            (learner, "knows", content),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"learner": learner, "content": content})


class EmotionChangeEvent(EventTemplate):
    """Emotional state change: X becomes emotion. (Ground truth: state change)"""
    
    VERBS = ["became", "felt", "grew", "turned"]
    
    def __init__(self):
        super().__init__("emotion_change", "state_change")
    
    def generate(self, rng: random.Random) -> Event:
        person = rng.choice(PEOPLE)
        old_emotion, new_emotion = rng.sample(EMOTIONS, 2)
        verb = rng.choice(self.VERBS)
        
        text = f"{person} {verb} {new_emotion}"
        before = WorldState.from_triples([
            (person, "feels", old_emotion),
        ])
        after = WorldState.from_triples([
            (person, "feels", new_emotion),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"person": person, "old_emotion": old_emotion, "new_emotion": new_emotion})


class IngestEvent(EventTemplate):
    """Ingestion: X eats/drinks Y. (Ground truth: INGEST)"""
    
    VERBS = ["ate", "drank", "consumed", "devoured", "sipped", "tasted"]
    
    def __init__(self):
        super().__init__("ingest", "ingest")
    
    def generate(self, rng: random.Random) -> Event:
        agent = rng.choice(PEOPLE)
        food = rng.choice(FOODS)
        verb = rng.choice(self.VERBS)
        
        text = f"{agent} {verb} the {food}"
        before = WorldState.from_triples([
            (agent, "has", food),
        ])
        after = WorldState.from_triples([
            (agent, "consumed", food),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"agent": agent, "substance": food})


class CreateEvent(EventTemplate):
    """Creation: X creates/builds Y. (Ground truth: new entity)"""
    
    VERBS = ["built", "created", "made", "constructed", "assembled",
             "crafted", "designed", "produced", "wrote", "painted"]
    
    def __init__(self):
        super().__init__("create", "create")
    
    def generate(self, rng: random.Random) -> Event:
        creator = rng.choice(PEOPLE)
        obj = rng.choice(OBJECTS)
        verb = rng.choice(self.VERBS)
        
        text = f"{creator} {verb} a {obj}"
        before = WorldState.from_triples([])
        after = WorldState.from_triples([
            (creator, "has", obj),
            (obj, "status", "exists"),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"creator": creator, "object": obj})


class DestroyEvent(EventTemplate):
    """Destruction: X destroys Y. (Ground truth: entity removal)"""
    
    VERBS = ["destroyed", "broke", "smashed", "burned", "deleted",
             "shredded", "demolished", "crushed", "ruined"]
    
    def __init__(self):
        super().__init__("destroy", "destroy")
    
    def generate(self, rng: random.Random) -> Event:
        destroyer = rng.choice(PEOPLE)
        obj = rng.choice(OBJECTS)
        verb = rng.choice(self.VERBS)
        
        text = f"{destroyer} {verb} the {obj}"
        before = WorldState.from_triples([
            (destroyer, "has", obj),
            (obj, "status", "exists"),
        ])
        after = WorldState.from_triples([
            (obj, "status", "destroyed"),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"agent": destroyer, "object": obj})


# ---- Compound Events (compositions of basic operators) ----

class MailEvent(EventTemplate):
    """Mailing: transfer + movement. (Ground truth: ATRANS ∘ PTRANS)"""
    
    VERBS = ["mailed", "shipped", "couriered", "dispatched", "forwarded"]
    
    def __init__(self):
        super().__init__("mail", "compound_transfer_movement")
    
    def generate(self, rng: random.Random) -> Event:
        sender, receiver = rng.sample(PEOPLE, 2)
        obj = rng.choice(OBJECTS)
        origin, dest = rng.sample(LOCATIONS, 2)
        verb = rng.choice(self.VERBS)
        
        text = f"{sender} {verb} the {obj} to {receiver}"
        before = WorldState.from_triples([
            (sender, "has", obj),
            (obj, "location", origin),
        ])
        after = WorldState.from_triples([
            (receiver, "has", obj),
            (obj, "location", dest),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"giver": sender, "receiver": receiver, 
                                "object": obj, "origin": origin, "destination": dest})


class TradeEvent(EventTemplate):
    """Trading: two transfers. (Ground truth: ATRANS ∘ ATRANS)"""
    
    VERBS = ["traded", "exchanged", "swapped", "bartered"]
    
    def __init__(self):
        super().__init__("trade", "compound_transfer_transfer")
    
    def generate(self, rng: random.Random) -> Event:
        person1, person2 = rng.sample(PEOPLE, 2)
        obj1, obj2 = rng.sample(OBJECTS, 2)
        verb = rng.choice(self.VERBS)
        
        text = f"{person1} {verb} the {obj1} for {person2}'s {obj2}"
        before = WorldState.from_triples([
            (person1, "has", obj1),
            (person2, "has", obj2),
        ])
        after = WorldState.from_triples([
            (person1, "has", obj2),
            (person2, "has", obj1),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"person1": person1, "person2": person2,
                                "object1": obj1, "object2": obj2})


class FetchEvent(EventTemplate):
    """Fetching: movement + transfer to self. (Ground truth: PTRANS ∘ ATRANS)"""
    
    VERBS = ["fetched", "retrieved", "picked up", "collected", "gathered"]
    
    def __init__(self):
        super().__init__("fetch", "compound_movement_transfer")
    
    def generate(self, rng: random.Random) -> Event:
        agent = rng.choice(PEOPLE)
        obj = rng.choice(OBJECTS)
        location = rng.choice(LOCATIONS)
        verb = rng.choice(self.VERBS)
        
        text = f"{agent} {verb} the {obj} from the {location}"
        before = WorldState.from_triples([
            (obj, "location", location),
        ])
        after = WorldState.from_triples([
            (agent, "has", obj),
            (obj, "location", "with_" + agent),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"agent": agent, "object": obj, "location": location})


class TeachEvent(EventTemplate):
    """Teaching with movement: go somewhere + transfer info. (Ground truth: PTRANS ∘ MTRANS)"""
    
    VERBS = ["went and taught", "traveled to teach", "visited to explain"]
    
    def __init__(self):
        super().__init__("teach_visit", "compound_movement_inform")
    
    def generate(self, rng: random.Random) -> Event:
        teacher, student = rng.sample(PEOPLE, 2)
        content = rng.choice(INFORMATION)
        origin, dest = rng.sample(LOCATIONS, 2)
        
        text = f"{teacher} went to the {dest} to teach {student} the {content}"
        before = WorldState.from_triples([
            (teacher, "location", origin),
            (teacher, "knows", content),
        ])
        after = WorldState.from_triples([
            (teacher, "location", dest),
            (teacher, "knows", content),
            (student, "knows", content),
        ])
        return Event(text=text, before=before, after=after,
                    participants={"teacher": teacher, "student": student,
                                "content": content, "destination": dest})


# ---- Dataset Generator ----

ALL_TEMPLATES = [
    # Basic (weight, template)
    (15, TransferEvent()),
    (8, TheftEvent()),
    (15, MovementEvent()),
    (8, ObjectMovementEvent()),
    (12, InformEvent()),
    (8, LearnEvent()),
    (8, EmotionChangeEvent()),
    (6, IngestEvent()),
    (5, CreateEvent()),
    (5, DestroyEvent()),
    # Compound
    (5, MailEvent()),
    (5, TradeEvent()),
    (5, FetchEvent()),
    (3, TeachEvent()),
]


def generate_dataset(n_events: int, seed: int = 42) -> Tuple[List[Event], Dict]:
    """
    Generate a synthetic dataset of events.
    
    Returns:
        (events, metadata) where metadata includes ground truth categories
    """
    rng = random.Random(seed)
    
    # Build weighted template list
    weighted = []
    for weight, template in ALL_TEMPLATES:
        weighted.extend([template] * weight)
    
    events = []
    categories = defaultdict(int)
    
    for _ in range(n_events):
        template = rng.choice(weighted)
        event = template.generate(rng)
        events.append(event)
        categories[template.name] += 1
    
    metadata = {
        "n_events": n_events,
        "seed": seed,
        "categories": dict(categories),
        "n_categories": len(categories),
    }
    
    return events, metadata


def save_dataset(events: List[Event], metadata: Dict, path: str):
    """Save dataset to JSON."""
    data = {
        "metadata": metadata,
        "events": [
            {
                "text": e.text,
                "before": list(e.before.triples),
                "after": list(e.after.triples),
                "participants": e.participants,
            }
            for e in events
        ]
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved {len(events)} events to {path}")


def load_dataset_file(path: str) -> List[Event]:
    """Load dataset from JSON."""
    with open(path) as f:
        data = json.load(f)
    
    events = []
    for item in data["events"]:
        events.append(Event(
            text=item["text"],
            before=WorldState.from_triples([tuple(t) for t in item["before"]]),
            after=WorldState.from_triples([tuple(t) for t in item["after"]]),
            participants=item.get("participants", {}),
        ))
    return events


# ---- GLUCOSE Converter ----

def convert_glucose_event(example: dict) -> Optional[Event]:
    """
    Convert a GLUCOSE example to our Event format.
    
    Uses dimensions 2 (before state) and 5 (after state) when available.
    Falls back to dimensions 1 (cause) and 4 (effect) for causal structure.
    """
    text = example.get("selected_sentence", "")
    if not text:
        return None
    
    # Try to extract before/after from structured annotations
    # GLUCOSE structured format: {entity}_[role] {verb}_[verb] {object}_[object] >Relation> ...
    before_struct = example.get("2_specificStructured", "")
    after_struct = example.get("5_specificStructured", "")
    
    # Also try cause/effect
    cause_struct = example.get("1_specificStructured", "")
    effect_struct = example.get("4_specificStructured", "")
    
    # For now, use a simple heuristic: extract subject-verb-object triples
    before_triples = _parse_glucose_structured(before_struct) if before_struct else []
    after_triples = _parse_glucose_structured(after_struct) if after_struct else []
    
    if not before_triples and not after_triples:
        # Try cause/effect
        before_triples = _parse_glucose_structured(cause_struct) if cause_struct else []
        after_triples = _parse_glucose_structured(effect_struct) if effect_struct else []
    
    if not before_triples and not after_triples:
        return None
    
    return Event(
        text=text,
        before=WorldState.from_triples(before_triples),
        after=WorldState.from_triples(after_triples),
    )


def _parse_glucose_structured(structured: str) -> List[Triple]:
    """
    Parse GLUCOSE structured format into triples.
    Format: {entity}_[subject] {verb}_[verb] {object}_[object] >Relation> ...
    """
    if not structured or structured == "escaped":
        return []
    
    triples = []
    
    # Split on >Relation> markers
    parts = structured.split(">")
    
    for part in parts:
        part = part.strip()
        if not part or part in ["Causes/Enables", "Enables", "Causes", "Motivates"]:
            continue
        
        # Extract {text}_[role] pairs
        import re
        matches = re.findall(r'\{([^}]+)\}_\[([^\]]+)\]', part)
        
        if len(matches) >= 2:
            subject = None
            verb = None
            objects = []
            
            for text, role in matches:
                if role == "subject":
                    subject = text.strip()
                elif role == "verb":
                    verb = text.strip()
                elif role.startswith("object"):
                    objects.append(text.strip())
                elif role.startswith("preposition"):
                    pass  # skip for now
            
            if subject and verb and objects:
                for obj in objects:
                    triples.append((subject, verb, obj))
            elif subject and verb:
                triples.append((subject, verb, "TRUE"))
    
    return triples


# ---- Main ----

if __name__ == "__main__":
    print("=" * 70)
    print("SYNTHETIC DATASET GENERATION")
    print("=" * 70)
    
    # Generate datasets of different sizes
    for size, name in [(100, "small"), (500, "medium"), (2000, "large")]:
        events, meta = generate_dataset(size, seed=42)
        path = f"../data/synthetic_{name}.json"
        save_dataset(events, meta, path)
        print(f"\n{name.upper()} dataset ({size} events):")
        for cat, count in sorted(meta["categories"].items(), key=lambda x: -x[1]):
            print(f"  {cat}: {count}")
    
    # Test GLUCOSE conversion
    print(f"\n{'='*70}")
    print("GLUCOSE CONVERSION TEST")
    print(f"{'='*70}")
    
    try:
        from datasets import load_dataset as hf_load
        ds = hf_load("glucose", split="train")
        
        converted = 0
        failed = 0
        for i in range(100):
            event = convert_glucose_event(ds[i])
            if event:
                converted += 1
                if converted <= 3:
                    print(f"\n  Event: {event.text}")
                    print(f"  Before: {event.before}")
                    print(f"  After: {event.after}")
            else:
                failed += 1
        
        print(f"\n  Converted: {converted}/100, Failed: {failed}/100")
    except Exception as e:
        print(f"  GLUCOSE not available: {e}")
        print("  (Will use synthetic data for now)")
