"""
Operator DSL for event decomposition.

Operators are typed state transformations with named arguments.
They form the "programming language" whose primitives we want to discover.

Key design: operators are TEMPLATES with typed slots.
An instantiated operator binds entities to slots and produces a StateDiff.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Callable
from world_state import WorldState, StateDiff, Triple, Event
import itertools


# ---- Operator Types ----

@dataclass(frozen=True)
class SlotType:
    """Type of an operator slot."""
    name: str  # e.g., "entity", "location", "information"
    
ENTITY = SlotType("entity")
LOCATION = SlotType("location") 
INFORMATION = SlotType("information")
PROPERTY = SlotType("property")
VALUE = SlotType("value")


@dataclass(frozen=True)
class Slot:
    """A named, typed parameter of an operator."""
    name: str
    slot_type: SlotType


@dataclass(frozen=True)
class OperatorTemplate:
    """
    An operator template: a reusable state transformation pattern.
    
    An operator specifies:
    - Named typed slots (parameters)
    - Triples to remove (patterns with slot references)
    - Triples to add (patterns with slot references)
    
    Slot references in triple patterns use $slot_name syntax.
    """
    name: str
    slots: Tuple[Slot, ...]
    remove_patterns: Tuple[Tuple[str, str, str], ...]  # patterns with $vars
    add_patterns: Tuple[Tuple[str, str, str], ...]      # patterns with $vars
    description: str = ""
    
    @property
    def arity(self) -> int:
        return len(self.slots)
    
    @property
    def slot_names(self) -> List[str]:
        return [s.name for s in self.slots]
    
    def instantiate(self, bindings: Dict[str, str]) -> 'OperatorInstance':
        """Bind slot variables to concrete entities."""
        # Verify all slots are bound
        for slot in self.slots:
            if slot.name not in bindings:
                raise ValueError(f"Slot '{slot.name}' not bound in {bindings}")
        return OperatorInstance(template=self, bindings=bindings)
    
    def description_length(self) -> float:
        """Cost of having this operator in the library (in bits)."""
        # Cost = number of patterns (a rough proxy for complexity)
        return len(self.remove_patterns) + len(self.add_patterns) + len(self.slots)
    
    def __repr__(self):
        slots_str = ", ".join(f"{s.name}:{s.slot_type.name}" for s in self.slots)
        return f"Op({self.name}({slots_str}))"


@dataclass(frozen=True)
class OperatorInstance:
    """An operator with concrete entity bindings."""
    template: OperatorTemplate
    bindings: Dict[str, str]  # slot_name → entity
    
    def _resolve(self, pattern: Tuple[str, str, str]) -> Triple:
        """Replace $variables in a pattern with bound values."""
        resolved = []
        for part in pattern:
            if part.startswith("$"):
                var_name = part[1:]
                if var_name in self.bindings:
                    resolved.append(self.bindings[var_name])
                else:
                    resolved.append(part)  # leave unresolved
            else:
                resolved.append(part)
        return tuple(resolved)
    
    def compute_diff(self) -> StateDiff:
        """Compute the state diff this operator instance produces."""
        removed = frozenset(self._resolve(p) for p in self.template.remove_patterns)
        added = frozenset(self._resolve(p) for p in self.template.add_patterns)
        return StateDiff(added=added, removed=removed)
    
    def apply(self, state: WorldState) -> WorldState:
        """Apply this operator to a world state."""
        return state.apply_diff(self.compute_diff())
    
    def description_length(self) -> float:
        """Cost of using this operator instance (in bits)."""
        # Cost = 1 (operator choice) + number of bindings
        return 1 + len(self.bindings)
    
    def __repr__(self):
        args = ", ".join(f"{k}={v}" for k, v in self.bindings.items())
        return f"{self.template.name}({args})"


@dataclass
class Program:
    """A sequence of operator instances that transforms a state."""
    steps: List[OperatorInstance]
    
    def execute(self, state: WorldState) -> WorldState:
        """Execute the program on a state."""
        for step in self.steps:
            state = step.apply(state)
        return state
    
    def compute_diff(self) -> StateDiff:
        """Compute the net diff of the entire program."""
        if not self.steps:
            return StateDiff(frozenset(), frozenset())
        net = self.steps[0].compute_diff()
        for step in self.steps[1:]:
            net = net.compose(step.compute_diff())
        return net
    
    def description_length(self) -> float:
        """Total description length of this program."""
        return sum(step.description_length() for step in self.steps)
    
    def __len__(self):
        return len(self.steps)
    
    def __repr__(self):
        steps_str = " → ".join(str(s) for s in self.steps)
        return f"Program[{steps_str}]"


# ---- Operator Library ----

@dataclass
class Library:
    """A library of operator templates."""
    operators: Dict[str, OperatorTemplate] = field(default_factory=dict)
    
    def add(self, op: OperatorTemplate):
        self.operators[op.name] = op
    
    def remove(self, name: str):
        del self.operators[name]
    
    def description_length(self) -> float:
        """Total cost of the library itself."""
        return sum(op.description_length() for op in self.operators.values())
    
    def __len__(self):
        return len(self.operators)
    
    def __repr__(self):
        ops = ", ".join(self.operators.keys())
        return f"Library({len(self)}: {ops})"


# ---- Seed Operators (Schank-inspired starting point) ----

def make_seed_library() -> Library:
    """
    Create a minimal seed library with very basic operators.
    NOT Schank's primitives — we want to DISCOVER those.
    These are more fundamental building blocks.
    """
    lib = Library()
    
    # SET: Set a property on an entity
    lib.add(OperatorTemplate(
        name="SET",
        slots=(Slot("entity", ENTITY), Slot("property", PROPERTY), Slot("value", VALUE)),
        remove_patterns=(),
        add_patterns=(("$entity", "$property", "$value"),),
        description="Set entity.property = value"
    ))
    
    # UNSET: Remove a property from an entity
    lib.add(OperatorTemplate(
        name="UNSET",
        slots=(Slot("entity", ENTITY), Slot("property", PROPERTY), Slot("value", VALUE)),
        remove_patterns=(("$entity", "$property", "$value"),),
        add_patterns=(),
        description="Remove entity.property = value"
    ))
    
    # MOVE_PROP: Transfer a property value from one entity to another
    lib.add(OperatorTemplate(
        name="MOVE_PROP",
        slots=(
            Slot("source", ENTITY), Slot("dest", ENTITY),
            Slot("property", PROPERTY), Slot("value", VALUE)
        ),
        remove_patterns=(("$source", "$property", "$value"),),
        add_patterns=(("$dest", "$property", "$value"),),
        description="Move property value from source to dest"
    ))
    
    # CHANGE: Change a property value
    lib.add(OperatorTemplate(
        name="CHANGE",
        slots=(
            Slot("entity", ENTITY), Slot("property", PROPERTY),
            Slot("old_value", VALUE), Slot("new_value", VALUE)
        ),
        remove_patterns=(("$entity", "$property", "$old_value"),),
        add_patterns=(("$entity", "$property", "$new_value"),),
        description="Change entity.property from old to new"
    ))
    
    return lib


def make_schank_library() -> Library:
    """
    Schank's hand-coded primitives for comparison.
    These are what we hope to DISCOVER, not what we start with.
    """
    lib = Library()
    
    # ATRANS: Abstract transfer of possession/ownership
    lib.add(OperatorTemplate(
        name="ATRANS",
        slots=(Slot("giver", ENTITY), Slot("receiver", ENTITY), Slot("object", ENTITY)),
        remove_patterns=(("$giver", "has", "$object"),),
        add_patterns=(("$receiver", "has", "$object"),),
        description="Transfer possession from giver to receiver"
    ))
    
    # PTRANS: Physical transfer of location
    lib.add(OperatorTemplate(
        name="PTRANS",
        slots=(Slot("mover", ENTITY), Slot("destination", LOCATION)),
        remove_patterns=(),  # we don't always know the origin
        add_patterns=(("$mover", "location", "$destination"),),
        description="Move entity to new location"
    ))
    
    # PTRANS_FULL: Physical transfer with origin
    lib.add(OperatorTemplate(
        name="PTRANS_FULL",
        slots=(
            Slot("mover", ENTITY), Slot("origin", LOCATION), 
            Slot("destination", LOCATION)
        ),
        remove_patterns=(("$mover", "location", "$origin"),),
        add_patterns=(("$mover", "location", "$destination"),),
        description="Move entity from origin to destination"
    ))
    
    # MTRANS: Mental transfer (communication)
    lib.add(OperatorTemplate(
        name="MTRANS",
        slots=(
            Slot("sender", ENTITY), Slot("receiver", ENTITY),
            Slot("content", INFORMATION)
        ),
        remove_patterns=(),
        add_patterns=(("$receiver", "knows", "$content"),),
        description="Transfer information from sender to receiver"
    ))
    
    # MBUILD: Mental construction (thinking, deciding)
    lib.add(OperatorTemplate(
        name="MBUILD",
        slots=(Slot("thinker", ENTITY), Slot("thought", INFORMATION)),
        remove_patterns=(),
        add_patterns=(("$thinker", "believes", "$thought"),),
        description="Agent constructs a mental representation"
    ))
    
    # PROPEL: Apply force to object
    lib.add(OperatorTemplate(
        name="PROPEL",
        slots=(Slot("agent", ENTITY), Slot("object", ENTITY)),
        remove_patterns=(),
        add_patterns=(("$object", "state", "in_motion"),),
        description="Agent applies force to object"
    ))
    
    # INGEST: Take something into the body
    lib.add(OperatorTemplate(
        name="INGEST",
        slots=(Slot("agent", ENTITY), Slot("substance", ENTITY)),
        remove_patterns=(("$agent", "near", "$substance"),),
        add_patterns=(("$agent", "consumed", "$substance"),),
        description="Agent ingests substance"
    ))
    
    return lib


# ---- Test ----

def test_operators():
    """Test operator instantiation and execution."""
    lib = make_seed_library()
    print(f"Seed library: {lib}")
    
    # Test MOVE_PROP (this should act like ATRANS)
    move_prop = lib.operators["MOVE_PROP"]
    give_book = move_prop.instantiate({
        "source": "John", "dest": "Mary",
        "property": "has", "value": "book"
    })
    print(f"\nInstantiated: {give_book}")
    
    before = WorldState.from_triples([
        ("John", "has", "book"),
        ("John", "location", "home"),
        ("Mary", "location", "home"),
    ])
    
    after = give_book.apply(before)
    print(f"Before: {before}")
    print(f"After: {after}")
    
    expected = WorldState.from_triples([
        ("John", "location", "home"),
        ("Mary", "has", "book"),
        ("Mary", "location", "home"),
    ])
    assert after == expected, f"Expected {expected}, got {after}"
    print("✓ MOVE_PROP works correctly (acts like ATRANS)")
    
    # Test program composition
    change_loc = lib.operators["CHANGE"].instantiate({
        "entity": "John", "property": "location",
        "old_value": "home", "new_value": "store"
    })
    
    prog = Program(steps=[give_book, change_loc])
    result = prog.execute(before)
    print(f"\nProgram: {prog}")
    print(f"Result: {result}")
    print(f"Program DL: {prog.description_length():.1f}")
    
    # Compare with Schank library
    schank = make_schank_library()
    print(f"\nSchank library: {schank}")
    
    atrans = schank.operators["ATRANS"].instantiate({
        "giver": "John", "receiver": "Mary", "object": "book"
    })
    after2 = atrans.apply(before)
    print(f"ATRANS result: {after2}")
    assert after2 == expected, "ATRANS should give same result as MOVE_PROP"
    print("✓ ATRANS matches MOVE_PROP (same semantics, different abstraction)")
    
    # Show DL comparison
    print(f"\nDescription length comparison:")
    print(f"  MOVE_PROP instance: {give_book.description_length():.1f} bits")
    print(f"  ATRANS instance: {atrans.description_length():.1f} bits")
    print(f"  Seed library cost: {lib.description_length():.1f} bits")
    print(f"  Schank library cost: {schank.description_length():.1f} bits")


if __name__ == "__main__":
    test_operators()
