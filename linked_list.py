"""Non-contiguous linked-list traversal workload."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Optional

from trace_generator.generator import MemoryTrace, TraceGenerator


@dataclass
class LinkedListNode:
    """A node in a singly linked list with a simulated heap address."""

    value: int
    address: int
    next_node: Optional["LinkedListNode"] = None


def run_linked_list_traversal(
    size: int = 5000,
    node_size: int = 32,
    passes: int = 1,
    seed: int = 42,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Construct a linked list with non-contiguous node addresses and traverse it.

    Nodes are placed in shuffled slots across a heap arena 4× larger than the
    active node count to realistically model fragmented dynamic heap allocation.
    """
    if size <= 0 or passes <= 0:
        raise ValueError("Linked list size and passes must be positive.")
    if node_size < 16:
        raise ValueError("node_size must be at least 16 bytes.")

    heap_slots = size * 4
    gen = trace_gen if trace_gen is not None else TraceGenerator()
    heap_base = gen.allocate_region("LinkedList_Heap", heap_slots, node_size)

    rng = random.Random(seed)
    chosen_slots = rng.sample(range(heap_slots), k=size)

    head: Optional[LinkedListNode] = None
    prev: Optional[LinkedListNode] = None
    for idx, slot in enumerate(chosen_slots, start=1):
        addr = gen.element_address(heap_base, slot, node_size)
        node = LinkedListNode(value=idx, address=addr)
        if head is None:
            head = node
        if prev is not None:
            prev.next_node = node
        prev = node

    checksum = 0
    for _ in range(passes):
        current = head
        while current is not None:
            gen.record_read(current.address)
            checksum += current.value
            current = current.next_node

    expected = passes * (size * (size + 1) // 2)
    if checksum != expected:
        raise RuntimeError("Linked list traversal checksum mismatch.")

    size_label = f"{size} nodes" if passes == 1 else f"{size} nodes ({passes} passes)"
    return gen.build_trace(
        workload_name="Linked List Traversal",
        input_size=size_label,
    )
