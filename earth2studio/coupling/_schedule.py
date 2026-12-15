# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dataflow scheduler shared by planning and execution.

Time is lead time from the item's initial time, in integer nanoseconds. Ticks are
the lead times at which some stateful component's output chunk is due. At each
tick, components run in declaration order whenever every slot they need can be
resolved, until nothing more can run. A component whose slot waits on a frame
not yet published runs later, once it is; one that never can is an error.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import xarray as xr

from earth2studio.coupling._buffer import _Buffer
from earth2studio.coupling._nodes import _Node, _Slot
from earth2studio.coupling.connector import Connector, _split_label
from earth2studio.coupling.errors import CouplingError
from earth2studio.utils.time_statistics import source_lead_times


def _fmt(lead: int) -> str:
    """Format nanoseconds as a signed compact duration such as ``+6h``."""
    sign = "-" if lead < 0 else "+"
    value = abs(int(lead))
    for suffix, scale in (
        ("h", 3_600_000_000_000),
        ("m", 60_000_000_000),
        ("s", 10**9),
    ):
        if value % scale == 0:
            return f"{sign}{value // scale}{suffix}"
    return f"{sign}{value}ns"


def _window(modifier: str, lead: int, spacing: int) -> tuple[int, ...]:
    """Producer lead times a qualified label at ``lead`` reduces over."""
    leads = source_lead_times(
        modifier, np.timedelta64(lead, "ns"), np.timedelta64(spacing, "ns")
    )
    return tuple(int(v) for v in leads.astype("timedelta64[ns]").astype(np.int64))


@dataclass(frozen=True)
class _Read:
    """How one slot label at one lead time is obtained."""

    label: str
    lead: int
    variable: str  # producer variable
    modifier: str | None
    frames: tuple[int, ...]  # producer lead times read; empty when fetched
    connector: Connector | None = None  # None: a label no connector feeds
    # Window frames at or before the item time that the producer does not hold,
    # fetched from the slot's source to complete a reduction.
    backfill: tuple[int, ...] = ()


@dataclass(frozen=True)
class _SlotPlan:
    """What one slot receives for one call; no reads means fetched whole."""

    slot: _Slot
    leads: np.ndarray
    reads: tuple[_Read, ...] = ()

    @property
    def connectors(self) -> tuple[Connector, ...]:
        """Connectors feeding the slot, in declaration order."""
        found: list[Connector] = []
        for read in self.reads:
            if read.connector is not None and read.connector not in found:
                found.append(read.connector)
        return tuple(found)

    @property
    def fetched(self) -> tuple[_Read, ...]:
        """Reads of a connected slot taken whole from the slot's source."""
        return tuple(read for read in self.reads if not read.frames)


@dataclass
class _Event:
    """One component action within a work item."""

    ordinal: int  # 0 is initialization, then one per tick
    tick: int
    node: _Node
    action: str  # "initial condition", "initialize", "step" or "call"
    index: int  # chunk number, or the valid time of a diagnostic call
    leads: np.ndarray  # lead times published
    slots: tuple[int, ...]  # output slots published
    plans: tuple[_SlotPlan, ...] = ()
    states: tuple[_SlotPlan, ...] = ()  # state overwrites, one per connector
    frames: tuple[xr.DataArray, ...] | None = field(default=None, repr=False)

    @property
    def streams(self) -> tuple[str, ...]:
        """Streams this event publishes to."""
        return tuple(self.node.streams[i] for i in self.slots)


class _Executor(Protocol):
    def initial(self, node: _Node) -> tuple[Any, ...] | None:
        """Fetch every input slot of ``node``, in slot order; ``None`` when planning."""
        ...

    def fire(
        self, event: _Event, buffers: Mapping[str, _Buffer]
    ) -> tuple[xr.DataArray, ...] | None:
        """Run the call ``event`` describes; ``None`` when planning."""
        ...


class _Planner:
    """Executor that runs nothing, for planning and validation."""

    def initial(self, node: _Node) -> None:
        return None

    def fire(self, event: _Event, buffers: Mapping[str, _Buffer]) -> None:
        return None


class _Scheduler:
    """Schedule components over one work item, driving an executor."""

    def __init__(
        self,
        nodes: Mapping[str, _Node],
        connectors: Mapping[tuple[str, int], tuple[Connector, ...]],
        spacing: Mapping[str, int],
        states: Mapping[str, tuple[Connector, ...]] | None = None,
    ) -> None:
        self.nodes = nodes
        self.connectors = connectors
        self.spacing = spacing
        self.states = dict(states or {})
        self.triggered: dict[str, list[str]] = {name: [] for name in nodes}
        for (dst, _), feeding in connectors.items():
            for connector in feeding:
                if not nodes[dst].stateful and connector.time == "exact":
                    if dst not in self.triggered[connector.src]:
                        self.triggered[connector.src].append(dst)
        self.start = self._starts()

    def _starts(self) -> dict[str, int]:
        """Lead time of each component's initial condition on the item's clock.

        A producer never publishes a frame before its start, so only those come
        from a consumer's source. A diagnostic starts once every producer feeding
        it through an exact connector has.
        """
        start = {
            name: node.ic_lead + node.offset
            for name, node in self.nodes.items()
            if node.stateful
        }
        for _ in self.nodes:  # resolve diagnostic chains
            for name in self.nodes:
                sources = [
                    c.src
                    for (dst, _), feeding in self.connectors.items()
                    for c in feeding
                    if dst == name and c.time == "exact"
                ]
                if name not in start and all(src in start for src in sources):
                    start[name] = max(start[src] for src in sources)
        return start

    def ticks(self, final: int) -> list[int]:
        """Lead times at which some stateful component's chunk is due or starts.

        Components initialized before the item time have ticks at or before zero;
        one initialized after it publishes its initial condition on its own tick.
        """
        ticks: set[int] = set()
        for name, node in self.nodes.items():
            if node.stateful:
                if 0 < self.start[name] <= final:
                    ticks.add(self.start[name])
                k = 0
                while node.due(k) <= final:
                    ticks.add(node.due(k))
                    k += 1
        return sorted(ticks)

    def run(
        self,
        executor: _Executor,
        final: int,
        slack: int = 0,
        retention: Mapping[str, int] | None = None,
        ages: dict[str, int] | None = None,
    ) -> Iterator[_Event]:
        """Yield every event of one item through lead time ``final``.

        ``slack`` excuses chunks due within that much of ``final`` from the
        completeness check, for planning over a truncated horizon. ``retention``
        bounds how far back each producer's frames are kept; ``ages`` collects the
        oldest frame each producer had to supply, to derive it.
        """
        run = _Run(self, executor, final, ages, retention)
        yield from run.initialize()
        yield from run.drain(0, 0)
        for ordinal, tick in enumerate(self.ticks(final), start=1):
            yield from run.drain(ordinal, tick)
            if retention is not None:
                for name, buffer in run.buffers.items():
                    buffer.prune(tick - retention.get(name, 0))
        run.check_complete(final - slack)


class _Run:
    """Mutable state of one scheduled item."""

    def __init__(
        self,
        scheduler: _Scheduler,
        executor: _Executor,
        final: int,
        ages: dict[str, int] | None,
        retention: Mapping[str, int] | None = None,
    ) -> None:
        self.s = scheduler
        self.executor = executor
        self.final = final
        self.ages = ages
        self.retention = retention
        self.buffers = {name: _Buffer() for name in scheduler.nodes}
        self.next_chunk = {
            name: 0 for name, node in scheduler.nodes.items() if node.stateful
        }
        self.pending: dict[str, list[int]] = {
            name: [] for name, node in scheduler.nodes.items() if not node.stateful
        }
        self.queued: dict[str, set[int]] = {name: set() for name in self.pending}
        # Inputs of components initialized after the item time, published on
        # their start tick so that no frame appears before its valid time.
        self.later: dict[str, tuple[Any, ...] | None] = {}

    # -- publication -------------------------------------------------------

    def _trigger(self, name: str, leads: np.ndarray) -> None:
        for consumer in self.s.triggered[name]:
            for lead in leads:
                lead = int(lead)
                if lead <= self.final and lead not in self.queued[consumer]:
                    self.queued[consumer].add(lead)
                    bisect.insort(self.pending[consumer], lead)

    def _publish(self, event: _Event) -> None:
        node, frames = event.node, event.frames
        if frames is not None and len(frames) != len(event.slots):
            raise CouplingError(
                f"Component {node.name!r} returned {len(frames)} outputs, expected "
                f"{len(event.slots)}"
            )
        for position, slot in enumerate(event.slots):
            frame = None if frames is None else frames[position]
            if frame is not None:
                actual = frame.coords["lead_time"].values.astype("timedelta64[ns]")
                if not np.array_equal(actual.astype(np.int64), event.leads):
                    raise CouplingError(
                        f"Component {node.name!r} output slot {slot} has lead times "
                        f"{actual}, expected {event.leads.astype('timedelta64[ns]')}"
                    )
            variables = frozenset(node.exports(slot))
            for i, lead in enumerate(event.leads):
                part = None if frame is None else frame.isel(lead_time=[i])
                self.buffers[node.name].add(int(lead), variables, event.ordinal, part)
        self._trigger(node.name, event.leads)

    # -- initialization ----------------------------------------------------

    def initialize(self) -> Iterator[_Event]:
        """Fetch every stateful component's inputs and publish initial conditions.

        A component initialized after the final lead time has nothing to do in
        this item: it fetches and publishes nothing.
        """
        for node in self.s.nodes.values():
            if not node.stateful:
                continue
            gridded = [s for s in node.inputs if not s.frame and not s.static]
            if min(int(node.initial_leads(s)[0]) for s in gridded) > self.final:
                continue
            arrays = self.executor.initial(node)
            if self.s.start[node.name] > 0:
                self.later[node.name] = arrays
                continue
            yield self._initial_condition(node, arrays, 0, 0)

    def _initial_condition(
        self, node: _Node, arrays: tuple[Any, ...] | None, ordinal: int, tick: int
    ) -> _Event:
        """Publish ``node``'s input history and initial condition at ``ordinal``."""
        buffer = self.buffers[node.name]
        # Input history is published only where it matches an output slot's
        # variables and grid, as initial conditions are.
        for i, slot in enumerate(node.inputs):
            if i not in node.ic_slots:
                continue
            for j, lead in enumerate(node.initial_leads(slot)):
                frame = None if arrays is None else arrays[i].isel(lead_time=[j])
                buffer.add(int(lead), frozenset(slot.labels), ordinal, frame)
        leads = np.array([node.ic_lead + node.offset], dtype=np.int64)
        event = _Event(
            ordinal, tick, node, "initial condition", 0, leads, node.ic_slots
        )
        if arrays is not None:
            event.frames = tuple(arrays[i].isel(lead_time=[-1]) for i in node.ic_slots)
        if node.ic_slots:
            self._trigger(node.name, leads)
        return event

    # -- planning ----------------------------------------------------------

    def _resolve(
        self,
        connector: Connector,
        labels: tuple[str, ...],
        leads: np.ndarray,
        ordinal: int,
        fallback: bool,
    ) -> tuple[_Read, ...] | None:
        """Plan reads of ``labels`` at ``leads``, or ``None`` if one must wait.

        Frames valid at or before the producer's start (the item time, unless it
        is offset) that it does not hold fall back to the slot's source when
        ``fallback`` is set: a whole read at or before it, or the missing early
        frames of a window ending after it. Later frames always come from the
        producer, so a consumer waits for them whatever the declaration order.
        """
        buffer = self.buffers[connector.src]
        start = self.s.start[connector.src]
        reads = []
        for lead in leads:
            lead = int(lead)
            for label in labels:
                base, modifier = _split_label(label)
                variable = connector.source_variable(base)
                frames: tuple[int, ...] | None = None
                backfill: tuple[int, ...] = ()
                if modifier is not None:
                    window = _window(modifier, lead, self.s.spacing[connector.src])
                    missing = tuple(f for f in window if not buffer.has(variable, f))
                    if not missing:
                        frames = window
                    elif fallback and lead > start and max(missing) <= start:
                        frames = tuple(f for f in window if f not in missing)
                        backfill = missing
                elif connector.time == "exact":
                    if buffer.has(variable, lead):
                        frames = (lead,)
                else:
                    held = buffer.latest(variable, lead, ordinal)
                    if held is not None:
                        frames = (held,)
                if frames is None:
                    if not (fallback and lead <= start):
                        return None
                    frames = ()
                reads.append(
                    _Read(label, lead, variable, modifier, frames, connector, backfill)
                )
        return tuple(reads)

    def _plans(
        self, node: _Node, slots: tuple[_Slot, ...], index: int, ordinal: int
    ) -> tuple[_SlotPlan, ...] | None:
        plans = []
        for slot in slots:
            leads = node.required(slot, index)
            feeding: tuple[Connector, ...] = ()
            if not slot.frame and not slot.static:
                feeding = self.s.connectors.get((node.name, slot.index), ())
            if not feeding:
                plans.append(_SlotPlan(slot, leads))
                continue
            reads: list[_Read] = []
            for connector in feeding:
                labels = tuple(label for label in slot.labels if connector.feeds(label))
                resolved = self._resolve(
                    connector, labels, leads, ordinal, node.stateful
                )
                if resolved is None:
                    return None
                reads.extend(resolved)
            # Labels no connector feeds come from the slot's source at every lead.
            fed = {read.label for read in reads}
            reads.extend(
                _Read(label, int(lead), label, None, ())
                for lead in leads
                for label in slot.labels
                if label not in fed
            )
            plans.append(_SlotPlan(slot, leads, tuple(reads)))
        return tuple(plans)

    def _state_plans(
        self, node: _Node, k: int, ordinal: int
    ) -> tuple[_SlotPlan, ...] | None:
        """Overwrites of ``node``'s state before chunk ``k``; unsupplied values stay."""
        plans = []
        for connector in self.s.states.get(node.name, ()):
            slot = node.inputs[connector.slot]
            leads = node.state_leads(slot, k)
            labels = tuple(connector.variables or {})
            reads = self._resolve(connector, labels, leads, ordinal, True)
            if reads is None:
                return None
            plans.append(_SlotPlan(slot, leads, reads))
        return tuple(plans)

    def _fire(self, event: _Event) -> _Event:
        if self.ages is not None:
            for plan in event.plans + event.states:
                for read in plan.reads:
                    if read.frames and read.connector is not None:
                        src = read.connector.src
                        age = event.tick - min(read.frames)
                        self.ages[src] = max(self.ages.get(src, 0), age)
        event.frames = self.executor.fire(event, self.buffers)
        self._publish(event)
        return event

    def drain(self, ordinal: int, tick: int) -> Iterator[_Event]:
        """Run everything that can run at ``tick`` until nothing more can."""
        for name in [n for n in self.later if self.s.start[n] <= tick]:
            yield self._initial_condition(
                self.s.nodes[name], self.later.pop(name), ordinal, tick
            )
        progress = True
        while progress:
            progress = False
            for name, node in self.s.nodes.items():
                if node.stateful:
                    # Initialization (ordinal 0) runs no chunks, so each chunk,
                    # even one due before the item time, runs on a tick after
                    # the initial conditions, and hold edges can read them.
                    while ordinal and node.due(self.next_chunk[name]) <= min(
                        tick, self.final
                    ):
                        k = self.next_chunk[name]
                        plans = self._plans(node, node.slots_for(k), k, ordinal)
                        states = self._state_plans(node, k, ordinal)
                        if plans is None or states is None:
                            break
                        action = "initialize" if k == 0 else "step"
                        event = _Event(
                            ordinal,
                            tick,
                            node,
                            action,
                            k,
                            node.chunk(k),
                            tuple(range(len(node.outputs))),
                            plans,
                            states,
                        )
                        yield self._fire(event)
                        self.next_chunk[name] = k + 1
                        progress = True
                else:
                    for valid in list(self.pending[name]):
                        plans = self._plans(node, node.inputs, valid, ordinal)
                        if plans is None:
                            continue
                        self.pending[name].remove(valid)
                        leads = np.array([valid], dtype=np.int64)
                        event = _Event(
                            ordinal,
                            tick,
                            node,
                            "call",
                            valid,
                            leads,
                            tuple(range(len(node.outputs))),
                            plans,
                        )
                        yield self._fire(event)
                        progress = True

    # -- completeness --------------------------------------------------------

    def _blocker(self, name: str) -> tuple[str, str, int] | None:
        """First ``(producer, label, lead)`` component ``name`` is waiting for."""
        node = self.s.nodes[name]
        if node.stateful:
            k = self.next_chunk[name]
            slots, index = node.slots_for(k), k
            for state in self.s.states.get(name, ()):
                slot = node.inputs[state.slot]
                for lead in node.state_leads(slot, k):
                    single = np.array([lead], dtype=np.int64)
                    for label in state.variables or {}:
                        if self._resolve(state, (label,), single, 1 << 62, True):
                            continue
                        return state.src, label, int(lead)
        else:
            if not self.pending[name]:
                return None
            slots, index = node.inputs, self.pending[name][0]
        for slot in slots:
            if slot.frame or slot.static:
                continue
            for connector in self.s.connectors.get((name, slot.index), ()):
                for lead in node.required(slot, index):
                    single = np.array([lead], dtype=np.int64)
                    for label in slot.labels:
                        if not connector.feeds(label):
                            continue
                        reads = self._resolve(
                            connector, (label,), single, 1 << 62, node.stateful
                        )
                        if reads is None:
                            return connector.src, label, int(lead)
        return None

    def check_complete(self, limit: int) -> None:
        """Raise if a stateful component never produced a chunk due by ``limit``."""
        stuck = [
            name
            for name, node in self.s.nodes.items()
            if node.stateful and node.due(self.next_chunk[name]) <= limit
        ]
        if not stuck:
            return
        name = stuck[0]
        node = self.s.nodes[name]
        due = node.due(self.next_chunk[name])
        path = [name]
        current = name
        for _ in range(len(self.s.nodes) + 1):
            blocked = self._blocker(current)
            if blocked is None:
                break
            current = blocked[0]
            if self.s.nodes[current].stateful and current not in stuck:
                break  # waiting on a component that simply has not run yet
            if current in path:
                cycle = path[path.index(current) :] + [current]
                raise CouplingError(
                    f"Coupling cycle {' -> '.join(cycle)} at {_fmt(due)}: each "
                    "component waits for a frame the next has not produced. Set "
                    "time='hold' on one of these connectors, or declare that "
                    "forcing at an earlier lead time (C11)"
                )
            path.append(current)
        blocked = self._blocker(name)
        detail = ""
        hint = "Use time='hold' to take the latest earlier frame, or check"
        if blocked is not None:
            producer, label, lead = blocked
            if _split_label(label)[1] is None:
                detail = (
                    f": {producer!r} publishes no frame for {label!r} valid at "
                    f"{_fmt(lead)}"
                )
            else:
                detail = (
                    f": {producer!r} publishes no frames after the item time for "
                    f"{label!r} over its window ending at {_fmt(lead)}"
                )
                if self.retention is not None and producer in self.retention:
                    kept = _fmt(self.retention[producer])[1:]
                    detail += (
                        f", or its frames are older than the {kept} of "
                        f"{producer!r} history the runner keeps"
                    )
                hint = "Reductions cannot hold; check"
        raise CouplingError(
            f"Component {name!r} cannot produce its output due at {_fmt(due)}"
            f"{detail}. {hint} the final lead time and the producer's cadence (C11)"
        )
