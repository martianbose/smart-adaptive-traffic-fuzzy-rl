from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

RULE_TABLE: List[Tuple[str, str, str, str]] = [
    ("high", "low", "short", "large"),
    ("high", "low", "mid", "medium"),
    ("high", "low", "long", "small"),
    ("high", "medium", "short", "medium"),
    ("high", "medium", "mid", "small"),
    ("high", "medium", "long", "none"),
    ("high", "high", "short", "small"),
    ("high", "high", "mid", "none"),
    ("high", "high", "long", "cut"),
    ("medium", "low", "short", "medium"),
    ("medium", "low", "mid", "small"),
    ("medium", "low", "long", "none"),
    ("medium", "medium", "short", "small"),
    ("medium", "medium", "mid", "none"),
    ("medium", "medium", "long", "cut"),
    ("medium", "high", "short", "none"),
    ("medium", "high", "mid", "cut"),
    ("medium", "high", "long", "cut"),
    ("low", "low", "short", "none"),
    ("low", "low", "mid", "cut"),
    ("low", "low", "long", "cut"),
    ("low", "medium", "short", "cut"),
    ("low", "medium", "mid", "cut"),
    ("low", "medium", "long", "cut"),
    ("low", "high", "short", "cut"),
    ("low", "high", "mid", "cut"),
    ("low", "high", "long", "cut"),
]


@dataclass(frozen=True)
class EmergencyOverride:
    active_approach: bool = False
    other_approach: bool = False


class FuzzyController:
    def __init__(self) -> None:
        q_active = ctrl.Antecedent(np.linspace(0, 20, 201), "queue_active")
        q_other = ctrl.Antecedent(np.linspace(0, 20, 201), "queue_other")
        elapsed = ctrl.Antecedent(np.linspace(0, 40, 401), "elapsed")
        extension = ctrl.Consequent(
            np.linspace(-5, 15, 401), "extension", defuzzify_method="centroid"
        )
        for ant in (q_active, q_other):
            ant["low"] = fuzz.trimf(ant.universe, [0, 0, 6])
            ant["medium"] = fuzz.trimf(ant.universe, [2, 8, 14])
            ant["high"] = fuzz.trimf(ant.universe, [10, 20, 20])
        elapsed["short"] = fuzz.trimf(elapsed.universe, [0, 0, 15])
        elapsed["mid"] = fuzz.trimf(elapsed.universe, [8, 20, 32])
        elapsed["long"] = fuzz.trimf(elapsed.universe, [25, 40, 40])
        extension["cut"] = fuzz.trimf(extension.universe, [-5, -5, 0])
        extension["none"] = fuzz.trimf(extension.universe, [-5, 0, 5])
        extension["small"] = fuzz.trimf(extension.universe, [0, 5, 10])
        extension["medium"] = fuzz.trimf(extension.universe, [5, 10, 15])
        extension["large"] = fuzz.trimf(extension.universe, [10, 15, 15])
        rules = [
            ctrl.Rule(q_active[qa] & q_other[qo] & elapsed[el], extension[out])
            for qa, qo, el, out in RULE_TABLE
        ]
        self._system = ctrl.ControlSystem(rules)

    def recommend(
        self,
        queue_active: float,
        queue_other: float,
        elapsed_s: float,
        emergency: EmergencyOverride = EmergencyOverride(),
    ) -> Dict[str, float | str]:
        if emergency.active_approach:
            return {"mode": "override_extend", "extension_s": 15.0}
        if emergency.other_approach:
            return {"mode": "override_cut", "extension_s": -5.0}
        sim = ctrl.ControlSystemSimulation(self._system)
        sim.input["queue_active"] = float(np.clip(queue_active, 0.0, 20.0))
        sim.input["queue_other"] = float(np.clip(queue_other, 0.0, 20.0))
        sim.input["elapsed"] = float(np.clip(elapsed_s, 0.0, 40.0))
        sim.compute()
        return {"mode": "mamdani", "extension_s": float(sim.output["extension"])}


@dataclass
class RLAdapter:
    actions: Tuple[float, ...] = (-2.0, 0.0, 2.0)
    alpha: float = 0.1
    gamma: float = 0.9
    epsilon: float = 0.1
    q_table: Dict[Tuple[int, int, int], np.ndarray] = field(default_factory=dict)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42))

    @staticmethod
    def discretize_state(queue_active: float, queue_other: float, elapsed_s: float) -> Tuple[int, int, int]:
        return (
            0 if queue_active < 6 else (1 if queue_active < 13 else 2),
            0 if queue_other < 6 else (1 if queue_other < 13 else 2),
            0 if elapsed_s < 15 else (1 if elapsed_s < 30 else 2),
        )

    def _ensure(self, s: Tuple[int, int, int]) -> np.ndarray:
        if s not in self.q_table:
            self.q_table[s] = np.zeros(len(self.actions), dtype=float)
        return self.q_table[s]

    def select_action(self, s: Tuple[int, int, int]) -> Tuple[int, float]:
        q = self._ensure(s)
        idx = int(self.rng.integers(0, len(self.actions))) if self.rng.random() < self.epsilon else int(np.argmax(q))
        return idx, float(self.actions[idx])

    def update(self, s: Tuple[int, int, int], a: int, r: float, s_next: Tuple[int, int, int]) -> None:
        q, q_next = self._ensure(s), self._ensure(s_next)
        q[a] += self.alpha * (r + self.gamma * float(np.max(q_next)) - q[a])


@dataclass
class Intersection:
    name: str
    queue_ns: float = 0.0
    queue_ew: float = 0.0
    green_ns: bool = True
    elapsed_s: float = 0.0
    served_total: int = 0


class CorridorSimulation:
    def __init__(self, names: List[str] | None = None, controller: FuzzyController | None = None, rl_adapter: RLAdapter | None = None) -> None:
        self.intersections = [Intersection(name=n) for n in (names or ["Main & 1st", "Main & 2nd", "Main & 3rd", "Main & 4th"])]
        self.controller = controller or FuzzyController()
        self.rl = rl_adapter or RLAdapter()
        self.history: List[Dict[str, float]] = []

    def step(self, dt: float = 1.0, arrival_rate_ns: float = 0.35, arrival_rate_ew: float = 0.20, discharge_rate: float = 0.45, use_rl: bool = True) -> None:
        for idx, inter in enumerate(self.intersections):
            prev_q = inter.queue_ns + inter.queue_ew
            s = self.rl.discretize_state(inter.queue_ns if inter.green_ns else inter.queue_ew, inter.queue_ew if inter.green_ns else inter.queue_ns, inter.elapsed_s)
            spill = min(self.intersections[idx - 1].served_total * 0.2, 2.0) if idx > 0 else 0.0
            inter.queue_ns += arrival_rate_ns * dt + spill
            inter.queue_ew += arrival_rate_ew * dt
            active_q = inter.queue_ns if inter.green_ns else inter.queue_ew
            other_q = inter.queue_ew if inter.green_ns else inter.queue_ns
            ext = float(self.controller.recommend(active_q, other_q, inter.elapsed_s)["extension_s"])
            rl_idx, rl_adj = (0, 0.0)
            if use_rl:
                rl_idx, rl_adj = self.rl.select_action(s)
                ext = float(np.clip(ext + rl_adj, -5.0, 15.0))
            inter.elapsed_s += dt
            departed = min(active_q, discharge_rate * dt)
            inter.served_total += int(departed)
            if inter.green_ns:
                inter.queue_ns = max(0.0, inter.queue_ns - departed)
            else:
                inter.queue_ew = max(0.0, inter.queue_ew - departed)
            if inter.elapsed_s >= max(10.0, 20.0 + ext):
                inter.green_ns = not inter.green_ns
                inter.elapsed_s = 0.0
            if use_rl:
                s_next = self.rl.discretize_state(inter.queue_ns if inter.green_ns else inter.queue_ew, inter.queue_ew if inter.green_ns else inter.queue_ns, inter.elapsed_s)
                self.rl.update(s, rl_idx, (prev_q - (inter.queue_ns + inter.queue_ew)) + 0.1 * departed, s_next)
            self.history.append({"intersection": idx, "queue_ns": inter.queue_ns, "queue_ew": inter.queue_ew, "extension_s": ext})
