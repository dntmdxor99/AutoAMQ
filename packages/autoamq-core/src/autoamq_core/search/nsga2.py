"""Constraint-aware NSGA-II multi-objective optimizer for mixed-precision search."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

from autoamq_core.ir.specs import QuantSpec


@dataclass
class NSGA2State:
    """Population state returned after one NSGA-II survival selection step."""

    population: list[dict[str, str]]
    objectives: list[tuple[float, float]]
    constraint_violations: list[float]
    ranks: list[int]
    crowding_distances: list[float]


def fast_non_dominated_sort(
    objectives: list[tuple[float, float]],
    constraint_violations: list[float] | None = None,
) -> list[list[int]]:
    """Deb et al. constraint-domination fast non-dominated sorting.

    Feasible individuals (`cv <= 0`) always dominate infeasible individuals (`cv > 0`).
    Between two infeasible individuals, smaller constraint violation dominates.
    Between two feasible individuals, standard Pareto minimization dominance applies.
    """
    n = len(objectives)
    if n == 0:
        return []
    cvs = constraint_violations if constraint_violations is not None else [0.0] * n

    domination_count = [0] * n
    dominated_sets: list[list[int]] = [[] for _ in range(n)]
    fronts: list[list[int]] = [[]]

    def _dominates(i: int, j: int) -> bool:
        cv_i, cv_j = cvs[i], cvs[j]
        if cv_i <= 0.0 and cv_j > 0.0:
            return True
        if cv_i > 0.0 and cv_j <= 0.0:
            return False
        if cv_i > 0.0 and cv_j > 0.0:
            return cv_i < cv_j
        a0, a1 = objectives[i]
        b0, b1 = objectives[j]
        return (a0 <= b0 and a1 <= b1) and (a0 < b0 or a1 < b1)

    for i in range(n):
        for j in range(i + 1, n):
            if _dominates(i, j):
                dominated_sets[i].append(j)
                domination_count[j] += 1
            elif _dominates(j, i):
                dominated_sets[j].append(i)
                domination_count[i] += 1
        if domination_count[i] == 0:
            fronts[0].append(i)

    idx = 0
    while idx < len(fronts) and fronts[idx]:
        next_front: list[int] = []
        for i in fronts[idx]:
            for j in dominated_sets[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    next_front.append(j)
        if next_front:
            fronts.append(next_front)
        idx += 1

    return fronts


def compute_crowding_distance(
    front: list[int],
    objectives: list[tuple[float, float]],
) -> dict[int, float]:
    """Compute NSGA-II crowding distance for indices in a single Pareto front."""
    if not front:
        return {}
    if len(front) <= 2:
        return {idx: math.inf for idx in front}

    distances: dict[int, float] = {idx: 0.0 for idx in front}
    for obj_dim in (0, 1):
        sorted_front = sorted(front, key=lambda idx: objectives[idx][obj_dim])
        distances[sorted_front[0]] = math.inf
        distances[sorted_front[-1]] = math.inf
        min_val = objectives[sorted_front[0]][obj_dim]
        max_val = objectives[sorted_front[-1]][obj_dim]
        span = max_val - min_val
        if span <= 1e-12:
            continue
        for pos in range(1, len(sorted_front) - 1):
            prev_val = objectives[sorted_front[pos - 1]][obj_dim]
            next_val = objectives[sorted_front[pos + 1]][obj_dim]
            distances[sorted_front[pos]] += (next_val - prev_val) / span
    return distances


class ConstraintAwareNSGA2:
    """NSGA-II optimizer that strictly enforces `locked_specs` and `allowed_specs`."""

    def __init__(
        self,
        group_order: list[str],
        allowed_specs: dict[str, list[str]],
        locked_specs: dict[str, str] | None = None,
        seed: int = 42,
        crossover_prob: float = 0.9,
        mutation_prob: float | None = None,
    ) -> None:
        self.group_order = list(group_order)
        self.locked_specs = dict(locked_specs or {})
        self.allowed_specs: dict[str, list[str]] = {}
        for var_id in self.group_order:
            if var_id in self.locked_specs:
                self.allowed_specs[var_id] = [self.locked_specs[var_id]]
            else:
                choices = list(dict.fromkeys(allowed_specs.get(var_id, [])))
                if not choices:
                    raise ValueError(f"Decision variable '{var_id}' has no allowed QuantSpecs.")
                self.allowed_specs[var_id] = choices

        self.mutable_vars = [
            var_id
            for var_id in self.group_order
            if var_id not in self.locked_specs and len(self.allowed_specs[var_id]) > 1
        ]
        self.rng = random.Random(seed)
        self.crossover_prob = crossover_prob
        self.mutation_prob = (
            mutation_prob
            if mutation_prob is not None
            else (1.0 / max(1, len(self.mutable_vars)))
        )

    def repair(self, individual: dict[str, str]) -> dict[str, str]:
        """Return a repaired copy guaranteed to satisfy all lock and allowed-spec rules."""
        repaired: dict[str, str] = {}
        for var_id in self.group_order:
            if var_id in self.locked_specs:
                repaired[var_id] = self.locked_specs[var_id]
            else:
                allowed = self.allowed_specs[var_id]
                val = individual.get(var_id)
                repaired[var_id] = val if val in allowed else allowed[0]
        return repaired

    def sample_initial_population(
        self,
        pop_size: int,
        catalog: dict[str, QuantSpec] | None = None,
        seed_individuals: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        """Generate an initial diverse, constraint-compliant population."""
        population: list[dict[str, str]] = []

        if seed_individuals:
            for ind in seed_individuals:
                if len(population) >= pop_size:
                    break
                population.append(self.repair(ind))

        # Seed uniform anchor candidates across the catalog to cover extreme bitwidths
        all_specs: list[str] = []
        for var_id in self.group_order:
            for sid in self.allowed_specs[var_id]:
                if sid not in all_specs:
                    all_specs.append(sid)
        if catalog is not None:
            all_specs.sort(
                key=lambda s: (
                    catalog[s].weight_bits if s in catalog else 16,
                    catalog[s].act_bits if s in catalog else 16,
                    s,
                )
            )

        for target_spec in all_specs:
            if len(population) >= pop_size:
                break
            anchor: dict[str, str] = {}
            for var_id in self.group_order:
                allowed = self.allowed_specs[var_id]
                if target_spec in allowed:
                    anchor[var_id] = target_spec
                elif catalog is not None and target_spec in catalog:
                    t_bits = catalog[target_spec].weight_bits
                    anchor[var_id] = min(
                        allowed,
                        key=lambda s: abs((catalog[s].weight_bits if s in catalog else 16) - t_bits),
                    )
                else:
                    anchor[var_id] = allowed[0]
            population.append(self.repair(anchor))

        while len(population) < pop_size:
            ind = {
                var_id: self.rng.choice(self.allowed_specs[var_id])
                for var_id in self.group_order
            }
            population.append(self.repair(ind))

        return population

    def crossover(self, parent_a: dict[str, str], parent_b: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
        """Constraint-aware uniform crossover across mutable decision variables."""
        child_a = self.repair(parent_a)
        child_b = self.repair(parent_b)
        if not self.mutable_vars or self.rng.random() > self.crossover_prob:
            return child_a, child_b

        for var_id in self.mutable_vars:
            if self.rng.random() < 0.5:
                child_a[var_id], child_b[var_id] = child_b[var_id], child_a[var_id]
        return child_a, child_b

    def mutate(self, individual: dict[str, str]) -> dict[str, str]:
        """Mutate only mutable variables (`len(allowed_specs) > 1` and not locked)."""
        mutated = self.repair(individual)
        for var_id in self.mutable_vars:
            if self.rng.random() < self.mutation_prob:
                allowed = self.allowed_specs[var_id]
                current = mutated[var_id]
                alternatives = [sid for sid in allowed if sid != current]
                if alternatives:
                    mutated[var_id] = self.rng.choice(alternatives)
        return mutated

    def _tournament_select(
        self,
        population: list[dict[str, str]],
        ranks: list[int],
        crowding: list[float],
    ) -> dict[str, str]:
        i = self.rng.randrange(len(population))
        j = self.rng.randrange(len(population))
        if ranks[i] < ranks[j]:
            return population[i]
        if ranks[j] < ranks[i]:
            return population[j]
        if crowding[i] > crowding[j]:
            return population[i]
        if crowding[j] > crowding[i]:
            return population[j]
        return population[self.rng.choice((i, j))]

    def select_next_generation(
        self,
        combined_pop: list[dict[str, str]],
        combined_objs: list[tuple[float, float]],
        combined_cvs: list[float],
        pop_size: int,
    ) -> NSGA2State:
        """Select `pop_size` survivors using constrained non-dominated sorting and crowding."""
        fronts = fast_non_dominated_sort(combined_objs, combined_cvs)
        selected_indices: list[int] = []
        selected_ranks: dict[int, int] = {}
        selected_crowding: dict[int, float] = {}

        for rank, front in enumerate(fronts):
            cd_map = compute_crowding_distance(front, combined_objs)
            if len(selected_indices) + len(front) <= pop_size:
                for idx in front:
                    selected_indices.append(idx)
                    selected_ranks[idx] = rank
                    selected_crowding[idx] = cd_map[idx]
            else:
                remaining = pop_size - len(selected_indices)
                ordered_front = sorted(front, key=lambda idx: cd_map[idx], reverse=True)
                for idx in ordered_front[:remaining]:
                    selected_indices.append(idx)
                    selected_ranks[idx] = rank
                    selected_crowding[idx] = cd_map[idx]
                break

        return NSGA2State(
            population=[combined_pop[idx] for idx in selected_indices],
            objectives=[combined_objs[idx] for idx in selected_indices],
            constraint_violations=[combined_cvs[idx] for idx in selected_indices],
            ranks=[selected_ranks[idx] for idx in selected_indices],
            crowding_distances=[selected_crowding[idx] for idx in selected_indices],
        )

    def make_offspring(self, state: NSGA2State, pop_size: int) -> list[dict[str, str]]:
        """Produce `pop_size` offspring via binary tournament, crossover, and mutation."""
        offspring: list[dict[str, str]] = []
        while len(offspring) < pop_size:
            p1 = self._tournament_select(state.population, state.ranks, state.crowding_distances)
            p2 = self._tournament_select(state.population, state.ranks, state.crowding_distances)
            c1, c2 = self.crossover(p1, p2)
            offspring.append(self.mutate(c1))
            if len(offspring) < pop_size:
                offspring.append(self.mutate(c2))
        return offspring

    def step(
        self,
        state: NSGA2State,
        evaluate_fn: Callable[[list[dict[str, str]]], tuple[list[tuple[float, float]], list[float]]],
    ) -> NSGA2State:
        """Advance one NSGA-II generation given a batch evaluation callback."""
        pop_size = len(state.population)
        offspring = self.make_offspring(state, pop_size)
        off_objs, off_cvs = evaluate_fn(offspring)
        return self.select_next_generation(
            combined_pop=state.population + offspring,
            combined_objs=state.objectives + off_objs,
            combined_cvs=state.constraint_violations + off_cvs,
            pop_size=pop_size,
        )
