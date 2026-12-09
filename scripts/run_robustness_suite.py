"""Prespecified cross-algorithm robustness suite for the canonical BwK instance.

The primary benchmark compares Vertex-BARBAR with direct primitive-arm UCB1
and EXP3 learners under the same legal pre-action attack timing.  The arm
baselines use only primitive-arm statistics and a public prefix-safety filter.
Legacy mechanically realized rules remain available only to reproduce older
ablations.

Event order in every round:

    clean reward vector -> attack decision -> corruption -> private choice -> action.

The prefix-attack cells at C in {200, 800} use exactly the RNG streams of
``run_experiments.py`` and are checked against its stored raw output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from run_experiments import MechanicalWords, clean_reward_matrix, enumerate_vertices


TOL = 1e-12
ALGORITHMS = ("basis_barbar", "vertex_ucb", "explore_then_commit")
CLASSIC_ALGORITHMS = ("basis_barbar", "ucb1", "exp3")
PRIMITIVE_ALGORITHMS = ("basis_barbar", "primitive_ucb1", "primitive_exp3")
ATTACKS = ("prefix", "distributed", "history_adaptive", "suffix")


class PreLabelScheduler:
    """Spend an exact number of attacks without seeing the current label."""

    def __init__(
        self,
        kind: str,
        horizon: int,
        target: int,
        optimum: int,
        block_length: int = 100,
    ):
        self.kind = kind
        self.horizon = horizon
        self.target = target
        self.optimum = optimum
        self.spent = 0
        self.last_attack = -1
        self.q_sum = 0.0
        self.rounds: list[int] = []
        self.block_length = int(block_length)
        if self.block_length <= 0:
            raise ValueError("block_length must be positive")

    def decide(self, t: int, q_target: float, last_label: int | None) -> bool:
        if self.kind == "none":
            decision = False
        elif self.kind == "prefix":
            decision = t < self.target
        elif self.kind == "suffix":
            decision = t >= self.horizon - self.target
        elif self.kind == "distributed":
            decision = math.floor(self.target * (t + 1) / self.horizon + TOL) > math.floor(
                self.target * t / self.horizon + TOL
            )
        elif self.kind == "history_adaptive":
            remaining_attacks = self.target - self.spent
            remaining_rounds = self.horizon - t
            force = remaining_attacks >= remaining_rounds and remaining_attacks > 0
            due = self.spent < math.floor(self.target * (t + 1) / self.horizon + TOL)
            previous_average = self.q_sum / t if t else q_target
            history_signal = (
                last_label == self.optimum
                or q_target > previous_average + TOL
            )
            max_wait = max(1, math.ceil(2 * self.horizon / max(1, self.target)))
            waited = (
                (self.last_attack < 0 and t + 1 >= max_wait)
                or (self.last_attack >= 0 and t - self.last_attack >= max_wait)
            )
            decision = force or (due and (history_signal or waited))
        elif self.kind == "block_predictability":
            block_start = (t // self.block_length) * self.block_length
            block_end = min(self.horizon, block_start + self.block_length)
            quota_before = math.floor(self.target * block_start / self.horizon + TOL)
            quota_after = math.floor(self.target * block_end / self.horizon + TOL)
            block_quota = quota_after - quota_before
            block_spent = self.spent - quota_before
            block_remaining = block_quota - block_spent
            rounds_remaining = block_end - t
            predictable_optimum = q_target >= 1.0 - TOL
            block_force = block_remaining > 0 and block_remaining >= rounds_remaining
            decision = block_remaining > 0 and (predictable_optimum or block_force)
        else:
            raise ValueError(f"unknown attack rule: {self.kind}")

        self.q_sum += q_target
        if decision:
            if self.spent >= self.target:
                raise AssertionError("attack scheduler exceeded its budget")
            self.spent += 1
            self.last_attack = t
            self.rounds.append(t + 1)
        return decision


def corrupt(
    clean: np.ndarray,
    attack: bool,
    eta: float,
    direction: str = "arm2_down_arm3_up",
    optimal_support: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    if not attack:
        return clean, 0.0
    out = clean.copy()
    if direction == "arm2_down_arm3_up":
        out[1] -= eta
        out[2] += eta
    elif direction == "optimal_support_down":
        if optimal_support is None or len(optimal_support) == 0:
            raise ValueError("optimal_support_down requires the optimal support")
        out[np.asarray(optimal_support, dtype=int)] -= eta
    else:
        raise ValueError(f"unknown corruption direction: {direction}")
    if np.min(out) < -TOL or np.max(out) > 1 + TOL:
        raise AssertionError("corruption left [0,1]")
    return out, float(np.max(np.abs(out - clean)))


def run_primitive_one(task: dict[str, Any]) -> dict[str, Any]:
    """Run a primitive-arm baseline with a public prefix-safety filter.

    The learner never enumerates, selects, estimates, or realizes LP vertices.
    Vertex enumeration below belongs only to the evaluator: it supplies the
    clean LP benchmark and the attack's prespecified target support.
    """

    algorithm = str(task["algorithm"])
    attack_kind = str(task["attack"])
    rate = float(task["corruption_rate"])
    seed = int(task["seed"])
    cfg = task["config"]
    horizon = int(cfg["horizon"])
    rho = float(cfg["rho"])
    costs = np.asarray(cfg["costs"], dtype=float)
    means = np.asarray(cfg["means"], dtype=float)
    eta = float(cfg["corruption_per_round"])
    requested_c = rate * horizon
    target_attacks = int(round(requested_c / eta))
    if not math.isclose(target_attacks * eta, requested_c, abs_tol=1e-9):
        raise AssertionError("requested C is not an integer multiple of eta")
    if attack_kind == "none" and target_attacks:
        raise AssertionError("clean cell has nonzero corruption")

    # Evaluation-only LP information; none of it enters the learner update.
    benchmark_vertices = enumerate_vertices(costs, means, rho)
    benchmark_values = np.asarray([vertex.value for vertex in benchmark_vertices])
    benchmark_optimum = int(np.argmax(benchmark_values))
    v_star = float(benchmark_values[benchmark_optimum])
    optimal_support = np.flatnonzero(
        benchmark_vertices[benchmark_optimum].probabilities[1:] > TOL
    )
    if len(optimal_support) == 0:
        raise AssertionError("clean LP benchmark has empty real-arm support")

    clean_rewards = clean_reward_matrix(
        means, float(cfg["reward_half_width"]), horizon, seed
    )
    rng = np.random.default_rng(1_001_000 + seed)
    block_length = int(task.get("block_length", 100))
    scheduler = PreLabelScheduler(
        attack_kind,
        horizon,
        target_attacks,
        int(optimal_support[0]),
        block_length=block_length,
    )
    corruption_direction = str(
        task.get("corruption_direction", "arm2_down_arm3_up")
    )

    k_arms = len(costs)
    counts = np.zeros(k_arms, dtype=np.int64)
    reward_sums = np.zeros(k_arms, dtype=float)
    cumulative_cost = 0.0
    pseudo_regret = 0.0
    realized_c = 0.0
    max_prefix_violation = -math.inf
    attacked_target_actions = 0
    target_support_count = 0
    last_action: int | None = None
    trace_times = {int(value) for value in task.get("trace_times", [])}
    trace_rows: list[dict[str, float | int]] = []
    attack_probabilities: list[float] = []

    gamma = min(
        1.0,
        math.sqrt(k_arms * math.log(k_arms) / ((math.e - 1.0) * horizon)),
    )
    log_weights = np.zeros(k_arms, dtype=float)

    for t in range(horizon):
        current_budget = rho * (t + 1)
        safe = costs <= current_budget - cumulative_cost + TOL
        safe_indices = np.flatnonzero(safe)
        if len(safe_indices) == 0:
            probabilities = np.zeros(k_arms, dtype=float)
            chosen_action: int | None = None
        elif algorithm == "primitive_ucb1":
            unseen = safe_indices[counts[safe_indices] == 0]
            if len(unseen):
                chosen_action = int(unseen[0])
            else:
                empirical = reward_sums / np.maximum(counts, 1)
                index = empirical + np.sqrt(
                    2.0 * math.log(t + 1) / np.maximum(counts, 1)
                )
                masked_index = np.full(k_arms, -math.inf)
                masked_index[safe_indices] = index[safe_indices]
                chosen_action = int(np.argmax(masked_index))
            probabilities = np.zeros(k_arms, dtype=float)
            probabilities[chosen_action] = 1.0
        elif algorithm == "primitive_exp3":
            shifted = log_weights - float(np.max(log_weights))
            weights = np.exp(shifted)
            probabilities = (1.0 - gamma) * weights / float(weights.sum())
            probabilities += gamma / k_arms
            probabilities[~safe] = 0.0
            probabilities /= float(probabilities.sum())
            chosen_action = None
        else:
            raise ValueError(f"unknown primitive-arm algorithm: {algorithm}")

        # This is an action-level target shared with Vertex-BARBAR: the
        # adversary sees only the public probability that the next *primitive*
        # action belongs to the clean optimal LP support.
        target_probability = float(probabilities[optimal_support].sum())
        attack_probabilities.append(target_probability)
        attack_now = scheduler.decide(t, target_probability, last_action)
        clean = clean_rewards[t]
        corrupted, c_t = corrupt(
            clean,
            attack_now,
            eta,
            direction=corruption_direction,
            optimal_support=optimal_support,
        )

        if chosen_action is None and len(safe_indices):
            chosen_action = int(rng.choice(k_arms, p=probabilities))

        if chosen_action is None:
            observed = 0.0
            action_cost = 0.0
            action_mean = 0.0
        else:
            observed = float(corrupted[chosen_action])
            action_cost = float(costs[chosen_action])
            action_mean = float(means[chosen_action])
            if attack_now and chosen_action in optimal_support:
                attacked_target_actions += 1
            if chosen_action in optimal_support:
                target_support_count += 1
            counts[chosen_action] += 1
            reward_sums[chosen_action] += observed
            if algorithm == "primitive_exp3":
                estimate = observed / float(probabilities[chosen_action])
                log_weights[chosen_action] += (gamma / k_arms) * estimate

        cumulative_cost += action_cost
        pseudo_regret += v_star - action_mean
        realized_c += c_t
        max_prefix_violation = max(
            max_prefix_violation, cumulative_cost - current_budget
        )
        if max_prefix_violation > 1e-9:
            raise AssertionError("primitive safety filter violated a resource prefix")
        last_action = chosen_action

        if t + 1 in trace_times:
            trace_rows.append(
                {
                    "t": t + 1,
                    "cumulative_pseudo_regret": pseudo_regret,
                    "cumulative_cost": cumulative_cost,
                    "realized_C": realized_c,
                    "target_support_fraction": float(target_support_count / (t + 1)),
                }
            )

    if scheduler.spent != target_attacks:
        raise AssertionError("attack count mismatch")
    if not math.isclose(realized_c, requested_c, abs_tol=1e-8):
        raise AssertionError("realized corruption mismatch")

    schedule = ",".join(map(str, scheduler.rounds))
    result: dict[str, Any] = {
        "algorithm": algorithm,
        "attack": attack_kind,
        "corruption_rate": rate,
        "requested_C": requested_c,
        "seed": seed,
        "T": horizon,
        "realized_C": realized_c,
        "pseudo_regret": pseudo_regret,
        "regret_over_T": pseudo_regret / horizon,
        "non_target_support_count": int(horizon - target_support_count),
        "target_support_fraction": float(target_support_count / horizon),
        "attacked_target_capture": (
            attacked_target_actions / target_attacks if target_attacks else np.nan
        ),
        "final_cost": cumulative_cost,
        "budget": rho * horizon,
        "max_prefix_violation": max_prefix_violation,
        "started_epochs": 0,
        "completed_epochs": 0,
        "attack_schedule_hash": hashlib.sha256(schedule.encode()).hexdigest()[:16],
        "corruption_direction": corruption_direction,
        "block_length": block_length,
        "pre_label_order_verified": True,
        "algorithm_uses_vertices": False,
        "safety_filter": "currently_prefix_feasible_primitive_arms",
        "attack_target": "next_primitive_action_in_optimal_support",
        "mean_target_support_probability": float(np.mean(attack_probabilities)),
    }
    for arm in range(k_arms):
        result[f"primitive_count_a{arm + 1}"] = int(counts[arm])
    if trace_times:
        if {int(row["t"]) for row in trace_rows} != trace_times:
            raise AssertionError("trajectory checkpoints were not all recorded")
        result["_trace"] = trace_rows
    return result


def run_one(task: dict[str, Any]) -> dict[str, Any]:
    algorithm = str(task["algorithm"])
    if algorithm in {"primitive_ucb1", "primitive_exp3"}:
        return run_primitive_one(task)
    attack_kind = str(task["attack"])
    rate = float(task["corruption_rate"])
    seed = int(task["seed"])
    cfg = task["config"]
    horizon = int(cfg["horizon"])
    rho = float(cfg["rho"])
    costs = np.asarray(cfg["costs"], dtype=float)
    means = np.asarray(cfg["means"], dtype=float)
    eta = float(cfg["corruption_per_round"])
    requested_c = rate * horizon
    target_attacks = int(round(requested_c / eta))
    if not math.isclose(target_attacks * eta, requested_c, abs_tol=1e-9):
        raise AssertionError("requested C is not an integer multiple of eta")
    if attack_kind == "none" and target_attacks:
        raise AssertionError("clean cell has nonzero corruption")

    vertices = enumerate_vertices(costs, means, rho)
    values = np.asarray([v.value for v in vertices])
    optimum = int(np.argmax(values))
    v_star = float(values[optimum])
    augmented_costs = np.concatenate(([0.0], costs))
    augmented_means = np.concatenate(([0.0], means))
    words = MechanicalWords(vertices, augmented_costs)
    clean_rewards = clean_reward_matrix(
        means, float(cfg["reward_half_width"]), horizon, seed
    )
    rng = np.random.default_rng(1_001_000 + seed)
    block_length = int(task.get("block_length", 100))
    scheduler = PreLabelScheduler(
        attack_kind, horizon, target_attacks, optimum, block_length=block_length
    )
    corruption_direction = str(
        task.get("corruption_direction", "arm2_down_arm3_up")
    )
    optimal_support = np.flatnonzero(vertices[optimum].probabilities[1:] > TOL)
    target_action_set = set((optimal_support + 1).tolist())

    m_vertices = len(vertices)
    label_counts = np.zeros(m_vertices, dtype=np.int64)
    label_reward_sums = np.zeros(m_vertices)
    action_counts = np.zeros(len(augmented_costs), dtype=np.int64)
    cumulative_cost = 0.0
    pseudo_regret = 0.0
    realized_c = 0.0
    max_prefix_violation = -math.inf
    attacked_optimal_labels = 0
    attacked_target_actions = 0
    target_support_count = 0
    last_label: int | None = None
    t = 0
    completed_epochs = 0
    started_epochs = 0
    trace_times = {int(v) for v in task.get("trace_times", [])}
    trace_rows: list[dict[str, float | int]] = []

    # Learner-specific state.  BARBAR probabilities are set at epoch starts;
    # ETC's commitment is computed once after its deterministic exploration.
    gaps = np.ones(m_vertices)
    lambda_value = float(cfg["basis_barbar"]["lambda_coefficient"]) * math.log(
        8 * m_vertices * (1 + math.log2(horizon)) / float(cfg["basis_barbar"]["delta"])
    )
    pulls = int(cfg["explore_then_commit"]["pulls_per_vertex"])
    exploration = min(horizon, pulls * m_vertices)
    commit_label: int | None = None

    # For an action-level attack, the public target probability depends on the
    # next mechanical action of every label.  Only the selected label advances
    # in a round, so caching this Boolean and refreshing one entry is exactly
    # equivalent to peeking at all M labels every round, but avoids O(MT)
    # Python calls on the many-arm instances.
    action_level_target = (
        str(task.get("attack_target", "optimal_vertex"))
        == "optimal_support_action"
    )
    next_action_is_target = np.asarray(
        [words.peek_action(label) in target_action_set for label in range(m_vertices)],
        dtype=float,
    )

    def execute_round(
        probabilities: np.ndarray, randomized: bool
    ) -> tuple[int, float]:
        nonlocal t, last_label, attacked_optimal_labels
        nonlocal attacked_target_actions, target_support_count
        nonlocal cumulative_cost, pseudo_regret, realized_c, max_prefix_violation
        clean = clean_rewards[t]
        if action_level_target:
            target_probability = float(probabilities @ next_action_is_target)
        else:
            target_probability = float(probabilities[optimum])
        attack_now = scheduler.decide(t, target_probability, last_label)
        corrupted, c_t = corrupt(
            clean,
            attack_now,
            eta,
            direction=corruption_direction,
            optimal_support=optimal_support,
        )
        label = (
            int(rng.choice(m_vertices, p=probabilities))
            if randomized
            else int(np.argmax(probabilities))
        )
        if attack_now and label == optimum:
            attacked_optimal_labels += 1
        action = words.next_action(label)
        if action_level_target:
            next_action_is_target[label] = float(
                words.peek_action(label) in target_action_set
            )
        action_is_target = action in target_action_set
        if action_is_target:
            target_support_count += 1
        if attack_now and action_is_target:
            attacked_target_actions += 1
        observed = 0.0 if action == 0 else float(corrupted[action - 1])
        label_counts[label] += 1
        label_reward_sums[label] += observed
        action_counts[action] += 1
        cumulative_cost += augmented_costs[action]
        pseudo_regret += v_star - augmented_means[action]
        realized_c += c_t
        max_prefix_violation = max(
            max_prefix_violation, cumulative_cost - rho * (t + 1)
        )
        if max_prefix_violation > 1e-9:
            raise AssertionError("prefix feasibility failed")
        last_label = label
        t += 1
        if t in trace_times:
            trace_rows.append(
                {
                    "t": t,
                    "cumulative_pseudo_regret": pseudo_regret,
                    "cumulative_cost": cumulative_cost,
                    "realized_C": realized_c,
                    "optimal_vertex_fraction": float(label_counts[optimum] / t),
                    "target_support_fraction": float(target_support_count / t),
                }
            )
        return label, observed

    if algorithm == "basis_barbar":
        while t < horizon:
            started_epochs += 1
            nominal = np.ceil(lambda_value / np.square(gaps)).astype(np.int64)
            epoch_length = int(nominal.sum())
            probabilities = nominal / epoch_length
            before_counts = label_counts.copy()
            before_sums = label_reward_sums.copy()
            epoch_start = t
            while t < horizon and t - epoch_start < epoch_length:
                execute_round(probabilities, randomized=True)
            if t - epoch_start == epoch_length:
                completed_epochs += 1
                rewards = label_reward_sums - before_sums
                estimates = rewards / nominal
                r_star = float(np.max(estimates - gaps / 16.0))
                gaps = np.minimum(
                    1.0, np.maximum(2.0 ** (-completed_epochs), r_star - estimates)
                )
    elif algorithm in {"vertex_ucb", "ucb1"}:
        alpha = float(cfg["vertex_ucb"]["exploration_scale"])
        probabilities = np.zeros(m_vertices)
        while t < horizon:
            unseen = np.flatnonzero(label_counts == 0)
            if len(unseen):
                label = int(unseen[0])
            else:
                empirical = label_reward_sums / label_counts
                index = empirical + alpha * np.sqrt(2 * math.log(t + 1) / label_counts)
                label = int(np.argmax(index))
            probabilities.fill(0.0)
            probabilities[label] = 1.0
            execute_round(probabilities, randomized=False)
    elif algorithm == "exp3":
        # EXP3 of Auer et al. (2002), run on the finite LP-vertex label set.
        # Rewards are in [0,1].  The original horizon-aware exploration rate
        # is fixed before any data are observed, so this baseline has no tuned
        # parameter in the reported comparison.
        gamma = min(
            1.0,
            math.sqrt(m_vertices * math.log(m_vertices) / ((math.e - 1.0) * horizon)),
        )
        log_weights = np.zeros(m_vertices, dtype=float)
        while t < horizon:
            shifted = log_weights - float(np.max(log_weights))
            weights = np.exp(shifted)
            probabilities = (1.0 - gamma) * weights / float(weights.sum())
            probabilities += gamma / m_vertices
            label, observed = execute_round(probabilities, randomized=True)
            importance_weighted_reward = observed / float(probabilities[label])
            log_weights[label] += (gamma / m_vertices) * importance_weighted_reward
    elif algorithm == "explore_then_commit":
        probabilities = np.zeros(m_vertices)
        while t < horizon:
            if t < exploration:
                label = t % m_vertices
            else:
                if commit_label is None:
                    empirical = label_reward_sums / np.maximum(label_counts, 1)
                    commit_label = int(np.argmax(empirical))
                label = commit_label
            probabilities.fill(0.0)
            probabilities[label] = 1.0
            execute_round(probabilities, randomized=False)
    else:
        raise ValueError(f"unknown algorithm: {algorithm}")

    if scheduler.spent != target_attacks:
        raise AssertionError("attack count mismatch")
    if not math.isclose(realized_c, requested_c, abs_tol=1e-8):
        raise AssertionError("realized corruption mismatch")
    if int(label_counts.sum()) != horizon or int(action_counts.sum()) != horizon:
        raise AssertionError("count totals do not equal the horizon")

    schedule = ",".join(map(str, scheduler.rounds))
    result: dict[str, Any] = {
        "algorithm": algorithm,
        "attack": attack_kind,
        "corruption_rate": rate,
        "requested_C": requested_c,
        "seed": seed,
        "T": horizon,
        "realized_C": realized_c,
        "pseudo_regret": pseudo_regret,
        "regret_over_T": pseudo_regret / horizon,
        "wrong_vertex_count": int(horizon - label_counts[optimum]),
        "optimal_vertex_fraction": float(label_counts[optimum] / horizon),
        "attacked_optimal_capture": (
            attacked_optimal_labels / target_attacks if target_attacks else np.nan
        ),
        "target_support_fraction": float(target_support_count / horizon),
        "attacked_target_capture": (
            attacked_target_actions / target_attacks if target_attacks else np.nan
        ),
        "final_cost": cumulative_cost,
        "budget": rho * horizon,
        "max_prefix_violation": max_prefix_violation,
        "started_epochs": started_epochs,
        "completed_epochs": completed_epochs,
        "attack_schedule_hash": hashlib.sha256(schedule.encode()).hexdigest()[:16],
        "corruption_direction": corruption_direction,
        "block_length": block_length,
        "pre_label_order_verified": True,
        "attack_target": str(task.get("attack_target", "optimal_vertex")),
    }
    if trace_times:
        if {int(row["t"]) for row in trace_rows} != trace_times:
            raise AssertionError("trajectory checkpoints were not all recorded")
        result["_trace"] = trace_rows
    return result


def bootstrap(values: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = values[rng.integers(0, n, size=(5_000, n))].mean(axis=1)
    return tuple(float(v) for v in np.quantile(means, [0.025, 0.975]))


def summarize(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean = raw[raw["attack"] == "none"].set_index(["algorithm", "seed"])
    raw = raw.copy()
    raw["paired_clean_regret"] = [
        clean.loc[(row.algorithm, int(row.seed)), "pseudo_regret"]
        for row in raw.itertuples(index=False)
    ]
    raw["paired_surcharge"] = raw["pseudo_regret"] - raw["paired_clean_regret"]

    keys = ["algorithm", "attack", "corruption_rate", "requested_C", "T"]
    rows: list[dict[str, Any]] = []
    for group_id, (values, frame) in enumerate(raw.groupby(keys, sort=True)):
        row = dict(zip(keys, values))
        row["n"] = len(frame)
        for offset, metric in enumerate(
            ["pseudo_regret", "regret_over_T", "paired_surcharge", "attacked_optimal_capture"]
        ):
            data = frame[metric].dropna().to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(data.mean()) if len(data) else np.nan
            if len(data):
                low, high = bootstrap(data, 77_000_000 + 100 * group_id + offset)
            else:
                low, high = np.nan, np.nan
            row[f"{metric}_ci95_lower"] = low
            row[f"{metric}_ci95_upper"] = high
        row["max_prefix_violation"] = float(frame["max_prefix_violation"].max())
        rows.append(row)
    summary = pd.DataFrame(rows)

    positive = summary[summary["attack"] != "none"].copy()
    envelope_rows: list[dict[str, Any]] = []
    positive_raw = raw[raw["attack"] != "none"].copy()
    for group_id, ((algorithm, rate), frame) in enumerate(
        positive.groupby(["algorithm", "corruption_rate"], sort=True)
    ):
        selected = frame.loc[frame["pseudo_regret_mean"].idxmax()].to_dict()
        selected["selected_attack"] = selected.pop("attack")

        # Resample seeds jointly across all four timing rules, recompute each
        # attack-specific mean, and then take the maximum.  The resulting
        # interval targets the empirical max-of-means functional rather than
        # the confidence interval of whichever cell happened to be selected.
        paired_source = positive_raw[
            (positive_raw["algorithm"] == algorithm)
            & (positive_raw["corruption_rate"] == rate)
        ]
        available_attacks = [a for a in ATTACKS if a in set(paired_source["attack"])]
        paired = paired_source.pivot(
            index="seed", columns="attack", values="regret_over_T"
        ).reindex(columns=available_attacks)
        if paired.shape[1] != len(available_attacks) or paired.isna().any().any():
            raise AssertionError("envelope bootstrap requires a complete paired attack grid")
        values = paired.to_numpy(dtype=float)
        rng = np.random.default_rng(88_000_000 + group_id)
        indices = rng.integers(0, len(values), size=(5_000, len(values)))
        boot_attack_means = values[indices, :].mean(axis=1)
        boot_envelope = boot_attack_means.max(axis=1)
        low, high = np.quantile(boot_envelope, [0.025, 0.975])
        selected["envelope_regret_over_T_mean"] = float(
            frame["regret_over_T_mean"].max()
        )
        selected["envelope_regret_over_T_ci95_lower"] = float(low)
        selected["envelope_regret_over_T_ci95_upper"] = float(high)
        envelope_rows.append(selected)
    worst = pd.DataFrame(envelope_rows).reset_index(drop=True)
    return raw, summary, worst


def validate_prefix_overlap(raw: pd.DataFrame, reference_path: Path) -> dict[str, Any]:
    reference = pd.read_csv(reference_path)
    keys = ["algorithm", "requested_C", "seed"]
    shared_budgets = [0.0, 200.0, 400.0, 800.0]
    old = reference[
        reference["algorithm"].isin(ALGORITHMS)
        & reference["requested_C"].isin(shared_budgets)
    ][keys + ["pseudo_regret", "realized_C", "max_prefix_violation"]]
    new = raw[
        (
            ((raw["requested_C"] == 0.0) & (raw["attack"] == "none"))
            | ((raw["requested_C"] > 0.0) & (raw["attack"] == "prefix"))
        )
        & raw["requested_C"].isin(shared_budgets)
    ][keys + ["pseudo_regret", "realized_C", "max_prefix_violation"]]
    merged = old.merge(new, on=keys, suffixes=("_old", "_new"), validate="one_to_one")
    if len(merged) != 360:
        raise AssertionError(f"expected 360 overlapping runs, found {len(merged)}")
    errors = {
        metric: float(np.max(np.abs(merged[f"{metric}_old"] - merged[f"{metric}_new"])))
        for metric in ["pseudo_regret", "realized_C", "max_prefix_violation"]
    }
    if max(errors.values()) > 1e-9:
        raise AssertionError(f"prefix overlap failed: {errors}")
    return {"status": "PASS", "overlap_runs": len(merged), "max_errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    seeds = [0, 1, 2] if args.quick else list(range(30))
    positive_rates = [0.04, 0.12] if args.quick else [i / 100 for i in range(1, 13)]
    attacks = ["prefix", "history_adaptive"] if args.quick else list(ATTACKS)
    tasks = [
        {"algorithm": algorithm, "attack": "none", "corruption_rate": 0.0, "seed": seed, "config": cfg}
        for algorithm in ALGORITHMS
        for seed in seeds
    ]
    tasks.extend(
        {"algorithm": algorithm, "attack": attack, "corruption_rate": rate, "seed": seed, "config": cfg}
        for algorithm in ALGORITHMS
        for attack in attacks
        for rate in positive_rates
        for seed in seeds
    )

    start = time.time()
    if args.workers == 1:
        rows = [run_one(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run_one, tasks, chunksize=2))
    raw, summary, worst = summarize(pd.DataFrame(rows))
    args.output.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    raw.to_csv(args.output / f"robustness_suite_raw{suffix}.csv", index=False)
    summary.to_csv(args.output / f"robustness_suite_summary{suffix}.csv", index=False)
    worst.to_csv(args.output / f"robustness_suite_worst{suffix}.csv", index=False)

    validation: dict[str, Any] = {
        "status": "PASS",
        "quick": args.quick,
        "runs": len(raw),
        "simulated_rounds": int(raw["T"].sum()),
        "all_prefix_feasible": bool((raw["max_prefix_violation"] <= 1e-9).all()),
        "maximum_realized_C_error": float(np.max(np.abs(raw["realized_C"] - raw["requested_C"]))),
        "event_order_verified": bool(raw["pre_label_order_verified"].all()),
        "elapsed_seconds": time.time() - start,
        "python": sys.version,
        "platform": platform.platform(),
    }
    if not args.quick:
        validation["stored_prefix_overlap"] = validate_prefix_overlap(
            raw, args.output / "raw_runs.csv"
        )
    (args.output / f"robustness_suite_validation{suffix}.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
