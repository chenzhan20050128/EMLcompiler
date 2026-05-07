from __future__ import annotations

import cmath
import functools
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

from eml_core import (
    BINARY_SCREEN_POINTS,
    BINARY_SEARCH_POINTS,
    EMLExpression,
    ONE,
    SearchResult,
    UNARY_SCREEN_POINTS,
    UNARY_SEARCH_POINTS,
    build_named_formula,
    is_close_complex,
    var,
)

ScreenKey = Tuple[Tuple[float, float], ...]
VerifyKey = Tuple[Tuple[float, float], ...]
SemanticKey = Tuple[ScreenKey, VerifyKey]


def _rounded_key(value: complex, digits: int = 10) -> Tuple[float, float]:
    if not math.isfinite(value.real) or not math.isfinite(value.imag):
        raise ValueError("non-finite value")
    return (round(value.real, digits), round(value.imag, digits))


def _rounded_vector(values: Sequence[complex]) -> Tuple[Tuple[float, float], ...]:
    return tuple(_rounded_key(value) for value in values)


def _swap_binary_vector(fn: Callable[[complex, complex], complex]) -> VerifyKey:
    return _rounded_vector(tuple(fn(y_value, x_value) for x_value, y_value in BINARY_SEARCH_POINTS))


@dataclass(frozen=True)
class SearchOptions:
    max_cost: int
    max_considered: Optional[int] = None
    time_limit_s: Optional[float] = None


@dataclass(frozen=True)
class Candidate:
    expression: EMLExpression
    render: str
    cost: int
    screen_values: Tuple[complex, ...]
    verify_values: Tuple[complex, ...]
    screen_exp_values: Optional[Tuple[complex, ...]]
    screen_log_values: Optional[Tuple[complex, ...]]
    verify_exp_values: Optional[Tuple[complex, ...]]
    verify_log_values: Optional[Tuple[complex, ...]]
    screen_key: ScreenKey
    verify_key: VerifyKey


@dataclass(frozen=True)
class TargetSpec:
    name: str
    arity: int
    max_cost: int
    target_keys: Tuple[VerifyKey, ...]
    matcher: Callable[[EMLExpression], bool]
    equivalence_class: str = "exact"


@dataclass(frozen=True)
class EnumeratedSpace:
    arity: int
    max_cost: int
    levels: Tuple[Tuple[Candidate, ...], ...]
    verify_indexes: Tuple[Dict[VerifyKey, Tuple[Candidate, ...]], ...]
    level_summaries: Tuple[Dict[str, object], ...]
    elapsed_ms: float


_SPACE_CACHE: Dict[Tuple[int, int], EnumeratedSpace] = {}


def _make_candidate(
    expression: EMLExpression,
    render: str,
    screen_values: Tuple[complex, ...],
    verify_values: Tuple[complex, ...],
    cost: int,
) -> Candidate:
    def safe_exp(values: Tuple[complex, ...]) -> Optional[Tuple[complex, ...]]:
        try:
            return tuple(cmath.exp(value) for value in values)
        except (ValueError, OverflowError, ZeroDivisionError):
            return None

    def safe_log(values: Tuple[complex, ...]) -> Optional[Tuple[complex, ...]]:
        try:
            return tuple(cmath.log(value) for value in values)
        except (ValueError, OverflowError, ZeroDivisionError):
            return None

    return Candidate(
        expression=expression,
        render=render,
        cost=cost,
        screen_values=screen_values,
        verify_values=verify_values,
        screen_exp_values=safe_exp(screen_values),
        screen_log_values=safe_log(screen_values),
        verify_exp_values=safe_exp(verify_values),
        verify_log_values=safe_log(verify_values),
        screen_key=_rounded_vector(screen_values),
        verify_key=_rounded_vector(verify_values),
    )


def _base_candidates(arity: int) -> Tuple[Candidate, ...]:
    if arity == 1:
        return (
            _make_candidate(ONE, "1", tuple(1 for _ in UNARY_SCREEN_POINTS), tuple(1 for _ in UNARY_SEARCH_POINTS), 0),
            _make_candidate(var("x"), "x", tuple(UNARY_SCREEN_POINTS), tuple(UNARY_SEARCH_POINTS), 0),
        )
    if arity == 2:
        return (
            _make_candidate(ONE, "1", tuple(1 for _ in BINARY_SCREEN_POINTS), tuple(1 for _ in BINARY_SEARCH_POINTS), 0),
            _make_candidate(var("x"), "x", tuple(x for x, _ in BINARY_SCREEN_POINTS), tuple(x for x, _ in BINARY_SEARCH_POINTS), 0),
            _make_candidate(var("y"), "y", tuple(y for _, y in BINARY_SCREEN_POINTS), tuple(y for _, y in BINARY_SEARCH_POINTS), 0),
        )
    raise ValueError(f"unsupported arity: {arity}")


def _eml_vector(left_values: Sequence[complex], right_values: Sequence[complex]) -> Tuple[complex, ...]:
    return tuple(cmath.exp(left) - cmath.log(right) for left, right in zip(left_values, right_values))


def _eml_from_transforms(left_exp_values: Optional[Sequence[complex]], right_log_values: Optional[Sequence[complex]]) -> Tuple[complex, ...]:
    if left_exp_values is None or right_log_values is None:
        raise ValueError("missing precomputed transforms")
    return tuple(left_exp - right_log for left_exp, right_log in zip(left_exp_values, right_log_values))


def _matches_unary(expr: EMLExpression, fn: Callable[[complex], complex]) -> bool:
    return all(is_close_complex(expr.evaluate({"x": sample}), fn(sample)) for sample in UNARY_SEARCH_POINTS)


def _matches_binary(expr: EMLExpression, fn: Callable[[complex, complex], complex]) -> bool:
    return all(is_close_complex(expr.evaluate({"x": x_value, "y": y_value}), fn(x_value, y_value)) for x_value, y_value in BINARY_SEARCH_POINTS)


def _target_candidates(level_index: Dict[VerifyKey, Tuple[Candidate, ...]], target_keys: Tuple[VerifyKey, ...]) -> Tuple[Candidate, ...]:
    seen: Dict[str, Candidate] = {}
    for key in target_keys:
        for candidate in level_index.get(key, ()): 
            seen.setdefault(candidate.render, candidate)
    return tuple(sorted(seen.values(), key=lambda item: item.render))


def _make_stats(
    *,
    arity: int,
    max_cost: int,
    considered: int,
    duplicate_candidates: int,
    dominated_candidates: int,
    rejected: int,
    unique_states: int,
    elapsed_ms: float,
    estimated_transcendental_calls_saved: int,
    optimal_proven: bool,
    levels: list[dict[str, object]],
    target_equivalence_class: str,
    space_cache_hit: bool,
    interrupt_reason: Optional[str] = None,
    completed_cost: Optional[int] = None,
) -> Dict[str, object]:
    return {
        "arity": arity,
        "max_cost": max_cost,
        "considered": considered,
        "duplicate_candidates": duplicate_candidates,
        "dominated_candidates": dominated_candidates,
        "rejected": rejected,
        "unique_states": unique_states,
        "elapsed_ms": round(elapsed_ms, 3),
        "estimated_transcendental_calls_saved": estimated_transcendental_calls_saved,
        "optimal_proven": optimal_proven,
        "target_equivalence_class": target_equivalence_class,
        "space_cache_hit": space_cache_hit,
        "interrupt_reason": interrupt_reason,
        "completed_cost": completed_cost,
        "levels": levels,
    }


def _summaries_prefix(level_summaries: Sequence[Dict[str, object]], completed_cost: int) -> Tuple[int, int, int, int, int, list[dict[str, object]]]:
    prefix = [dict(summary) for summary in level_summaries[: completed_cost + 1]]
    considered = sum(int(summary["considered"]) for summary in prefix)
    duplicates = sum(int(summary["duplicates"]) for summary in prefix)
    dominated = sum(int(summary["dominated"]) for summary in prefix)
    rejected = sum(int(summary["rejected"]) for summary in prefix)
    unique_states = sum(int(summary["unique_states"]) for summary in prefix)
    return considered, duplicates, dominated, rejected, unique_states, prefix


def _sample_width(arity: int) -> int:
    if arity == 1:
        return len(UNARY_SCREEN_POINTS) + len(UNARY_SEARCH_POINTS)
    if arity == 2:
        return len(BINARY_SCREEN_POINTS) + len(BINARY_SEARCH_POINTS)
    return 0


def _estimated_transcendental_calls_saved(arity: int, considered: int, rejected: int, unique_states: int) -> int:
    sample_width = _sample_width(arity)
    naive_calls = max(0, considered - rejected) * sample_width * 2
    cached_calls = unique_states * sample_width * 2
    return max(0, naive_calls - cached_calls)


def _level_verify_index(candidates: Tuple[Candidate, ...]) -> Dict[VerifyKey, Tuple[Candidate, ...]]:
    index: Dict[VerifyKey, list[Candidate]] = {}
    for candidate in candidates:
        index.setdefault(candidate.verify_key, []).append(candidate)
    return {key: tuple(sorted(values, key=lambda item: item.render)) for key, values in index.items()}


def _enumerate_space_uncached(arity: int, max_cost: int) -> EnumeratedSpace:
    started = time.perf_counter()
    base = tuple(sorted(_base_candidates(arity), key=lambda item: item.render))
    best_seen: Dict[SemanticKey, Candidate] = {(candidate.screen_key, candidate.verify_key): candidate for candidate in base}
    levels_by_cost = [base]
    verify_indexes = [_level_verify_index(base)]
    level_summaries: list[Dict[str, object]] = [
        {"cost": 0, "unique_states": len(base), "considered": 0, "duplicates": 0, "dominated": 0, "rejected": 0}
    ]

    for cost in range(1, max_cost + 1):
        current: Dict[SemanticKey, Candidate] = {}
        level_considered = 0
        level_duplicates = 0
        level_dominated = 0
        level_rejected = 0
        for left_cost in range(cost):
            right_cost = cost - 1 - left_cost
            for left_candidate in levels_by_cost[left_cost]:
                for right_candidate in levels_by_cost[right_cost]:
                    level_considered += 1
                    try:
                        screen_values = _eml_from_transforms(left_candidate.screen_exp_values, right_candidate.screen_log_values)
                        verify_values = _eml_from_transforms(left_candidate.verify_exp_values, right_candidate.verify_log_values)
                    except (ValueError, OverflowError, ZeroDivisionError):
                        level_rejected += 1
                        continue

                    candidate = _make_candidate(
                        EMLExpression(kind="eml", left=left_candidate.expression, right=right_candidate.expression),
                        f"eml({left_candidate.render},{right_candidate.render})",
                        screen_values,
                        verify_values,
                        cost,
                    )
                    semantic_key = (candidate.screen_key, candidate.verify_key)
                    if semantic_key in best_seen:
                        level_dominated += 1
                        continue
                    existing = current.get(semantic_key)
                    if existing is not None:
                        level_duplicates += 1
                    if existing is None or candidate.render < existing.render:
                        current[semantic_key] = candidate

        level_candidates = tuple(sorted(current.values(), key=lambda item: item.render))
        for candidate in level_candidates:
            best_seen[(candidate.screen_key, candidate.verify_key)] = candidate
        levels_by_cost.append(level_candidates)
        verify_indexes.append(_level_verify_index(level_candidates))
        level_summaries.append(
            {
                "cost": cost,
                "unique_states": len(level_candidates),
                "considered": level_considered,
                "duplicates": level_duplicates,
                "dominated": level_dominated,
                "rejected": level_rejected,
            }
        )

    return EnumeratedSpace(
        arity=arity,
        max_cost=max_cost,
        levels=tuple(levels_by_cost),
        verify_indexes=tuple(verify_indexes),
        level_summaries=tuple(level_summaries),
        elapsed_ms=(time.perf_counter() - started) * 1000,
    )


def _get_space(arity: int, max_cost: int) -> Tuple[EnumeratedSpace, bool]:
    cache_key = (arity, max_cost)
    cached = _SPACE_CACHE.get(cache_key)
    if cached is not None:
        return cached, True
    space = _enumerate_space_uncached(arity, max_cost)
    _SPACE_CACHE[cache_key] = space
    return space, False


def clear_search_caches() -> None:
    _SPACE_CACHE.clear()
    _search_named_target_cached.cache_clear()


def _build_target_spec(name: str, max_cost: Optional[int]) -> Optional[TargetSpec]:
    normalized = name.strip().lower()
    if normalized == "exp":
        bound = max_cost or 4
        return TargetSpec(
            name="exp",
            arity=1,
            max_cost=bound,
            target_keys=(_rounded_vector(tuple(cmath.exp(sample) for sample in UNARY_SEARCH_POINTS)),),
            matcher=lambda expr: _matches_unary(expr, cmath.exp),
        )
    if normalized in {"ln", "log"}:
        bound = max_cost or 4
        return TargetSpec(
            name="ln",
            arity=1,
            max_cost=bound,
            target_keys=(_rounded_vector(tuple(cmath.log(sample) for sample in UNARY_SEARCH_POINTS)),),
            matcher=lambda expr: _matches_unary(expr, cmath.log),
        )
    if normalized in {"sub", "add", "mul", "div"}:
        targets: Dict[str, Tuple[Callable[[complex, complex], complex], int, str]] = {
            "sub": (lambda x_value, y_value: x_value - y_value, 5, "exact"),
            "add": (lambda x_value, y_value: x_value + y_value, 10, "swap_symmetric"),
            "mul": (lambda x_value, y_value: x_value * y_value, 10, "swap_symmetric"),
            "div": (lambda x_value, y_value: x_value / y_value, 10, "exact"),
        }
        target_fn, default_bound, equivalence_class = targets[normalized]
        bound = max_cost or default_bound
        target_keys = [_rounded_vector(tuple(target_fn(x_value, y_value) for x_value, y_value in BINARY_SEARCH_POINTS))]
        if equivalence_class == "swap_symmetric":
            target_keys.append(_swap_binary_vector(target_fn))
        return TargetSpec(
            name=normalized,
            arity=2,
            max_cost=bound,
            target_keys=tuple(dict.fromkeys(target_keys)),
            matcher=lambda expr: _matches_binary(expr, target_fn),
            equivalence_class=equivalence_class,
        )
    return None


def _search_from_space(spec: TargetSpec, space: EnumeratedSpace, *, space_cache_hit: bool) -> SearchResult:
    for cost in range(1, spec.max_cost + 1):
        candidates = _target_candidates(space.verify_indexes[cost], spec.target_keys)
        for candidate in candidates:
            if spec.matcher(candidate.expression):
                considered, duplicates, dominated, rejected, unique_states, level_summaries = _summaries_prefix(space.level_summaries, cost)
                return SearchResult(
                    name=spec.name,
                    status="proven_minimal_within_bound",
                    cost=candidate.expression.cost,
                    expression=candidate.expression,
                    note=f"searched exhaustively up to cost {cost}",
                    stats=_make_stats(
                        arity=spec.arity,
                        max_cost=spec.max_cost,
                        considered=considered,
                        duplicate_candidates=duplicates,
                        dominated_candidates=dominated,
                        rejected=rejected,
                        unique_states=unique_states,
                        elapsed_ms=space.elapsed_ms,
                        estimated_transcendental_calls_saved=_estimated_transcendental_calls_saved(
                            spec.arity, considered, rejected, unique_states
                        ),
                        optimal_proven=True,
                        levels=level_summaries,
                        target_equivalence_class=spec.equivalence_class,
                        space_cache_hit=space_cache_hit,
                        interrupt_reason=None,
                        completed_cost=cost,
                    ),
                )

    considered, duplicates, dominated, rejected, unique_states, level_summaries = _summaries_prefix(space.level_summaries, spec.max_cost)
    expression = build_named_formula(spec.name)
    return SearchResult(
        name=spec.name,
        status="compiled_after_search_bound",
        cost=expression.cost,
        expression=expression,
        note=f"no exact hit within exhaustive bound {spec.max_cost}; returned constructive formula",
        stats=_make_stats(
            arity=spec.arity,
            max_cost=spec.max_cost,
            considered=considered,
            duplicate_candidates=duplicates,
            dominated_candidates=dominated,
            rejected=rejected,
            unique_states=unique_states,
            elapsed_ms=space.elapsed_ms,
            estimated_transcendental_calls_saved=_estimated_transcendental_calls_saved(
                spec.arity, considered, rejected, unique_states
            ),
            optimal_proven=False,
            levels=level_summaries,
            target_equivalence_class=spec.equivalence_class,
            space_cache_hit=space_cache_hit,
            interrupt_reason="max_cost",
            completed_cost=spec.max_cost,
        ),
    )


def _search_with_limits(spec: TargetSpec, options: SearchOptions) -> SearchResult:
    started = time.perf_counter()
    base = tuple(sorted(_base_candidates(spec.arity), key=lambda item: item.render))
    levels_by_cost = [base]
    best_seen: Dict[SemanticKey, Candidate] = {(candidate.screen_key, candidate.verify_key): candidate for candidate in base}
    considered = 0
    duplicates = 0
    dominated = 0
    rejected = 0
    level_summaries: list[dict[str, object]] = [
        {"cost": 0, "unique_states": len(base), "considered": 0, "duplicates": 0, "dominated": 0, "rejected": 0}
    ]

    def finish(status: str, expression: EMLExpression, note: str, *, interrupt_reason: Optional[str], completed_cost: int, optimal_proven: bool) -> SearchResult:
        unique_states = sum(int(summary["unique_states"]) for summary in level_summaries)
        return SearchResult(
            name=spec.name,
            status=status,
            cost=expression.cost,
            expression=expression,
            note=note,
            stats=_make_stats(
                arity=spec.arity,
                max_cost=spec.max_cost,
                considered=considered,
                duplicate_candidates=duplicates,
                dominated_candidates=dominated,
                rejected=rejected,
                unique_states=unique_states,
                elapsed_ms=(time.perf_counter() - started) * 1000,
                estimated_transcendental_calls_saved=_estimated_transcendental_calls_saved(
                    spec.arity, considered, rejected, unique_states
                ),
                optimal_proven=optimal_proven,
                levels=level_summaries,
                target_equivalence_class=spec.equivalence_class,
                space_cache_hit=False,
                interrupt_reason=interrupt_reason,
                completed_cost=completed_cost,
            ),
        )

    for cost in range(1, options.max_cost + 1):
        current: Dict[SemanticKey, Candidate] = {}
        level_considered = 0
        level_duplicates = 0
        level_dominated = 0
        level_rejected = 0
        for left_cost in range(cost):
            right_cost = cost - 1 - left_cost
            for left_candidate in levels_by_cost[left_cost]:
                for right_candidate in levels_by_cost[right_cost]:
                    considered += 1
                    level_considered += 1
                    if options.max_considered is not None and considered > options.max_considered:
                        return finish(
                            "interrupted",
                            build_named_formula(spec.name),
                            f"search interrupted after hitting max_considered={options.max_considered}",
                            interrupt_reason="max_considered",
                            completed_cost=cost - 1,
                            optimal_proven=False,
                        )
                    if options.time_limit_s is not None and time.perf_counter() - started > options.time_limit_s:
                        return finish(
                            "interrupted",
                            build_named_formula(spec.name),
                            f"search interrupted after hitting time_limit_s={options.time_limit_s}",
                            interrupt_reason="time_limit_s",
                            completed_cost=cost - 1,
                            optimal_proven=False,
                        )
                    try:
                        screen_values = _eml_from_transforms(left_candidate.screen_exp_values, right_candidate.screen_log_values)
                        verify_values = _eml_from_transforms(left_candidate.verify_exp_values, right_candidate.verify_log_values)
                    except (ValueError, OverflowError, ZeroDivisionError):
                        rejected += 1
                        level_rejected += 1
                        continue

                    candidate = _make_candidate(
                        EMLExpression(kind="eml", left=left_candidate.expression, right=right_candidate.expression),
                        f"eml({left_candidate.render},{right_candidate.render})",
                        screen_values,
                        verify_values,
                        cost,
                    )
                    semantic_key = (candidate.screen_key, candidate.verify_key)
                    if semantic_key in best_seen:
                        dominated += 1
                        level_dominated += 1
                        continue
                    existing = current.get(semantic_key)
                    if existing is not None:
                        duplicates += 1
                        level_duplicates += 1
                    if existing is None or candidate.render < existing.render:
                        current[semantic_key] = candidate

        level_candidates = tuple(sorted(current.values(), key=lambda item: item.render))
        for candidate in level_candidates:
            best_seen[(candidate.screen_key, candidate.verify_key)] = candidate
        levels_by_cost.append(level_candidates)
        level_summaries.append(
            {
                "cost": cost,
                "unique_states": len(level_candidates),
                "considered": level_considered,
                "duplicates": level_duplicates,
                "dominated": level_dominated,
                "rejected": level_rejected,
            }
        )
        level_index = _level_verify_index(level_candidates)
        for candidate in _target_candidates(level_index, spec.target_keys):
            if spec.matcher(candidate.expression):
                return finish(
                    "proven_minimal_within_bound",
                    candidate.expression,
                    f"searched exhaustively up to cost {cost}",
                    interrupt_reason=None,
                    completed_cost=cost,
                    optimal_proven=True,
                )

    return finish(
        "compiled_after_search_bound",
        build_named_formula(spec.name),
        f"no exact hit within exhaustive bound {options.max_cost}; returned constructive formula",
        interrupt_reason="max_cost",
        completed_cost=options.max_cost,
        optimal_proven=False,
    )


def _search_generic(
    *,
    name: str,
    arity: int,
    max_cost: int,
    target_key: Tuple[Tuple[float, float], ...],
    matcher: Callable[[EMLExpression], bool],
    options: SearchOptions,
) -> SearchResult:
    equivalence_class = "exact"
    target_keys = (target_key,)
    if arity == 2 and name in {"add", "mul"}:
        equivalence_class = "swap_symmetric"
        target_keys = tuple(dict.fromkeys((target_key, _swap_binary_vector(lambda x_value, y_value: x_value + y_value if name == "add" else x_value * y_value))))
    spec = TargetSpec(
        name=name,
        arity=arity,
        max_cost=max_cost,
        target_keys=target_keys,
        matcher=matcher,
        equivalence_class=equivalence_class,
    )
    if options.max_considered is None and options.time_limit_s is None:
        space, cache_hit = _get_space(arity, max_cost)
        return _search_from_space(spec, space, space_cache_hit=cache_hit)
    return _search_with_limits(spec, options)


def search_named_target(
    name: str,
    max_cost: Optional[int] = None,
    max_considered: Optional[int] = None,
    time_limit_s: Optional[float] = None,
) -> SearchResult:
    if max_considered is None and time_limit_s is None:
        return _search_named_target_cached(name, max_cost)
    return _search_named_target_uncached(name, max_cost, max_considered, time_limit_s)


@functools.lru_cache(maxsize=None)
def _search_named_target_cached(name: str, max_cost: Optional[int]) -> SearchResult:
    return _search_named_target_uncached(name, max_cost, None, None)


def _search_named_target_uncached(
    name: str,
    max_cost: Optional[int],
    max_considered: Optional[int],
    time_limit_s: Optional[float],
) -> SearchResult:
    spec = _build_target_spec(name, max_cost)
    if spec is not None:
        options = SearchOptions(spec.max_cost, max_considered=max_considered, time_limit_s=time_limit_s)
        if max_considered is None and time_limit_s is None:
            space, cache_hit = _get_space(spec.arity, spec.max_cost)
            return _search_from_space(spec, space, space_cache_hit=cache_hit)
        return _search_with_limits(spec, options)

    normalized = name.strip().lower()
    expr = build_named_formula(normalized)
    return SearchResult(
        name=normalized,
        status="compiled_from_minimal_subexpressions",
        cost=expr.cost,
        expression=expr,
        note="constructed from known EML identities",
        stats=_make_stats(
            arity=0,
            max_cost=0,
            considered=0,
            duplicate_candidates=0,
            dominated_candidates=0,
            rejected=0,
            unique_states=0,
            elapsed_ms=0.0,
            estimated_transcendental_calls_saved=0,
            optimal_proven=False,
            levels=[],
            target_equivalence_class="exact",
            space_cache_hit=False,
            interrupt_reason=None,
            completed_cost=0,
        ),
    )
