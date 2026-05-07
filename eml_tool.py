from __future__ import annotations

import argparse
import cmath
import json
import sys
from typing import Dict, Iterable, Optional, Sequence

from eml_compiler import compile_expression
from eml_core import (
    BINARY_SEARCH_POINTS,
    CompileResult,
    EMLExpression,
    SearchResult,
    UNARY_SEARCH_POINTS,
    is_close_complex,
)
from eml_enumerator import search_named_target


PAPER_CORE_BENCHMARKS = (
    {"id": "exp", "expr": "exp(x)", "target": "exp", "category": "unary", "max_cost": 4},
    {"id": "ln", "expr": "ln(x)", "target": "ln", "category": "unary", "max_cost": 4},
    {"id": "sqrt", "expr": "sqrt(x)", "target": "sqrt", "category": "unary", "max_cost": 0},
    {"id": "sub", "expr": "x-y", "target": "sub", "category": "binary", "max_cost": 5},
    {"id": "add", "expr": "x+y", "target": "add", "category": "binary", "max_cost": 6},
    {"id": "mul", "expr": "x*y", "target": "mul", "category": "binary", "max_cost": 6},
    {"id": "div", "expr": "x/y", "target": "div", "category": "binary", "max_cost": 6},
)


def _tree_lines(expr: EMLExpression, prefix: str = "") -> Iterable[str]:
    if expr.kind == "eml":
        yield f"{prefix}eml"
        yield from _tree_lines(expr.left, prefix + "  L-")
        yield from _tree_lines(expr.right, prefix + "  R-")
        return
    yield f"{prefix}{expr.render()}"


def _expression_payload(expr: EMLExpression) -> Dict[str, object]:
    return expr.metrics()


def _compile_payload(result: CompileResult) -> Dict[str, object]:
    payload = {"source": result.source, "status": result.status, "note": result.note}
    payload.update(_expression_payload(result.expression))
    return payload


def _search_payload(result: SearchResult) -> Dict[str, object]:
    payload = {"target": result.name, "status": result.status, "note": result.note, "stats": result.stats or {}}
    payload.update(_expression_payload(result.expression))
    return payload


def _format_result(
    status: str,
    expression: EMLExpression,
    note: str = "",
    show_tree: bool = False,
    show_full_expression: bool = False,
    stats: Optional[Dict[str, object]] = None,
    show_stats: bool = False,
) -> str:
    metrics = _expression_payload(expression)
    rendered = metrics["expression"]
    lines = [
        f"status: {status}",
        f"cost: {metrics['cost']}",
        f"tree_depth: {metrics['tree_depth']}",
        f"node_count: {metrics['node_count']}",
        f"k_value: {metrics['k_value']}",
        f"expression_length: {metrics['expression_length']}",
    ]
    if show_full_expression or metrics["expression_length"] <= 240:
        lines.append(f"expression: {rendered}")
    else:
        lines.append(f"expression_preview: {rendered[:237]}...")
        lines.append("hint: use --full to print the complete expression")
    if note:
        lines.append(f"note: {note}")
    if show_stats and stats:
        lines.append(
            "stats: "
            + ", ".join(
                f"{key}={stats[key]}"
                for key in ("arity", "max_cost", "considered", "duplicate_candidates", "rejected", "unique_states", "elapsed_ms", "optimal_proven", "interrupt_reason")
                if key in stats and stats[key] is not None
            )
        )
        levels = stats.get("levels") or []
        if levels:
            lines.append("levels:")
            for level in levels:
                lines.append(
                    f"  cost={level['cost']} unique_states={level['unique_states']} considered={level['considered']} duplicates={level.get('duplicates', 0)} rejected={level['rejected']}"
                )
    if show_tree:
        lines.append("tree:")
        lines.extend(_tree_lines(expression, "  "))
    return "\n".join(lines)


def _compare_payload(source: str, target: str, compiler: CompileResult, enumerator: SearchResult) -> Dict[str, object]:
    compiler_payload = _compile_payload(compiler)
    enumerator_payload = _search_payload(enumerator)
    equivalent = True
    if (enumerator.stats or {}).get("arity") == 2:
        for x_value, y_value in BINARY_SEARCH_POINTS:
            left = compiler.expression.evaluate({"x": x_value, "y": y_value})
            right = enumerator.expression.evaluate({"x": x_value, "y": y_value})
            if not is_close_complex(left, right, tol=1e-8):
                equivalent = False
                break
    else:
        for x_value in UNARY_SEARCH_POINTS:
            left = compiler.expression.evaluate({"x": x_value})
            right = enumerator.expression.evaluate({"x": x_value})
            if not is_close_complex(left, right, tol=1e-8):
                equivalent = False
                break
    cost_gap = compiler.expression.cost - enumerator.expression.cost
    k_gap = compiler.expression.rpn_length() - enumerator.expression.rpn_length()
    depth_gap = compiler.expression.tree_depth() - enumerator.expression.tree_depth()
    node_gap = compiler.expression.node_count() - enumerator.expression.node_count()
    return {
        "source": source,
        "target": target,
        "equivalent_on_samples": equivalent,
        "compiler": compiler_payload,
        "enumerator": enumerator_payload,
        "delta": {
            "cost_gap": cost_gap,
            "cost_ratio": round(compiler.expression.cost / enumerator.expression.cost, 3) if enumerator.expression.cost else None,
            "k_gap": k_gap,
            "k_ratio": round(compiler.expression.rpn_length() / enumerator.expression.rpn_length(), 3) if enumerator.expression.rpn_length() else None,
            "depth_gap": depth_gap,
            "node_gap": node_gap,
            "expression_length_gap": compiler_payload["expression_length"] - enumerator_payload["expression_length"],
        },
    }


def _format_compare(payload: Dict[str, object], show_full_expression: bool = False) -> str:
    compiler = payload["compiler"]
    enumerator = payload["enumerator"]
    lines = [
        f"source: {payload['source']}",
        f"target: {payload['target']}",
        f"equivalent_on_samples: {payload['equivalent_on_samples']}",
        "compiler:",
        f"  cost={compiler['cost']} depth={compiler['tree_depth']} nodes={compiler['node_count']} k={compiler['k_value']}",
        "enumerator:",
        f"  cost={enumerator['cost']} depth={enumerator['tree_depth']} nodes={enumerator['node_count']} k={enumerator['k_value']}",
        "delta:",
        f"  cost_gap={payload['delta']['cost_gap']} cost_ratio={payload['delta']['cost_ratio']} k_gap={payload['delta']['k_gap']} k_ratio={payload['delta']['k_ratio']} depth_gap={payload['delta']['depth_gap']} node_gap={payload['delta']['node_gap']}",
    ]
    if show_full_expression:
        lines.append(f"compiler_expression: {compiler['expression']}")
        lines.append(f"enumerator_expression: {enumerator['expression']}")
    return "\n".join(lines)


def _benchmark_payload(
    suite: str,
    *,
    max_cost: Optional[int],
    max_considered: Optional[int],
    time_limit: Optional[float],
) -> Dict[str, object]:
    if suite != "paper_core":
        raise ValueError(f"unsupported benchmark suite: {suite}")
    cases = []
    for case in PAPER_CORE_BENCHMARKS:
        compiled = compile_expression(case["expr"])
        case_max_cost = max_cost if max_cost is not None else case.get("max_cost")
        enumerated = search_named_target(case["target"], case_max_cost, max_considered, time_limit)
        payload = _compare_payload(case["expr"], case["target"], compiled, enumerated)
        payload.update({"id": case["id"], "category": case["category"], "max_cost": case_max_cost})
        cases.append(payload)

    case_count = len(cases)
    equivalent_count = sum(1 for case in cases if case["equivalent_on_samples"])
    optimal_count = sum(1 for case in cases if (case["enumerator"].get("stats") or {}).get("optimal_proven"))
    interrupted_count = sum(1 for case in cases if case["enumerator"]["status"] == "interrupted")
    constructive_fallback_count = sum(
        1 for case in cases if case["enumerator"]["status"] == "compiled_from_minimal_subexpressions"
    )
    worst_cost_case = max(cases, key=lambda case: case["delta"]["cost_gap"])
    worst_k_case = max(cases, key=lambda case: case["delta"]["k_gap"])
    summary = {
        "case_count": case_count,
        "equivalent_count": equivalent_count,
        "optimal_count": optimal_count,
        "interrupted_count": interrupted_count,
        "constructive_fallback_count": constructive_fallback_count,
        "avg_cost_gap": round(sum(case["delta"]["cost_gap"] for case in cases) / case_count, 3),
        "avg_k_gap": round(sum(case["delta"]["k_gap"] for case in cases) / case_count, 3),
        "worst_cost_gap_case": worst_cost_case["id"],
        "worst_k_gap_case": worst_k_case["id"],
    }
    return {"suite": suite, "summary": summary, "cases": cases}


def _format_benchmark(payload: Dict[str, object], show_full_expression: bool = False) -> str:
    summary = payload["summary"]
    lines = [
        f"suite: {payload['suite']}",
        f"summary: case_count={summary['case_count']} equivalent_count={summary['equivalent_count']} optimal_count={summary['optimal_count']} interrupted_count={summary['interrupted_count']} constructive_fallback_count={summary['constructive_fallback_count']} avg_cost_gap={summary['avg_cost_gap']} avg_k_gap={summary['avg_k_gap']} worst_cost_gap_case={summary['worst_cost_gap_case']} worst_k_gap_case={summary['worst_k_gap_case']}",
        "cases:",
    ]
    for case in payload["cases"]:
        lines.append(
            f"  {case['id']}: target={case['target']} max_cost={case['max_cost']} compiler_cost={case['compiler']['cost']} enumerator_cost={case['enumerator']['cost']} cost_gap={case['delta']['cost_gap']} k_gap={case['delta']['k_gap']} optimal={(case['enumerator'].get('stats') or {}).get('optimal_proven')}"
        )
        if show_full_expression:
            lines.append(f"    compiler_expression: {case['compiler']['expression']}")
            lines.append(f"    enumerator_expression: {case['enumerator']['expression']}")
    return "\n".join(lines)


def _run_selftest() -> int:
    assert search_named_target("exp").expression.render() == "eml(x,1)"
    assert search_named_target("ln").expression.render() == "eml(1,eml(eml(1,x),1))"
    sub_result = search_named_target("sub")
    assert sub_result.status == "proven_minimal_within_bound"
    assert sub_result.cost == 5
    compiled = compile_expression("sqrt(x) + y")
    for x_value, y_value in [(4.0 + 0j, 2.5 - 0.5j), (1.2 + 0.3j, -0.25 + 0.75j)]:
        assert is_close_complex(compiled.expression.evaluate({"x": x_value, "y": y_value}), cmath.sqrt(x_value) + y_value, tol=1e-8)
    print("SELFTEST PASS")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pure-stdlib EML compiler, enumerator, and comparator")
    subparsers = parser.add_subparsers(dest="command", required=True)

    search_parser = subparsers.add_parser("search", help="run the brute-force enumerator on a named target")
    search_parser.add_argument("target", help="exp, ln, sqrt, add, sub, mul, div, pow, log_base, e, zero")
    search_parser.add_argument("--max-cost", type=int, default=None, help="enumeration bound for searchable targets")
    search_parser.add_argument("--max-considered", type=int, default=None, help="interrupt after considering this many candidate combinations")
    search_parser.add_argument("--time-limit", type=float, default=None, help="interrupt after this many seconds")
    search_parser.add_argument("--tree", action="store_true", help="print the expression tree")
    search_parser.add_argument("--full", action="store_true", help="print the full expression even when it is very long")
    search_parser.add_argument("--stats", action="store_true", help="print search statistics")
    search_parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    compile_parser = subparsers.add_parser("compile", help="run the constructive compiler on an input expression")
    compile_parser.add_argument("expr", help="expression such as 'sqrt(x) + y' or 'x**y'")
    compile_parser.add_argument("--tree", action="store_true", help="print the expression tree")
    compile_parser.add_argument("--full", action="store_true", help="print the full expression even when it is very long")
    compile_parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    compare_parser = subparsers.add_parser("compare", help="compare compiler output against enumerator output")
    compare_parser.add_argument("expr", help="expression to compile, for example 'x-y'")
    compare_parser.add_argument("--target", required=True, help="named target for the enumerator, for example 'sub'")
    compare_parser.add_argument("--max-cost", type=int, default=None, help="enumeration bound for searchable targets")
    compare_parser.add_argument("--max-considered", type=int, default=None, help="interrupt after considering this many candidate combinations")
    compare_parser.add_argument("--time-limit", type=float, default=None, help="interrupt after this many seconds")
    compare_parser.add_argument("--full", action="store_true", help="print both full expressions in text mode")
    compare_parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    benchmark_parser = subparsers.add_parser("benchmark", help="run a built-in benchmark suite comparing compiler and enumerator")
    benchmark_parser.add_argument("--suite", default="paper_core", help="benchmark suite name")
    benchmark_parser.add_argument("--max-cost", type=int, default=None, help="enumeration bound for searchable targets")
    benchmark_parser.add_argument("--max-considered", type=int, default=None, help="interrupt after considering this many candidate combinations")
    benchmark_parser.add_argument("--time-limit", type=float, default=None, help="interrupt after this many seconds")
    benchmark_parser.add_argument("--full", action="store_true", help="print full expressions for each benchmark case in text mode")
    benchmark_parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    subparsers.add_parser("selftest", help="run built-in self checks")

    args = parser.parse_args(argv)
    try:
        if args.command == "search":
            result = search_named_target(args.target, args.max_cost, args.max_considered, args.time_limit)
            payload = _search_payload(result)
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(_format_result(result.status, result.expression, result.note, args.tree, args.full, result.stats, args.stats))
            return 0
        if args.command == "compile":
            result = compile_expression(args.expr)
            payload = _compile_payload(result)
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(_format_result(result.status, result.expression, result.note, args.tree, args.full))
            return 0
        if args.command == "compare":
            compiled = compile_expression(args.expr)
            enumerated = search_named_target(args.target, args.max_cost, args.max_considered, args.time_limit)
            payload = _compare_payload(args.expr, args.target, compiled, enumerated)
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(_format_compare(payload, show_full_expression=args.full))
            return 0
        if args.command == "benchmark":
            payload = _benchmark_payload(
                args.suite,
                max_cost=args.max_cost,
                max_considered=args.max_considered,
                time_limit=args.time_limit,
            )
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(_format_benchmark(payload, show_full_expression=args.full))
            return 0
        if args.command == "selftest":
            return _run_selftest()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
