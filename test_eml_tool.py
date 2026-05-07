import cmath
import json
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "eml_tool.py"


class EMLToolTests(unittest.TestCase):
    COMPILE_STATUSES = {
        "compiled",
        "compiled_from_minimal_subexpressions",
        "compiled_from_constructive_identities",
    }

    def test_expression_metrics_are_available(self):
        import eml_core

        expr = eml_core.eml(eml_core.var("x"), eml_core.ONE)
        self.assertEqual(expr.tree_depth(), 2)
        self.assertEqual(expr.node_count(), 3)
        self.assertEqual(expr.rpn_length(), 3)

    def test_compiler_module_exports_compile_api(self):
        import eml_compiler

        compiled = eml_compiler.compile_expression("sqrt(x) + y")
        self.assertIn(compiled.status, self.COMPILE_STATUSES)

    def test_enumerator_module_exports_search_api(self):
        import eml_enumerator

        result = eml_enumerator.search_named_target("sub")
        self.assertEqual(result.status, "proven_minimal_within_bound")
        self.assertEqual(result.cost, 5)
        self.assertIn("levels", result.stats)
        self.assertGreater(len(result.stats["levels"]), 0)

    def test_enumerator_interruption_report(self):
        import eml_enumerator

        result = eml_enumerator.search_named_target("add", max_cost=10, max_considered=100)
        self.assertEqual(result.status, "interrupted")
        self.assertFalse(result.stats["optimal_proven"])
        self.assertEqual(result.stats["interrupt_reason"], "max_considered")

    def test_search_stats_include_duplicate_accounting(self):
        import eml_enumerator

        result = eml_enumerator.search_named_target("sub")
        self.assertIn("duplicate_candidates", result.stats)
        self.assertIn("dominated_candidates", result.stats)
        self.assertIn("estimated_transcendental_calls_saved", result.stats)
        self.assertGreaterEqual(result.stats["duplicate_candidates"], 0)
        self.assertGreaterEqual(result.stats["dominated_candidates"], 0)
        self.assertGreater(result.stats["estimated_transcendental_calls_saved"], 0)
        self.assertIn("duplicates", result.stats["levels"][0])

    def test_binary_search_reuses_layer_cache_across_targets(self):
        import eml_enumerator

        eml_enumerator.clear_search_caches()
        first = eml_enumerator.search_named_target("add", max_cost=6)
        second = eml_enumerator.search_named_target("mul", max_cost=6)

        self.assertFalse(first.stats["space_cache_hit"])
        self.assertTrue(second.stats["space_cache_hit"])

    def test_symmetric_target_records_equivalence_class_metadata(self):
        import eml_enumerator

        eml_enumerator.clear_search_caches()
        result = eml_enumerator.search_named_target("add", max_cost=6)
        self.assertEqual(result.stats["target_equivalence_class"], "swap_symmetric")

    def test_search_exp_returns_proven_minimal_result(self):
        import eml_tool

        result = eml_tool.search_named_target("exp")
        self.assertEqual(result.status, "proven_minimal_within_bound")
        self.assertEqual(result.cost, 1)
        self.assertEqual(result.expression.render(), "eml(x,1)")
        self.assertEqual(result.stats["arity"], 1)
        self.assertGreater(result.stats["considered"], 0)

    def test_search_ln_returns_known_depth_three_formula(self):
        import eml_tool

        result = eml_tool.search_named_target("ln")
        self.assertEqual(result.status, "proven_minimal_within_bound")
        self.assertEqual(result.cost, 3)
        self.assertEqual(result.expression.render(), "eml(1,eml(eml(1,x),1))")

        for value in [0.8 + 0.1j, 1.3 + 0.4j, 2.0 - 0.2j]:
            actual = result.expression.evaluate({"x": value})
            expected = cmath.log(value)
            self.assertAlmostEqual(actual.real, expected.real, places=9)
            self.assertAlmostEqual(actual.imag, expected.imag, places=9)

    def test_search_sub_returns_binary_minimal_result(self):
        import eml_tool

        result = eml_tool.search_named_target("sub")
        self.assertEqual(result.status, "proven_minimal_within_bound")
        self.assertEqual(result.cost, 5)
        self.assertEqual(result.stats["arity"], 2)
        self.assertGreater(result.stats["unique_states"], 0)

        for x_value, y_value in [
            (1.2 + 0.3j, 0.7 - 0.1j),
            (2.1 - 0.5j, 1.4 + 0.8j),
        ]:
            actual = result.expression.evaluate({"x": x_value, "y": y_value})
            expected = x_value - y_value
            self.assertAlmostEqual(actual.real, expected.real, places=8)
            self.assertAlmostEqual(actual.imag, expected.imag, places=8)

    def test_compile_expression_handles_sqrt_and_addition(self):
        import eml_tool

        compiled = eml_tool.compile_expression("sqrt(x) + y")
        self.assertIn(compiled.status, self.COMPILE_STATUSES)

        for x_value, y_value in [
            (4.0 + 0j, 2.5 - 0.5j),
            (1.2 + 0.3j, -0.25 + 0.75j),
        ]:
            actual = compiled.expression.evaluate({"x": x_value, "y": y_value})
            expected = cmath.sqrt(x_value) + y_value
            self.assertAlmostEqual(actual.real, expected.real, places=8)
            self.assertAlmostEqual(actual.imag, expected.imag, places=8)

    def test_compiler_subtraction_is_constructive_not_optimal(self):
        import eml_compiler
        import eml_enumerator

        compiled = eml_compiler.compile_expression("x-y")
        enumerated = eml_enumerator.search_named_target("sub")

        self.assertEqual(enumerated.status, "proven_minimal_within_bound")
        self.assertGreater(compiled.expression.cost, enumerated.expression.cost)
        self.assertGreater(compiled.expression.rpn_length(), enumerated.expression.rpn_length())

    def test_cli_compare_shows_positive_gap_for_constructive_subtraction(self):
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "compare", "x-y", "--target", "sub", "--json"],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertTrue(payload["equivalent_on_samples"])
        self.assertGreater(payload["delta"]["cost_gap"], 0)
        self.assertGreater(payload["delta"]["k_gap"], 0)

    def test_compiler_reports_clear_integer_constant_error(self):
        import eml_compiler

        with self.assertRaisesRegex(ValueError, "only integer constants are supported"):
            eml_compiler.compile_expression("x + 0.5")

    def test_cli_selftest(self):
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "selftest"],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("SELFTEST PASS", completed.stdout)

    def test_cli_search_stats(self):
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "search", "sub", "--stats"],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("stats:", completed.stdout)
        self.assertIn("considered=", completed.stdout)

    def test_cli_compile_json(self):
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "compile", "x-y", "--json"],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertIn(payload["status"], self.COMPILE_STATUSES)
        self.assertIn("tree_depth", payload)
        self.assertIn("k_value", payload)

    def test_cli_search_json_contains_optimality_and_levels(self):
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "search", "sub", "--json"],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["status"], "proven_minimal_within_bound")
        self.assertTrue(payload["stats"]["optimal_proven"])
        self.assertGreater(len(payload["stats"]["levels"]), 0)

    def test_cli_compare_reports_compiler_vs_enumerator(self):
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "compare", "x-y", "--target", "sub", "--json"],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["target"], "sub")
        self.assertTrue(payload["equivalent_on_samples"])
        self.assertIn("delta", payload)
        self.assertIn("k_gap", payload["delta"])
        self.assertIn("cost_ratio", payload["delta"])
        self.assertTrue(payload["enumerator"]["stats"]["optimal_proven"])

    def test_cli_search_interrupted_json(self):
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "search", "add", "--max-cost", "10", "--max-considered", "100", "--json"],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["status"], "interrupted")
        self.assertEqual(payload["stats"]["interrupt_reason"], "max_considered")

    def test_cli_benchmark_json_summarizes_suite(self):
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "benchmark", "--json"],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["suite"], "paper_core")
        self.assertGreaterEqual(payload["summary"]["case_count"], 4)
        self.assertEqual(len(payload["cases"]), payload["summary"]["case_count"])
        self.assertIn("worst_cost_gap_case", payload["summary"])


if __name__ == "__main__":
    unittest.main()
