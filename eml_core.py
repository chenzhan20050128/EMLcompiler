from __future__ import annotations

import cmath
import functools
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


COMPLEX_EPS = 1e-9
UNARY_SEARCH_POINTS: Tuple[complex, ...] = (
    0.8 + 0.1j,
    1.3 + 0.4j,
    2.0 - 0.2j,
)
UNARY_SCREEN_POINTS: Tuple[complex, ...] = (
    0.6 + 0.2j,
    1.1 - 0.3j,
    1.8 + 0.5j,
    2.4 - 0.1j,
)
BINARY_SEARCH_POINTS: Tuple[Tuple[complex, complex], ...] = (
    (1.2 + 0.3j, 0.7 - 0.1j),
    (2.1 - 0.5j, 1.4 + 0.8j),
    (0.9 + 0.6j, 1.8 - 0.4j),
)
BINARY_SCREEN_POINTS: Tuple[Tuple[complex, complex], ...] = (
    (0.8 + 0.2j, 0.9 - 0.3j),
    (1.6 - 0.4j, 1.1 + 0.5j),
    (2.3 + 0.1j, 1.4 - 0.7j),
    (1.1 + 0.9j, 0.6 + 0.4j),
)


class EvaluationError(ValueError):
    pass


@dataclass(frozen=True)
class EMLExpression:
    kind: str
    value: Optional[complex] = None
    name: Optional[str] = None
    left: Optional["EMLExpression"] = None
    right: Optional["EMLExpression"] = None

    def evaluate(self, env: Dict[str, complex]) -> complex:
        if self.kind == "const":
            if self.value is None:
                raise EvaluationError("missing constant value")
            return complex(self.value)
        if self.kind == "var":
            if self.name not in env:
                raise EvaluationError(f"missing variable: {self.name}")
            return complex(env[self.name])
        if self.kind != "eml" or self.left is None or self.right is None:
            raise EvaluationError("invalid expression node")
        return cmath.exp(self.left.evaluate(env)) - cmath.log(self.right.evaluate(env))

    def render(self) -> str:
        if self.kind == "const":
            if self.value == 1:
                return "1"
            if self.value == 0:
                return "0"
            if self.value == -1:
                return "-1"
            if self.value is None:
                return "?"
            real = float(self.value.real)
            if self.value.imag == 0 and real.is_integer():
                return str(int(real))
            return repr(self.value)
        if self.kind == "var":
            return self.name or "?"
        return f"eml({self.left.render()},{self.right.render()})"

    @functools.cached_property
    def cost(self) -> int:
        if self.kind != "eml":
            return 0
        return 1 + self.left.cost + self.right.cost

    def node_count(self) -> int:
        if self.kind != "eml":
            return 1
        return 1 + self.left.node_count() + self.right.node_count()

    def tree_depth(self) -> int:
        if self.kind != "eml":
            return 1
        return 1 + max(self.left.tree_depth(), self.right.tree_depth())

    def rpn_length(self) -> int:
        if self.kind != "eml":
            return 1
        return 1 + self.left.rpn_length() + self.right.rpn_length()

    def metrics(self) -> Dict[str, object]:
        rendered = self.render()
        return {
            "expression": rendered,
            "expression_length": len(rendered),
            "tree_depth": self.tree_depth(),
            "node_count": self.node_count(),
            "k_value": self.rpn_length(),
            "cost": self.cost,
        }


@dataclass(frozen=True)
class SearchResult:
    name: str
    status: str
    cost: int
    expression: EMLExpression
    note: str = ""
    stats: Optional[Dict[str, object]] = None


@dataclass(frozen=True)
class CompileResult:
    source: str
    status: str
    expression: EMLExpression
    note: str = ""


ONE = EMLExpression(kind="const", value=1)


def var(name: str) -> EMLExpression:
    return EMLExpression(kind="var", name=name)


def eml(left: EMLExpression, right: EMLExpression) -> EMLExpression:
    return EMLExpression(kind="eml", left=left, right=right)


def is_close_complex(left: complex, right: complex, tol: float = COMPLEX_EPS) -> bool:
    return abs(left - right) <= tol * max(1.0, abs(left), abs(right))


@functools.lru_cache(maxsize=None)
def exp_expr(value: EMLExpression) -> EMLExpression:
    return eml(value, ONE)


@functools.lru_cache(maxsize=None)
def ln_of(expr: EMLExpression) -> EMLExpression:
    return eml(ONE, eml(eml(ONE, expr), ONE))


@functools.lru_cache(maxsize=None)
def const_e() -> EMLExpression:
    return exp_expr(ONE)


@functools.lru_cache(maxsize=None)
def sub_direct(left: EMLExpression, right: EMLExpression) -> EMLExpression:
    return eml(ln_of(left), exp_expr(right))


@functools.lru_cache(maxsize=None)
def zero_expr() -> EMLExpression:
    return sub_direct(ONE, ONE)


@functools.lru_cache(maxsize=None)
def neg_expr(value: EMLExpression) -> EMLExpression:
    return sub_direct(sub_direct(const_e(), value), const_e())


@functools.lru_cache(maxsize=None)
def add_expr(left: EMLExpression, right: EMLExpression) -> EMLExpression:
    return sub_direct(left, neg_expr(right))


@functools.lru_cache(maxsize=None)
def sub_expr(left: EMLExpression, right: EMLExpression) -> EMLExpression:
    return add_expr(left, neg_expr(right))


@functools.lru_cache(maxsize=None)
def mul_expr(left: EMLExpression, right: EMLExpression) -> EMLExpression:
    return exp_expr(add_expr(ln_of(left), ln_of(right)))


@functools.lru_cache(maxsize=None)
def inv_expr(value: EMLExpression) -> EMLExpression:
    return exp_expr(neg_expr(ln_of(value)))


@functools.lru_cache(maxsize=None)
def div_expr(left: EMLExpression, right: EMLExpression) -> EMLExpression:
    return mul_expr(left, inv_expr(right))


@functools.lru_cache(maxsize=None)
def const_neg_one() -> EMLExpression:
    return neg_expr(ONE)


@functools.lru_cache(maxsize=None)
def const_two() -> EMLExpression:
    return add_expr(ONE, ONE)


@functools.lru_cache(maxsize=None)
def const_half() -> EMLExpression:
    return inv_expr(const_two())


@functools.lru_cache(maxsize=None)
def pow_expr(base: EMLExpression, exponent: EMLExpression) -> EMLExpression:
    return exp_expr(mul_expr(exponent, ln_of(base)))


@functools.lru_cache(maxsize=None)
def sqrt_expr(value: EMLExpression) -> EMLExpression:
    return pow_expr(value, const_half())


@functools.lru_cache(maxsize=None)
def log_base_expr(base: EMLExpression, value: EMLExpression) -> EMLExpression:
    return div_expr(ln_of(value), ln_of(base))


def build_named_formula(name: str) -> EMLExpression:
    x_expr = var("x")
    y_expr = var("y")
    formulas = {
        "zero": zero_expr(),
        "e": const_e(),
        "neg": neg_expr(x_expr),
        "inv": inv_expr(x_expr),
        "sqrt": sqrt_expr(x_expr),
        "add": add_expr(x_expr, y_expr),
        "sub": sub_direct(x_expr, y_expr),
        "mul": mul_expr(x_expr, y_expr),
        "div": div_expr(x_expr, y_expr),
        "pow": pow_expr(x_expr, y_expr),
        "log_base": log_base_expr(x_expr, y_expr),
    }
    if name not in formulas:
        raise LookupError(f"unsupported target: {name}")
    return formulas[name]


@functools.lru_cache(maxsize=None)
def const_from_int(value: int) -> EMLExpression:
    if value == 1:
        return ONE
    if value == 0:
        return zero_expr()
    if value == -1:
        return const_neg_one()
    if value == 2:
        return const_two()
    if value > 1:
        result = ONE
        for _ in range(value - 1):
            result = add_expr(result, ONE)
        return result
    return neg_expr(const_from_int(-value))


def const_from_python(value: object) -> EMLExpression:
    if isinstance(value, bool):
        raise ValueError("布尔常量不受支持；当前编译器只允许整数常量。")
    if isinstance(value, int):
        return const_from_int(value)
    if isinstance(value, float):
        if value.is_integer():
            return const_from_int(int(value))
        raise ValueError(f"only integer constants are supported in compiler mode; got {value!r}")
    raise ValueError(f"unsupported constant type {type(value).__name__}; current compiler only accepts integers")
