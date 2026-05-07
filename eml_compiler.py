from __future__ import annotations

import ast

from eml_core import (
    CompileResult,
    EMLExpression,
    add_expr,
    const_from_python,
    div_expr,
    exp_expr,
    ln_of,
    log_base_expr,
    mul_expr,
    neg_expr,
    pow_expr,
    sub_expr,
    sqrt_expr,
    var,
)


class _Compiler(ast.NodeVisitor):
    def visit_Expression(self, node: ast.Expression) -> EMLExpression:
        return self.visit(node.body)

    def visit_Name(self, node: ast.Name) -> EMLExpression:
        return var(node.id)

    def visit_Constant(self, node: ast.Constant) -> EMLExpression:
        return const_from_python(node.value)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> EMLExpression:
        operand = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return neg_expr(operand)
        if isinstance(node.op, ast.UAdd):
            return operand
        raise ValueError("unsupported unary operator")

    def visit_BinOp(self, node: ast.BinOp) -> EMLExpression:
        left = self.visit(node.left)
        right = self.visit(node.right)
        if isinstance(node.op, ast.Add):
            return add_expr(left, right)
        if isinstance(node.op, ast.Sub):
            return sub_expr(left, right)
        if isinstance(node.op, ast.Mult):
            return mul_expr(left, right)
        if isinstance(node.op, ast.Div):
            return div_expr(left, right)
        if isinstance(node.op, ast.Pow):
            return pow_expr(left, right)
        raise ValueError("unsupported binary operator")

    def visit_Call(self, node: ast.Call) -> EMLExpression:
        if not isinstance(node.func, ast.Name):
            raise ValueError("unsupported call target")
        name = node.func.id.lower()
        args = [self.visit(arg) for arg in node.args]
        if name == "sqrt" and len(args) == 1:
            return sqrt_expr(args[0])
        if name == "exp" and len(args) == 1:
            return exp_expr(args[0])
        if name in {"ln", "log"} and len(args) == 1:
            return ln_of(args[0])
        if name == "pow" and len(args) == 2:
            return pow_expr(args[0], args[1])
        if name == "log_base" and len(args) == 2:
            return log_base_expr(args[0], args[1])
        raise ValueError(f"unsupported call: {name}")

    def generic_visit(self, node: ast.AST) -> EMLExpression:
        raise ValueError(f"unsupported syntax: {node.__class__.__name__}")


def compile_expression(source: str) -> CompileResult:
    try:
        expression = _Compiler().visit(ast.parse(source, mode="eval"))
    except SyntaxError as exc:
        raise ValueError(f"invalid expression syntax: {exc.msg}") from exc
    except ValueError as exc:
        raise ValueError(f"compile failed for {source!r}: {exc}") from exc
    return CompileResult(
        source=source,
        status="compiled_from_constructive_identities",
        expression=expression,
        note="parser accepted restricted Python-like syntax and emitted constructive EML identities",
    )
