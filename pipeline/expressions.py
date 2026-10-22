"""Small, auditable Python expression language for agent-generated numeric features.

No statements, attributes, imports, subscripts, target access or arbitrary calls.
The validated expression tree is interpreted, never passed to Python eval/exec.
"""
from __future__ import annotations

import ast
import operator
import re

import numpy as np
import pandas as pd

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: np.divide}
_FUNCTIONS = {"abs": (np.abs, 1), "log1p": (np.log1p, 1), "sqrt": (np.sqrt, 1),
              "clip": (np.clip, 3), "minimum": (np.minimum, 2), "maximum": (np.maximum, 2)}


def _parse(expression: str, available_columns=None):
    if not isinstance(expression, str) or len(expression) > 600:
        raise ValueError("Feature expression must be a string of at most 600 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid feature expression") from exc
    if len(list(ast.walk(tree))) > 100:
        raise ValueError("Feature expression is too complex")

    def check(node):
        if isinstance(node, ast.Expression):
            check(node.body)
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            check(node.left)
            check(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            check(node.operand)
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not np.isfinite(node.value) or abs(node.value) > 1e9:
                raise ValueError("Numeric constant out of range")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name == "col":
                if (len(node.args) != 1 or not isinstance(node.args[0], ast.Constant)
                        or not isinstance(node.args[0].value, str)):
                    raise ValueError("col requires one literal column name")
                if available_columns is not None and node.args[0].value not in available_columns:
                    raise ValueError(f"Unavailable numeric feature: {node.args[0].value}")
            elif name in _FUNCTIONS and len(node.args) == _FUNCTIONS[name][1]:
                for arg in node.args:
                    check(arg)
            else:
                raise ValueError("Unsupported feature function or argument count")
        else:
            raise ValueError("Only numeric arithmetic and approved feature functions are allowed")
    check(tree)
    return tree.body


def validate_program(program, available_columns=None) -> None:
    """Raise ValueError for anything outside the feature language."""
    if not isinstance(program, list) or len(program) > 8:
        raise ValueError("generated_features must be a list with at most 8 expressions")
    names = set()
    for feature in program:
        if not isinstance(feature, dict) or set(feature) != {"name", "expression"}:
            raise ValueError("Each feature needs exactly name and expression")
        name = feature["name"]
        if not isinstance(name, str) or not re.fullmatch(r"feat_[A-Za-z0-9_]{1,60}", name):
            raise ValueError("Feature names must start with feat_ and contain ASCII letters/digits/_")
        if name in names or (available_columns is not None and name in available_columns):
            raise ValueError("Duplicate or conflicting generated feature name")
        names.add(name)
        _parse(feature["expression"], available_columns)


def apply_program(X: pd.DataFrame, program) -> pd.DataFrame:
    numeric = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
    validate_program(program, numeric)

    def calculate(node):
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            value = calculate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            return _BINARY[type(node.op)](calculate(node.left), calculate(node.right))
        if node.func.id == "col":
            return pd.to_numeric(X[node.args[0].value], errors="coerce").to_numpy(dtype=float)
        return _FUNCTIONS[node.func.id][0](*(calculate(a) for a in node.args))

    out = {}
    with np.errstate(all="ignore"):
        for feature in program:
            result = calculate(_parse(feature["expression"], numeric))
            values = np.broadcast_to(np.asarray(result, dtype=float), (len(X),)).copy()
            # A deterministic fill prevents train/validation statistics from leaking.
            out[feature["name"]] = np.clip(np.nan_to_num(values, nan=0, posinf=0, neginf=0), -1e15, 1e15)
    return pd.DataFrame(out, index=X.index, dtype="float32")
