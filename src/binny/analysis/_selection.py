"""Mathematical selection of tomographic bin combinations."""

from __future__ import annotations

import ast
import operator
from functools import cache

import numpy as np

from binny.analysis.composition import align_bin_grids
from binny.analysis.stats import bin_moments
from binny.utils.normalization import integrate_1d
from binny.utils.pairwise_metrics import overlap

_SCORES = {
    "mean_z": "mean",
    "median_z": "median",
    "peak_z": "mode",
    "width": "width_68",
}

_ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_COMPARISONS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def _is_boolean(node):
    """Check whether an expression represents a Boolean condition."""
    return isinstance(node, (ast.Compare, ast.BoolOp)) or (
        isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
    )


def _compile_expression(expression, order, metrics):
    """Compile a restricted mathematical expression into a callable."""
    try:
        tree = ast.parse(expression, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Invalid selection: {expression!r}.") from exc

    def compile_node(node):
        if isinstance(node, ast.Constant):
            if type(node.value) in (int, float):
                return lambda context: node.value

        if isinstance(node, ast.Subscript):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in (*_SCORES, "norm", "indices")
                and isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is int
                and 0 <= node.slice.value < order
            ):
                name = node.value.id
                slot = node.slice.value
                return lambda context: context(name, slot)

        if isinstance(node, ast.BinOp):
            op = _ARITHMETIC.get(type(node.op))
            if op is not None:
                left = compile_node(node.left)
                right = compile_node(node.right)
                return lambda context: op(left(context), right(context))

        if isinstance(node, ast.UnaryOp):
            operand = compile_node(node.operand)

            if isinstance(node.op, ast.USub):
                return lambda context: -operand(context)

            if isinstance(node.op, ast.UAdd):
                return lambda context: +operand(context)

            if isinstance(node.op, ast.Not) and _is_boolean(node.operand):
                return lambda context: not operand(context)

        if isinstance(node, ast.Compare):
            operands = [compile_node(item) for item in [node.left, *node.comparators]]
            ops = [_COMPARISONS.get(type(op)) for op in node.ops]

            if all(op is not None for op in ops):

                def compare(context):
                    values = [item(context) for item in operands]

                    if not all(np.isfinite(value) for value in values):
                        raise FloatingPointError("Undefined comparison.")

                    return all(
                        op(a, b) for op, a, b in zip(ops, values[:-1], values[1:], strict=True)
                    )

                return compare

        if isinstance(node, ast.BoolOp):
            if not all(_is_boolean(item) for item in node.values):
                raise ValueError("Boolean operators require conditions.")

            operands = [compile_node(item) for item in node.values]

            if isinstance(node.op, ast.And):
                return lambda context: all(item(context) for item in operands)

            if isinstance(node.op, ast.Or):
                return lambda context: any(item(context) for item in operands)

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id

            if name == "abs" and len(node.args) == 1 and not node.keywords:
                operand = compile_node(node.args[0])
                return lambda context: abs(operand(context))

            if name == "overlap" and not node.args:
                normalization = "pdf"

                if node.keywords:
                    if (
                        len(node.keywords) != 1
                        or node.keywords[0].arg != "normalization"
                        or not isinstance(node.keywords[0].value, ast.Constant)
                    ):
                        raise ValueError("Invalid overlap arguments.")

                    normalization = node.keywords[0].value.value

                if normalization not in ("pdf", "min_area", "none"):
                    raise ValueError(f"Unknown overlap normalization: {normalization!r}.")

                return lambda context: context("overlap", normalization)

            if name in metrics and not node.args and not node.keywords:
                return lambda context: context(name, None)

        raise ValueError(f"Unsupported selection expression: {ast.unparse(node)!r}.")

    if not _is_boolean(tree):
        raise ValueError("Selection must be a Boolean expression.")

    return compile_node(tree)


def select_combinations(combinations, samples, *, where, metrics=None):
    """Select combinations satisfying mathematical conditions."""
    metrics = {} if metrics is None else dict(metrics)

    reserved = {*_SCORES, "norm", "indices", "overlap", "abs"}

    for name, metric in metrics.items():
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or name in reserved
            or not callable(metric)
        ):
            raise ValueError(f"Invalid custom metric: {name!r}.")

    predicate = _compile_expression(where, len(samples), metrics)

    @cache
    def norm(slot, index):
        sample = samples[slot]
        return integrate_1d(sample.z, sample.bins[index])

    @cache
    def moments(slot, index):
        sample = samples[slot]

        if norm(slot, index) == 0.0:
            return dict.fromkeys(_SCORES.values(), np.nan)

        return bin_moments(sample.z, sample.bins[index])

    @cache
    def aligned_curves():
        z, *curves = align_bin_grids(
            *(item for sample in samples for item in (sample.z, sample.bins))
        )
        return z, curves

    def keep(indices):
        @cache
        def context(name, argument):
            if name == "indices":
                return indices[argument]

            if name == "norm":
                return norm(argument, indices[argument])

            if name in _SCORES:
                return moments(argument, indices[argument])[_SCORES[name]]

            z, curves = aligned_curves()
            selected = [mapping[i] for mapping, i in zip(curves, indices, strict=True)]

            if name == "overlap":
                return overlap(z, *selected, normalization=argument)

            return float(metrics[name](z, *selected))

        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                result = predicate(context)
        except (FloatingPointError, ZeroDivisionError, OverflowError):
            return False

        if not isinstance(result, (bool, np.bool_)):
            raise ValueError("Selection must evaluate to a Boolean.")

        return result

    return [indices for indices in combinations if keep(indices)]
