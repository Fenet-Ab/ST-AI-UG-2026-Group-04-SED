"""Unit bridging: convert a subtree's units instead of deleting it.

Suppose a subtree has unit d and its context requires unit r. Any product of
powers of the input variables, M = prod_i X_i^(a_i), whose unit equals r - d
(unit vectors add under multiplication) turns the subtree s into s * M with
exactly the required unit. For example, a length L that must become an energy
can be multiplied by a force F, because [F] = energy / length.

The exponents a_i are found in two ways. Products of at most three variables
with small powers are enumerated once per problem. Products of three or four
variables with independent units have exactly one solution for each required
unit, which is obtained from a linear system. A variable is only used in a denominator, or under a root, when its training
values make that operation safe, so a bridge never introduces a new numerical
domain violation.
"""

import heapq
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from .domains import DOMAIN_EPSILON
from .nodes import ConstantNode, OperatorNode, VariableNode
from .tree import ExpressionTree
from .units import (
    dimensions_equal,
    is_dimensionless,
    subtract_dimensions,
)


# Exponent magnitudes enumerated for a product of k variables.
EXPONENT_MENU = {
    1: (0.5, 1.0, 1.5, 2.0, 3.0, 4.0),
    2: (0.5, 1.0, 1.5, 2.0, 3.0, 4.0),
    3: (0.5, 1.0, 2.0),
}

# Numbers of variables handled by the linear system, and its exponent limit.
SOLVED_SIZES = (3, 4)
MAX_EXPONENT = 4.0

# Products kept per unit: the cheapest ones, up to this many extra nodes.
EXTRA_NODES = 4
MAX_PRODUCTS_PER_UNIT = 48


def _unit_key(dimension):
    return tuple(int(round(float(v) * 1e6)) for v in dimension)


def _factor_cost(exponent):
    """Nodes needed for one factor plus the operator joining it."""
    magnitude = abs(exponent)
    if magnitude == 1.0:
        return 2
    if magnitude in (2.0, 0.5):
        return 3
    return 4


def _power(index, magnitude):
    variable = VariableNode(index)
    if magnitude == 1.0:
        return variable
    if magnitude == 2.0:
        return OperatorNode("square", [variable])
    if magnitude == 0.5:
        return OperatorNode("sqrt", [variable])
    return OperatorNode("^", [variable, ConstantNode(magnitude)])


def _depth(node):
    return ExpressionTree(node).depth()


def _balanced_product(factors):
    """Multiply factors so that the resulting tree is as shallow as possible."""
    heap = [(_depth(node), order, node) for order, node in enumerate(factors)]
    heapq.heapify(heap)
    order = len(heap)
    while len(heap) > 1:
        depth_a, _, a = heapq.heappop(heap)
        depth_b, _, b = heapq.heappop(heap)
        node = OperatorNode("*", [b, a])
        heapq.heappush(heap, (max(depth_a, depth_b) + 1, order, node))
        order += 1
    return heap[0][2]


def build_product(powers, multiplicand=None):
    """Build multiplicand * prod X_i^a_i from (index, exponent) pairs."""
    numerator = [] if multiplicand is None else [multiplicand]
    numerator += [_power(i, a) for i, a in powers if a > 0]
    denominator = [_power(i, -a) for i, a in powers if a < 0]

    if not numerator:
        numerator = [ConstantNode(1.0)]

    top = _balanced_product(numerator)
    if not denominator:
        return top
    return OperatorNode("/", [top, _balanced_product(denominator)])


@lru_cache(maxsize=16)
def _product_table(variable_dimensions, divisible, rootable):
    """Map each reachable unit to its cheapest products of variables."""
    usable = [
        i for i, dimension in enumerate(variable_dimensions)
        if not is_dimensionless(dimension)
    ]

    def exponents(index, magnitudes):
        for magnitude in magnitudes:
            fractional = magnitude != round(magnitude)
            if fractional and not rootable[index]:
                continue
            yield magnitude
            if divisible[index]:
                yield -magnitude

    found = {}
    for count, magnitudes in EXPONENT_MENU.items():
        for indices in combinations(usable, count):
            choices = [tuple(exponents(i, magnitudes)) for i in indices]
            units = [
                {a: tuple(a * v for v in variable_dimensions[i]) for a in options}
                for i, options in zip(indices, choices)
            ]
            for powers in product(*choices):
                unit = tuple(
                    map(sum, zip(*(u[a] for u, a in zip(units, powers))))
                )
                cost = sum(_factor_cost(a) for a in powers)
                found.setdefault(_unit_key(unit), []).append(
                    (cost, tuple(zip(indices, powers)))
                )

    return {key: _cheapest(products) for key, products in found.items()}


def _cheapest(products):
    """Keep the cheapest distinct products, in a reproducible order."""
    ordered = sorted(set(products))
    if not ordered:
        return ()
    limit = ordered[0][0] + EXTRA_NODES
    return tuple(
        item for item in ordered if item[0] <= limit
    )[:MAX_PRODUCTS_PER_UNIT]


@lru_cache(maxsize=16)
def _independent_systems(variable_dimensions):
    """Return (indices, unit matrix, pseudo-inverse) for independent subsets."""
    usable = [
        i for i, dimension in enumerate(variable_dimensions)
        if not is_dimensionless(dimension)
    ]
    systems = []
    for count in SOLVED_SIZES:
        for indices in combinations(usable, count):
            units = np.array([variable_dimensions[i] for i in indices]).T
            if np.linalg.matrix_rank(units) == count:
                systems.append((indices, units, np.linalg.pinv(units)))
    return systems


@lru_cache(maxsize=4096)
def _products_for_unit(variable_dimensions, divisible, rootable, dimension):
    """Return the cheapest products of variables with the given unit."""
    products = list(
        _product_table(variable_dimensions, divisible, rootable).get(
            _unit_key(dimension), ()
        )
    )

    for indices, units, inverse in _independent_systems(variable_dimensions):
        exact = inverse @ np.array(dimension)
        powers = np.round(2.0 * exact) / 2.0
        if (
            np.any(powers == 0.0)
            or np.any(np.abs(powers) > MAX_EXPONENT)
            or np.max(np.abs(units @ powers - dimension)) > 1e-6
        ):
            continue
        if any(
            (a < 0 and not divisible[i]) or (a % 1.0 and not rootable[i])
            for i, a in zip(indices, powers)
        ):
            continue
        powers = tuple(float(a) for a in powers)
        products.append(
            (sum(_factor_cost(a) for a in powers), tuple(zip(indices, powers)))
        )

    return _cheapest(products)


class UnitBridge:
    """Finds unit-converting products for one problem's input variables."""

    def __init__(self, variable_dimensions, X=None):
        self.variable_dimensions = tuple(variable_dimensions)
        count = len(self.variable_dimensions)

        if X is None:
            self._divisible = self._rootable = (True,) * count
        else:
            self._divisible = tuple(
                bool(v) for v in np.all(np.abs(X) > DOMAIN_EPSILON, axis=0)
            )
            self._rootable = tuple(bool(v) for v in np.all(X >= 0, axis=0))

    def products(self, dimension):
        """Return (cost, powers) pairs whose unit equals dimension."""
        return _products_for_unit(
            self.variable_dimensions,
            self._divisible,
            self._rootable,
            tuple(dimension),
        )

    def can_reach(self, dimension):
        """Return whether some expression can have the given unit safely.

        A dimensionless result is always reachable through a constant.
        """
        return not any(dimension) or bool(self.products(dimension))

    def convert(self, node, dimension, required, max_height, rng):
        """Return node converted to the required unit, or None.

        The result contains node and is at most max_height deep. Among the
        products that fit, a cheap one is drawn with rng.
        """
        if dimensions_equal(dimension, required):
            return node if _depth(node) <= max_height else None

        if isinstance(node, VariableNode):
            # Multiplying X_i by a product containing 1/X_i would cancel it,
            # so choose a product of the required unit that contains X_i.
            products = [
                item for item in self.products(required)
                if any(i == node.index for i, _ in item[1])
            ]
            attach = build_product
        else:
            products = self.products(
                subtract_dimensions(required, dimension)
            )

            def attach(powers):
                return self._multiply_inside(node, powers, max_height)

        # Products are sorted by cost, so the search stops one node above the
        # cheapest product that fits.
        options = []
        cheapest = None
        for cost, powers in products:
            if cheapest is not None and cost > cheapest + 1:
                break
            candidate = attach(powers)
            if candidate is None or _depth(candidate) > max_height:
                continue
            if cheapest is None:
                cheapest = cost
            options.append(candidate)

        if not options:
            return None

        return ExpressionTree(rng.choice(options)).copy().root

    def _multiply_inside(self, node, powers, max_height):
        """Multiply node by a product, at the root or inside its factors.

        a * b * M equals (a * M) * b, so when the root has no spare depth the
        product is attached to the shallower factor instead.
        """
        candidate = build_product(powers, multiplicand=node)
        if _depth(candidate) <= max_height:
            return candidate

        if not isinstance(node, OperatorNode) or max_height < 1:
            return None

        if node.operator == "*":
            for slot in sorted((0, 1), key=lambda i: _depth(node.children[i])):
                inner = self._multiply_inside(
                    node.children[slot], powers, max_height - 1
                )
                if inner is not None:
                    children = list(node.children)
                    children[slot] = inner
                    return OperatorNode("*", children)

        elif node.operator == "/":
            inner = self._multiply_inside(
                node.children[0], powers, max_height - 1
            )
            if inner is not None:
                return OperatorNode("/", [inner, node.children[1]])

        return None
