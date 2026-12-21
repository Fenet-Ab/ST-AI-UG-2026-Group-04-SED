"""Genetic operators for expression trees."""

import random

from ..expression import (
    ConstantNode,
    ExpressionTree,
    OperatorNode,
    PiNode,
    VariableNode,
)
from .initialization import generate_random_tree


def get_node_paths(node, path=()):
    """Return the paths to every node in an expression tree."""

    paths = [path]

    if isinstance(node, OperatorNode):
        for index, child in enumerate(node.children):
<<<<<<< HEAD
            paths.extend(
                get_node_paths(child, path + (index,))
            )
=======
            paths.extend(get_node_paths(child, path + (index,)))
>>>>>>> ee139402ca71ff0a9e4a928710754b496be46eac

    return paths


def replace_subtree(node, path, replacement):
    """Replace the node at path with a new subtree."""

    if not path:
        return replacement

    if isinstance(node, OperatorNode):
        index = path[0]

<<<<<<< HEAD
        new_children = [
            child for child in node.children
        ]
=======
        new_children = [child for child in node.children]
>>>>>>> ee139402ca71ff0a9e4a928710754b496be46eac

        new_children[index] = replace_subtree(
            new_children[index],
            path[1:],
            replacement,
        )

        return OperatorNode(node.operator, new_children)

    raise ValueError("Invalid path: reached a terminal node too early.")


def mutate(
    tree: ExpressionTree,
    n_variables: int,
    max_depth: int = 3,
) -> ExpressionTree:
    """Replace one subtree structurally without perturbing constants."""

    paths = get_node_paths(tree.root)
    path = random.choice(paths)
    remaining_depth = max_depth - len(path)

    if remaining_depth < 0:
        return tree.copy()

    target_node = get_subtree(tree.root, path)

    # Never replace a constant with another random constant.
    if isinstance(target_node, ConstantNode):
        replacement_leaf = (
            VariableNode(random.randrange(n_variables))
            if random.random() < 0.85
            else PiNode()
        )
        new_subtree = ExpressionTree(replacement_leaf)
    else:
        new_subtree = generate_random_tree(
            n_variables=n_variables,
            max_depth=remaining_depth,
            method="grow",
        )

    new_root = replace_subtree(
        tree.copy().root,
        path,
        new_subtree.root,
    )

    mutated_tree = ExpressionTree(new_root)

    if mutated_tree.depth() > max_depth:
        return tree.copy()

    return mutated_tree


def get_subtree(node, path):
    """Get the node located at a given path."""

    current = node

    for index in path:
        current = current.children[index]

    return current


def crossover(
    parent1: ExpressionTree,
    parent2: ExpressionTree,
    max_depth: int = 3,
) -> tuple[ExpressionTree, ExpressionTree]:
    """Exchange randomly selected subtrees between two parents."""

    paths1 = get_node_paths(parent1.root)
    paths2 = get_node_paths(parent2.root)

    path1 = random.choice(paths1)
    path2 = random.choice(paths2)

    root1 = parent1.copy().root
    root2 = parent2.copy().root

    subtree1 = get_subtree(root1, path1)
    subtree2 = get_subtree(root2, path2)

    # Copy exchanged subtrees to avoid sharing mutable nodes.
    replacement1 = ExpressionTree(subtree2).copy().root
    replacement2 = ExpressionTree(subtree1).copy().root

<<<<<<< HEAD
    child1 = ExpressionTree(
        replace_subtree(root1, path1, replacement1)
    )

    child2 = ExpressionTree(
        replace_subtree(root2, path2, replacement2)
    )
=======
    child1 = ExpressionTree(replace_subtree(root1, path1, replacement1))

    child2 = ExpressionTree(replace_subtree(root2, path2, replacement2))
>>>>>>> ee139402ca71ff0a9e4a928710754b496be46eac

    # Reject offspring that exceed the maximum allowed depth.
    if child1.depth() > max_depth:
        child1 = parent1.copy()

    if child2.depth() > max_depth:
        child2 = parent2.copy()

    return child1, child2
