"""Collision free joint space planning (bidirectional RRT).

Units: radians. A path is a list of joint vectors joined by straight lines.
"""

import numpy as np

import collision
import config
import ik

STEP = 0.35         # largest tree extension, rad
RESOLUTION = 0.03   # collision check spacing along an edge, rad


def is_free(model, q):
    return not collision.check_configuration(
        model.robot, q, model.obstacles, model.tool, model.margin)


def edge_is_free(model, a, b):
    count = max(int(np.ceil(np.max(np.abs(b - a)) / RESOLUTION)), 1)
    return all(is_free(model, a + (b - a) * s)
            for s in np.linspace(0.0, 1.0, count + 1)[1:])


def goal_configurations(model, target, attempts=30, wanted=6):
    """Distinct collision free IK solutions, closest to the current q first."""
    rng = np.random.default_rng(0)
    limits = np.asarray(config.ROBOT.joint_limits)
    goals = []
    for attempt in range(attempts):
        seed = model.q if attempt == 0 else rng.uniform(-limits, limits)
        result = ik.inverse_kinematics(
            model.robot, target, q0=seed, tool=model.tool,
            restarts=0, max_iterations=80)
        if (result.success and is_free(model, result.q)
                and all(np.max(np.abs(result.q - g)) > 0.1 for g in goals)):
            goals.append(result.q)
        yield None
        if len(goals) >= wanted:
            break
    return sorted(goals, key=lambda g: np.linalg.norm(g - model.q))


def _extend(model, tree, sample):
    """Grow the tree one step towards the sample. Returns the new index."""
    nodes, parents = tree
    near = int(np.argmin(np.linalg.norm(np.array(nodes) - sample, axis=1)))
    delta = sample - nodes[near]
    largest = np.max(np.abs(delta))
    if largest < 1e-9:
        return near
    new = nodes[near] + delta * min(1.0, STEP / largest)
    if not edge_is_free(model, nodes[near], new):
        return None
    nodes.append(new)
    parents.append(near)
    return len(nodes) - 1


def _branch(tree, index):
    """Nodes from the root of the tree to the given index."""
    nodes, parents = tree
    path = []
    while index is not None:
        path.append(nodes[index])
        index = parents[index]
    return path[::-1]


def _shortcut(model, path, rng, attempts=60):
    """Remove detours by joining random pairs of nodes."""
    for _ in range(attempts):
        if len(path) <= 2:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i > 1 and edge_is_free(model, path[i], path[j]):
            path = path[:i + 1] + path[j:]
        yield None
    return path


def plan(model, target, iterations=4000, seed=0):
    """Generator: yields None while working, returns the list of waypoints.

    'target' is a tool pose (SE3) or a joint vector (numpy array).
    """
    if isinstance(target, np.ndarray):
        goals = [target] if is_free(model, target) else []
    else:
        goals = yield from goal_configurations(model, target)
    if not goals:
        raise RuntimeError("target is unreachable or in collision")
    start = model.q
    for goal in goals:
        if edge_is_free(model, start, goal):
            return [start, goal]

    rng = np.random.default_rng(seed)
    limits = np.asarray(config.ROBOT.joint_limits)
    trees = [([start], [None]), (list(goals), [None] * len(goals))]

    for iteration in range(iterations):
        side = iteration % 2
        grow, other = trees[side], trees[1 - side]
        new = _extend(model, grow, rng.uniform(-limits, limits))
        if new is not None:
            point = grow[0][new]
            # Connect the other tree towards the new node
            while True:
                reached = _extend(model, other, point)
                if reached is None:
                    break
                if np.max(np.abs(other[0][reached] - point)) < 1e-6:
                    ends = [None, None]
                    ends[side], ends[1 - side] = new, reached
                    path = (_branch(trees[0], ends[0])
                            + _branch(trees[1], ends[1])[::-1][1:])
                    return (yield from _shortcut(model, path, rng))
                yield None
        yield None
    raise RuntimeError("planner found no path")