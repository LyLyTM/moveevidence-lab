"""Exact toy model of evidence acquisition for constrained allocation.

Inspired by the abstract of arXiv:2612.39396 (MOVE).  This module does not
reproduce the authors' system or numbers; it defines a small model where
every quantity is an exact ``fractions.Fraction`` so mechanisms can be
checked without sampling noise.

Model
-----
- ``n`` items with integer weights; a feasible allocation is a subset whose
  total weight is at most ``capacity`` (a knapsack constraint).
- Item utilities are uncertain.  The prior is a finite set of *worlds*:
  each world is a full utility vector with a rational probability.  Worlds
  may encode correlation between items; independent priors are the special
  case built by :func:`independent_worlds`.
- A *query* (evidence acquisition) reveals one item's utility exactly.
  The posterior is the set of worlds consistent with everything revealed,
  reweighted by Bayes' rule.  A belief state is a bitmask over worlds.
- After at most ``budget`` adaptive queries the allocator commits to the
  feasible allocation with the highest posterior expected utility.
  The value of a policy is the expected realised utility under the prior.

Policies compared
-----------------
- ``optimal``: exact dynamic programming over belief states.
- ``evpi`` greedy: query the item whose one-step expected value of perfect
  information is largest -- the exact analogue of scoring evidence by how
  much it can change which feasible allocation is preferable (the
  allocation-contrast idea), with no smoothing or learned model.
- ``variance`` greedy: query the item with the largest posterior variance
  (pure uncertainty reduction).
- ``entropy`` greedy: query the item with the largest Gini impurity
  ``1 - sum p^2`` of its posterior value distribution (exact rational
  stand-in for entropy, which is not rational).
- ``random``: uniform random unqueried item, expected value exact.
"""

from fractions import Fraction
from itertools import combinations

F = Fraction


def independent_worlds(specs):
    """Build the world list for independent items.

    ``specs[i]`` is a list of ``(probability, value)`` pairs for item ``i``.
    """
    worlds = [(F(1), ())]
    for spec in specs:
        worlds = [
            (p * q, utils + (v,))
            for p, utils in worlds
            for q, v in spec
        ]
    return worlds


class Instance:
    """A constrained-allocation instance with a finite rational prior."""

    def __init__(self, worlds, weights, capacity):
        self.worlds = [(F(p), tuple(F(v) for v in u)) for p, u in worlds]
        self.weights = list(weights)
        self.capacity = capacity
        self.n = len(weights)
        assert all(len(u) == self.n for _, u in self.worlds)
        assert sum(p for p, _ in self.worlds) == 1
        self.allocs = [
            s
            for r in range(self.n + 1)
            for s in combinations(range(self.n), r)
            if sum(weights[i] for i in s) <= capacity
        ]
        # alloc_util[w][a]: utility of allocation a in world w
        self.alloc_util = [
            [sum(u[i] for i in a) for a in self.allocs]
            for _, u in self.worlds
        ]
        self.full_belief = (1 << len(self.worlds)) - 1
        self._best_cache = {}
        self._partition_cache = {}
        self._optimal_cache = {}
        self.states_visited = 0

    # -- belief helpers -------------------------------------------------
    def _members(self, belief):
        return [w for w in range(len(self.worlds)) if belief >> w & 1]

    def posterior(self, belief):
        """List of (probability, utility vector) under the belief."""
        members = self._members(belief)
        tot = sum(self.worlds[w][0] for w in members)
        return [(self.worlds[w][0] / tot, self.worlds[w][1]) for w in members]

    def best(self, belief):
        """Posterior expected utility of the best feasible allocation."""
        if belief not in self._best_cache:
            members = self._members(belief)
            tot = sum(self.worlds[w][0] for w in members)
            self._best_cache[belief] = max(
                sum(self.worlds[w][0] * self.alloc_util[w][a] for w in members)
                / tot
                for a in range(len(self.allocs))
            )
        return self._best_cache[belief]

    def best_alloc(self, belief):
        members = self._members(belief)
        tot = sum(self.worlds[w][0] for w in members)
        return max(
            self.allocs,
            key=lambda a: sum(
                self.worlds[w][0] * sum(self.worlds[w][1][i] for i in a)
                for w in members
            )
            / tot,
        )

    def partition(self, belief, item):
        """Split a belief by the revealed value of ``item``.

        Returns a list of ``(probability, sub_belief)``.
        """
        key = (belief, item)
        if key not in self._partition_cache:
            groups = {}
            for w in self._members(belief):
                groups.setdefault(self.worlds[w][1][item], 0)
                groups[self.worlds[w][1][item]] |= 1 << w
            tot = sum(self.worlds[w][0] for w in self._members(belief))
            self._partition_cache[key] = [
                (
                    sum(
                        self.worlds[w][0]
                        for w in self._members(sub)
                    )
                    / tot,
                    sub,
                )
                for sub in groups.values()
            ]
        return self._partition_cache[key]

    # -- per-item scores --------------------------------------------------
    def variance(self, belief, item):
        post = self.posterior(belief)
        mean = sum(p * u[item] for p, u in post)
        return sum(p * (u[item] - mean) ** 2 for p, u in post)

    def gini(self, belief, item):
        dist = {}
        for p, u in self.posterior(belief):
            dist[u[item]] = dist.get(u[item], F(0)) + p
        return 1 - sum(p * p for p in dist.values())

    def evpi1(self, belief, item):
        """One-step expected value of revealing ``item`` exactly."""
        return (
            sum(p * self.best(sub) for p, sub in self.partition(belief, item))
            - self.best(belief)
        )

    def score(self, belief, item, kind):
        if kind == "variance":
            return self.variance(belief, item)
        if kind == "entropy":
            return self.gini(belief, item)
        if kind == "evpi":
            return self.evpi1(belief, item)
        raise ValueError(kind)

    # -- policies ---------------------------------------------------------
    def optimal(self, belief, queried_mask, budget):
        """Exact DP value with at most ``budget`` further queries."""
        if budget == 0:
            return self.best(belief)
        key = (belief, queried_mask, budget)
        if key not in self._optimal_cache:
            self.states_visited += 1
            value = self.best(belief)
            for i in range(self.n):
                if queried_mask >> i & 1:
                    continue
                cand = sum(
                    p * self.optimal(sub, queried_mask | (1 << i), budget - 1)
                    for p, sub in self.partition(belief, i)
                )
                value = max(value, cand)
            self._optimal_cache[key] = value
        return self._optimal_cache[key]

    def greedy_choice(self, belief, queried_mask, kind):
        cand = [i for i in range(self.n) if not queried_mask >> i & 1]
        if not cand:
            return None
        return max(cand, key=lambda i: (self.score(belief, i, kind), -i))

    def greedy(self, belief, queried_mask, budget, kind):
        if budget == 0:
            return self.best(belief)
        i = self.greedy_choice(belief, queried_mask, kind)
        if i is None:
            return self.best(belief)
        return sum(
            p * self.greedy(sub, queried_mask | (1 << i), budget - 1, kind)
            for p, sub in self.partition(belief, i)
        )

    def random_value(self, belief, queried_mask, budget):
        if budget == 0:
            return self.best(belief)
        cand = [i for i in range(self.n) if not queried_mask >> i & 1]
        if not cand:
            return self.best(belief)
        return sum(
            sum(
                p * self.random_value(sub, queried_mask | (1 << i), budget - 1)
                for p, sub in self.partition(belief, i)
            )
            for i in cand
        ) / len(cand)

    def optimal_net(self, belief, queried_mask, cost):
        """Optimal value when each query costs ``cost`` utility units.

        The allocator may stop querying at any point; returns
        ``(net_value, expected_number_of_queries)`` under the optimal
        stopping/querying policy (ties broken towards stopping).
        """
        best_value = self.best(belief)
        best_queries = F(0)
        for i in range(self.n):
            if queried_mask >> i & 1:
                continue
            parts = [
                self.optimal_net(sub, queried_mask | (1 << i), cost)
                for _, sub in self.partition(belief, i)
            ]
            probs = [p for p, _ in self.partition(belief, i)]
            cand = sum(p * v for p, (v, _) in zip(probs, parts)) - cost
            if cand > best_value:
                best_value = cand
                best_queries = 1 + sum(
                    p * q for p, (_, q) in zip(probs, parts)
                )
        return best_value, best_queries


def evaluate_under(believed, true, budget, kind):
    """Value of a policy chosen under ``believed`` but realised under ``true``.

    Both instances must share the same world utility vectors (same order);
    only the probabilities may differ.  ``kind`` is ``"optimal"`` or a greedy
    score name.  The final allocation is also chosen under the believed
    posterior, so miscalibration hurts twice: wrong queries, wrong commit.
    """
    assert [u for _, u in believed.worlds] == [u for _, u in true.worlds]

    def commit_value(belief):
        alloc = believed.best_alloc(belief)
        members = true._members(belief)
        tot = sum(true.worlds[w][0] for w in members)
        return (
            sum(
                true.worlds[w][0] * sum(true.worlds[w][1][i] for i in alloc)
                for w in members
            )
            / tot
        )

    def rec(belief, queried_mask, budget_left):
        if budget_left == 0:
            return commit_value(belief)
        if kind == "optimal":
            # choose the query the believed-optimal DP would choose
            best_i, best_v = None, believed.best(belief)
            for i in range(believed.n):
                if queried_mask >> i & 1:
                    continue
                cand = sum(
                    p * believed.optimal(sub, queried_mask | (1 << i),
                                          budget_left - 1)
                    for p, sub in believed.partition(belief, i)
                )
                if cand > best_v:
                    best_i, best_v = i, cand
            i = best_i
        else:
            i = believed.greedy_choice(belief, queried_mask, kind)
        if i is None:
            return commit_value(belief)
        return sum(
            p * rec(sub, queried_mask | (1 << i), budget_left - 1)
            for p, sub in true.partition(belief, i)
        )

    return rec(true.full_belief, 0, budget)
