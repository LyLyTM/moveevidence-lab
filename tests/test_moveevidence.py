import itertools
import unittest
from fractions import Fraction as F

from moveevidence.core import Instance, evaluate_under, independent_worlds


def trap():
    # Item 0 always wins a slot but its magnitude is hugely uncertain;
    # items 1 and 2 compete for the second slot.
    specs = [
        [(F(1, 2), F(100)), (F(1, 2), F(200))],
        [(F(1, 2), F(0)), (F(1, 2), F(10))],
        [(F(1, 2), F(4)), (F(1, 2), F(8))],
    ]
    return Instance(independent_worlds(specs), [1, 1, 1], 2)


class TestTrap(unittest.TestCase):
    def test_sure_winner_has_variance_but_no_value(self):
        inst = trap()
        fb = inst.full_belief
        self.assertEqual(inst.variance(fb, 0), F(2500))
        self.assertEqual(inst.evpi1(fb, 0), F(0))
        self.assertEqual(inst.evpi1(fb, 1), F(2))
        self.assertEqual(inst.evpi1(fb, 2), F(1, 2))

    def test_variance_greedy_wastes_first_query(self):
        inst = trap()
        fb = inst.full_belief
        self.assertEqual(inst.best(fb), F(156))
        self.assertEqual(inst.greedy(fb, 0, 1, "variance"), F(156))
        self.assertEqual(inst.greedy(fb, 0, 1, "evpi"), F(158))
        self.assertEqual(inst.optimal(fb, 0, 1), F(158))
        self.assertEqual(inst.optimal(fb, 0, 2), F(158))
        self.assertEqual(inst.greedy(fb, 0, 2, "variance"), F(158))


class TestCensus(unittest.TestCase):
    def test_variance_greedy_suboptimal_rate(self):
        # n=4, capacity 2, two-point priors on a 6-point grid: 1296 instances.
        cnt = var_sub = evpi_sub = 0
        total_loss = F(0)
        for combo in itertools.product(
            [(0, 2), (0, 6), (0, 14), (3, 2), (3, 6), (3, 14)], repeat=4
        ):
            specs = [[(F(1, 2), F(a)), (F(1, 2), F(a + d))] for a, d in combo]
            inst = Instance(independent_worlds(specs), [1] * 4, 2)
            fb = inst.full_belief
            opt = inst.optimal(fb, 0, 1)
            cnt += 1
            if inst.greedy(fb, 0, 1, "variance") < opt:
                var_sub += 1
                total_loss += opt - inst.greedy(fb, 0, 1, "variance")
            if inst.greedy(fb, 0, 1, "evpi") < opt:
                evpi_sub += 1
        self.assertEqual(cnt, 1296)
        self.assertEqual(var_sub, 238)
        # With one query, one-step EVPI greedy is optimal by construction.
        self.assertEqual(evpi_sub, 0)
        self.assertEqual(total_loss / cnt, F(275, 1296))

    def test_diminishing_returns_can_fail(self):
        # Marginal value of the optimal budget need not decrease: queries
        # can be complements.  96 of 256 grid instances violate it.
        viol = tot = 0
        for combo in itertools.product(
            [(0, 2), (0, 6), (3, 6), (3, 14)], repeat=4
        ):
            specs = [[(F(1, 2), F(a)), (F(1, 2), F(a + d))] for a, d in combo]
            inst = Instance(independent_worlds(specs), [1] * 4, 2)
            fb = inst.full_belief
            vals = [inst.optimal(fb, 0, b) for b in range(5)]
            gains = [vals[i + 1] - vals[i] for i in range(4)]
            tot += 1
            if any(gains[i + 1] > gains[i] for i in range(3)):
                viol += 1
        self.assertEqual((viol, tot), (96, 256))


class TestConstraintAndCorrelation(unittest.TestCase):
    def test_evidence_value_vanishes_at_extreme_capacity(self):
        specs = [[(F(1, 2), F(0)), (F(1, 2), F(10))]] * 4
        gains = []
        for cap in range(5):
            inst = Instance(independent_worlds(specs), [1] * 4, cap)
            fb = inst.full_belief
            gains.append(inst.optimal(fb, 0, 1) - inst.best(fb))
        self.assertEqual(gains, [F(0), F(5, 2), F(5, 2), F(5, 2), F(0)])

    def test_correlation_makes_second_query_worthless(self):
        worlds = [
            (F(1, 4), (F(f), F(f), F(u2)))
            for f in (0, 10)
            for u2 in (4, 6)
        ]
        corr = Instance(worlds, [1, 1, 1], 1)
        specs = [[(F(1, 2), F(0)), (F(1, 2), F(10))]] * 2 + [
            [(F(1, 2), F(4)), (F(1, 2), F(6))]
        ]
        indep = Instance(independent_worlds(specs), [1, 1, 1], 1)
        # Same marginals, same one-query value...
        self.assertEqual(corr.optimal(corr.full_belief, 0, 1), F(15, 2))
        self.assertEqual(indep.optimal(indep.full_belief, 0, 1), F(15, 2))
        # ...but under correlation one query resolves both contenders.
        self.assertEqual(corr.optimal(corr.full_belief, 0, 2), F(15, 2))
        self.assertEqual(indep.optimal(indep.full_belief, 0, 2), F(35, 4))

    def test_unallocatable_proxy_can_be_as_valuable_as_the_item(self):
        # Item 2 cannot fit (weight 2 > capacity 1) but perfectly signals
        # item 0 through a shared factor.
        worlds = [(F(1, 2), (F(f), F(5), F(f))) for f in (0, 10)]
        inst = Instance(worlds, [1, 1, 2], 1)
        fb = inst.full_belief
        self.assertEqual(inst.evpi1(fb, 2), inst.evpi1(fb, 0))
        self.assertEqual(inst.evpi1(fb, 2), F(5, 2))


class TestEntropyVsVariance(unittest.TestCase):
    def test_entropy_prefers_many_outcomes_over_decisive_ones(self):
        specs = [
            [(F(1, 3), F(4)), (F(1, 3), F(5)), (F(1, 3), F(6))],
            [(F(1, 2), F(0)), (F(1, 2), F(9))],
            [(F(1), F(5))],
        ]
        inst = Instance(independent_worlds(specs), [1, 1, 1], 1)
        fb = inst.full_belief
        self.assertGreater(inst.gini(fb, 0), inst.gini(fb, 1))
        self.assertEqual(inst.greedy(fb, 0, 1, "entropy"), F(16, 3))
        self.assertEqual(inst.greedy(fb, 0, 1, "variance"), F(7))
        self.assertEqual(inst.optimal(fb, 0, 1), F(7))


class TestCostAndMiscalibration(unittest.TestCase):
    def test_optimal_stopping(self):
        inst = trap()
        fb = inst.full_belief
        self.assertEqual(inst.optimal_net(fb, 0, F(0)), (F(158), F(2)))
        self.assertEqual(inst.optimal_net(fb, 0, F(1, 2)), (F(315, 2), F(1)))
        self.assertEqual(inst.optimal_net(fb, 0, F(5)), (F(156), F(0)))

    def test_wrong_prior_hurts_commit_more_than_queries(self):
        def mk(p0, p1):
            ws = []
            for a in (0, 20):
                for b in (0, 10):
                    pa = p0 if a else 1 - p0
                    pb = p1 if b else 1 - p1
                    ws.append((pa * pb, (F(a), F(b), F(6))))
            return Instance(ws, [1, 1, 1], 1)

        believed = mk(F(1, 2), F(1, 2))
        true = mk(F(1, 20), F(9, 10))
        # Committing under the believed prior: true value 1 vs oracle 9.
        self.assertEqual(evaluate_under(believed, true, 0, "optimal"), F(1))
        self.assertEqual(true.best(true.full_belief), F(9))
        # One query under the wrong prior still trails the oracle badly.
        self.assertEqual(
            evaluate_under(believed, true, 1, "optimal"), F(67, 10)
        )
        self.assertEqual(true.optimal(true.full_belief, 0, 1), F(48, 5))


if __name__ == "__main__":
    unittest.main()
