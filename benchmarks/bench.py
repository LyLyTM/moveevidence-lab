"""Benchmark tables for moveevidence-lab.  Run: python3 -m benchmarks.bench"""

import itertools
import time
from fractions import Fraction as F

from moveevidence.core import Instance, evaluate_under, independent_worlds


def fmt(x):
    return f"{float(x):.4f}"


def table1_trap():
    print("== 1. Sure-winner trap: variance 2500, evidence value 0 ==")
    specs = [
        [(F(1, 2), F(100)), (F(1, 2), F(200))],
        [(F(1, 2), F(0)), (F(1, 2), F(10))],
        [(F(1, 2), F(4)), (F(1, 2), F(8))],
    ]
    inst = Instance(independent_worlds(specs), [1, 1, 1], 2)
    fb = inst.full_belief
    for i in range(3):
        print(f"  item {i}: var={fmt(inst.variance(fb, i))} "
              f"gini={fmt(inst.gini(fb, i))} evpi1={fmt(inst.evpi1(fb, i))}")
    for b in range(4):
        print(f"  B={b} optimal={fmt(inst.optimal(fb, 0, b))} "
              f"evpi={fmt(inst.greedy(fb, 0, b, 'evpi'))} "
              f"variance={fmt(inst.greedy(fb, 0, b, 'variance'))} "
              f"entropy={fmt(inst.greedy(fb, 0, b, 'entropy'))} "
              f"random={fmt(inst.random_value(fb, 0, b))}")


def table2_census():
    print("== 2. Census 1296 instances (n=4, cap=2), B=1 ==")
    cnt = var_sub = ent_sub = 0
    var_loss = ent_loss = F(0)
    for combo in itertools.product(
        [(0, 2), (0, 6), (0, 14), (3, 2), (3, 6), (3, 14)], repeat=4
    ):
        specs = [[(F(1, 2), F(a)), (F(1, 2), F(a + d))] for a, d in combo]
        inst = Instance(independent_worlds(specs), [1] * 4, 2)
        fb = inst.full_belief
        opt = inst.optimal(fb, 0, 1)
        cnt += 1
        vg = inst.greedy(fb, 0, 1, "variance")
        eg = inst.greedy(fb, 0, 1, "entropy")
        if vg < opt:
            var_sub += 1
            var_loss += opt - vg
        if eg < opt:
            ent_sub += 1
            ent_loss += opt - eg
    print(f"  variance-greedy suboptimal {var_sub}/{cnt} "
          f"({var_sub / cnt:.2%}), mean loss {fmt(var_loss / cnt)}")
    print(f"  entropy-greedy  suboptimal {ent_sub}/{cnt} "
          f"({ent_sub / cnt:.2%}), mean loss {fmt(ent_loss / cnt)}")
    print("  evpi-greedy suboptimal 0 (optimal by construction at B=1)")


def table3_capacity():
    print("== 3. Value of one query vs constraint tightness ==")
    specs = [[(F(1, 2), F(0)), (F(1, 2), F(10))]] * 4
    for cap in range(5):
        inst = Instance(independent_worlds(specs), [1] * 4, cap)
        fb = inst.full_belief
        print(f"  cap={cap} best={fmt(inst.best(fb))} "
              f"gain(B=1)={fmt(inst.optimal(fb, 0, 1) - inst.best(fb))}")


def table4_correlation():
    print("== 4. Correlation: same marginals, different evidence value ==")
    worlds = [
        (F(1, 4), (F(f), F(f), F(u2))) for f in (0, 10) for u2 in (4, 6)
    ]
    corr = Instance(worlds, [1, 1, 1], 1)
    specs = [[(F(1, 2), F(0)), (F(1, 2), F(10))]] * 2 + [
        [(F(1, 2), F(4)), (F(1, 2), F(6))]
    ]
    indep = Instance(independent_worlds(specs), [1, 1, 1], 1)
    for name, inst in (("correlated", corr), ("independent", indep)):
        fb = inst.full_belief
        print(f"  {name}: " + " ".join(
            f"B={b}:{fmt(inst.optimal(fb, 0, b))}" for b in range(4)))
    worlds = [(F(1, 2), (F(f), F(5), F(f))) for f in (0, 10)]
    proxy = Instance(worlds, [1, 1, 2], 1)
    fb = proxy.full_belief
    print(f"  unallocatable proxy item: evpi1={fmt(proxy.evpi1(fb, 2))} "
          f"= evpi1 of the item it signals ({fmt(proxy.evpi1(fb, 0))})")


def table5_diminishing():
    print("== 5. Diminishing returns of budget: census 256 ==")
    viol = tot = 0
    example = None
    for combo in itertools.product([(0, 2), (0, 6), (3, 6), (3, 14)], repeat=4):
        specs = [[(F(1, 2), F(a)), (F(1, 2), F(a + d))] for a, d in combo]
        inst = Instance(independent_worlds(specs), [1] * 4, 2)
        fb = inst.full_belief
        vals = [inst.optimal(fb, 0, b) for b in range(5)]
        gains = [vals[i + 1] - vals[i] for i in range(4)]
        tot += 1
        if any(gains[i + 1] > gains[i] for i in range(3)):
            viol += 1
            if example is None:
                example = (combo, gains)
    print(f"  marginal gain increases somewhere in {viol}/{tot} instances")
    print(f"  example {example[0]}: gains "
          + ", ".join(fmt(g) for g in example[1]))


def table6_entropy():
    print("== 6. Entropy prefers many outcomes over decisive ones ==")
    specs = [
        [(F(1, 3), F(4)), (F(1, 3), F(5)), (F(1, 3), F(6))],
        [(F(1, 2), F(0)), (F(1, 2), F(9))],
        [(F(1), F(5))],
    ]
    inst = Instance(independent_worlds(specs), [1, 1, 1], 1)
    fb = inst.full_belief
    for i in range(3):
        print(f"  item {i}: gini={fmt(inst.gini(fb, i))} "
              f"var={fmt(inst.variance(fb, i))} evpi1={fmt(inst.evpi1(fb, i))}")
    print(f"  B=1 entropy={fmt(inst.greedy(fb, 0, 1, 'entropy'))} "
          f"variance={fmt(inst.greedy(fb, 0, 1, 'variance'))} "
          f"optimal={fmt(inst.optimal(fb, 0, 1))}")


def table7_cost():
    print("== 7. Query cost: optimal stopping vs fixed budget ==")
    specs = [
        [(F(1, 2), F(100)), (F(1, 2), F(200))],
        [(F(1, 2), F(0)), (F(1, 2), F(10))],
        [(F(1, 2), F(4)), (F(1, 2), F(8))],
    ]
    inst = Instance(independent_worlds(specs), [1, 1, 1], 2)
    fb = inst.full_belief
    for c in [F(0), F(1, 10), F(1, 2), F(1), F(2), F(5)]:
        net, exp_q = inst.optimal_net(fb, 0, c)
        print(f"  cost={fmt(c)} optimal net={fmt(net)} "
              f"E[queries]={fmt(exp_q)} "
              f"variance-greedy B=2 net="
              f"{fmt(inst.greedy(fb, 0, 2, 'variance') - 2 * c)}")


def table8_miscalibration():
    print("== 8. Miscalibrated prior: believed vs true ==")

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
    print(f"  believed evpi1: "
          + ", ".join(fmt(believed.evpi1(believed.full_belief, i))
                      for i in range(3)))
    print(f"  true     evpi1: "
          + ", ".join(fmt(true.evpi1(true.full_belief, i)) for i in range(3)))
    for b in range(3):
        print(f"  B={b} believed-policy under true="
              f"{fmt(evaluate_under(believed, true, b, 'optimal'))} "
              f"oracle={fmt(true.optimal(true.full_belief, 0, b))}")


def table9_scale():
    print("== 9. Exact DP scale (B=3) ==")
    for n in (4, 5, 6, 7):
        specs = [[(F(1, 2), F(0)), (F(1, 2), F(2 * i + 2))] for i in range(n)]
        inst = Instance(independent_worlds(specs), [1] * n, n // 2)
        t0 = time.time()
        inst.optimal(inst.full_belief, 0, 3)
        print(f"  n={n} worlds={len(inst.worlds)} allocs={len(inst.allocs)} "
              f"DP states={inst.states_visited} t={time.time() - t0:.2f}s")


if __name__ == "__main__":
    t0 = time.time()
    for fn in (table1_trap, table2_census, table3_capacity,
               table4_correlation, table5_diminishing, table6_entropy,
               table7_cost, table8_miscalibration, table9_scale):
        fn()
    print(f"total {time.time() - t0:.1f}s")
