"""Interval estimates and paired tests for the archived scores. Standard library only.

Three seeds on one scene are not three independent scenes, so static scores carry a
scene-level bootstrap interval next to the usual binomial one.
"""
from collections import defaultdict
from math import comb, sqrt

if __package__:
    from .evaluate import read, references, strict, verify
else:
    from evaluate import read, references, strict, verify


def wilson(hits, n, z=1.959964):
    """Two-sided 95% Wilson interval for independent trials."""
    if not 0 <= hits <= n or n < 1:
        raise ValueError("Invalid counts")
    p, d = hits / n, 1 + z*z/n
    mid = (p + z*z/(2*n)) / d
    half = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return max(0., mid-half), min(1., mid+half)


def mcnemar(gained, lost):
    """Exact two-sided McNemar p-value from the discordant pairs."""
    n = gained + lost
    if not n:
        return 1.
    tail = sum(comb(n, k) for k in range(min(gained, lost) + 1)) / 2**n
    return min(1., 2*tail)


def by_scene(records):
    """Exact scene-level bootstrap interval. Every seed of a drawn scene stays together.

    Drawing n scenes with replacement convolves the per-scene pass counts n times,
    so no random resampling is needed. Every scene must have the same trial count.
    """
    scenes = defaultdict(list)
    for scene, ok in records:
        scenes[scene].append(bool(ok))
    trials = {len(v) for v in scenes.values()}
    if len(trials) != 1:
        raise ValueError("Scenes need equal trial counts")
    n, each = len(scenes), trials.pop()
    share = [sum(sum(v) == k for v in scenes.values()) / n for k in range(each + 1)]
    pmf = [1.]
    for _ in range(n):
        pmf = [sum(share[k] * pmf[i-k] for k in range(each + 1) if 0 <= i-k < len(pmf))
               for i in range(len(pmf) + each)]
    total, out = 0., []
    for hits, mass in enumerate(pmf):
        total += mass
        if len(out) < 1 and total >= .025 or len(out) == 1 and total >= .975:
            out.append(hits / (n*each))
    return tuple(out)


def scene_pairs(triples):
    """Collapse seeds and conditions. Count scenes that only improved or only regressed."""
    delta = defaultdict(lambda: [0, 0])
    for scene, before, after in triples:
        delta[scene][0] += after and not before
        delta[scene][1] += before and not after
    return (sum(g > 0 and not l for g, l in delta.values()),
            sum(l > 0 and not g for g, l in delta.values()), len(delta))


def swap():
    """Same 40 scenes and seed slots, two policies, with and without the harness."""
    rows = read("policy_swap.csv")
    out = {}
    for kg in ("2", "5"):
        sub = [r for r in rows if r["kg"] == kg]
        base = [(r["case"], r["base_strict"] == "1") for r in sub]
        full = [(r["case"], r["harness_strict"] == "1") for r in sub]
        pairs = [(a, b) for (_, a), (_, b) in zip(base, full)]
        seeds = defaultdict(set)
        for case, ok in base:
            seeds[case].add(ok)
        won, worse, _ = scene_pairs((c, a, b) for (c, a), (_, b) in zip(base, full))
        out[kg] = dict(scene_gained=won, scene_lost=worse,
                       n=len(sub), base=sum(ok for _, ok in base), harness=sum(ok for _, ok in full),
                       gained=pairs.count((False, True)), lost=pairs.count((True, False)),
                       base_ci=by_scene(base), scenes=len(seeds),
                       unanimous=sum(len(v) == 1 for v in seeds.values()),
                       regrasps=(sum(int(r["regrasps"]) for r in sub),
                                 sum(int(r["regrasps_ok"]) for r in sub)))
    return out


def paired(kg):
    _, base, final = references(verify())
    triples = [(r["case"].rsplit("_", 1)[0], strict(r), strict(final[kg, r["condition"], r["case"]]))
               for r in base if r["kg"] == kg and r["system"] == "R1"]
    pairs = [t[1:] for t in triples]
    return pairs.count((False, True)), pairs.count((True, False)), scene_pairs(triples)


def pct(ci):
    return "[{:.1f}, {:.1f}]".format(*(100*v for v in ci))


def main():
    rows = verify()
    print("R1 vs R1 + FastHarness, paired trials (35 scenes, two conditions each)")
    for kg in ("2", "5"):
        gained, lost, (won, worse, scenes) = paired(kg)
        print(f"  {kg} kg  trials +{gained}/-{lost}  scenes +{won}/-{worse} of {scenes}"
              f"  scene-level exact p={mcnemar(won, worse):.1e}")
    print("Full system, static set (95% intervals, %)")
    for kg in ("2", "5", "10"):
        sub = [r for r in rows if r["kg"] == kg and r["condition"] == "static"]
        hits, solid = sum(map(strict, sub)), 0
        for case in {r["case"] for r in sub}:
            solid += all(strict(r) for r in sub if r["case"] == case)
        ci = wilson(40, 40) if solid == 40 else by_scene((r["case"], strict(r)) for r in sub)
        print(f"  {kg:>2} kg  {hits}/{len(sub)}  scenes passing every seed {solid}/40  by scene {pct(ci)}")
    print("Policy swap: visual-head policy without Route 1")
    for kg, r in swap().items():
        print(f"  {kg} kg  {r['base']}/{r['n']} -> {r['harness']}/{r['n']}"
              f"  scenes +{r['scene_gained']}/-{r['scene_lost']}"
              f"  scene-level exact p={mcnemar(r['scene_gained'], r['scene_lost']):.1e}"
              f"  same verdict on all seeds {r['unanimous']}/{r['scenes']}"
              f"  regrasps {r['regrasps'][1]}/{r['regrasps'][0]}")


if __name__ == "__main__":
    main()
