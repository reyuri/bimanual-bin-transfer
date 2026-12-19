"""Re-score the exported rollouts. Python 3.9+, standard library only."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def strict(row):
    return (int(row["error"]) == 0 and int(row["steps"]) == 800
            and int(row["protocol"]) == 1 and int(row["illegal_substeps"]) == 0
            and float(row["stable_s"]) >= 2.0 - 1e-8)


def check_terminal(row):
    if not (0 <= int(row["steps"]) <= 800 and int(row["illegal_substeps"]) >= 0
            and 0 <= float(row["stable_s"]) <= int(row["steps"])/25 + 1e-6
            and all(row[k] in {"0", "1"} for k in ("error", "protocol", "strict"))
            and strict(row) == int(row["strict"])):
        raise ValueError(f"Invalid terminal metrics for {row['case']}")


def verify(rows=None):
    rows = read("rollouts.csv") if rows is None else rows
    seen = set()
    for row in rows:
        key = tuple(row[k] for k in ("kg", "condition", "case", "slot"))
        check_terminal(row)
        if key in seen or not 0 <= int(row["place_steps"]) <= int(row["steps"]):
            raise ValueError(f"Duplicate or score mismatch: {key}")
        seen.add(key)
    expected = {(k, c): n for k in ("2", "5", "10")
                for c, n in (("static", 120), ("none", 35), ("after", 35))
                if k != "10" or c == "static"}
    if Counter((r["kg"], r["condition"]) for r in rows) != expected:
        raise ValueError("Unexpected evaluation split")
    for kg in ("2", "5", "10"):
        slots = [{r["case"] for r in rows if r["kg"] == kg and
                  r["condition"] == "static" and r["slot"] == s} for s in "123"]
        if len(slots[0]) != 40 or not slots[0] == slots[1] == slots[2]:
            raise ValueError("Static case sets do not match")
        for case in slots[0]:
            sub = [r for r in rows if r["kg"] == kg and r["case"] == case]
            if len({r["seed"] for r in sub}) != 3 or len({r["height_mm"] for r in sub}) != 1:
                raise ValueError(f"Duplicate seed or inconsistent scene: {case}")
    for kg in ("2", "5"):
        pairs = {c: {(r["case"].rsplit("_", 1)[0], r["height_mm"], r["seed"])
                     for r in rows if r["kg"] == kg and r["condition"] == c}
                 for c in ("none", "after")}
        if pairs["none"] != pairs["after"] or len(pairs["none"]) != 35:
            raise ValueError("Stationary controls and shifted cases do not match")
    return rows


def references(rows, paired=None):
    """Join by load, scene and condition. Baseline RNG seeds are unavailable."""
    static = read("baselines.csv")
    expected = {(k, m, s) for k in ("2", "5") for m in ("pi05", "R1")
                for s in "123"} | {("10", "R1", "1")}
    for r in static:
        key = r["kg"], r["system"], r["slot"]
        if (key not in expected or r["condition"] != "static" or int(r["total"]) != 40
                or not 0 <= int(r["strict"]) <= int(r["protocol"]) <= 40):
            raise ValueError(f"Invalid static summary: {key}")
        expected.remove(key)
    if expected:
        raise ValueError("Missing static summaries")
    paired = read("paired_baselines.csv") if paired is None else paired
    fh = {(r["kg"], r["condition"], r["case"]): r for r in rows if r["condition"] != "static"}
    pending = {(model, *key) for key in fh for model in (("R1",) if key[0] == "2" else ("pi05", "R1"))}
    for r in paired:
        check_terminal(r)
        key = r["system"], r["kg"], r["condition"], r["case"]
        if key not in pending or r["height_mm"] != fh[key[1:]]["height_mm"]:
            raise ValueError(f"Unexpected paired record: {key}")
        pending.remove(key)
    if pending:
        raise ValueError("Missing paired cases")
    return static, paired, fh


def report(rows):
    refs, paired, fh = references(rows)
    refs += [dict(r, slot="1", total="1") for r in paired]
    print("kg  split    slot   pi0.5       R1          R1+FH      PLACE steps")
    for kg in ("2", "5", "10"):
        for cond in ("static", "none", "after"):
            for slot in (["1", "all"] if kg == "10" else ["all"]):
                def match(r):
                    return (r["kg"] == kg and r["condition"] == cond and
                            (slot == "all" or r["slot"] == slot))
                group = list(filter(match, rows))
                if not group:
                    continue
                def ref(model):
                    sub = [r for r in refs if match(r) and r["system"] == model]
                    n = sum(int(r["total"]) for r in sub)
                    hits = sum(int(r["strict"]) for r in sub)
                    return f"{hits}/{n}" if n == len(group) else "-"
                score = f"{sum(map(strict, group))}/{len(group)}"
                share = sum(int(r["place_steps"]) for r in group) / sum(int(r["steps"]) for r in group)
                print(f"{kg:>2}  {cond:8} {slot:6} {ref('pi05'):11} {ref('R1'):11} {score:10} {share:.1%}")
    for kg in ("2", "5"):
        pairs = [(strict(r), strict(fh[kg, r["condition"], r["case"]]))
                 for r in paired if r["kg"] == kg and r["system"] == "R1"]
        sub = [r for r in fh.values() if r["kg"] == kg]
        share = sum(int(r["place_steps"]) for r in sub) / sum(int(r["steps"]) for r in sub)
        print(f"{kg} kg matched R1 -> FH: gained={pairs.count((False, True))}, "
              f"lost={pairs.count((True, False))}, gate rejects={sum(int(r['gate_rejects']) for r in sub)}, "
              f"PLACE={share:.1%}")
    heavy = [r for r in rows if r["kg"] == "10"]
    print("10 kg passes by seed slot:", [sum(strict(r) for r in heavy if r["slot"] == s) for s in "123"])
    print("10 kg scenes passing all seeds:", 40-len({r["case"] for r in heavy if not strict(r)}))
    for h in ("400", "540", "680"):
        subset = [r for r in heavy if r["height_mm"] == h]
        print(f"10 kg / {h} mm: {sum(map(strict, subset))}/{len(subset)}")
    print("First illegal contact:", dict(Counter(r["first_contact"] for r in heavy if not strict(r))))


if __name__ == "__main__":
    report(verify())
