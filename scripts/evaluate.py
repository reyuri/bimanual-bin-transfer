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


def verify():
    rows = read("rollouts.csv")
    seen = set()
    for row in rows:
        key = tuple(row[k] for k in ("kg", "condition", "case", "slot"))
        if key in seen or strict(row) != int(row["strict"]):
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
    return rows


def report(rows):
    refs = read("baselines.csv")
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
    heavy = [r for r in rows if r["kg"] == "10"]
    for h in ("400", "540", "680"):
        subset = [r for r in heavy if r["height_mm"] == h]
        print(f"10 kg / {h} mm: {sum(map(strict, subset))}/{len(subset)}")
    print("First illegal contact:", dict(Counter(r["first_contact"] for r in heavy if not strict(r))))


if __name__ == "__main__":
    report(verify())
