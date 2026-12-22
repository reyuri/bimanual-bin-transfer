"""Pack data/*.csv into docs/episodes.js so the explorer works on GitHub Pages and offline."""
import json
import sys

if __package__:
    from .evaluate import ROOT, read, references, strict, verify
else:
    from evaluate import ROOT, read, references, strict, verify

EVENTS = ("grasp_s", "lift_s", "rest_s", "release_s", "retract_s")


def pack():
    rows = verify()
    _, paired, _ = references(rows)
    key = ("kg", "condition", "case", "slot")
    times = {tuple(r[k] for k in key): [float(r[e]) if r[e] else None for e in EVENTS]
             for r in read("stage_events.csv")}
    final = [dict(kg=int(r["kg"]), set=r["condition"], case=r["case"], slot=int(r["slot"]), h=int(r["height_mm"]),
                  ok=int(strict(r)), bad=int(r["illegal_substeps"]), stable=float(r["stable_s"]), place=int(r["place_steps"]),
                  gate=int(r["gate_rejects"]), n=int(r["steps"]), touch=r["first_contact"], t=times[tuple(r[k] for k in key)]) for r in rows]
    before = {f'{r["system"]}|{r["kg"]}|{r["case"]}': [int(strict(r)), int(r["illegal_substeps"]), int(r["steps"])] for r in paired}
    swap = [dict(kg=int(r["kg"]), case=r["case"], slot=int(r["slot"]), h=int(r["height_mm"]), was=int(r["base_strict"]),
                 hit=int(r["base_illegal"]), steps=int(r["base_steps"]), ok=int(r["harness_strict"]), place=int(r["place_steps"]),
                 gate=int(r["gate_rejects"]), re=int(r["regrasps"])) for r in read("policy_swap.csv")]
    return "window.EPISODES=" + json.dumps(dict(final=final, before=before, swap=swap), separators=(",", ":")) + ";\n"


if __name__ == "__main__":
    target = ROOT / "docs" / "episodes.js"
    text = pack()
    if "--check" in sys.argv:
        sys.exit(0 if target.read_text(encoding="utf-8") == text else "docs/episodes.js is stale")
    target.write_bytes(text.encode())
    print("wrote", target.name, len(text))
