"""Optional figure builder. Requires Pillow and Segoe UI or DejaVu Sans."""
from PIL import Image, ImageDraw, ImageFont
from evaluate import ROOT, references, strict, verify

rows = verify()
_, refs, _ = references(rows)
ink, gray, blue, mint, coral = "#12283e", "#4b6174", "#2865ae", "#007c70", "#bb441f"
im = Image.new("RGB", (1800, 740), "#f3f7fb")
draw = ImageDraw.Draw(im)


def label(x, y, text, size=16, color=ink, bold=False, anchor="lm"):
    try:
        font = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size * 2)
    except OSError:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size * 2)
    draw.text((2*x, 2*y), text, font=font, fill=color, anchor=anchor)


def bar(x, y, w, h, color):
    draw.rounded_rectangle((x*2, y*2, (x+w)*2, (y+h)*2), radius=5, fill=color)


label(28, 29, "5 KG    /    PAIRED TRIALS", 14, blue, True)
label(28, 62, "Strict success by system", 22, ink, True)
label(464, 29, "10 KG    /    STATIC", 14, blue, True)
label(464, 62, "Where the 12 failures occurred", 22, ink, True)
draw.line((867, 48, 867, 682), fill="#cbd9e4", width=2)
for i, (model, name) in enumerate([("pi05", "Base policy"), ("R1", "Visual IK + policy"), ("FH", "+ FastHarness")]):
    y = 105 + i * 74
    source = rows if model == "FH" else refs
    subset = [r for r in source if r["kg"] == "5" and r["condition"] in ("none", "after")
              and r.get("system", "FH") == model]
    n = sum(int(r["strict"]) for r in subset)
    label(28, y, name, 17, ink, True)
    label(402, y, f"{n}/{len(subset)}", 17, ink, True, "rm")
    bar(28, y+20, 374, 15, "#dce6ef")
    bar(28, y+20, 374*n/len(subset), 15, ["#71859b", blue, mint][i])
for i, height in enumerate(["400", "540", "680"]):
    group = [r for r in rows if r["kg"] == "10" and r["height_mm"] == height]
    y = 126 + 74*i
    label(464, y, height + " mm", 15, ink, True)
    for j, case in enumerate(sorted({r["case"] for r in group})):
        for r in group:
            bar(540+18*j, y-19+(int(r["slot"])-1)*14, 14, 10, mint if strict(r) else coral)
    label(870, y, f"{sum(map(strict, group))}/{len(group)}", 16, ink, True, "rm")
label(28, 334, "35 scenes  ×  stationary and shifted trials", 15, gray)
label(464, 334, "Columns = scenes    /    Rows = seeds", 14, gray)
bar(726, 329, 11, 11, mint)
label(744, 334, "Pass", 14, gray)
bar(802, 329, 11, 11, coral)
label(820, 334, "Fail", 14, gray)
im.save(ROOT / "assets" / "results.png")
