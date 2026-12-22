"""Build every README figure from data/*.csv. The anchor panel runs the MuJoCo fixture.

    python scripts/figures.py            # all figures
    python scripts/figures.py results    # one figure
"""
import sys

import numpy as np

from evaluate import ROOT, read, references, strict, verify
from stats import wilson
from style import arrow, box, render, title

sys.path.insert(0, str(ROOT))
ROWS = verify()


def system(fig, c, t):
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 12), ylim=(0, 5.5))
    ax.axis("off")
    ax.text(.3, 5.2, t("训练闭环", "TRAINING LOOP"), fontsize=10.5, color=c["c"], fontweight="bold", va="center")
    ax.text(.3, 2.62, t("执行闭环 · 25 Hz", "EXECUTION LOOP · 25 Hz"), fontsize=10.5, color=c["a"], fontweight="bold", va="center")
    w, h, y1, y2 = 2.5, 1.25, 3.6, 1.0
    xs = [.3, 3.27, 6.23, 9.2]
    top = [(t("MuJoCo 物理仿真", "MuJoCo physics"), [t("20 DoF 本体 · 三档货架", "20-DoF robot · 3 shelves"), t("800 Hz 回放验收", "800 Hz replay checks")]),
           (t("专家与纠错轨迹", "Expert + corrections"), [t("失败前快照重新规划", "Replan before the failure"), t("回放合格才入库", "Admit only after replay")]),
           (t("π0.5 流匹配微调", "π0.5 flow matching"), [t("冻结视觉语言主干", "Frozen VLM backbone"), t("更新 18 层动作专家", "18-layer action expert")]),
           (t("冻结策略权重", "Frozen checkpoint"), [t("H40 动作块", "40-step action chunk"), t("相对上一拍下发指令", "Relative to last command")])]
    low = [(t("严格判分", "Strict scoring"), [t("800 拍 · 零非法接触", "800 ticks · no bad contact"), t("末态稳定 ≥ 2 s", "Stable for 2 s or more")]),
           ("FastHarness", [t("预演 · 监测 · 恢复", "Preview · monitor · recover"), t("主动放置", "Active placement")]),
           ("Route 1", [t("角点定位 + 双臂 IK", "Corner pose + bimanual IK"), t("抓稳后逐步交接", "Blend out after lift")]),
           (t("三路 RGB + 本体状态", "3 RGB views + joint state"), [t("头部与双腕相机", "Head and wrist cameras"), t("每 16 拍重新规划", "Replan every 16 ticks")])]
    for x, (a, b) in zip(xs, top):
        box(ax, x, y1, w, h, a, b, c)
    for x, (a, b) in zip(xs, low):
        hot = a in ("FastHarness", "Route 1")
        box(ax, x, y2, w, h, a, b, c, tone="wash" if hot else "card", edge=c["a"] if hot else None)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, [(a+w, y1+h/2), (b, y1+h/2)], c["c"])
        arrow(ax, [(b, y2+h/2), (a+w, y2+h/2)], c["a"])
    arrow(ax, [(xs[3]+w/2+.5, y1), (xs[3]+w/2+.5, y2+h)], c["a"])
    ax.text(xs[3]+w/2+.36, 2.92, t("部署", "deploy"), fontsize=9.6, color=c["mute"], ha="right", va="center")
    arrow(ax, [(xs[0]+w-.22, y2+h), (xs[0]+w-.22, 3.0), (xs[1]+w/2, 3.0), (xs[1]+w/2, y1)], c["c"],
          label=t("仅训练场景的失败回合", "Training-scene failures"), at=(3.62, 3.0), c=c)
    arrow(ax, [(xs[1]+w/2, y2), (xs[1]+w/2, .45), (xs[3]+w/2, .45), (xs[3]+w/2, y2)], c["a"],
          label=t("执行后的新观测", "New observation after execution"), at=(7.5, .45), c=c)


def results(fig, c, t):
    refs, paired, _ = references(ROWS)
    refs = refs + [dict(r, total="1") for r in paired]
    ax = fig.add_axes([.17, .13, .71, .66])
    lanes = [("2", ("static",), t("2 kg · 静态", "2 kg · static")), ("2", ("none", "after"), t("2 kg · 动静配对", "2 kg · paired")),
             ("5", ("static",), t("5 kg · 静态", "5 kg · static")), ("5", ("none", "after"), t("5 kg · 动静配对", "5 kg · paired")),
             ("10", ("static",), t("10 kg · 静态", "10 kg · static"))]
    names = [("pi05", t("原生 π0.5", "π0.5 alone"), c["base"]), ("R1", "+ Route 1", c["b"]), ("FH", "+ FastHarness", c["a"])]
    for i, (kg, cond, label) in enumerate(lanes):
        y, pts = -i, []
        for key, _, color in names:
            sub = [r for r in (ROWS if key == "FH" else refs) if r["kg"] == kg and r["condition"] in cond
                   and (key == "FH" or r["system"] == key)]
            if not sub:
                continue
            hits = sum(int(r["strict"]) for r in sub)
            n = len(sub) if key == "FH" else sum(int(r["total"]) for r in sub)
            pts.append((100*hits/n, f"{hits}/{n}", color))
        ax.plot([p[0] for p in pts], [y]*len(pts), color=c["line"], lw=3, zorder=1, solid_capstyle="round")
        for j, (x, text, color) in enumerate(pts):
            ax.scatter(x, y, s=120, color=color, zorder=3, ec=c["bg"], lw=2)
            last = j == len(pts)-1
            ax.annotate(text, (x, y), xytext=(13, 0) if last else (0, 11), textcoords="offset points",
                        ha="left" if last else "center", va="center", fontsize=11 if last else 10,
                        fontweight="bold" if last else "normal", color=c["ink"] if last else c["mute"])
    ax.set(xlim=(-2, 102), ylim=(-4.5, .55), yticks=[-i for i in range(5)], xticks=range(0, 101, 20))
    ax.set_yticklabels([l[2] for l in lanes], color=c["ink"], fontsize=11.5)
    ax.set_xticklabels([f"{v}%" for v in range(0, 101, 20)])
    ax.xaxis.grid(True, color=c["grid"], lw=1)
    ax.set_axisbelow(True)
    ax.spines[["left", "bottom"]].set_visible(False)
    fig.text(.03, .925, t("策略权重冻结，逐层加入执行模块", "Frozen policy weights, execution layers added one at a time"), fontsize=15, fontweight="bold")
    for k, (_, label, color) in enumerate(names):
        x = .033 + k*.155
        fig.text(x, .85, "●", color=color, fontsize=12, va="center")
        fig.text(x+.02, .85, label, color=c["mute"], fontsize=11, va="center")
    fig.text(.975, .85, t("严格成功率", "Strict success rate"), color=c["mute"], fontsize=10.5, va="center", ha="right")


def execution(fig, c, t):
    from transfer.anchor import hold
    ax = fig.add_axes([.062, .16, .40, .64])
    rows = read("execution_ladder.csv")
    for i, r in enumerate(rows):
        k, n = int(r["strict"]), int(r["total"])
        lo, hi = wilson(k, n)
        last = i == len(rows)-1
        ax.bar(i, 100*k/n, width=.52, color=c["a"] if last else c["base"], zorder=2)
        ax.plot([i, i], [100*lo, 100*hi], color=c["ink"], lw=1.3, zorder=3)
        ax.annotate(f"{k}/{n}", (i, 100*hi), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=11, fontweight="bold" if last else "normal", color=c["ink"])
    ax.set(xticks=range(5), ylim=(0, 108), yticks=[0, 25, 50, 75, 100], xlim=(-.5, 4.5))
    ax.set_xticklabels(["E5", "E8", "E12", "E16", "E16\nτ 0.6"], color=c["ink"])
    ax.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)])
    ax.yaxis.grid(True, color=c["grid"])
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    title(ax, t("同一份权重，只改执行节奏", "Same weights, different execution"),
          t("E = 每次推理后执行的拍数 · 竖线为 95% 区间", "E = ticks executed per inference · 95% interval"), c)
    bx = fig.add_axes([.555, .16, .325, .64])
    time = np.arange(1, 101) / 25
    for execute, anchor, color, label in [(5, "measured", c["b"], t("实测角 · E5", "measured · E5")),
                                          (16, "measured", c["c"], t("实测角 · E16", "measured · E16")),
                                          (16, "issued", c["a"], t("下发指令", "last command"))]:
        _, drop = hold(10., execute, anchor)
        bx.plot(time, -drop, color=color, lw=2.2, solid_capstyle="round")
        bx.annotate(label, (time[-1], -drop[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=10.5, color=c["ink"])
        if execute == 5:
            bx.annotate(t("触台", "table"), (2.75, -182), xytext=(0, -13), textcoords="offset points", ha="left", fontsize=9.6, color=c["mute"])
    bx.set(xlim=(0, 4), ylim=(-205, 12), xticks=range(5), yticks=[0, -50, -100, -150, -200], xlabel=t("保持时间（s）", "Hold time (s)"))
    bx.yaxis.grid(True, color=c["grid"])
    bx.set_axisbelow(True)
    bx.spines["left"].set_visible(False)
    title(bx, t("锚点取错，10 kg 料箱持续下沉", "Wrong anchor, sinking 10 kg payload"),
          t("策略要求原地保持 · 高度变化 mm · 简化场景", "Policy asks for no motion · height change, mm · fixture"), c)


def heavy(fig, c, t):
    ax = fig.add_axes([.062, .17, .355, .63])
    rows = read("heavy_iterations.csv")
    for key, color, label in [("h400", c["b"], "400 mm"), ("h540", c["c"], "540 mm"), ("h680", c["a"], "680 mm")]:
        y = [100*eval_fraction(r[key]) for r in rows]
        ax.plot(range(4), y, "-o", color=color, lw=2.2, ms=8, mec=c["bg"], mew=1.6)
        ax.annotate(label, (3, y[-1]), xytext=(11, {"h400": -4, "h540": -5, "h680": 6}[key]), textcoords="offset points", va="center", fontsize=10.5, color=c["ink"])
    ax.set(xlim=(-.25, 3.2), ylim=(0, 108), yticks=[0, 25, 50, 75, 100], xticks=range(4))
    ax.set_xticklabels([t("仅 Route 1", "Route 1") + "\n20/40", t("主动放置", "Placement") + "\n28/40",
                        t("腰矩防护", "Torque guard") + "\n36/40", t("横向制动", "Lateral brake") + "\n37/40"], color=c["ink"], fontsize=10)
    ax.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)])
    ax.yaxis.grid(True, color=c["grid"])
    ax.spines["left"].set_visible(False)
    title(ax, t("逐轮修复打开了哪一档高度", "Where each fix paid off"), t("10 kg · 首种子 40 局 · 各高度成功率", "10 kg · first seed, 40 scenes · success by shelf"), c)
    bx = fig.add_axes([.555, .17, .43, .63])
    heavy_rows = [r for r in ROWS if r["kg"] == "10"]
    for i, h in enumerate(("400", "540", "680")):
        group = [r for r in heavy_rows if r["height_mm"] == h]
        for j, case in enumerate(sorted({r["case"] for r in group})):
            for r in group:
                if r["case"] == case:
                    ok = strict(r)
                    y = -i*4 - (int(r["slot"])-1)
                    bx.scatter(j, y, s=92, marker="s", color=c["a"] if ok else c["bg"], ec=c["a"] if ok else c["b"], lw=0 if ok else 1.8, zorder=2)
                    if not ok:
                        bx.scatter(j, y, s=30, marker="x", color=c["b"], lw=1.8, zorder=3)
        bx.text(-1.1, -i*4-1, f"{h} mm", ha="right", va="center", fontsize=11, color=c["ink"])
        bx.text(14.3, -i*4-1, f"{sum(map(strict, group))}/{len(group)}", ha="left", va="center", fontsize=11, fontweight="bold")
    bx.set(xlim=(-3.4, 16.2), ylim=(-10.9, .9))
    bx.axis("off")
    title(bx, t("剩余 12 次失败集中在低桌", "11 of 12 remaining failures sit on the low shelf"), t("每列一个场景，每行一个种子 · × 为未通过", "One column per scene, one row per seed · × = failed"), c)


def eval_fraction(text):
    a, b = text.split("/")
    return int(a) / int(b)


def timeline(fig, c, t):
    events = read("stage_events.csv")
    keys = ["grasp_s", "lift_s", "rest_s", "release_s", "retract_s"]
    names = [t("双侧夹住", "grasp"), t("离开货架", "lift"), t("落入大框", "rest"), t("松爪", "release"), t("撤手", "retract")]
    ax = fig.add_axes([.085, .17, .885, .56])
    for i, kg in enumerate(("2", "5", "10")):
        sub = [r for r in events if r["kg"] == kg and r["condition"] == "static"]
        med = []
        for j, key in enumerate(keys):
            v = np.array([float(r[key]) for r in sub if r[key]])
            med.append(float(np.median(v)))
            if j in (0, 1, 2):
                lo, hi = np.percentile(v, [25, 75])
                ax.plot([lo, hi], [-i, -i], color=c["band"], lw=9, solid_capstyle="round", zorder=1)
        ax.plot([0, 32], [-i, -i], color=c["grid"], lw=2, zorder=0)
        ax.scatter(med[:3]+med[4:], [-i]*4, s=95, color=c["a"], ec=c["bg"], lw=1.8, zorder=3)
        for j in (0, 1, 2, 4):
            place = {0: (-3, "right"), 1: (3, "left"), 2: (-3, "right"), 4: (3, "left")}[j]
            ax.annotate(f"{med[j]:.1f}", (med[j], -i), xytext=(place[0], 13), textcoords="offset points", ha=place[1], fontsize=10.5, color=c["ink"])
            if i == 0:
                ax.annotate(names[j], (med[j], 0), xytext=(place[0], 30), textcoords="offset points", ha=place[1], fontsize=10.5, color=c["mute"])
    ax.set(xlim=(0, 32.4), ylim=(-2.45, .95), yticks=[0, -1, -2], xticks=[0, 8, 16, 24, 32], xlabel=t("仿真时间（s）", "Simulated time (s)"))
    ax.set_yticklabels(["2 kg", "5 kg", "10 kg"], color=c["ink"], fontsize=11.5)
    ax.spines[["left", "bottom"]].set_visible(False)
    fig.text(.03, .915, t("一次搬运的时间线", "Timeline of one transfer"), fontsize=15, fontweight="bold")
    fig.text(.03, .845, t("Route 1 + FastHarness 静态评测 · 圆点为中位数，色带为四分位区间 · 每档负载 120 局", "Route 1 + FastHarness, static set · dots are medians, bands are quartiles · 120 trials per payload"), fontsize=10.5, color=c["mute"])


def thor(fig, c, t):
    rows = read("thor_benchmark.csv")
    models = ["pi0", "GR00T N1.7", "pi0.5", "RDT-1B", "LingBot-VLA 2.0"]
    pilot = {"pi0": "6/20", "GR00T N1.7": "0/20 †", "pi0.5": "16/20", "RDT-1B": "1/20", "LingBot-VLA 2.0": "—"}
    ax = fig.add_axes([.17, .14, .63, .60])
    for i, m in enumerate(models):
        v = sorted((float(r["mean_ms"]), r["runtime"]) for r in rows if r["model"] == m)
        slow = next(x for x, r in v if r == "PyTorch")
        ax.plot([v[0][0], slow], [-i, -i], color=c["line"], lw=3, zorder=1)
        ax.scatter(slow, -i, s=95, color=c["base"], ec=c["bg"], lw=2, zorder=2)
        ax.scatter(v[0][0], -i, s=120, color=c["a"], ec=c["bg"], lw=2, zorder=3)
        ax.annotate(f"{v[0][0]:.1f}", (v[0][0], -i), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=11, fontweight="bold")
        ax.annotate(f"{slow:.0f}", (slow, -i), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=10, color=c["mute"])
        ax.text(790, -i, pilot[m], fontsize=12, fontweight="bold" if m == "pi0.5" else "normal", va="center", ha="center", clip_on=False)
    ax.axvline(200, color=c["b"], lw=1.5, zorder=0)
    ax.text(206, -4.62, t("预算 200 ms", "200 ms budget"), color=c["ink"], fontsize=10, va="center")
    ax.text(790, .78, t("540 mm 搬运试验", "540 mm pilot"), fontsize=10.5, color=c["mute"], ha="center", clip_on=False)
    ax.set(xlim=(60, 730), ylim=(-4.8, .6), yticks=[-i for i in range(5)], xticks=[100, 200, 300, 400, 500, 600, 700], xlabel=t("生成一个动作块的平均时延（ms）", "Mean latency per action chunk (ms)"))
    ax.set_yticklabels([m.replace("pi", "π") for m in models], color=c["ink"], fontsize=11.5)
    ax.xaxis.grid(True, color=c["grid"])
    ax.set_axisbelow(True)
    ax.spines[["left", "bottom"]].set_visible(False)
    fig.text(.03, .915, t("先用时延筛选，再用任务成绩定型", "Screen by latency, decide by task success"), fontsize=15, fontweight="bold")
    fig.text(.033, .83, "●", color=c["base"], fontsize=12, va="center")
    fig.text(.053, .83, t("PyTorch 原生", "PyTorch eager"), color=c["mute"], fontsize=11, va="center")
    fig.text(.183, .83, "●", color=c["a"], fontsize=12, va="center")
    fig.text(.203, .83, t("最快部署形态", "Fastest runtime"), color=c["mute"], fontsize=11, va="center")


FIGURES = dict(system=(system, (12, 5.5)), results=(results, (12, 4.9)), execution=(execution, (12, 4.2)),
               heavy=(heavy, (12, 4.2)), timeline=(timeline, (12, 3.9)), thor=(thor, (12, 4.7)))


if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        draw, size = FIGURES[name]
        render(name, draw, size)
