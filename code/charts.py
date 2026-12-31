"""charts.py <folder with the result files> <folder for the pictures>      draws the charts of RESULTS.md from round1.json, round2a_physics.json, round2a_looks.json and round2b_real.json"""
import os, sys, json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
SRC, OUT = sys.argv[1], sys.argv[2]; INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"; BLUE, ORANGE, AQUA, YELLOW, PINK, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "savefig.dpi": 200})
read = lambda f: json.load(open(f"{SRC}/{f}.json")) if os.path.exists(f"{SRC}/{f}.json") else None; R, PH, LO, REAL = read("round1"), read("round2a_physics"), read("round2a_looks"), read("round2b_real")
def title(fig, head, sub): fig.text(.02, .975, head, fontsize=14, weight="bold", va="top"); fig.text(.02, .975 - .30 / fig.get_figheight(), sub, fontsize=10.5, color=SOFT, va="top", linespacing=1.35)
def save(fig, name): os.makedirs(OUT, exist_ok=True); fig.savefig(f"{OUT}/{name}.png", facecolor="white"); plt.close(fig)
PART = lambda m: " (with the world model's site memory)" if m in ("auto_mem", "auto_ownmem") else ""                # say it when the best rival is partly the world model
row = lambda D, key, n, i=0: [x for x in D["marks"][key]["rows"] if x.get("n") == n][i]


def known():
    """How much of what can be known each kind of method knows."""
    T = R["table_A"]["share"]; w = lambda key, side: [row(R, key, n)[side] for n in (50, 100, 250)]; at = lambda ms: [100 * T[m][i] for i, m in enumerate(ms)]
    rival = [row(R, k, n)["b"] for k, n in (("1 useful", 50), ("3 lasts", 100), ("lead at 250", 250))]; world = [row(R, k, n)["a"] for k, n in (("1 useful", 50), ("3 lasts", 100), ("lead at 250", 250))]
    plain = [x["b"] for x in R["marks"]["not a mark: rivals that answer without any part of the world model"]["rows"]]
    lines = [("World model", BLUE, at(world)), ("Best rival" + (", with the world\nmodel's site memory" if PART(rival[0]) else ""), ORANGE, at(rival)), ("Best rival without any\npart of the world model", GREEN, at(plain)), ("Direct network, other\nsites' labels too", AQUA, at([R["marks"]["5 the forecast helps"]["rows"][-1]["b"]] * 3)), ("Direct network + forecast", YELLOW, at([R["marks"]["5 the forecast helps"]["rows"][0]["a"]] * 3)), ("Engineer with the logs", PINK, at(w("not a mark: engineer with the logs", "b")))]
    fig, ax = plt.subplots(figsize=(8.4, 5.4)); fig.subplots_adjust(.08, .108, .57, .815); x = np.arange(3); ax.grid(axis="y", color=GRID, lw=1); ax.axhline(0, color=SOFT, lw=1.5, dashes=(4, 2.7)); ax.text(2.0, 1, "site average, 0%", color=SOFT, fontsize=9.5, ha="right", va="bottom")
    for n, c, v in lines: ax.plot(x, v, color=c, lw=2, marker="o", ms=8, mec="white", mew=2, solid_capstyle="round", solid_joinstyle="round", zorder=4 if c == BLUE else 3)
    first = {n: v[0] for n, _, v in lines}; ends = sorted((v[-1], n, c) for n, c, v in lines); lo, hi = min(min(v) for _, _, v in lines + [("", "", [0])]), max(max(v) for _, _, v in lines); lo, hi = min(-3, lo - 3), hi + 6; ax.set_ylim(lo, hi); step = .105 * (hi - lo); y = [e[0] for e in ends]
    for _ in range(200):                                                                                                                      # push labels apart, joined to their lines by leaders
        for i in range(len(y) - 1):
            if y[i + 1] - y[i] < step: m = (y[i] + y[i + 1]) / 2; y[i], y[i + 1] = m - step / 2, m + step / 2
    for (v, n, c), k in zip(ends, y): ax.annotate(f"{n}: {first[n]:.0f} to {v:.0f}%", (2, v), (2.22, k), fontsize=10, linespacing=1.15, va="center", color=INK, annotation_clip=False, arrowprops=dict(arrowstyle="-", color=c, lw=1.2, shrinkA=0, shrinkB=6, relpos=(0, .5)))
    ax.set_xticks(x, ["50", "100", "250"]); ax.set_xlim(-.1, 2.08); ax.set_xlabel("Labelled local attempts at the new site"); ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%"); ax.spines["left"].set_visible(False)
    title(fig, "How much of what can be known does each method know?", "Round 1, in simulation: 80 new sites, 8,000 grabs, average of 3 trained models.\n0% = always saying the site's own failure rate. 100% = knowing the true odds. On the right: 50 to 250 attempts."); save(fig, "round1_known")


def gains():
    """Every comparison that decides, with its interval."""
    few, plain, near = "not a mark: small classifiers only", "not a mark: rivals that answer without any part of the world model", "4 beats an engineer with only local attempts"; five = R["marks"]["5 the forecast helps"]["rows"]
    rows = [("Round 1: against the best rival*, 50 attempts", row(R, "1 useful", 50)), ("the same, 100 attempts", row(R, "3 lasts", 100)), ("the same, 250 attempts", row(R, "lead at 250", 250)), ("against 21 exact measurements, 50", R["marks"][near]["rows"][0]), ("against the site's own failure rate, 50", R["marks"][near]["rows"][1]), ("direct network + forecast against the same without, 50", five[0]), *[("the same against the best direct network, 50", x) for x in five[1:]], ("not a mark: best rival without any world model part, 50", row(R, plain, 50)), ("not a mark: small classifiers, 50", row(R, few, 50))]
    for n, D in (("physics outside", PH), ("looks outside", LO)):
        if D: rows += [(f"Round 2, {n}: against the best rival*, 50", row(D, "1 useful", 50)), ("not a mark: best rival without any world model part, 50", row(D, plain, 50))]
    mark = [not n.startswith("not a mark") for n, _ in rows]
    fig, ax = plt.subplots(figsize=(9, 1.75 + .42 * len(rows))); h = fig.get_figheight(); fig.subplots_adjust(.42, .62 / h, .80, 1 - 1.16 / h); ax.grid(axis="x", color=GRID, lw=1); ax.axvline(0, color=SOFT, lw=1); ax.axvline(.005, color=SOFT, lw=1.5, dashes=(4, 2.7)); 
    for i, (n, r) in enumerate(rows): ax.plot([r["low"], r["high"]], [i, i], color=BLUE, lw=2, solid_capstyle="round"); ax.plot(r["gain"], i, "o", color=BLUE if mark[i] else "white", ms=9 if mark[i] else 7, mec="white" if mark[i] else BLUE, mew=2, zorder=3); ax.text(1.02, i, ("passes" if mark[i] else "better") if r["state"] == "pass" else ("worse" if r["gain"] <= -.005 else "slightly worse") if r["worse"] else "about equal" if r["low"] > -.005 and r["high"] < .005 else "not clear" if r["state"] == "unclear" else r["state"], transform=ax.get_yaxis_transform(), va="center", fontsize=10)
    lo, hi = ax.get_xlim(); left = .005 - lo > .6 * (hi - lo); ax.text(.005, -.72, "least gain that counts, 0.005 " if left else " least gain that counts, 0.005", color=SOFT, fontsize=9.5, va="center", ha="right" if left else "left", bbox=dict(fc="white", ec="none", pad=1), zorder=2.5)
    ax.set_yticks(range(len(rows)), [n for n, _ in rows], color=INK, fontsize=10); ax.set_ylim(len(rows) - .5, -1.05); ax.set_xlabel("Gain in Brier score, with 95% interval over sites (right of zero: the world model is better)"); ax.xaxis.set_label_coords(.32, -.42 / (h - 1.6)); ax.spines["left"].set_visible(False)
    title(fig, "Does the world model beat the others?", "In simulation. A pass also needs each of the 3 trained models to stay above zero on its own.\n*This rival also reads the world model's site memory. Hollow dots are not marks."); save(fig, "gains")


def honesty():
    """Stated odds against true odds."""
    sets = [("Round 1", R), ("Physics outside", PH), ("Looks outside", LO)]; sets = [s for s in sets if s[1]]; fig, axs = plt.subplots(1, len(sets), figsize=(3.6 * len(sets) + .6, 4.9), squeeze=False); fig.subplots_adjust(.65 / fig.get_figwidth(), .125, .985, .74, wspace=.16)
    for ax, (n, D) in zip(axs[0], sets):
        ax.plot([0, 100], [0, 100], color=SOFT, lw=1.5, dashes=(4, 2.7)); ax.grid(color=GRID, lw=1); ax.set_title(n, loc="left", fontsize=11, color=INK)
        for m, c, z in ((D["marks"]["not a mark: honesty of others"]["rows"][0], ORANGE, 2), (D["marks"]["2 honest"]["rows"][0], BLUE, 3)):
            b = np.array([s["bins"] for s in m["starts"]]); N = b[..., 0].sum(0); k = N >= 90; ax.plot(100 * (b[..., 1] * b[..., 0]).sum(0)[k] / N[k], 100 * (b[..., 2] * b[..., 0]).sum(0)[k] / N[k], color=c, lw=2, marker="o", ms=8, mec="white", mew=2, zorder=z, label="Best rival" + PART(m["m"]) if c == ORANGE else "World model")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal"); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%"); ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%"); ax.set_xlabel("Stated odds of failing"); ax.set_xticks(range(0, 101, 25)); ax.set_yticks(range(25, 101, 25))
        if ax is not axs[0, 0]: ax.tick_params(labelleft=False)
    axs[0, 0].set_ylabel("True odds of failing"); axs[0, 0].text(76, 84, "honest", color=SOFT, fontsize=9.5, rotation=45, ha="center", va="center"); H, L = axs[0, 0].get_legend_handles_labels(); fig.legend(H[::-1], L[::-1], loc="upper left", bbox_to_anchor=(.012, .87), ncols=2, fontsize=10, handlelength=1.6, columnspacing=1.5)
    title(fig, "When it says 35%, do 35% fail?", "In simulation, 50 local attempts. Each dot: grabs with similar stated odds. Groups with few grabs are left out."); save(fig, "honesty")


def real():
    """Round 2b: the gain at each real site."""
    d = REAL["decides"]; c = next(x for x in REAL["ceiling"] if x["question"] == d["question"] and x["n"] == d["n"]); names = dict(berkeley="Berkeley", austin="Austin", montreal="Montreal", yonsei="Yonsei", upenn="UPenn", stanford="Stanford", nvidia="NVIDIA"); S = list(d["sites"]); fig, ax = plt.subplots(figsize=(8, 5)); fig.subplots_adjust(.16, .125, .97, .74); ax.grid(axis="x", color=GRID, lw=1); ax.axvline(0, color=SOFT, lw=1)
    for x, col, off, lab in ((c, ORANGE, .13, "with the real later pictures instead (a yardstick)"), (d, BLUE, -.13, "with the forecast")):
        ax.plot([x["sites"][s] for s in S], np.arange(len(S)) + off, "o", color=col, ms=8, mec="white", mew=2, label=lab); y = len(S) + .25 + off; ax.plot([x["low"], x["high"]], [y, y], color=col, lw=2, solid_capstyle="round"); ax.plot(x["gain"], y, "D", color=col, ms=9, mec="white", mew=2, zorder=3)
    ax.set_yticks([*range(len(S)), len(S) + .25], [*(names.get(s, s) for s in S), "All sites"], color=INK); ax.set_ylim(len(S) + .8, -.6); ax.axvline(d["least"], color=SOFT, lw=1.5, dashes=(4, 2.7)); ax.text(d["least"], -.45, f" least gain that counts, {d['least']:.4f}", color=SOFT, fontsize=9.5, va="center"); ax.set_xlabel("Gain in Brier score over the same method without it"); ax.spines["left"].set_visible(False)
    H, L = ax.get_legend_handles_labels(); fig.legend(H[::-1], L[::-1], loc="upper left", bbox_to_anchor=(.012, .87), ncols=2, fontsize=10, handletextpad=.3, columnspacing=1.5); title(fig, "Does a forecast from the first picture help on real robots?", "RoboArena, 7 held-out sites, \"less than half done\". The local attempts were not used here. Bar: 95% interval."); save(fig, "round2b_real")


if R: known(); gains(); honesty()
if REAL: real()
