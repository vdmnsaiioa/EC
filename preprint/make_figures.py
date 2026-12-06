"""The label-free preprint's figures, from the run outputs in the EC repository; nothing is computed here but means.

    ~/anaconda3/envs/mace-polar/bin/python preprint/make_figures.py [--out ~/6b141f5f4e11bd4b79d9ff74/figures]

Inputs (all in the EC repository):
  results/preprint/sweep.json           MACE-POLAR-1 S/M/L on a fine grid, 2.5 to 1e4 A (preprint_sweep.py)
  results/e4_job17r/dft.json            wB97M-V/def2-TZVPPD, the hetero pairs at 5-100 A, orientation 0 (job 17R)
  results/e4_job17r/readings.json       the rotation spreads (job 17R, K17R.0)
  results/e4_job17q/*.npz               every model on job 17's cluster pairs, 7 to 1000 A (job 17Q)
  data/e4/job17_wb97mv.npz              wB97M-V on the same cluster pairs, 9 to 30 A (job 19's labels)
  results/e4_job20_results/ours/harness our model (job 20, rs arm): the cluster pairs at 7-30 A; T0 at 1000 A and rotation

  results/preprint/fukui.json           MACE-POLAR-1 S/M/L's sharing steps at 1000 A (preprint_fukui.py)
  results/preprint/charging.json        the plateau against the fragments' charging energies (preprint_charging.py)

Outputs: fig1_separability.pdf, fig2_triplet.pdf, fig3_prop1.pdf, figS_shares.pdf, fig4_rotation.pdf (and .png
previews).
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARTREE_KCAL = 627.509474

# The reference categorical palette (dataviz skill, references/palette.md), slots in fixed order. Colour follows the
# entity in every figure: S, M, L are slots 1-3 throughout; the trained models take slots 4-6.
COLOR = {"S": "#257de0", "M": "#f47230", "L": "#00b894",
         "PolarMACE": "#f2a600", "MACE-LES": "#ee7fac", "ours": "#6a4ce2"}
# ours takes the palette's violet (slot 7), not its green (slot 6): green sat too close to L's aqua in Fig. 1.
# It also carries diamond markers, so it is told apart by shape as well as colour.
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
OURS = "Ours (fixed charges per molecule)"   # one name in every figure and table
MODELS = (("polar-1-s", "S"), ("polar-1-m", "M"), ("polar-1-l", "L"))

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "lines.linewidth": 1.4, "lines.solid_capstyle": "round",
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 200,
})


def path(*p):
    return os.path.join(REPO, *p)


def grid(ax):
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------------------------------------------------------
def fig1(out):
    sweep = json.load(open(path("results/preprint/sweep.json")))
    R = np.array(sweep["grid"])
    dft = json.load(open(path("results/e4_job17r/dft.json")))["calcs"]

    fig, axes = plt.subplots(1, 3, figsize=(6.6, 3.1), sharey=True, constrained_layout=True)
    for ax, (pair, title) in zip(axes[:2], (("H2O-CH3COCH3", r"(a) H$_2$O–acetone"), ("NH3-HF", r"(b) NH$_3$–HF"))):
        for key, tag in MODELS:
            E = sweep["models"][key]["systems"][pair]["orientations"][0]["E"]
            ax.plot(R, np.abs(E), color=COLOR[tag], label=f"MACE-POLAR-1 {tag}")
        gaps = [5, 10, 30, 100]
        ref = np.array([dft[f"{pair}|AB|{g}"]["E_int_kcal"] for g in gaps])
        ax.plot(R[R >= 30], abs(ref[2]) * (30.0 / R[R >= 30]) ** 3, color=INK, linestyle=":", linewidth=1.0)
        for g, e in zip(gaps, ref):
            ax.plot(g, abs(e), "o", ms=4.5, color=INK, zorder=5,
                    label=r"reference (DFT, $\omega$B97M-V)" if g == 5 else None)
        ax.set_title(title, loc="left")
        ax.set_xlabel(r"smallest atom–atom distance (Å)")
        ax.annotate("reference", (100, abs(ref[3])), xytext=(8, 2), textcoords="offset points", fontsize=6.5,
                    color=INK2, va="bottom")
        if pair == "NH3-HF":
            ax.annotate("models: attractive\nreference: repulsive", (1300, 4e-4), ha="center", va="top",
                        fontsize=6.5, color=INK2)

    # (c) two 16-molecule water clusters: rms over the 12 pairs
    ax = axes[2]
    q = {k: np.load(path("results/e4_job17q", f"{k}.npz")) for k in
         ("polar-1-s", "polar-1-m", "polar-1-l", "polarmace_job18_s0_stagetwo", "polarmace_job18_s1_stagetwo",
          "maceles_job18_s0_stagetwo", "maceles_job18_s1_stagetwo")}
    gq = q["polar-1-m"]["n16_gaps"]
    def rms(a):
        a = np.asarray(a, float) ** 2
        n = np.isfinite(a).sum(axis=0)
        return np.where(n > 0, np.sqrt(np.nansum(a, axis=0) / np.maximum(n, 1)), np.nan)
    for key, tag in MODELS:
        ax.plot(gq, rms(q[key]["n16_interaction"]), color=COLOR[tag])
    for s in (0, 1):
        ax.plot(gq, rms(q[f"polarmace_job18_s{s}_stagetwo"]["n16_interaction"]), color=COLOR["PolarMACE"],
                label="PolarMACE, charges only (2 seeds)" if s == 0 else None)
        ax.plot(gq, rms(q[f"maceles_job18_s{s}_stagetwo"]["n16_interaction"]), color=COLOR["MACE-LES"],
                label="MACE-LES (2 seeds)" if s == 0 else None)
    for s in (0, 1):
        h = json.load(open(path("results/e4_job20_results/ours/harness",
                                f"e4_job20__M_16C2pm_us_d20_rs__seed{s}.json")))["clusters"]["16"]
        t0 = json.load(open(path("results/e4_job20_results/ours/harness",
                                 f"t0__e4_job20__M_16C2pm_us_d20_rs__seed{s}.json")))
        ours = (np.array(h["E_AB"]) - np.array(h["E_A"])[:, None] - np.array(h["E_B"])[:, None]) * HARTREE_KCAL
        x_ours, y_ours = list(gq[:7]), list(rms(ours))
        # the gaps between 30 and 1000 A (run_preprint_ours_sweep.sh, exploratory), where they exist
        for G in (40, 50, 70, 100, 150, 200, 300, 500, 700):
            f = path("results/preprint/ours_sweep", f"gap_{G}", f"t0__e4_job20__M_16C2pm_us_d20_rs__seed{s}.json")
            if os.path.exists(f):
                d = json.load(open(f))
                x_ours.append(float(d["gap"]))
                y_ours.append(float(np.sqrt(np.mean(np.array(d["interaction"]["16"], float) ** 2))))
        x_ours.append(1000.0)
        y_ours.append(float(np.sqrt(np.mean(np.array(t0["interaction"]["16"], float) ** 2))))
        o = np.argsort(x_ours)
        x_ours, y_ours = np.array(x_ours)[o], np.array(y_ours)[o]
        if s == 0:
            print(f"  ours, 16 + 16, seed 0: {len(x_ours)} gaps, {x_ours.min():g} to {x_ours.max():g} A")
        ax.plot(x_ours, y_ours, color=COLOR["ours"], zorder=6, marker="D", ms=3.5, mec="white", mew=0.6,
                label=OURS + ", 2 seeds" if s == 0 else None)
    z = np.load(path("data/e4/job17_wb97mv.npz"))
    ti = (z["c16_E_AB"] - z["c16_E_A"][:, None] - z["c16_E_B"][:, None]) * HARTREE_KCAL
    gz, rz = z["gaps"], rms(ti)
    ok = np.isfinite(rz)
    ax.plot(gz[ok], rz[ok], "o", ms=4.5, mfc=INK, mec=INK, zorder=5)
    far_R = np.geomspace(30, 1000, 20)
    ax.plot(far_R, rz[-1] * (30.0 / far_R) ** 3, color=INK, linestyle=":", linewidth=1.0)
    ax.set_title("(c) water clusters, 16 + 16", loc="left")
    ax.set_xlabel(r"smallest atom–atom distance (Å)")

    axes[0].set_ylabel(r"$|E_{\mathrm{int}}|$ (kcal/mol)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(3e-8, 3)
        grid(ax)
    axes[0].set_xlim(2.5, 1e4)
    axes[1].set_xlim(2.5, 1e4)
    axes[2].set_xlim(6, 1500)

    # one legend for the whole figure, below the panels; the line styles explained in it too
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    from matplotlib.lines import Line2D
    handles += [Line2D([], [], color=INK, linestyle=":", linewidth=1.0)]
    labels += [r"reference continued as $R^{-3}$"]
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, handlelength=2.2,
               columnspacing=1.5)
    save(fig, out, "fig1_separability")


# ------------------------------------------------------------------------------------------------------------------
def fig2(out):
    sweep = json.load(open(path("results/preprint/sweep.json")))
    R = np.array(sweep["grid"])
    pairs = (("H+OH", "H + OH"), ("CH3+H", r"CH$_3$ + H"), ("Na+Cl", "Na + Cl"), ("OH+OH", "OH + OH (control)"))
    fig, axes = plt.subplots(2, 4, figsize=(6.6, 3.6), sharex=True, sharey="row", constrained_layout=True)
    for j, (key, title) in enumerate(pairs):
        for m, tag in MODELS:
            r = sweep["models"][m]["systems"][key]
            axes[0, j].plot(R, r["E"], color=COLOR[tag], label=f"MACE-POLAR-1 {tag}")
            axes[1, j].plot(R, np.array(r["spin_A"], float), color=COLOR[tag])
        # the exact separated limits, drawn only where the radicals are far apart (the exact curve is not 0 or 1 at
        # short range, where the radicals overlap)
        axes[0, j].hlines(0.0, 100.0, 1e4, color=INK, linestyle=":", linewidth=1.2,
                          label=r"exact limit, $R \to \infty$")
        axes[1, j].hlines(1.0, 100.0, 1e4, color=INK, linestyle=":", linewidth=1.2)
        axes[0, j].set_title(title, loc="left")
        axes[1, j].set_xlabel("R (Å)")
        for ax in axes[:, j]:
            ax.set_xscale("log")
            grid(ax)
    axes[0, 0].set_ylabel(r"$E_{\mathrm{int}}$, triplet (kcal/mol)")
    axes[1, 0].set_ylabel(r"unpaired electrons on A, $s_A$")
    axes[0, 0].set_xlim(2.5, 1e4)
    for j in range(4):
        axes[0, j].set_xticks([10, 100, 1000, 10000])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False)
    save(fig, out, "fig2_triplet")


# ------------------------------------------------------------------------------------------------------------------
MARK = {"S": "o", "M": "s", "L": "^"}


def signed(v):
    return f"{v:+.2f}".replace("-", "\u2212")


def fig3(out):
    """Proposition 1 against MACE-POLAR-1's sharing steps (exploratory): (a) the charge the first step moves onto A
    against the final charge on A; (b) S's charging check (the plateau against the two fragments' charging energies)."""
    fk = json.load(open(path("results/preprint/fukui.json")))["models"]
    ch = json.load(open(path("results/preprint/charging.json")))["models"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.9), constrained_layout=True)
    lim = 0
    for m, tag in MODELS:
        fr = fk[m]["frames"]
        het = [r for r in fr if r["kind"] == "hetero"]
        x, y = 1e3 * np.array([r["Q1_A"] for r in het]), 1e3 * np.array([r["Q_A"] for r in het])
        lim = max(lim, np.abs(x).max(), np.abs(y).max())
        rr = fk[m]["summary"]["hetero_corr_Q1_final"]
        a.plot(x, y, MARK[tag], ms=4.5, color=COLOR[tag], mec="white", mew=0.6, linestyle="none",
               label=f"MACE-POLAR-1 {tag} ($r$ = {signed(rr)})")
        ctl = [r for r in fr if r["kind"] == "control"]
        a.plot(1e3 * np.array([r["Q1_A"] for r in ctl]), 1e3 * np.array([r["Q_A"] for r in ctl]), MARK[tag],
               ms=6, mfc="none", mec=INK2, mew=0.7, linestyle="none", zorder=5)
    lim *= 1.08
    a.plot([-lim, lim], [-lim, lim], color=INK, linestyle=":", linewidth=1.0, label="$y = x$")
    a.plot([], [], "o", ms=6, mfc="none", mec=INK2, mew=0.7, linestyle="none", label="identical pairs (controls)")
    a.set_xlim(-lim, lim), a.set_ylim(-lim, lim)
    a.set_aspect("equal")
    a.set_xlabel(r"first sharing step, $Q_A^{(1)}$ ($10^{-3}\,e$)")
    a.set_ylabel(r"final charge on A, $Q_A$ ($10^{-3}\,e$)")
    a.set_title("(a) first step against outcome", loc="left")
    a.legend(loc="upper left", frameon=False, fontsize=6.3, handletextpad=0.3, borderaxespad=0.2)
    grid(a)

    # S only: M's and L's predictions reach 0.16 kcal/mol and would squeeze S into a corner; their r is in the legend.
    het = [r for r in ch["polar-1-s"]["pairs"] if r["pair"].split("-")[0] != r["pair"].split("-")[1]]
    x = 1e3 * np.array([r["predicted"] for r in het])
    y = 1e3 * np.array([r["measured"] for r in het])
    b.plot(x, y, MARK["S"], ms=4.5, color=COLOR["S"], mec="white", mew=0.6, linestyle="none", zorder=4,
           label=f"MACE-POLAR-1 S ($r$ = {signed(ch['polar-1-s']['summary']['hetero_corr'])})")
    for m, tag in MODELS[1:]:
        b.plot([], [], " ", label=f"{tag}: $r$ = {signed(ch[m]['summary']['hetero_corr'])} (not shown)")
    lo, hi = b.get_xlim()
    lo2, hi2 = b.get_ylim()
    lo, hi = min(lo, lo2), max(hi, hi2)
    b.plot([lo, hi], [lo, hi], color=INK, linestyle=":", linewidth=1.0)
    b.set_xlim(lo, hi), b.set_ylim(lo, hi)
    b.set_xlabel(r"$\Delta E_A(Q_A) + \Delta E_B(-Q_A)$ ($10^{-3}$ kcal/mol)")
    b.set_ylabel(r"plateau at 1000 Å ($10^{-3}$ kcal/mol)")
    b.set_title("(b) charging check", loc="left")
    b.legend(loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.2)
    grid(b)
    save(fig, out, "fig3_prop1")


def figS_shares(out):
    """the supplement's per-atom shares (exploratory): each atom's charge and spin in the pair minus alone (neutral),
    against the same when the molecule alone is charged to the net charge the pair left it with."""
    fk = json.load(open(path("results/preprint/fukui.json")))["models"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), constrained_layout=True)
    for j, (key, name) in enumerate((("charges", "charge"), ("spins", "spin"))):
        ax, lim = axes[j], 0
        for m, tag in MODELS:
            het = [r for r in fk[m]["frames"] if r["kind"] == "hetero"]
            pair = np.concatenate([r[key + "_pair"] for r in het])
            alone = np.concatenate([r[key + "_alone"] for r in het])
            charged = np.concatenate([r[key + "_alone_charged"] for r in het])
            x, y = 1e3 * (charged - alone), 1e3 * (pair - alone)
            lim = max(lim, np.abs(x).max(), np.abs(y).max())
            ax.plot(x, y, MARK[tag], ms=3.5, color=COLOR[tag], mec="white", mew=0.4, alpha=0.8, linestyle="none",
                    label=f"MACE-POLAR-1 {tag}")
        lim *= 1.08
        ax.plot([-lim, lim], [-lim, lim], color=INK, linestyle=":", linewidth=1.0, label="$y = x$")
        ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel(f"alone, charged to $\\pm Q_A$, minus neutral ($10^{{-3}}$)")
        ax.set_ylabel(f"in the pair minus alone ($10^{{-3}}$)")
        ax.set_title(f"({'ab'[j]}) each atom's {name}", loc="left")
        grid(ax)
    axes[0].legend(loc="upper left", frameon=False, fontsize=6.5, handletextpad=0.3)
    save(fig, out, "figS_shares")


# ------------------------------------------------------------------------------------------------------------------
def fig4(out):
    rd = json.load(open(path("results/e4_job17r/readings.json")))["models"]
    mols = ("H2O", "NH3", "CH3OH", "CH3COCH3", "CH3CN", "HF", "CH4", "C6H6")
    names = (r"H$_2$O", r"NH$_3$", r"CH$_3$OH", "acetone", r"CH$_3$CN", "HF", r"CH$_4$", "benzene")
    spread = {tag: rd[key]["rotations"]["spread"] for key, tag in MODELS}
    missing = [m for m in mols if m not in spread["M"]]
    if missing:
        raise SystemExit(f"rotation spreads lack {missing}; keys are {sorted(spread['M'])}")
    t0 = [json.load(open(path("results/e4_job20_results/ours/harness",
                              f"t0__e4_job20__M_16C2pm_us_d20_rs__seed{s}.json")))["rot_spread"] for s in (0, 1)]

    fig, ax = plt.subplots(figsize=(6.6, 2.7), constrained_layout=True)
    x = np.arange(len(mols))
    for k, (key, tag) in enumerate(MODELS):
        ax.plot(x + (k - 1) * 0.18, [spread[tag][m] for m in mols], "o", ms=5.5, color=COLOR[tag],
                mec="white", mew=1.0, label=f"MACE-POLAR-1 {tag}", linestyle="none")
    ax.plot(0 + 0.36, max(t0), "D", ms=5, color=COLOR["ours"], mec="white", mew=1.0, linestyle="none",
            label=OURS + ", water only")
    ax.axhline(1e-6, color=INK, linestyle=":", linewidth=1.0)
    ax.text(-0.55, 1.4e-6, "pass criterion, $10^{-6}$", ha="left", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x, names)
    ax.set_yscale("log")
    ax.set_ylim(1e-13, 3e-2)
    ax.set_xlim(-0.6, len(mols) - 0.4)
    ax.set_ylabel("energy spread over 8 orientations\n(kcal/mol)")
    grid(ax)
    ax.grid(False, axis="x")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, columnspacing=1.2)
    save(fig, out, "fig4_rotation")


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"))
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".pdf"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.expanduser("~/6b141f5f4e11bd4b79d9ff74/figures"))
    ap.add_argument("--only", default="", help="comma-separated figure names, e.g. fig3,figS_shares; default all")
    a = ap.parse_args()
    figs = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "figS_shares": figS_shares, "fig4": fig4}
    for name in (a.only.split(",") if a.only else figs):
        figs[name](a.out)


if __name__ == "__main__":
    main()
