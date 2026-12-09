"""Draws the figures of the final report.

    python python/make_figures.py                      figures from report/data/measured.json
    python python/make_figures.py --bench results/ghc/P* --profile results/profile/B* --quality runs/cifar_B*

The first four figures use only report/data/measured.json. The last three are drawn when their run
directories are given and hold results (summary.json of csrc/train, fid.json of python/fid_eval.py):
    fig_scaling.pdf    speedup against the number of GPUs      (scripts/ghc_multi.sh or ncsa_bench.sbatch)
    fig_profile.pdf    share of each kind of work in a step    (scripts/profile.sh)
    fig_fid.pdf        FID-10k against hours of training       (scripts/quality.sh)
Output: report/figures/*.pdf. Nothing is estimated here except the curve of fig_linkmodel.pdf, which is a
model and is labeled as one in the figure.
"""
import argparse
import json
import math
import os
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # fixed order, never cycled
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "legend.fontsize": 7.5, "legend.frameon": False, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def clean(ax, grid="x"):
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.5)
    ax.tick_params(length=2.5, width=0.5)
    if not ax.spines["left"].get_visible():  # bar charts with names on the left need no tick marks there
        ax.tick_params(axis="y", length=0)


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT))


# ---------------------------------------------------------------------------------------------- method
def fig_method(out):
    """(a) the timestep distribution cut into equal-mass intervals, (b) blocks x replicas on four GPUs."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.25), gridspec_kw={"width_ratios": [0.82, 1.5], "wspace": 0.16})
    nd = NormalDist()
    ts = [i / 1000 for i in range(1, 1000)]
    dens = [nd.pdf(math.log(t / (1 - t))) / (t * (1 - t)) for t in ts]
    B = 3
    edges = [0.0] + [1 / (1 + math.exp(-nd.inv_cdf(k / B))) for k in range(1, B)] + [1.0]
    for k in range(B):
        seg = [(t, d) for t, d in zip(ts, dens) if edges[k] <= t <= edges[k + 1]]
        a.fill_between([t for t, _ in seg], [d for _, d in seg], color=SERIES[k], alpha=0.85, linewidth=0)
        mid = 0.5 * (max(edges[k], 0.16) + min(edges[k + 1], 0.84))  # upright in the tall part of each band
        a.text(mid, 0.62, f"block {k}", ha="center", va="center", rotation=90, color="#0b0b0b", fontsize=7.5,
               fontweight="bold")
    for i, e in enumerate(edges[1:-1]):
        a.plot([e, e], [0, 1.72], color="#ffffff", linewidth=1.5)
        a.text(e, 1.76, f"t = {e:.3f}", ha="right" if i == 0 else "left", va="bottom", color=INK2, fontsize=7)
    a.plot(ts, dens, color=INK, linewidth=0.8)
    a.set_xlim(0, 1)
    a.set_ylim(0, 2.0)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    a.set_xticklabels(["0\ndata", "0.25", "0.5", "0.75", "1\nnoise"])
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_xlabel("timestep t", labelpad=1)
    a.set_title("(a) Timestep partition, B = 3", loc="left")
    clean(a, grid=None)

    b.set_xlim(0, 10.6)
    b.set_ylim(0, 6.3)
    b.axis("off")
    b.set_title("(b) Blocks and replicas on four GPUs", loc="left")
    rows = [("B = 1, D = 4", [0, 0, 0, 0], "one all-reduce over 4 GPUs: 194.9 MB per GPU per step"),
            ("B = 2, D = 2", [0, 0, 1, 1], "one all-reduce per block: 66.1 MB per GPU per step"),
            ("B = 4, D = 1", [0, 1, 2, 3], "no communication between GPUs")]
    X0 = 2.75  # left edge of the first GPU box
    for r, (name, blocks, note) in enumerate(rows):
        y = 4.55 - 2.05 * r
        b.text(0.0, y + 0.42, name, ha="left", va="center", fontsize=8, fontweight="bold")
        for g, blk in enumerate(blocks):
            x = X0 + 1.95 * g
            b.add_patch(FancyBboxPatch((x, y), 1.7, 0.85, boxstyle="round,pad=0.02,rounding_size=0.12",
                                       facecolor=SERIES[blk], edgecolor="none"))
            b.text(x + 0.85, y + 0.42, f"block {blk}", ha="center", va="center", fontsize=7,
                   color="#0b0b0b" if blk else "#ffffff", fontweight="bold")
        groups = {}
        for g, blk in enumerate(blocks):
            groups.setdefault(blk, []).append(g)
        for blk, gs in groups.items():
            if len(gs) > 1:  # bracket under the replicas that average their gradients
                x0, x1 = X0 + 1.95 * gs[0] + 0.15, X0 + 1.95 * gs[-1] + 1.55
                b.plot([x0, x0, x1, x1], [y - 0.08, y - 0.28, y - 0.28, y - 0.08], color=INK2, linewidth=0.8)
        b.text(X0, y - 0.62, note, ha="left", va="center", fontsize=7.2, color=INK2)
    save(fig, out, "fig_method.pdf")


# ---------------------------------------------------------------------------------------------- step time
def fig_steptime(out, m):
    runs = m["scaling"]["runs"]
    by = {(r["P"], r["B"], r["D"]): r for r in runs}
    rows = [((1, 1, 1), "1 GPU, end-to-end", ""),
            ((1, 2, 1), "1 GPU, 2 blocks in turn", ""),
            ((1, 3, 1), "1 GPU, 3 blocks in turn", ""),
            ((1, 4, 1), "1 GPU, 4 blocks in turn", ""),
            ((2, 2, 1), "2 GPUs, 2 blocks, one per GPU", "2.00\u00d7 over 2 blocks on one GPU"),
            ((2, 1, 2), "2 GPUs, end-to-end, 2 replicas", "1.16\u00d7 over one GPU")]
    fig, ax = plt.subplots(figsize=(6.5, 2.35))
    for i, (key, name, note) in enumerate(rows):
        r = by[key]
        y = len(rows) - 1 - i
        # independent blocks: the slowest rank is the step. Replicas: the mean over ranks adds up to the step.
        c, a = (r["compute"], 0.0) if r["D"] == 1 else (r["compute_mean"], r["allreduce_mean"])
        ax.barh(y, c, height=0.56, color=SERIES[0], edgecolor="#ffffff", linewidth=1.2, label="compute" if i == 0 else None)
        if a > 0:
            ax.barh(y, a, left=c, height=0.56, color=SERIES[1], edgecolor="#ffffff", linewidth=1.2,
                    label="gradient all-reduce")
            ax.text(c + a / 2, y, f"{a:.0f}", ha="center", va="center", color="#0b0b0b", fontsize=7)
        ax.text(c / 2, y, f"{c:.0f}", ha="center", va="center", color="#ffffff", fontsize=7)
        ax.text(c + a + 45, y, f"{r['step']:.0f} ms" + (f"   {note}" if note else ""), ha="left", va="center", fontsize=7.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for _, n, _ in rows][::-1], color=INK)
    ax.set_xlim(0, 5400)
    ax.set_xlabel("milliseconds per optimizer step (512 images per block)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper right", ncol=1, handlelength=1.2, borderaxespad=0.2)
    clean(ax)
    save(fig, out, "fig_steptime.pdf")


# ---------------------------------------------------------------------------------------------- link model
def link_model(m):
    by = {(r["P"], r["B"], r["D"]): r for r in m["scaling"]["runs"]}
    one, dp, bp = by[(1, 1, 1)], by[(2, 1, 2)], by[(2, 2, 1)]
    wire_s = m["allreduce"]["bytes_D2"] * 8 / (m["allreduce"]["link_gbps"] * 1e9)  # at the full link rate
    transfer_ms = 2 * dp["allreduce_mean"] - dp["allreduce"]  # the rank that does not wait for the other
    eta = wire_s * 1e3 / transfer_ms  # fraction of the link rate that the all-reduce reaches
    def speedup(gbps):
        return one["step"] / (dp["compute"] + wire_s * 1e3 / (eta * gbps / m["allreduce"]["link_gbps"]) + dp["optimizer"])
    return dict(eta=eta, transfer_ms=transfer_ms, wire_ms=wire_s * 1e3, speedup=speedup,
                measured_dp=one["step"] / dp["step"], measured_bp=one["step"] / bp["step"])


def fig_linkmodel(out, m):
    lm = link_model(m)
    fig, ax = plt.subplots(figsize=(3.9, 2.35))
    xs = [10 ** (-1 + 3 * i / 300) for i in range(301)]
    ax.plot(xs, [lm["speedup"](x) for x in xs], color=SERIES[0], linewidth=1.6, label="2 replicas, model")
    ax.plot([1.0], [lm["measured_dp"]], "o", color=SERIES[0], markersize=6.5, markeredgecolor="#ffffff", markeredgewidth=1.2,
            label="2 replicas, measured")
    ax.axhline(lm["measured_bp"], color=SERIES[1], linewidth=1.6)
    ax.plot([1.0], [lm["measured_bp"]], "o", color=SERIES[1], markersize=6.5, markeredgecolor="#ffffff", markeredgewidth=1.2,
            label="2 blocks, measured")
    ax.text(0.115, lm["measured_bp"] + 0.04, "2 blocks on 2 GPUs: no gradient exchange", fontsize=7.2, va="bottom")
    ax.text(1.25, lm["measured_dp"] - 0.03, f"measured {lm['measured_dp']:.2f}x", fontsize=7.2, va="top")
    ax.text(100, lm["speedup"](100) - 0.09, "model", fontsize=7.2, va="top", ha="right", color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 100)
    ax.set_ylim(0, 2.3)
    ax.set_xticks([0.1, 1, 10, 100])
    ax.set_xticklabels(["0.1", "1\nlab Ethernet", "10", "100"])
    ax.set_xlabel("link rate between the two GPUs (Gb/s)")
    ax.set_ylabel("speedup over one GPU")
    ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.3)
    clean(ax, grid="y")
    save(fig, out, "fig_linkmodel.pdf")


# ---------------------------------------------------------------------------------------------- MNIST loss
def fig_mnist_loss(out, m):
    mn = m["mnist"]
    log = mn["c_b2"]["log_step_loss_b0_loss_b1"]
    steps = [r[0] for r in log]
    fig, ax = plt.subplots(figsize=(2.55, 2.35))
    e2e = mn["c_e2e"]["final_loss"]
    ax.axhline(e2e, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(60, e2e * 0.93, f"end-to-end model\nat step 3000: {e2e:.3f}", fontsize=6.8, color=INK2, ha="left", va="top")
    for k, name in ((0, "block 0"), (1, "block 1")):
        ys = [r[1 + k] for r in log]
        ax.plot(steps, ys, color=SERIES[k], linewidth=1.6, label=name)
        ax.text(3060, ys[-1], f"{ys[-1]:.3f}", fontsize=7, va="center", ha="left")
    ax.set_yscale("log")
    ax.set_ylim(0.08, 1.6)
    ax.set_yticks([0.1, 0.2, 0.5, 1.0])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1"])
    ax.minorticks_off()
    ax.set_xlim(0, 3000)
    ax.set_xticks([0, 1000, 2000, 3000])
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("training loss (mean of 50 steps)")
    ax.legend(loc="upper right", handlelength=1.4, borderaxespad=0.2)
    clean(ax, grid="y")
    save(fig, out, "fig_mnist_loss.pdf")


# ---------------------------------------------------------------------------------------------- from run directories
def load_summaries(dirs):
    rows = []
    for d in dirs:
        f = os.path.join(d, "summary.json")
        if os.path.exists(f):
            rows.append(json.load(open(f)))
    return rows


def fig_scaling(out, dirs):
    rows = [r for r in load_summaries(dirs) if r.get("gpus", r["world_size"]) == r["world_size"]]
    serial = {r["blocks"]: r["ms_max"]["step"] for r in rows if r["world_size"] == 1}
    if 1 not in serial or max((r["world_size"] for r in rows), default=1) < 3:
        return print("fig_scaling.pdf skipped: it needs one-GPU baselines and runs on 3 or more GPUs")
    blocks = sorted((r["world_size"], serial[r["blocks"]] / r["ms_max"]["step"]) for r in rows
                    if r["replicas"] == 1 and r["blocks"] == r["world_size"] and r["blocks"] in serial)
    reps = sorted((r["world_size"], serial[1] / r["ms_max"]["step"]) for r in rows if r["blocks"] == 1)
    mixed = sorted((r["world_size"], serial[r["blocks"]] / r["ms_max"]["step"], r["blocks"], r["replicas"]) for r in rows
                   if r["blocks"] > 1 and r["replicas"] > 1 and r["blocks"] in serial)
    pmax = max(p for p, _ in blocks + reps)
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    ax.plot([1, pmax], [1, pmax], color=AXIS, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(1.42, 1.62, "ideal", fontsize=7, color=INK2, ha="right", va="bottom")
    for k, (pts, name) in enumerate(((blocks, "one block per GPU"), (reps, "one replica per GPU"))):
        ax.plot([p for p, _ in pts], [s for _, s in pts], "-o", color=SERIES[k], linewidth=1.6, markersize=6,
                markeredgecolor="#ffffff", markeredgewidth=1.2, label=name)
        for p, s in pts[1:]:
            ax.text(p, s + (0.12 if k == 0 else -0.14), f"{s:.2f}", fontsize=7, ha="center", va="bottom" if k == 0 else "top")
    for p, s, b, d in mixed[:1]:  # blocks with replicas, for example 2 blocks x 2 replicas on 4 GPUs
        ax.plot([p], [s], "s", color=SERIES[2], markersize=6, markeredgecolor="#ffffff", markeredgewidth=1.2,
                label=f"{b} blocks \u00d7 {d} replicas")
        ax.text(p - 0.12, s, f"{s:.2f}", fontsize=7, ha="right", va="center")
    ax.set_xticks(range(1, pmax + 1))
    ax.set_xlim(0.8, pmax + 0.3)
    ax.set_ylim(0, pmax + 0.6)
    ax.set_xlabel("GPUs")
    ax.set_ylabel("speedup over one GPU")
    ax.legend(loc="upper left", handlelength=1.6, borderaxespad=0.2)
    clean(ax, grid="y")
    save(fig, out, "fig_scaling.pdf")


PROFILE_GROUPS = [("linear layers (GEMM)", ["linear layers forward", "linear layers backward"]),
                  ("attention matmuls (batched GEMM)", ["attention matmuls"]),
                  ("bias additions", ["bias additions"]),
                  ("attention softmax and permutes", ["attention softmax and permutes"]),
                  ("LayerNorm, modulation, gates, GELU", ["LayerNorm, modulation and gates", "GELU and SiLU"]),
                  ("everything else", ["batch and loss", "embeddings and conditioning", "all-reduce", "optimizer and EMA"])]
OTHER = "#b8b8b8"  # the rest is not a series of its own, so it gets a neutral gray


def fig_profile(out, dirs):
    rows = sorted((r for r in load_summaries(dirs) if "profile_ms" in r and not r.get("fuse") and r.get("row_threads", 32) == 32),
                  key=lambda r: (r["blocks"], r["micro_batch"]))
    if not rows:
        return print("fig_profile.pdf skipped: no run with a profile_ms entry (train --profile 1)")
    fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(rows) + 0.95))
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        total = sum(r["profile_ms"].values())
        left = 0.0
        for k, (name, keys) in enumerate(PROFILE_GROUPS):
            share = 100.0 * sum(r["profile_ms"].get(key, 0.0) for key in keys) / total
            ax.barh(y, share, left=left, height=0.6, color=SERIES[k] if k < 5 else OTHER, edgecolor="#ffffff",
                    linewidth=1.2, label=name if i == 0 else None)
            if share >= 6:
                ax.text(left + share / 2, y, f"{share:.0f}%", ha="center", va="center", fontsize=7,
                        color="#ffffff" if k in (0,) else "#0b0b0b")
            left += share
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"B = {r['blocks']}, micro-batch {r['micro_batch']}" for r in rows][::-1], color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the step time (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.2, columnspacing=1.2)
    clean(ax)
    save(fig, out, "fig_profile.pdf")


def fig_fid(out, dirs):
    series = {}
    from analyze_quality import quality_rows

    for (B, _), r in quality_rows(dirs).items():
        series.setdefault(B, []).append((r["hours"], r["fid"]))
    if not series:
        return print("fig_fid.pdf skipped: no fid.json under the quality runs")
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    for k, B in enumerate(sorted(series)[:3]):
        pts = sorted(series[B])
        name = "end-to-end" if B == 1 else f"{B} blocks"
        # the last value goes into the legend: end labels would overlap when the curves are close
        ax.plot([h for h, _ in pts], [f for _, f in pts], "-o", color=SERIES[k], linewidth=1.6, markersize=6,
                markeredgecolor="#ffffff", markeredgewidth=1.2, label=f"{name}, last {pts[-1][1]:.1f}")
    ax.set_xlabel("hours of training on one GPU")
    ax.set_ylabel("FID (lower is better)")
    ax.set_ylim(0, 1.12 * max(f for pts in series.values() for _, f in pts))
    ax.legend(loc="upper right", handlelength=1.6, borderaxespad=0.2)
    clean(ax, grid="y")
    save(fig, out, "fig_fid.pdf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "report", "data", "measured.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "report", "figures"))
    ap.add_argument("--bench", nargs="*", default=[])
    ap.add_argument("--profile", nargs="*", default=[])
    ap.add_argument("--quality", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = json.load(open(a.data))
    fig_method(a.out)
    fig_steptime(a.out, m)
    fig_linkmodel(a.out, m)
    fig_mnist_loss(a.out, m)
    lm = link_model(m)
    print(f"link model: transfer {lm['transfer_ms']:.1f} ms for {lm['wire_ms']:.1f} ms at the full link rate "
          f"(eta {lm['eta']:.3f}), predicted speedup {lm['speedup'](1):.3f} at 1 Gb/s, {lm['speedup'](10):.3f} at 10 Gb/s, "
          f"{lm['speedup'](100):.3f} at 100 Gb/s")
    if a.bench:
        fig_scaling(a.out, a.bench)
    if a.profile:
        fig_profile(a.out, a.profile)
    if a.quality:
        fig_fid(a.out, a.quality)


if __name__ == "__main__":
    main()
