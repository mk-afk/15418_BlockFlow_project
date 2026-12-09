"""Fills the final report from run directories: figures, tables, and the numbers for the text.

    python3 python/make_report.py --bench results/ghc/P* --profile results/profile/* --quality runs/cifar_B*

Writes report/figures/*.pdf (make_figures.py), report/generated/tab_*.tex, which report/final.tex
includes in place of its red TODO tables, report/generated/values.tex with the headline numbers for
report/poster.tex, and report/generated/facts.txt with the numbers that the TODO sentences of the
report need. Every caption starts with a call of the macro lead, which prints the key point of the table
in bold. final.tex defines these sentences next to its other text (with deflead), and a name without a
sentence prints nothing. Each option can be left out. Two more options: --ncsa results/ncsa/P* adds
Table tab:ncsa for the runs of scripts/ncsa_bench.sbatch, and --big results/big_S/* results/big_B/* adds
Table tab:big for the runs of scripts/profile.sh big (the text of both is in final.tex). A part whose runs
are missing is skipped, and its place in the report stays a red TODO. Nothing is estimated: every value
is read from summary.json, log.jsonl or fid.json of a run, except the columns that are marked as a model
or as a count.
"""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figures as mf  # noqa: E402
from analyze_quality import quality_rows  # noqa: E402


def load(dirs):
    rows = []
    for d in dirs:
        f = os.path.join(d, "summary.json")
        if os.path.exists(f):
            rows.append(dict(json.load(open(f)), dir=d, mtime=os.path.getmtime(f)))
    return rows


def day(rows):  # the date of the newest run, in Pittsburgh time unless TZ says otherwise
    os.environ.setdefault("TZ", "America/New_York")
    time.tzset()
    return time.strftime("%b. %d", time.localtime(max(r["mtime"] for r in rows))).replace(" 0", " ")


def days(rows):
    """The date of the runs, or a date for each GPU if they differ: 'Dec. 7 (RTX 2080) and Dec. 8 (L4)'."""
    by = {}
    for r in rows:
        by.setdefault(short(r["device"]), []).append(r)
    if len({day(v) for v in by.values()}) == 1:
        return day(rows)
    when = {}  # day -> its GPUs, in the order of the days
    for d, v in sorted(by.items(), key=lambda kv: (max(r["mtime"] for r in kv[1]), kv[0])):
        when.setdefault(day(v), []).append(d)
    return " and ".join(f"{t} ({', '.join(ds)})" for t, ds in when.items())


def tex(text):
    return text.replace("_", r"\_")


def short(device):
    """GPU name as the report writes it: 'NVIDIA GeForce RTX 2080' becomes 'RTX 2080'."""
    return tex(device.replace("NVIDIA ", "").replace("GeForce ", "").replace("Tesla ", ""))


def gpu(device):
    """GPU name for a narrow column: 'NVIDIA A100-SXM4-40GB' becomes 'A100', 'NVIDIA GeForce RTX 2080' 'RTX 2080'."""
    d = device.replace("NVIDIA ", "").replace("GeForce ", "").replace("Tesla ", "")
    return tex(" ".join(d.split()[:2]) if d.startswith(("RTX", "GTX")) else d.split()[0].split("-")[0])


def shared(r):
    """True for a run whose ranks used fewer GPUs than there were ranks."""
    return r.get("gpus", r["world_size"]) < r["world_size"]


def tflop_per_step(r):
    """Floating-point operations of the matrix products of one step for CIFAR-10 (256 tokens of 12 values),
    counted like python/param_count.py does: three times the forward pass."""
    C, L, T, P, F = r.get("hidden", 384), r.get("depth", 12) // r["blocks"], 256, 12, 256
    per_layer = T * (4 * C * C + 2 * C * 4 * C) + 2 * T * T * C + 6 * C * C
    forward = 2 * (L * per_layer + 2 * T * P * C + 2 * C * C + F * C + C * C)
    return 3 * forward * r["batch_per_block"] * r["blocks"] / 1e12


def write(gen, name, text):
    os.makedirs(gen, exist_ok=True)
    with open(os.path.join(gen, name), "w") as f:
        f.write(text)
    print("wrote", os.path.relpath(os.path.join(gen, name), mf.ROOT))


# ------------------------------------------------------------------------------------ three and four GPUs
def link_rate(m):
    """Bytes per second in each direction that the two-GPU all-reduce of Nov. 23 reached."""
    dp = next(r for r in m["scaling"]["runs"] if (r["P"], r["B"], r["D"]) == (2, 1, 2))
    return m["allreduce"]["bytes_D2"] / ((2 * dp["allreduce_mean"] - dp["allreduce"]) / 1e3)


def model_step(m, P, B, ring_bytes):
    """Step in ms that the link model predicts from the Nov. 23 runs: the one-GPU step divided by P plus
    the ring traffic of one GPU at the measured rate."""
    old = {(r["P"], r["B"], r["D"]): r for r in m["scaling"]["runs"]}
    return old[(1, B, 1)]["step"] / P + 1e3 * ring_bytes / link_rate(m)


def bench_part(dirs, m, gen, facts, vals):
    runs = load(dirs)
    for r in runs:
        if shared(r):
            print(f"left out of tab_multi.tex, its ranks shared a GPU: {r['dir']}")
    runs = sorted((r for r in runs if not shared(r)), key=lambda r: (r["world_size"], r["blocks"], r["replicas"]))
    serial = {r["blocks"]: r["ms_max"]["step"] for r in runs if r["world_size"] == 1}
    if 1 not in serial or max((r["world_size"] for r in runs), default=0) < 3:
        return print("tab_multi.tex skipped: it needs one-GPU baselines and runs on 3 or more separate GPUs")
    old = {(r["P"], r["B"], r["D"]): r for r in m["scaling"]["runs"]}
    lines, out, prev = [], [f"T2. Layouts on up to four GPUs ({os.path.dirname(runs[0]['dir']) or '.'}, measured {day(runs)})"], None
    out.append(f"  link model: {link_rate(m) / 1e6:.1f} MB/s in each direction, from the two-GPU run of Nov. 23")
    for r in runs:
        P, B, D, mx, mean = r["world_size"], r["blocks"], r["replicas"], r["ms_max"], r["ms_mean"]
        ring = r["allreduce_bytes_per_rank_per_block_step"]
        vs_serial = serial[B] / mx["step"] if B in serial else None
        vs_one = serial[1] / mx["step"]
        pred = old[(1, 1, 1)]["step"] / model_step(m, P, B, ring) if P > 1 and (1, B, 1) in old else None
        if prev is not None and prev != P:
            lines.append("\\midrule")
        prev = P
        cell = "n/a" if vs_serial is None else f"{vs_serial:.2f}"
        if P > 1 and B * D == P and vs_serial is not None:  # every GPU trains one block: the main comparison
            cell = f"\\textbf{{{cell}}}"
        lines.append(f"{P} & {B} & {D} & {mx['step']:.1f} & {mx['compute']:.1f} & {mx['allreduce']:.1f} & "
                     f"{mx['optimizer']:.1f} & {r['device_memory_gb_max']:.2f} & "
                     f"{cell} & {vs_one:.2f} & "
                     f"{'n/a' if pred is None else f'{pred:.2f}'} \\\\")
        fact = f"  P={P} B={B} D={D}: step {mx['step']:.1f} ms on the slowest rank"
        if (P, B, D) in old:
            was = old[(P, B, D)]["step"]
            fact += f" (Nov. 23: {was:.1f}, {100.0 * (mx['step'] / was - 1.0):+.1f}%)"
        if P > 1:
            fact += f", {vs_serial:.2f}x over the same blocks on one GPU, {vs_one:.2f}x over end-to-end on one GPU"
            fact += f" (model {pred:.2f}x)" if pred is not None else ""
            fact += f", slowest rank computes {100.0 * (mx['compute'] / mean['compute'] - 1.0):.1f}% longer than the mean"
        if P > 2:
            vals[f"ghcP{P}B{B}D{D}"] = f"{vs_one:.2f}"
            vals[f"ghcP{P}B{B}D{D}serial"] = f"{vs_serial:.2f}"
            if D > 1:
                vals[f"ghcP{P}B{B}D{D}share"] = f"{100.0 * mean['allreduce'] / mean['step']:.0f}"
        if D > 1:
            fact += (f"\n      all-reduce {mean['allreduce']:.1f} ms mean and {mx['allreduce']:.1f} ms max over ranks, "
                     f"{100.0 * mean['allreduce'] / mean['step']:.0f}% of the mean step, ring traffic {ring / 1e6:.1f} MB per GPU, "
                     f"which is {ring / 1e6 / (mean['allreduce'] / 1e3):.0f} MB/s at the mean all-reduce time")
        out.append(fact)
    facts.append("\n".join(out))
    write(gen, "tab_multi.tex", r"""\begin{table}[!htb]
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{\lead{multi}Layouts on up to four GHC machines with one GPU each, measured in one session on """ + day(runs) + r""".
The columns are those of Table~\ref{tab:scaling}, and bold marks the layouts in which every GPU trains one
block. The last column is the speedup over one GPU that the link model predicted from the two-GPU runs of
Table~\ref{tab:scaling} before these runs were made.}
\label{tab:multi}
\begin{tabular}{@{}rrrB{1.3cm}B{1.3cm}B{1.3cm}B{1.3cm}B{1.3cm}B{1.3cm}B{1.3cm}B{1.0cm}@{}}
\toprule
$P$ & $B$ & $D$ & Step & Compute & All-reduce & Optimizer & Memory (GB) & vs.\ serial & vs.\ 1-GPU & Model \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------------------------ time breakdown
KINDS = [("linear layers forward", "Linear layers, forward"), ("linear layers backward", "Linear layers, backward"),
         ("bias additions", "Bias additions"),
         ("attention matmuls", "Attention products"), ("attention softmax and permutes", "Attention softmax and permutations"),
         ("LayerNorm, modulation and gates", "LayerNorm, modulation, and gates"), ("GELU and SiLU", "GELU and SiLU"),
         ("embeddings and conditioning", "Embeddings and conditioning"), ("batch and loss", "Batch construction and loss"),
         ("all-reduce", "All-reduce"), ("optimizer and EMA", "Optimizer and EMA"), ("outside the step", "Outside the step")]


def variant(r):
    return ("fuse" if r.get("fuse") else "naive" if r.get("row_threads", 32) == 1 else "tf32" if r.get("tf32") else
            "wide" if r.get("wide") else "")


def profile_part(dirs, gen, facts, vals):
    runs = {(r["blocks"], r["micro_batch"], "profile_ms" in r): r for r in load(dirs)
            if not variant(r) and r["world_size"] == 1}
    profiled = sorted((b, mb) for b, mb, p in runs if p)
    if not profiled:
        return print("tab_profile.tex skipped: no run with a profile_ms entry (scripts/profile.sh)")
    top = 32 if any(mb == 32 for _, mb in profiled) else max(mb for _, mb in profiled)  # the micro-batch of all other runs
    blocks = [b for b, mb in profiled if mb == top]
    prof = {b: runs[(b, top, True)]["profile_ms"] for b in blocks}
    total = {b: sum(prof[b].values()) for b in blocks}
    plain = {b: runs[(b, top, False)]["ms_max"]["step"] for b in blocks if (b, top, False) in runs}
    name = lambda b: "End-to-end" if b == 1 else f"$B={b}$"  # noqa: E731
    lines = []
    out = [f"T1. Time breakdown ({os.path.dirname(runs[(blocks[0], top, True)]['dir']) or '.'}, measured {day(list(runs.values()))}), "
           f"micro-batch {top}"]
    for b in blocks:
        out.append(f"  B={b}: profiled step {total[b]:.1f} ms" + (f", normal step {plain[b]:.1f} ms, profiling adds "
                   f"{100.0 * (total[b] / plain[b] - 1.0):.1f}%" if b in plain else ""))
    for key, label in KINDS:
        if all(prof[b].get(key, 0.0) < 0.0005 * total[b] for b in blocks):
            continue  # under 0.05 % everywhere, for example the all-reduce on one GPU
        lines.append(label + "".join(f" & {prof[b].get(key, 0.0):.1f} & {100.0 * prof[b].get(key, 0.0) / total[b]:.1f}"
                                     for b in blocks) + " \\\\")
        fact = f"  {key:<34}" + "".join(f"  B={b}: {prof[b].get(key, 0.0):>8.1f} ms {100.0 * prof[b].get(key, 0.0) / total[b]:>5.1f}%"
                                         for b in blocks)
        if len(blocks) > 1:
            fact += f"   difference {prof[blocks[-1]].get(key, 0.0) - prof[blocks[0]].get(key, 0.0):+.1f} ms"
        out.append(fact)
    for b in blocks:
        gemm = sum(prof[b].get(k, 0.0) for k in ("linear layers forward", "linear layers backward", "attention matmuls"))
        out.append(f"  B={b}: cuBLAS calls (linear layers and attention products) {100.0 * gemm / total[b]:.1f}% of the step, "
                   f"our kernels and everything else {100.0 * (1.0 - gemm / total[b]):.1f}%")
        vals[f"cublasShareB{b}"] = f"{100.0 * gemm / total[b]:.0f}"
        vals[f"kernelShareB{b}"] = f"{100.0 * (1.0 - gemm / total[b]):.0f}"
    if len(blocks) > 1 and all(b in plain for b in blocks):
        out.append(f"  normal step, B={blocks[-1]} minus B={blocks[0]}: {plain[blocks[-1]] - plain[blocks[0]]:+.1f} ms "
                   f"({100.0 * (plain[blocks[-1]] / plain[blocks[0]] - 1.0):+.1f}%)")
    over = " and ".join(f"{100.0 * (total[b] / plain[b] - 1.0):.1f}\\%" for b in blocks if b in plain)
    cols = "".join("B{1.3cm}B{1.0cm}" for _ in blocks)
    gemm = {b: sum(prof[b].get(k, 0.0) for k in ("linear layers forward", "linear layers backward", "attention matmuls"))
            for b in blocks}  # the two subtotals that the text of the report builds on
    sums = ("cuBLAS calls: linear layers and attention products" +
            "".join(f" & {gemm[b]:.1f} & {100.0 * gemm[b] / total[b]:.1f}" for b in blocks) + " \\\\\n" +
            "Our kernels: all other rows" +
            "".join(f" & {total[b] - gemm[b]:.1f} & {100.0 * (1.0 - gemm[b] / total[b]):.1f}" for b in blocks) + " \\\\")
    write(gen, "tab_profile.tex", r"""\begin{table}[!htb]
\centering\small
\caption{\lead{profile}Time per step by kind of work on one GHC GPU, measured on """ + day(list(runs.values())) + r""", with 512 images per
block per step and micro-batches of """ + str(top) + r""". The times are exclusive wall-clock times from the profile mode, which waits for
the GPU after every group of kernels. The linear layers and the attention products are cuBLAS calls, and
the other rows are our kernels. The two rows above the step add them up.""" + (f" The profiled step is {over} longer than the normal step." if over else "") + r"""}
\label{tab:profile}
\begin{tabular}{@{}l""" + cols + r"""@{}}
\toprule
 & """ + " & ".join(f"\\multicolumn{{2}}{{c}}{{{name(b)}}}" for b in blocks) + r""" \\
Kind of work""" + "".join(" & ms & \\%" for _ in blocks) + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\midrule
""" + sums + r"""
\midrule
Step""" + "".join(f" & {total[b]:.1f} & 100.0" for b in blocks) + r""" \\
\bottomrule
\end{tabular}
\end{table}
""")
    micros = sorted({mb for _, mb, p in runs if not p})
    bl = [b for b in sorted({b for b, _, p in runs if not p}) if sum((b, mb, False) in runs for mb in micros) > 1]
    if len(micros) > 1 and bl:
        lines = []
        usual = 32 if 32 in micros else micros[-1]  # the micro-batch of all other runs
        for mb in micros:
            cells = []
            for b in bl:
                r, ref = runs.get((b, mb, False)), runs.get((b, usual, False))
                rel = "n/a" if r is None or ref is None else f"{r['ms_max']['step'] / ref['ms_max']['step']:.3f}"
                cells.append("n/a & n/a & n/a" if r is None else
                             f"{r['ms_max']['step']:.1f} & {rel} & {r['device_memory_gb_max']:.2f}")
            acc = next((runs[(b, mb, False)]["accumulation"] for b in bl if (b, mb, False) in runs), "n/a")
            lines.append(f"{mb} & {acc} & " + " & ".join(cells) + " \\\\")
            out.append(f"  micro-batch {mb}: " + ", ".join(
                f"B={b} step {runs[(b, mb, False)]['ms_max']['step']:.1f} ms" for b in bl if (b, mb, False) in runs))
        for b in bl:
            if (b, micros[0], False) in runs and (b, micros[-1], False) in runs:
                lo, hi = runs[(b, micros[0], False)]["ms_max"]["step"], runs[(b, micros[-1], False)]["ms_max"]["step"]
                out.append(f"  B={b}: micro-batch {micros[0]} takes {100.0 * (lo / hi - 1.0):+.1f}% compared with micro-batch {micros[-1]}")
        write(gen, "tab_micro.tex", r"""\begin{table}[!htb]
\centering\small
\caption{\lead{micro}Step time and GPU memory for different micro-batch sizes on one GHC GPU, measured on
""" + day(list(runs.values())) + r""". Every step processes 512 images per block, so a smaller micro-batch means more accumulation steps of smaller kernels.
Relative is the step time divided by the one at micro-batch """ + str(usual) + r""". n/a marks a configuration without
a run.}
\label{tab:micro}
\begin{tabular}{@{}rr""" + "".join("B{1.5cm}B{1.3cm}B{1.1cm}" for _ in bl) + r"""@{}}
\toprule
 & & """ + " & ".join(f"\\multicolumn{{3}}{{c}}{{{name(b)}}}" for b in bl) + r""" \\
Micro-batch & Accumulation""" + "".join(" & Step (ms) & Relative & GB" for _ in bl) + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    facts.append("\n".join(out))


# ------------------------------------------------------------------------------------ variants of the trainer
OPT_COLS = [("bias additions", "Bias additions"), ("attention softmax and permutes", "Attention softmax, permutations"),
            ("LayerNorm, modulation and gates", "LayerNorm, modulation, gates"), ("GELU and SiLU", "GELU, SiLU")]
OPT_ROWS = [("naive", "One thread per row"), ("", "One warp per row (baseline)"), ("fuse", "Baseline with fused bias additions")]


def change(new, base):
    """'3.1% shorter' or '0.4% longer': how a time compares with the baseline."""
    d = 100.0 * (new / base - 1.0)
    return f"{abs(d):.1f}% {'longer' if d > 0 else 'shorter'}"


def last_loss(run):
    f = os.path.join(run["dir"], "log.jsonl")
    lines = [json.loads(line) for line in open(f) if line.strip()] if os.path.exists(f) else []
    return lines[-1]["loss"] if lines else None


def opt_part(dirs, gen, facts, vals):
    runs = {(r["blocks"], r["micro_batch"], variant(r), "profile_ms" in r): r for r in load(dirs) if r["world_size"] == 1}
    pick = sorted((b, mb) for b, mb, v, p in runs if v and not p and (b, mb, "", False) in runs)
    if not pick:
        return print("tab_opt.tex skipped: no fuse or naive run next to a normal run (scripts/profile.sh)")
    b, mb = pick[0]
    base = runs[(b, mb, "", False)]["ms_max"]["step"]
    out = [f"T7. Variants of the trainer, B={b}, micro-batch {mb} ({os.path.dirname(runs[(b, mb, '', False)]['dir']) or '.'}, "
           f"measured {day(list(runs.values()))})"]
    lines = []
    for v, label in OPT_ROWS:
        plain, prof = runs.get((b, mb, v, False)), runs.get((b, mb, v, True))
        if plain is None:
            continue
        step = plain["ms_max"]["step"]
        cells = [f"{prof['profile_ms'].get(k, 0.0):.1f}" if prof else "n/a" for k, _ in OPT_COLS]
        lines.append(f"{label} & {step:.1f} & {step / base:.3f} & " + " & ".join(cells) + " \\\\")
        fact = f"  {v or 'baseline':<8} step {step:.1f} ms ({100.0 * (step / base - 1.0):+.1f}% against the baseline)"
        if prof:
            fact += f", profiled step {sum(prof['profile_ms'].values()):.1f} ms"
            fact += "".join(f"\n      {k:<34} {prof['profile_ms'].get(k, 0.0):>8.1f} ms" for k in prof["profile_ms"])
        out.append(fact)
    if (b, mb, "fuse", False) in runs:
        fuse = runs[(b, mb, "fuse", False)]
        vals["fuseChange"] = change(fuse["ms_max"]["step"], base).replace("%", "\\%")
        same = last_loss(fuse) is not None and last_loss(fuse) == last_loss(runs[(b, mb, "", False)])
        out.append(f"  fused bias additions: step {change(fuse['ms_max']['step'], base)}, "
                   f"final losses identical to the baseline: {'yes' if same else 'NO, check the log'}")
    if (b, mb, "naive", False) in runs:
        naive = runs[(b, mb, "naive", False)]
        out.append(f"  one thread per row: step {change(naive['ms_max']['step'], base)} than the baseline")
        pn, pb = runs.get((b, mb, "naive", True)), runs.get((b, mb, "", True))
        if pn and pb:
            rows = ("attention softmax and permutes", "LayerNorm, modulation and gates")
            tn, tb = (sum(x["profile_ms"].get(k, 0.0) for k in rows) for x in (pn, pb))
            vals["rowChange"] = f"{tn / tb:.1f}\\x\\ faster" if tn >= tb else f"{tb / tn:.1f}\\x\\ slower"
            out.append(f"  the two kinds of work that hold the row kernels take {tn:.1f} ms with one thread per row and {tb:.1f} ms "
                       f"with one warp per row: the warp mapping is {tn / tb:.2f} times as fast on them")
    facts.append("\n".join(out))
    write(gen, "tab_opt.tex", r"""\begin{table}[!htb]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{\lead{opt}Variants of the trainer on one GHC GPU for the end-to-end model with micro-batches of """ + str(mb) + r""",
measured on """ + day(list(runs.values())) + r""". Step is
the time of a normal run, and Relative compares it with the baseline, which is the trainer of all other
measurements. The other columns are times from the profiled runs, in ms per step, for the kinds of work
that the variants change.}
\label{tab:opt}
\begin{tabular}{@{}lB{1.2cm}B{1.2cm}B{1.5cm}B{2.2cm}B{2.2cm}B{1.3cm}@{}}
\toprule
Variant & Step (ms) & Relative & """ + " & ".join(label for _, label in OPT_COLS) + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------------------------ blocks at once on one GPU
def is_mps(r):
    return os.path.basename(os.path.normpath(r["dir"])).endswith("_mps")


def share_part(dirs, gen, facts, vals):
    """Runs in which n processes trained n blocks on the same GPU, as plain processes (time slices) and
    through MPS, next to the run of one process that trained the same n blocks in turn (same GPU, model,
    micro-batch, and folder)."""
    runs = [r for r in load(dirs) if "profile_ms" not in r and not variant(r)]
    key = lambda r: (r["device"], r.get("hidden", 384), r["micro_batch"], r["blocks"], os.path.dirname(os.path.normpath(r["dir"])))  # noqa: E731
    turn = {key(r): r for r in runs if r["world_size"] == 1}
    groups = {}
    for r in runs:
        if r["world_size"] == r["blocks"] > 1 and r.get("gpus") == 1 and key(r) in turn:
            groups.setdefault(key(r), {})["mps" if is_mps(r) else "slices"] = r
    if not groups:
        return print("tab_share.tex skipped: no run of several blocks at once on one GPU next to the same blocks in turn")
    every = [r for g in groups.values() for r in g.values()]
    out = [f"T9. Several blocks at the same time on one GPU, one process per block (measured {day(every)})"]
    best = {}  # one table row per GPU and number of blocks: the folder whose runs have the most timed steps
    for k, g in groups.items():
        steps = max(r["timed_steps"] for r in g.values())
        if k[:4] not in best or steps > best[k[:4]][1]:
            best[k[:4]] = (k, steps)
    lines, pick = [], {}
    for k in sorted(groups):
        g, one, n = groups[k], turn[k], k[3]
        a = one["ms_max"]["step"]
        cells, parts = [], []
        for how, label in (("slices", "time slices"), ("mps", "MPS")):
            r = g.get(how)
            if r is None:
                cells += ["n/a", "n/a"]
                continue
            b = r["ms_max"]["step"]
            cells += [f"{b:.1f}", f"{b / a:.2f}"]
            fact = f"{label} {b:.1f} ms ({change(b, a)}, ratio {b / a:.2f}), GPU memory {r['device_memory_gb_max']:.2f} GB"
            if how == "mps":
                fact += ", MPS server log in the run folder: " + (
                    "yes" if os.path.exists(os.path.join(r["dir"], "server.log")) else "NO, so the run may not have used MPS")
            parts.append(fact)
            # the poster shows two blocks, preferably through MPS and on the RTX 2080
            rank = (how != "mps", "2080" not in k[0])
            if n == 2 and (2 not in pick or rank < pick[2][0]):
                pick[2] = (rank, change(b, a), "with MPS" if how == "mps" else "in time slices")
        if best[k[:4]][0] == k:
            lines.append(f"{short(k[0])} & {n} & {k[2]} & {a:.1f} & " + " & ".join(cells) + " \\\\")
        out.append(f"  {k[0]}, {one.get('model', 'DiT-S/2')}, {n} blocks, micro-batch {k[2]}: in turn {a:.1f} ms with "
                   f"{one['device_memory_gb_max']:.2f} GB, " + ", ".join(parts) + f" ({k[4]})")
    if 2 in pick:
        vals["shareChange2"] = pick[2][1].replace("%", "\\%")
        vals["shareHow2"] = pick[2][2]
    facts.append("\n".join(out))
    write(gen, "tab_share.tex", r"""\begin{table}[!htb]
\centering\small
\caption{\lead{share}Several blocks on one GPU, measured on """ + days(every) + r""". In turn is one process that trains the blocks
one after the other.
Time slices and MPS are one process per block, all on the same GPU at the same time, as plain processes
and through the Multi-Process Service. Times are ms per step, in which every block processes 512 images.
Ratio is the time at once divided by the time in turn, so a value below 1 means that the GPU had
capacity left.}
\label{tab:share}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrB{1.3cm}B{1.4cm}B{1.15cm}B{1.4cm}B{1.15cm}@{}}
\toprule
 & & & In turn & \multicolumn{2}{c}{Time slices} & \multicolumn{2}{c}{MPS} \\
GPU & Blocks & Micro-batch & (ms) & (ms) & Ratio & (ms) & Ratio \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------------------------ a larger GPU and model
GEMM_KINDS = ("linear layers forward", "linear layers backward", "attention matmuls")
VARIANTS = {"fuse": ", fused bias", "naive": ", thread per row", "tf32": ", TF32"}
ROW_KINDS = ("attention softmax and permutes", "LayerNorm, modulation and gates")


def big_part(dirs, m, gen, facts, vals):
    runs = {(r["device"], r.get("hidden", 384), r["micro_batch"], variant(r), "profile_ms" in r): r
            for r in load(dirs) if r["world_size"] == 1 and r["blocks"] == 1}
    plain = sorted(k[:3] for k in runs if not k[3] and not k[4])
    if not plain:
        return print("tab_big.tex skipped: no end-to-end run under the folders of scripts/profile.sh big")
    name = lambda r: r.get("model", "DiT-S/2") if r.get("model", "DiT-S/2") != "DiT" else f"hidden size {r.get('hidden')}"  # noqa: E731
    devices = sorted({d for d, _, _ in plain})
    every = [runs[k + ("", False)] for k in plain]
    out = [f"T8. A larger GPU and a larger model, end-to-end on one GPU ({', '.join(sorted({os.path.dirname(r['dir']) or '.' for r in every}))}, "
           f"measured {day(every)})"]
    rows = []  # per GPU and model: the micro-batch sizes, then the variants next to the baseline of their micro-batch
    for dev, hidden in sorted({k[:2] for k in plain}):
        mbs = [mb for d, h, mb in plain if (d, h) == (dev, hidden)]
        rows += [(dev, hidden, mb, "") for mb in mbs]
        rows += [(dev, hidden, mb, v) for v in VARIANTS for mb in mbs if (dev, hidden, mb, v, False) in runs]
    lines, prev = [], None
    for dev, hidden, mb, v in rows:
        r, p = runs[(dev, hidden, mb, v, False)], runs.get((dev, hidden, mb, v, True))
        step, rate = r["ms_max"]["step"], tflop_per_step(r) / (r["ms_max"]["step"] / 1e3)
        cells, fact = ["n/a", "n/a", "n/a"], ""
        if p:
            total = sum(p["profile_ms"].values())
            shares = [100.0 * sum(p["profile_ms"].get(k, 0.0) for k in kinds) / total
                      for kinds in (GEMM_KINDS, ("bias additions",), ROW_KINDS)]
            cells = [f"{x:.1f}" for x in shares]
            fact = (f", profiled step {total:.1f} ms: cuBLAS calls {shares[0]:.1f}%, bias additions {shares[1]:.1f}%, "
                    f"softmax, permutes, LayerNorm, modulation and gates {shares[2]:.1f}%")
        if prev not in (None, (dev, hidden)):
            lines.append("\\midrule")
        prev = (dev, hidden)
        lines.append((f"{short(dev)} & " if len(devices) > 1 else "") + f"{name(r)}{VARIANTS.get(v, '')} & {mb} & {step:.1f} & "
                     f"{1e3 * r['batch_per_block'] / step:.0f} & {r['device_memory_gb_max']:.1f} & {rate:.1f} & " + " & ".join(cells) + " \\\\")
        if not v:
            out.append(f"  {dev}, {name(r)} ({r['params_per_block']:,} parameters, {tflop_per_step(r):.1f} TFLOP per step by count), "
                       f"micro-batch {mb}: step {step:.1f} ms, {1e3 * r['batch_per_block'] / step:.0f} images/s, "
                       f"{r['device_memory_gb_max']:.1f} GB, {rate:.1f} TFLOP/s" + fact)
    for dev, hidden in sorted({k[:2] for k in plain}):
        mbs = [mb for d, h, mb in plain if (d, h) == (dev, hidden)]
        lo, hi = runs[(dev, hidden, mbs[0], "", False)], runs[(dev, hidden, mbs[-1], "", False)]
        if len(mbs) > 1:
            out.append(f"  {dev}, {name(lo)}: the step with micro-batch {mbs[-1]} is {change(hi['ms_max']['step'], lo['ms_max']['step'])} "
                       f"than with micro-batch {mbs[0]}")
        for v, label in (("fuse", "fused bias additions"), ("naive", "one thread per row"), ("tf32", "TF32 tensor cores")):
            for mb in mbs:
                if (dev, hidden, mb, v, False) in runs:
                    base, var = runs[(dev, hidden, mb, "", False)], runs[(dev, hidden, mb, v, False)]
                    fact = (f"  {dev}, {name(base)}, micro-batch {mb}, {label}: step {var['ms_max']['step']:.1f} ms, "
                            f"{change(var['ms_max']['step'], base['ms_max']['step'])} than the baseline")
                    if v == "fuse":
                        same = last_loss(var) is not None and last_loss(var) == last_loss(base)
                        fact += f", final losses identical to the baseline: {'yes' if same else 'NO, check the log'}"
                    pv, pb = runs.get((dev, hidden, mb, v, True)), runs.get((dev, hidden, mb, "", True))
                    if v == "tf32":
                        fact += f", final losses {last_loss(var)} against {last_loss(base)} without TF32"
                        if hidden == 384 and "tf32Change" not in vals:
                            vals["tf32Change"] = change(var["ms_max"]["step"], base["ms_max"]["step"]).replace("%", "\\%")
                        if pv and pb:
                            sv, sb = (100.0 * sum(x["profile_ms"].get(k, 0.0) for k in GEMM_KINDS) / sum(x["profile_ms"].values())
                                      for x in (pv, pb))
                            fact += f", cuBLAS share of the profiled step {sv:.1f}% against {sb:.1f}%"
                    if v == "naive" and pv and pb:
                        tn, tb = (sum(x["profile_ms"].get(k, 0.0) for k in ROW_KINDS) for x in (pv, pb))
                        fact += f", the kinds of work with the row kernels take {tn:.1f} ms against {tb:.1f} ms with one warp per row"
                    out.append(fact)
        if hidden == 384 and (dev, 384, 32, "", False) in runs:
            ref, here = m["speed_vs_pytorch"]["c_cuda_ms"], runs[(dev, 384, 32, "", False)]["ms_max"]["step"]
            out.append(f"  {dev}, DiT-S/2, micro-batch 32: {here:.1f} ms per step against {ref:.1f} ms on the RTX 2080 "
                       f"(Nov. 23), {ref / here:.2f} times as fast")
            vals["bigSpeed"] = f"{ref / here:.1f}"
        small = {mb: runs[(dev, 384, mb, "", False)] for d, h, mb in plain if (d, h) == (dev, 384)}
        if hidden != 384:
            for mb in mbs:
                if mb in small:
                    a, b = small[mb], runs[(dev, hidden, mb, "", False)]
                    out.append(f"  {dev}, micro-batch {mb}: {name(b)} takes {b['ms_max']['step'] / a['ms_max']['step']:.2f} times as long "
                               f"as DiT-S/2 for {tflop_per_step(b) / tflop_per_step(a):.2f} times the operations by count")
    facts.append("\n".join(out))
    vals["bigDevice"] = gpu(devices[0])
    write(gen, "tab_big.tex", r"""\begin{table}[!htb]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{\lead{big}The end-to-end model on one """ + " and one ".join(short(d) for d in devices) + r""", measured on """ + day(every) + r""", with 512 images per step.
TFLOP/s is the count of the operations in the matrix products of one step, divided by the step time.
The last three columns are shares of the profiled step: the cuBLAS calls, the bias additions, and the
two kinds of work that hold the row kernels (attention softmax and permutations, and LayerNorm,
modulation, and gates). The rows with fused bias, thread per row, or TF32 differ from the row of the same
model and micro-batch only in that switch.}
\label{tab:big}
\begin{tabular}{@{}""" + ("l" if len(devices) > 1 else "") + r"""lrB{1.3cm}B{1.3cm}B{1.3cm}B{1.3cm}B{1.3cm}B{1.3cm}B{1.3cm}@{}}
\toprule
""" + ("GPU & " if len(devices) > 1 else "") + r"""Model & Micro-batch & Step (ms) & Images/s & Memory (GB) & TFLOP/s & cuBLAS (\%) & Bias (\%) & Rows (\%) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------------------------ the effect of each technique
def effects_part(a, m, gen, facts):
    """One row per technique and GPU: the same workload without and with the technique, from the runs given
    to this script and from data/measured.json. A technique whose runs are missing has no row. If two
    folders measured the same thing on the same GPU, the row with more timed steps is kept."""
    rows, seen = [], {}  # technique, idea of the course, GPU, ms without, ms with, where the numbers come from

    def add(what, idea, dev, without, with_, src, weight=0):
        if not (without and with_):
            return
        k = (what, gpu(dev))
        if k in seen and seen[k][1] >= weight:
            return
        if k in seen:
            rows.remove(seen[k][0])
        row = (what, idea, gpu(dev), without, with_, src)
        rows.append(row)
        seen[k] = (row, weight)

    sp, sc = m["speed_vs_pytorch"], {(r["P"], r["B"], r["D"]): r["step"] for r in m["scaling"]["runs"]}
    add("Our C/CUDA trainer instead of PyTorch", "Own kernels around cuBLAS", "RTX 2080", sp["pytorch_ms"], sp["c_cuda_ms"], "Nov. 23")
    add("Two blocks on two GPUs instead of in turn on one", "No communication", "RTX 2080", sc[(1, 2, 1)], sc[(2, 2, 1)], "Nov. 23")
    add("Two replicas on two GPUs instead of one GPU", "Ring all-reduce", "RTX 2080", sc[(1, 1, 1)], sc[(2, 1, 2)], "Nov. 23")
    step = lambda r: r["ms_max"]["step"] if r else None  # noqa: E731
    # The switches on the lab GPU. From the other GPU (--big) only the tensor cores, which the lab GPU lacks:
    # its other switches are in tab:big and tab:share, next to the text that says how far its runs compare.
    for dirs in (a.profile, a.big):
        idx = {(r["device"], r.get("hidden", 384), r["blocks"], r["micro_batch"], variant(r)): r
               for r in load(dirs) if r["world_size"] == 1 and "profile_ms" not in r}
        for dev in sorted({k[0] for k in idx}):
            get = lambda mb, v="": idx.get((dev, 384, 1, mb, v))  # noqa: E731
            mbs = sorted(k[3] for k in idx if k[0] == dev and k[1:3] == (384, 1) and not k[4])
            src = ", ".join(sorted({day([r]) for k, r in idx.items() if k[0] == dev}))
            v = 32 if 32 in mbs else (mbs[0] if mbs else None)
            add("TF32 tensor cores for the matrix products", "Specialized hardware", dev, step(get(v)), step(get(v, "tf32")), src)
            if dirs is a.big:
                continue
            add("Bias additions fused into the next kernel", "Loop fusion", dev, step(get(v)), step(get(v, "fuse")), src)
            add("One warp per row instead of one thread", "Coalesced memory access", dev, step(get(v, "naive")), step(get(v)), src)
            if len(mbs) > 1:
                add(f"Micro-batches of {mbs[-1]} instead of {mbs[0]}", "Coarser granularity", dev, step(get(mbs[0])), step(get(mbs[-1])), src)
    every = load(a.profile + a.ncsa)
    folder = lambda r: os.path.dirname(os.path.normpath(r["dir"]))  # noqa: E731
    turn = {(r["device"], r["blocks"], r["micro_batch"], folder(r)): r for r in every
            if r["world_size"] == 1 and "profile_ms" not in r and not variant(r)}
    for r in sorted(every, key=lambda r: (r["device"], r["blocks"], is_mps(r))):
        k = (r["device"], r["blocks"], r["micro_batch"], folder(r))
        n = r["blocks"]
        if r["world_size"] == n > 1 and r.get("gpus") == 1 and k in turn and (n == 2 or is_mps(r)):
            add(f"{'Two' if n == 2 else 'Four' if n == 4 else n} blocks at once on one GPU, " + ("through MPS" if is_mps(r) else "as plain processes"),
                "Concurrent kernels" if is_mps(r) else "Time slicing", r["device"], step(turn[k]), step(r), day([r]), r["timed_steps"])
    word = lambda n: {2: "two", 3: "three", 4: "four", 6: "six", 8: "eight", 12: "twelve"}.get(n, str(n))  # noqa: E731
    for dirs in (a.bench, a.ncsa):
        idx = {(r["world_size"], r["blocks"], r["replicas"], r.get("backend", "none")): r for r in load(dirs) if not shared(r)}
        top = max((P for P, _, _, _ in idx), default=0)
        if top < 3 and dirs is a.bench:
            continue  # two lab GPUs are the rows of Nov. 23 above
        most_blocks = max((P for P, B, D, _ in idx if P == B > 1), default=0)  # the most GPUs with blocks only
        most_repl = max((P for P, B, D, _ in idx if P == D > 1), default=0)  # the most GPUs with replicas only
        most_uneven = max((P for P, B, D, _ in idx if D == 1 and B > P > 1), default=0)  # more blocks than GPUs
        for (P, B, D, back), r in sorted(idx.items()):
            if D == 1 and P == B == most_blocks:
                add(f"{word(B).capitalize()} blocks on {word(P)} GPUs instead of in turn on one", "No communication", r["device"],
                    step(idx.get((1, B, 1, "none"))), step(r), day([r]), r["timed_steps"])
            if D == P == most_repl and back != "nccl":
                add(f"{word(D).capitalize()} replicas on {word(P)} GPUs instead of one GPU", "Ring all-reduce", r["device"],
                    step(idx.get((1, 1, 1, "none"))), step(r), day([r]), r["timed_steps"])
            if D == 1 and B > P == most_uneven:
                add(f"{word(B).capitalize()} blocks on {word(P)} GPUs instead of in turn on one, {-(-B // P)} on some GPUs",
                    "Static assignment", r["device"], step(idx.get((1, B, 1, "none"))), step(r), day([r]), r["timed_steps"])
            if 1 < B < P and P == top and back != "nccl":
                add(f"{word(B).capitalize()} blocks with {word(D)} replicas each on {word(P)} GPUs instead of in turn on one",
                    "Blocks and replicas", r["device"], step(idx.get((1, B, 1, "none"))), step(r), day([r]), r["timed_steps"])
            if back == "nccl" and (P == top or P == D == most_repl):
                what = f"{word(D)} replicas" if B == 1 else f"{word(B)} blocks with {word(D)} replicas each"
                add(f"NCCL instead of MPI, {what}", "GPU ring all-reduce", r["device"],
                    step(idx.get((P, B, D, "mpi"))), step(r), day([r]), r["timed_steps"])
    across = ("No communication", "Ring all-reduce", "Static assignment", "Blocks and replicas", "GPU ring all-reduce")
    lines = []  # two groups, and in each the largest effect first
    for title, group in (("Across GPUs", [r for r in rows if r[1] in across]),
                         ("Inside one GPU", [r for r in rows if r[1] not in across])):
        if not group:
            continue
        if lines:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        for w, i, g, x, y, _ in sorted(group, key=lambda r: r[4] / r[3]):
            lines.append(f"{w} & {i} & {g} & {x:.1f} & {y:.1f} & {x / y:.2f} \\\\")
    facts.append("Table tab:effects, the effect of each technique (no TODO, for reference)\n" + "\n".join(
        f"  {w}, {g}: {x:.1f} ms without, {y:.1f} ms with, {x / y:.2f} times as fast ({src})" for w, i, g, x, y, src in rows))
    write(gen, "tab_effects.tex", r"""\begin{table}[!htb]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{\lead{effects}The effect of each technique, measured as the time of one training step of the same
workload without and with it on the same GPU, with the largest effect of each group first. Speedup is the
time without divided by the time with, so a value below 1 means that the technique made the step slower.}
\label{tab:effects}
\begin{tabularx}{\textwidth}{@{}L>{\raggedright\arraybackslash}p{3.1cm}lB{1.4cm}B{1.4cm}B{1.3cm}@{}}
\toprule
Technique & Idea & GPU & Without (ms) & With (ms) & Speedup \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabularx}
\end{table}
""")


# ------------------------------------------------------------------------------------ sample quality
def sample_grid(npy, png):
    """The first 64 images of a samples.npy file (uint8, N x H x W x C) as an 8 x 8 grid, enlarged twice."""
    import numpy as np
    from PIL import Image

    x = np.load(npy, mmap_mode="r")[:64]
    n, h, w, c = x.shape
    grid = np.zeros((8 * h, 8 * w, c), dtype=np.uint8)
    for i in range(n):
        grid[(i // 8) * h:(i // 8 + 1) * h, (i % 8) * w:(i % 8 + 1) * w] = x[i]
    Image.fromarray(grid.squeeze(-1) if c == 1 else grid).resize((16 * w, 16 * h), Image.NEAREST).save(png)


def quality_part(dirs, gen, facts, vals, figdir):
    rows = quality_rows(dirs)
    if not rows:
        return print("tab_fid.tex skipped: no fid.json under the quality runs (scripts/quality.sh)")
    models = sorted({B for B, _ in rows})
    steps = sorted(set.intersection(*[{s for B, s in rows if B == b} for b in models]))
    if not steps:
        return print("tab_fid.tex skipped: the runs have no evaluated step in common")
    final = steps[-1]
    name = lambda b: "End-to-end" if b == 1 else f"$B={b}$"  # noqa: E731
    n = sorted({r["n"] for r in rows.values() if r["n"]})
    out = [f"T3. CIFAR-10 sample quality ({', '.join(sorted({r['dir'] for r in rows.values()}))}, measured {day(list(rows.values()))})",
           f"  samples per FID: {', '.join(str(x) for x in n)}", f"  steps evaluated for every model: {steps}"]
    for r in load(sorted({r["dir"] for r in rows.values()})):
        out.append(f"  trained on: {r['device']}, B={r['blocks']}, {r['ms_max']['step']:.1f} ms per step ({r['dir']})")
    lines = []
    vals["fidSteps"] = f"{final:,}".replace(",", "{,}")
    for b in models:
        rel = rows[(b, final)]["fid"] / rows[(1, final)]["fid"] if (1, final) in rows else None
        vals[f"fidB{b}"] = f"{rows[(b, final)]['fid']:.1f}"
        if rel is not None and b != 1:
            vals[f"fidRelB{b}"] = f"{rel:.2f}"
        lines.append(name(b) + "".join(f" & {rows[(b, s)]['fid']:.2f}" for s in steps) +
                     f" & {rows[(b, final)]['hours']:.1f} & {'n/a' if rel is None else f'{rel:.2f}'} \\\\")
        for s in steps:
            r = rows[(b, s)]
            vs = f", {r['fid'] / rows[(1, s)]['fid']:.3f} of end-to-end" if (1, s) in rows and b != 1 else ""
            out.append(f"  B={b} step {s}: FID {r['fid']:.2f}{vs}, mean block loss {r['loss']:.4f}, {r['hours']:.2f} hours")
    if 1 in models and len(models) > 1:
        worst = max(rows[(b, final)]["fid"] / rows[(1, final)]["fid"] for b in models if b != 1)
        out.append(f"  goal 2 (blockwise FID within 10% of end-to-end at step {final}): "
                   f"{'met' if worst <= 1.10 else 'not met'}, worst ratio {worst:.3f}")
    facts.append("\n".join(out))
    write(gen, "tab_fid.tex", r"""\begin{table}[!htb]
\centering\small
\caption{\lead{fid}CIFAR-10 at equal compute on one GPU, with 512 images per block per step. FID is computed with
clean-fid against the training set from """ + (f"{n[-1]:,}".replace(",", "{,}") if n else "10{,}000") + r""" samples, which are generated with EMA weights and 50 Euler
steps. The last column is the FID after """ + f"{final:,}".replace(",", "{,}") + r""" steps relative to the end-to-end model.}
\label{tab:fid}
\begin{tabular}{@{}l""" + "".join("B{1.5cm}" for _ in steps) + r"""B{1.6cm}B{2.2cm}@{}}
\toprule
 & \multicolumn{""" + str(len(steps)) + r"""}{c}{FID after this many steps} & Hours on & Relative to \\
Model""" + "".join(f" & {s:,}".replace(",", "{,}") for s in steps) + r""" & one GPU & end-to-end \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    for b in models:  # sample grids: the first 64 of the samples that the last FID was computed from
        run = rows[(b, final)]["dir"]
        npy = [f for f in (os.path.join(run, f"step{final}", "samples.npy"), os.path.join(run, "samples.npy")) if os.path.exists(f)]
        # Without samples.npy (a copy of the results without the large files): the grid that scripts/quality.sh
        # wrote as results/figures/<run>.png, next to the folder of the runs or in this repository.
        png = os.path.basename(os.path.normpath(run)) + ".png"
        old = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(run))), "results", "figures", png)
        if not os.path.exists(old):
            old = os.path.join(mf.ROOT, "results", "figures", png)
        if npy and os.path.exists(os.path.join(os.path.dirname(npy[0]), "fid.json")):
            sample_grid(npy[0], os.path.join(figdir, f"cifar_B{b}.png"))
            print("wrote", os.path.relpath(os.path.join(figdir, f"cifar_B{b}.png"), mf.ROOT), "from", npy[0])
        elif os.path.exists(old):
            shutil.copy(old, os.path.join(figdir, f"cifar_B{b}.png"))
            print("copied", os.path.relpath(old, mf.ROOT), "to", os.path.relpath(figdir, mf.ROOT))


# ------------------------------------------------------------------------------------ one multi-GPU node
def ncsa_part(dirs, gen, facts, vals):
    runs = sorted((r for r in load(dirs) if not shared(r)),  # share_part reports the runs that shared a GPU
                  key=lambda r: (r["world_size"], r["blocks"], r["replicas"], r["backend"]))
    serial = {r["blocks"]: r["ms_max"]["step"] for r in runs if r["world_size"] == 1}
    if 1 not in serial or max((r["world_size"] for r in runs), default=0) < 2:
        return print("tab_ncsa.tex skipped: it needs one-GPU baselines and runs on 2 or more separate GPUs")
    device, pmax = runs[0]["device"], max(r["world_size"] for r in runs)
    via = {"none": "n/a", "mpi": "MPI", "nccl": "NCCL"}
    lines, prev = [], None
    out = [f"T6. One node with {pmax} GPUs ({os.path.dirname(runs[0]['dir']) or '.'}, measured {day(runs)}), device: {device}",
           f"  micro-batch {runs[0]['micro_batch']}, {runs[0]['batch_per_block']} images per block per step"]
    vals["ncsaDevice"] = device
    for r in runs:
        P, B, D, mx, mean, back = r["world_size"], r["blocks"], r["replicas"], r["ms_max"], r["ms_mean"], r["backend"]
        vs_serial = serial[B] / mx["step"] if B in serial else None
        vs_one = serial[1] / mx["step"]
        if prev is not None and prev != P:
            lines.append("\\midrule")
        prev = P
        lines.append(f"{P} & {B} & {D} & {via.get(back, back)} & {mx['step']:.1f} & {mx['compute']:.1f} & {mx['allreduce']:.1f} & "
                     f"{r['device_memory_gb_max']:.2f} & {'n/a' if vs_serial is None else f'{vs_serial:.2f}'} & {vs_one:.2f} \\\\")
        fact = f"  P={P} B={B} D={D} ({back}): step {mx['step']:.1f} ms on the slowest rank"
        if P > 1:
            fact += f", {vs_serial:.2f}x over the same blocks on one GPU, {vs_one:.2f}x over end-to-end on one GPU"
            vals[f"ncsaP{P}B{B}D{D}{back if D > 1 else ''}"] = f"{vs_one:.2f}"
            vals[f"ncsaP{P}B{B}D{D}{back if D > 1 else ''}serial"] = f"{vs_serial:.2f}"
        if D > 1:
            ring = r["allreduce_bytes_per_rank_per_block_step"]
            fact += (f"\n      all-reduce {mean['allreduce']:.1f} ms mean and {mx['allreduce']:.1f} ms max over ranks, "
                     f"{100.0 * mean['allreduce'] / mean['step']:.0f}% of the mean step, ring traffic {ring / 1e6:.1f} MB per GPU, "
                     f"which is {ring / 1e9 / (mean['allreduce'] / 1e3):.2f} GB/s at the mean all-reduce time")
            vals[f"ncsaP{P}B{B}D{D}{back}share"] = f"{100.0 * mean['allreduce'] / mean['step']:.0f}"
        out.append(fact)
    out.append("  for comparison, two lab machines over 1 Gb/s Ethernet (Nov. 23): two replicas 1.16x with 44% all-reduce, "
               "two blocks 1.99x over one GPU")
    facts.append("\n".join(out))
    write(gen, "tab_ncsa.tex", r"""\begin{table}[!htb]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{\lead{ncsa}Layouts on one NCSA node with """ + str(pmax) + " " + device.replace("_", r"\_") + r""" GPUs, measured on """ + day(runs) + r""",
with """ + str(runs[0]["batch_per_block"]) + r""" images per block per step and micro-batches of """ + str(runs[0]["micro_batch"]) + r""". Times are ms per step on the slowest rank. The
fourth column is the library that carries the gradient all-reduce.}
\label{tab:ncsa}
\begin{tabular}{@{}rrrcB{1.3cm}B{1.3cm}B{1.3cm}B{1.3cm}B{1.3cm}B{1.3cm}@{}}
\toprule
$P$ & $B$ & $D$ & All-reduce via & Step & Compute & All-reduce & Memory (GB) & vs.\ serial & vs.\ 1-GPU \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------------------------ further experiments
TRIES = [  # label, course topic, run folder without, run folder with (scripts/profile.sh tries, ghc_multi.sh comm)
    ("A thread block per 32 features in two backward reductions, micro-batch 32", "Parallel slack", "B1_m32", "B1_m32_wide"),
    ("The same at micro-batch 8", "Parallel slack", "B1_m8", "B1_m8_wide"),
    ("Micro-batches of 64 instead of 32, 2 blocks", "Granularity", "B2_m32", "B2_m64"),
    ("2 blocks at once on one GPU through MPS", "Concurrent kernels", "B2_m32", "S2_m32_mps"),
    ("The same with the block-wide reductions", "Concurrent kernels", "B2_m32_wide", "S2_m32_wide_mps"),
    ("Gradients as bfloat16, 2 replicas", "Fewer bytes", "P2_B1_D2", "P2_B1_D2_bf16"),
    (r"Gradients as bfloat16, 2 blocks $\times$ 2 replicas", "Fewer bytes", "P4_B2_D2", "P4_B2_D2_bf16"),
    ("Gradients as bfloat16, 4 replicas", "Fewer bytes", "P4_B1_D4", "P4_B1_D4_bf16"),
    ("Ring instead of Rabenseifner's algorithm (the default), 4 replicas", "Collective algorithm", "P4_B1_D4", "P4_B1_D4_ring"),
    ("Recursive doubling instead of the default, 4 replicas", "Collective algorithm", "P4_B1_D4", "P4_B1_D4_recdoubling"),
    ("Rabenseifner's algorithm forced, 4 replicas", "Collective algorithm", "P4_B1_D4", "P4_B1_D4_rabenseifner"),
    ("Ring in pieces of 8 MB instead of whole, 4 replicas", "Pipelined pieces (flits)", "P4_B1_D4_ring", "P4_B1_D4_segring8192k"),
    ("Ring in pieces of 1 MB instead of whole, 4 replicas", "Pipelined pieces (flits)", "P4_B1_D4_ring", "P4_B1_D4_segring1024k"),
    ("Ring in pieces of 64 KB instead of whole, 4 replicas", "Pipelined pieces (flits)", "P4_B1_D4_ring", "P4_B1_D4_segring64k"),
    (r"Ring instead of the default, 2 blocks $\times$ 2 replicas", "Collective algorithm", "P4_B2_D2", "P4_B2_D2_ring"),
    (r"Ring in pieces of 1 MB instead of whole, 2 blocks $\times$ 2 replicas", "Pipelined pieces (flits)", "P4_B2_D2_ring", "P4_B2_D2_segring1024k"),
]


def final_loss(r):
    """Losses of the last log line of a run, one per block."""
    try:
        with open(os.path.join(r["dir"], "log.jsonl")) as f:
            return json.loads(f.read().strip().splitlines()[-1])["loss"]
    except (OSError, IndexError, KeyError, ValueError):
        return None


def tries_part(dirs, gen, facts, vals):
    runs = {os.path.basename(os.path.normpath(r["dir"])): r for r in load(dirs)}
    serial = {r["blocks"]: r["ms_max"]["step"] for r in runs.values() if r["world_size"] == 1 and r.get("replicas", 1) == 1
              and os.path.basename(os.path.normpath(r["dir"])).startswith("P1_")}
    out, lines = [f"T10. Further experiments ({', '.join(sorted({os.path.dirname(r['dir']) for r in runs.values()}))}, "
                  f"measured {day(list(runs.values()))})" if runs else "T10. Further experiments: no runs"], []
    for label, topic, a, b in TRIES:
        if a not in runs or b not in runs:
            out.append(f"  {label}: not measured (needs {a} and {b})")
            continue
        ra, rb = runs[a], runs[b]
        ta, tb = ra["ms_max"]["step"], rb["ms_max"]["step"]
        lines.append(f"{label} & {topic} & {gpu(rb['device'])} & {ta:.1f} & {tb:.1f} & {ta / tb:.2f} \\\\")
        fact = f"  {label}: step {ta:.1f} ms without, {tb:.1f} ms with, {ta / tb:.2f} times as fast ({100.0 * (tb / ta - 1.0):+.1f}%)"
        if rb.get("replicas", 1) > 1:
            for name, r in (("without", ra), ("with", rb)):
                mean, ring = r["ms_mean"], r["allreduce_bytes_per_rank_per_block_step"] * r["blocks"] / max(r["groups"], 1)
                fact += (f"\n      {name}: all-reduce {mean['allreduce']:.1f} ms mean ({100.0 * mean['allreduce'] / mean['step']:.0f}% "
                         f"of the step), {ring / 1e6:.1f} MB per GPU, {ring / 1e6 / (mean['allreduce'] / 1e3):.0f} MB/s, "
                         f"{r.get('allreduce_dtype', 'float32')}, Open MPI algorithm {r.get('mpi_allreduce_algorithm', 'default')}, "
                         f"pieces of {r.get('mpi_allreduce_segment_bytes', 'default')} bytes")
                if r["blocks"] in serial:
                    fact += f", {serial[r['blocks']] / r['ms_max']['step']:.2f}x over the same blocks in turn on one GPU"
                ex = r.get("allreduce_exchange_ms")
                if ex:  # the rest of the all-reduce is the copies between GPU and host and the conversions
                    rest = mean["allreduce"] - ex["mean"]
                    fact += (f", inside MPI_Allreduce {ex['mean']:.1f} ms mean, copies and conversions {rest:.1f} ms "
                             f"({100.0 * rest / mean['allreduce']:.1f}% of the all-reduce, {100.0 * rest / mean['step']:.1f}% of the step)")
        la, lb = final_loss(ra), final_loss(rb)
        if la and lb and len(la) == len(lb) and ra["steps"] == rb["steps"]:  # losses of equally long runs only
            diff = max(abs(x - y) / abs(x) for x, y in zip(la, lb))
            fact += f"\n      final losses without {', '.join(f'{x:.5f}' for x in la)}, with {', '.join(f'{y:.5f}' for y in lb)}, " \
                    f"largest relative difference {diff:.1e}, after {rb['steps']} steps"
        out.append(fact)
    four = sorted((r["ms_mean"]["allreduce"], name) for name, r in runs.items() if name.startswith("P4_B1_D4")
                  and name[len("P4_B1_D4"):] in ("", "_ring", "_recdoubling", "_rabenseifner") or name.startswith("P4_B1_D4_segring"))
    if four:  # every algorithm and piece size of the 4-replica all-reduce, fastest first
        out.append("  All-reduce of 4 replicas, ms per step (mean over ranks), fastest first: " +
                   ", ".join(f"{name[len('P4_B1_D4_'):] or 'default'} {ms:.1f}" for ms, name in four))
    for key, run, blocks in (("bfTwoByTwo", "P4_B2_D2_bf16", 2), ("bfTwoByTwoBefore", "P4_B2_D2", 2),
                             ("bfFourReplicas", "P4_B1_D4_bf16", 1), ("bfTwoReplicas", "P2_B1_D2_bf16", 1),
                             ("bfTwoByTwoOne", "P4_B2_D2_bf16", 1)):  # the last one over the end-to-end model
        if run in runs and blocks in serial:
            vals[key] = f"{serial[blocks] / runs[run]['ms_max']['step']:.2f}"
    for key, a, b in (("wideChange", "B1_m32", "B1_m32_wide"), ("wideChangeEight", "B1_m8", "B1_m8_wide")):
        if a in runs and b in runs:
            ta, tb = runs[a]["ms_max"]["step"], runs[b]["ms_max"]["step"]
            vals[key] = f"{abs(100.0 * (1.0 - tb / ta)):.1f}\\% {'shorter' if tb < ta else 'longer'}"
    if "P4_B1_D4_ring" in runs and 1 in serial:  # four replicas with the ring forced
        r = runs["P4_B1_D4_ring"]
        vals["ringFourReplicas"] = f"{serial[1] / r['ms_max']['step']:.2f}"
        ring = r["allreduce_bytes_per_rank_per_block_step"] * r["blocks"] / max(r["groups"], 1)
        vals["ringFourRate"] = f"{ring / 1e6 / (r['ms_mean']['allreduce'] / 1e3):.0f}"
    facts.append("\n".join(out))
    if not lines:
        return print("tab_tries.tex skipped: no pair of runs of TRIES")
    write(gen, "tab_tries.tex", r"""\begin{table}[!htb]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{\lead{tries}Further experiments on lab machines, measured on """ + day(list(runs.values())) + r""". Each row compares the
time of one training step of the same workload without and with the change. Speedup is the time without
divided by the time with, so a value below 1 means that the change made the step slower.}
\label{tab:tries}
\begin{tabularx}{\textwidth}{@{}L>{\raggedright\arraybackslash}p{3.0cm}lB{1.4cm}B{1.4cm}B{1.3cm}@{}}
\toprule
Experiment & Course topic & GPU & Without (ms) & With (ms) & Speedup \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabularx}
\end{table}
""")


# ------------------------------------------------------------------------------------ overlapped all-reduce
OVER = "Overlap of communication and computation"
BEST = [  # label, course topic, run folder without, run folder with (scripts/ghc_multi.sh best)
    (r"All-reduce of a block during the gradient of the next one, 2 blocks $\times$ 2 replicas on 2 GPUs", OVER,
     "P2_B2_D2", "P2_B2_D2_overlap"),
    (r"The same, 4 blocks $\times$ 2 replicas on 4 GPUs", OVER, "P4_B4_D2", "P4_B4_D2_overlap"),
    (r"The same with the ring and bfloat16, 2 blocks $\times$ 4 replicas on 4 GPUs", OVER,
     "P4_B2_D4_ring_bf16", "P4_B2_D4_ring_bf16_overlap"),
    (r"2 blocks on 4 GPUs as bfloat16: 4 replicas each, overlapped, instead of 2 replicas each", "Choice of layout",
     "P4_B2_D2_bf16", "P4_B2_D4_ring_bf16_overlap"),
    ("Ring instead of the default with bfloat16, 4 replicas", "Collective algorithm", "P4_B1_D4_bf16", "P4_B1_D4_ring_bf16"),
]


def best_part(dirs, gen, facts):
    """Table and facts of scripts/ghc_multi.sh best: steps without and with train --overlap 1."""
    runs = {os.path.basename(os.path.normpath(r["dir"])): r for r in load(dirs)}
    serial = {r["blocks"]: r["ms_max"]["step"] for name, r in runs.items() if name.startswith("P1_")}
    out, lines = [f"T11. Overlapped all-reduce (scripts/ghc_multi.sh best, measured {day(list(runs.values()))})"
                  if runs else "T11. Overlapped all-reduce: no runs"], []
    for label, topic, a, b in BEST:
        if a not in runs or b not in runs:
            out.append(f"  {label}: not measured (needs {a} and {b})")
            continue
        ra, rb = runs[a], runs[b]
        if b.endswith("_overlap") and not rb.get("overlap"):  # the trainer says why in the log of the run
            out.append(f"  {label}: {b} ran without the overlap, so there is nothing to compare")
            continue
        ta, tb = ra["ms_max"]["step"], rb["ms_max"]["step"]
        one = serial.get(rb["blocks"])
        lines.append(f"{label} & {topic} & {ta:.1f} & {tb:.1f} & {ta / tb:.2f} & " + (f"{one / tb:.2f}" if one else "n/a") + " \\\\")
        fact = f"  {label}: step {ta:.1f} ms without, {tb:.1f} ms with, {ta / tb:.2f} times as fast ({100.0 * (tb / ta - 1.0):+.1f}%)"
        for name, r in (("without", ra), ("with", rb)):
            mean, ring = r["ms_mean"], r["allreduce_bytes_per_rank_per_block_step"] * r["blocks"] / max(r["groups"], 1)
            ex = r.get("allreduce_exchange_ms", {}).get("mean", 0.0)
            fact += (f"\n      {name} ({os.path.basename(os.path.normpath(r['dir']))}): compute {mean['compute']:.1f} ms, "
                     + (f"waiting for the all-reduce and copies {mean['allreduce']:.1f} ms, inside MPI_Allreduce beside the compute {ex:.1f} ms"
                        if r.get("overlap") else f"all-reduce {mean['allreduce']:.1f} ms, of it inside MPI_Allreduce {ex:.1f} ms")
                     + f", optimizer {mean['optimizer']:.1f} ms, step {mean['step']:.1f} ms mean and {r['ms_max']['step']:.1f} ms on the "
                     f"slowest rank, {ring / 1e6:.1f} MB per GPU and step, {r.get('allreduce_dtype', 'float32')}, "
                     f"Open MPI algorithm {r.get('mpi_allreduce_algorithm', 'default')}")
            if r["blocks"] in serial:
                fact += f", {serial[r['blocks']] / r['ms_max']['step']:.2f}x over the same blocks in turn on one GPU"
        la, lb = final_loss(ra), final_loss(rb)
        if la and lb and len(la) == len(lb) and ra["steps"] == rb["steps"] and ra["replicas"] == rb["replicas"]:
            fact += ("\n      final losses " + ("identical" if la == lb else "DIFFERENT") + f" after {rb['steps']} steps: "
                     f"{', '.join(f'{x:.6f}' for x in la)} without, {', '.join(f'{y:.6f}' for y in lb)} with")
        out.append(fact)
    facts.append("\n".join(out))
    if not lines:
        return print("tab_best.tex skipped: no pair of runs of BEST")
    write(gen, "tab_best.tex", r"""\begin{table}[!htb]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{\lead{best}The overlapped all-reduce and the combined settings on lab machines, measured on """ + day(list(runs.values())) + r""".
Each row compares the time of one training step of the same blocks and batch without and with the change.
Speedup is the time without divided by the time with. The last column is the speed with the change over the
same blocks trained in turn on one GPU in the same session.}
\label{tab:best}
\begin{tabularx}{\textwidth}{@{}L>{\raggedright\arraybackslash}p{3.0cm}B{1.4cm}B{1.4cm}B{1.3cm}B{1.6cm}@{}}
\toprule
Experiment & Course topic & Without (ms) & With (ms) & Speedup & Over one GPU \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabularx}
\end{table}
""")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(mf.ROOT, "report", "data", "measured.json"))
    ap.add_argument("--out", default=os.path.join(mf.ROOT, "report"), help="directory with figures/ and generated/")
    ap.add_argument("--bench", nargs="*", default=[])
    ap.add_argument("--profile", nargs="*", default=[])
    ap.add_argument("--quality", nargs="*", default=[])
    ap.add_argument("--ncsa", nargs="*", default=[])
    ap.add_argument("--big", nargs="*", default=[])
    ap.add_argument("--tries", nargs="*", default=[], help="results/tries/* and results/ghc_comm/*")
    ap.add_argument("--best", nargs="*", default=[], help="results/ghc_best/P*")
    a = ap.parse_args()
    figdir, gen = os.path.join(a.out, "figures"), os.path.join(a.out, "generated")
    os.makedirs(figdir, exist_ok=True)
    m = json.load(open(a.data))
    mf.fig_method(figdir)
    mf.fig_steptime(figdir, m)
    mf.fig_linkmodel(figdir, m)
    mf.fig_mnist_loss(figdir, m)
    facts, vals = [], {}
    if a.bench:
        mf.fig_scaling(figdir, a.bench)
        bench_part(a.bench, m, gen, facts, vals)
    if a.ncsa:
        ncsa_part(a.ncsa, gen, facts, vals)
    if a.profile:
        mf.fig_profile(figdir, a.profile)
        profile_part(a.profile, gen, facts, vals)
        opt_part(a.profile, gen, facts, vals)
    if a.big:
        big_part(a.big, m, gen, facts, vals)
    if a.profile or a.ncsa or a.big:
        share_part(a.profile + a.ncsa + a.big, gen, facts, vals)
    if a.quality:
        mf.fig_fid(figdir, a.quality)
        quality_part(a.quality, gen, facts, vals, figdir)
    if a.tries:
        tries_part(a.tries, gen, facts, vals)
    if a.best:
        best_part(a.best, gen, facts)
    effects_part(a, m, gen, facts)
    if vals:  # headline numbers for poster.tex, which prints a red TODO for a name that is not defined
        write(gen, "values.tex", "".join(f"\\bfset{{{k}}}{{{v}}}\n" for k, v in sorted(vals.items())))
    if facts:
        write(gen, "facts.txt", "Numbers for the TODO sentences of report/final.tex. Every value comes from a run directory.\n\n" +
              "\n\n".join(facts) + "\n")
        print()
        print("\n\n".join(facts))


if __name__ == "__main__":
    main()
