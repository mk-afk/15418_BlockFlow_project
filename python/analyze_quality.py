"""Quality table of the CIFAR-10 runs of scripts/quality.sh.

    python python/analyze_quality.py runs/cifar_B*

One row per checkpoint that has a fid.json: blocks, optimizer steps, hours of training up to that step
(from log.jsonl and the logs of resumed runs), the mean training loss of the blocks at that step, and FID. The last column is the
FID relative to the end-to-end run at the same step, which is the comparison at equal compute.
"""
import glob
import json
import os
import sys


def quality_rows(dirs):
    """One record per evaluated checkpoint, keyed by (blocks, step). A snapshot directory step<S> gives its
    own step, so a run that was cut short still counts with the snapshots that it wrote."""
    rows = {}
    for run in dirs:
        logs = sorted(glob.glob(os.path.join(run, "log*.jsonl")))  # log.resume-step<S>.jsonl: a resumed run
        if not logs:
            continue
        log = [json.loads(line) for f in logs for line in open(f) if line.strip()]
        summ = os.path.join(run, "summary.json")
        for fj in glob.glob(os.path.join(run, "step*", "fid.json")) + glob.glob(os.path.join(run, "fid.json")):
            d = os.path.dirname(fj)
            base = os.path.basename(d)
            if base.startswith("step"):
                step = int(base[4:])
            elif os.path.exists(summ):
                step = json.load(open(summ))["steps"]
            else:
                continue
            at = min(log, key=lambda r: abs(r["step"] - step))
            B = len(at["loss"])  # one loss per block. The block files may be missing in a copy of the run.
            rec = json.load(open(fj))
            rows[(B, step)] = dict(B=B, step=step, hours=at["time_s"] / 3600.0, loss=sum(at["loss"]) / len(at["loss"]),
                                   fid=rec["fid"], n=rec.get("n"), mtime=os.path.getmtime(fj), dir=run)
    return rows


def main() -> None:
    rows = quality_rows(sys.argv[1:])
    if not rows:
        sys.exit("no fid.json found (scripts/quality.sh writes them)")
    print(f"{'B':>2} {'step':>7} {'hours':>7} {'loss':>8} {'samples':>8} {'FID':>8} {'vs end-to-end':>14}")
    for (B, step), r in sorted(rows.items()):
        rel = f"{r['fid'] / rows[(1, step)]['fid']:.3f}" if (1, step) in rows else "n/a"
        print(f"{B:>2} {step:>7} {r['hours']:>7.2f} {r['loss']:>8.4f} {r['n'] or 0:>8} {r['fid']:>8.2f} {rel:>14}")


if __name__ == "__main__":
    main()
