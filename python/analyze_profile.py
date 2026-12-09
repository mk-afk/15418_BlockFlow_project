"""Time breakdown of profiled runs of csrc/train (train --profile 1, see scripts/profile.sh).

    python python/analyze_profile.py results/profile/B*

For every configuration it prints the step time of the normal run, the step time of the profiled run,
and the share of each kind of work in the profiled step. Shares are exclusive wall times on rank 0
with a GPU synchronization after every group of kernels. A configuration is (blocks, micro-batch,
variant), where the variant is "fuse" for train --fuse 1 and "naive" for build/gpu/train_naive.
Every block of lines starts with the model, so that a part of the output still says what it measured.
"""
import json
import os
import sys


def variant(r):
    return "fuse" if r.get("fuse") else "naive" if r.get("row_threads", 32) == 1 else "tf32" if r.get("tf32") else ""


def load(dirs):
    runs = {}
    for d in dirs:
        f = os.path.join(d, "summary.json")
        if os.path.exists(f):
            r = dict(json.load(open(f)), dir=d, mtime=os.path.getmtime(f))
            runs[(r["blocks"], r["micro_batch"], variant(r), "profile_ms" in r)] = r
    return runs


def main() -> None:
    runs = load(sys.argv[1:])
    keys = sorted({k[:3] for k in runs if k[3]})
    if not keys:
        sys.exit("no profiled runs found (train --profile 1)")
    for b, m, v in keys:
        plain, prof = runs.get((b, m, v, False)), runs[(b, m, v, True)]
        p = prof["profile_ms"]
        total = sum(p.values())
        head = f"{prof.get('model', 'DiT-S/2')} B={b} micro={m}{' ' + v if v else ''}: "  # the model in every block
        if plain:
            step = plain["ms_max"]["step"]
            print(f"{head}step {step:.1f} ms, profiled step {total:.1f} ms ({100.0 * (total / step - 1.0):+.1f}% from profiling)")
        else:
            print(f"{head}profiled step {total:.1f} ms")
        for n in p:
            print(f"    {n:<34} {p[n]:>9.1f} ms {100.0 * p[n] / total:>6.1f}%")


if __name__ == "__main__":
    main()
