#!/bin/bash
# Sample quality at equal compute on one GPU: CIFAR-10 trained end-to-end and as 2 and 3 blocks, then
# FID-10k (clean-fid) of every snapshot. Blocks never communicate, so training them in turn on one GPU
# gives the same models as training them in parallel.
#   ./scripts/quality.sh                               LAYOUTS="1 2 3" STEPS=10000 SNAP=2500 MICRO=32
#   LAYOUTS=2 STEPS=5000 ./scripts/quality.sh          one layout, half as long
#   RUNS=runs/smoke LAYOUTS=2 STEPS=20 SNAP=10 NSAMPLES=2048 ./scripts/quality.sh
#                                                      10-minute test of the whole pipeline, run it first
# One layout of 10000 steps takes about 9 hours on an RTX 2080, plus up to 20 minutes per snapshot for
# the samples. Start it inside nohup or tmux. A finished training run is not repeated, so the script can
# be started again if sampling or FID was interrupted.
#   TRAINONLY=1   only trains (needs no python). Use it to train one layout per machine at the same time,
#                 then copy the runs/ folders to one machine and evaluate there with NOTRAIN=1.
#   NOTRAIN=1     only evaluates the checkpoints that exist, also those of a run that was cut short.
# The FID needs python3 with numpy, pillow, torch and clean-fid (pip install clean-fid). Without them the
# script still trains and samples, and NOTRAIN=1 adds the FID later, also on another machine after
# copying runs/ (the samples.npy files are enough for python/fid_eval.py).
# On a Slurm cluster the same script is a one-GPU job per layout, submitted from the project folder:
#   sbatch --account=<account> --partition=<gpu partition> --nodes=1 --ntasks=1 --gpus-per-node=1 \
#          --cpus-per-task=16 --mem=60g --time=08:00:00 --export=ALL,LAYOUTS=1 scripts/quality.sh
# Output: runs/cifar_B<B>/, a fid.json next to every samples.npy, results/figures/cifar_B<B>.png and the
# table of python/analyze_quality.py.
#SBATCH --job-name=blockflow-quality
#SBATCH --output=blockflow-quality-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HWLOC_COMPONENTS=-gl
[ -z "${SLURM_JOB_ID:-}" ] || NOMPI=${NOMPI:-1}  # one process needs no MPI, see scripts/profile.sh
if [ -n "${NOMPI:-}" ]; then BIN=build/serial; else BIN=build/gpu; fi
STEPS=${STEPS:-10000}
SNAP=${SNAP:-2500}
MICRO=${MICRO:-32}
NSAMPLES=${NSAMPLES:-10000}
RUNS=${RUNS:-runs/cifar}
mkdir -p results/figures
{
    [ -r data/cifar10_train.bin ] || { echo "missing data/cifar10_train.bin"; exit 1; }
    if [ -z "${TRAINONLY:-}" ] && ! python3 -c "import cleanfid, torch, PIL, numpy" 2> /dev/null; then
        echo "python3 lacks clean-fid, torch, pillow or numpy: this run trains and samples, without the FID."
        echo "Add it later with NOTRAIN=1 ./scripts/quality.sh where the packages are installed."
        NOFID=1
    fi
    echo "machine: $(hostname), $(date), layouts: ${LAYOUTS:-1 2 3}, $STEPS steps"
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader)"
    echo "cpu: $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) cores"
    make BUILD="$BIN" USE_MPI="$([ -n "${NOMPI:-}" ] && echo 0 || echo 1)" "$BIN/train" "$BIN/sample"
    for B in ${LAYOUTS:-1 2 3}; do
        RUN=${RUNS}_B$B
        if [ ! -e "$RUN/block0.bin" ] && [ -z "${NOTRAIN:-}" ]; then
            "$BIN/train" --data data/cifar10_train.bin --blocks "$B" --micro "$MICRO" --steps "$STEPS" \
                --snapshot "$SNAP" --out "$RUN" ${ARGS:-}
        fi
        [ -z "${TRAINONLY:-}" ] || continue
        for ckpt in "$RUN"/step*/ "$RUN"/; do
            ckpt=${ckpt%/}
            [ -e "$ckpt/block0.bin" ] || continue
            if [ ! -e "$ckpt/samples.npy" ]; then  # written under another name first, so a killed run leaves no half file
                "$BIN/sample" --ckpt "$ckpt" --n "$NSAMPLES" --out "$ckpt/samples.part.npy" | tail -n 1
                mv "$ckpt/samples.part.npy" "$ckpt/samples.npy"
            fi
            [ -n "${NOFID:-}" ] || [ -e "$ckpt/fid.json" ] || python3 python/fid_eval.py "$ckpt/samples.npy" ||
                echo "FAILED: FID of $ckpt/samples.npy"
        done
        [ -n "${NOFID:-}" ] || [ ! -e "$RUN/block0.bin" ] ||
            python3 python/sample_ref.py --ckpt "$RUN" --n 64 --grid "results/figures/$(basename "$RUNS")_B$B.png" ||
            echo "FAILED: sample grid of $RUN"
    done
    [ -n "${TRAINONLY:-}" ] || [ -n "${NOFID:-}" ] || python3 python/analyze_quality.py "$RUNS"_B* || true
} 2>&1 | tee -a "results/quality_$(hostname -s).log"
