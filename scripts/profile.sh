#!/bin/bash
# Where the time of a step goes, on one idle GPU.
#   ./scripts/profile.sh          the lab runs, about 15 minutes on an RTX 2080
#   ./scripts/profile.sh big      for a GPU with 40 GB or more, about 20 minutes: DiT-S/2 up to micro-batch
#                                 256, then DiT-B/2 (hidden size 768, about four times the work per image)
#   ./scripts/profile.sh tries    further experiments on one lab GPU, about 12 minutes, into results/tries/:
#                                 train --wide 1 at micro-batches 32 and 8, 2 blocks at micro-batch 64, and
#                                 2 blocks at once on the GPU (time slices and MPS) with and without --wide 1
# On a Slurm cluster the same script is a one-GPU job, submitted from the project folder:
#   sbatch --account=<account> --partition=<gpu partition> --nodes=1 --ntasks=1 --cpus-per-task=16 \
#          --gpus-per-node=1 --mem=60g --time=01:00:00 scripts/profile.sh big
# What it runs:
# 1. The built-in breakdown (train --profile 1) for the end-to-end model, and without "big" also for
#    4 blocks, at several micro-batch sizes. A size that does not fit the GPU is reported and skipped.
# 2. Variants of the end-to-end model at micro-batch 32, each against the same run without it:
#    fuse    train --fuse 1: the bias of a linear layer is added by the kernel that reads its output
#    naive   train_naive: LayerNorm and softmax with one thread per row instead of one warp
#    tf32    train --tf32 1: matrix products on the tensor cores (only with "big": an A100 or newer)
# 3. Two and four blocks at the same time on this one GPU, one process per block, against the same
#    blocks in turn: first as plain processes, which the GPU runs in time slices, then through NVIDIA's
#    Multi-Process Service (MPS), which lets their kernels run at the same time. The MPS runs are
#    skipped if this user cannot start MPS. This part needs mpirun and is left out inside a Slurm job.
# Every configuration of 1 and 2 runs twice: without the profile for the true step time, with it for
# the shares. Output: results/profile/ (big: results/big_S/ and results/big_B/) with the run folders
# B<B>_m<micro>[_fuse|_naive|_tf32][_prof]/ and S<n>_m<micro>[_mps]/, and the table of analyze_profile.py.
#SBATCH --job-name=blockflow-profile
#SBATCH --output=blockflow-profile-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HWLOC_COMPONENTS=-gl
MODE=${1:-}
STEPS=${STEPS:-12}
V=${VMICRO:-32}  # micro-batch of the variants and of part 3
# One process needs no MPI. Inside a Slurm job the programs are built without it (NOMPI=1 does the same
# anywhere), so the runs do not depend on how the cluster starts MPI programs.
[ -z "${SLURM_JOB_ID:-}" ] || NOMPI=${NOMPI:-1}
MPIRUN="mpirun --oversubscribe"
[ "$(id -u)" != 0 ] || MPIRUN="$MPIRUN --allow-run-as-root"

build() {  # build <folder suffix> <model flags>: sets BIN to the folder with train and train_naive
    if [ -n "${NOMPI:-}" ]; then BIN=build/serial$1; else BIN=build/gpu$1; fi
    make BUILD="$BIN" USE_MPI="$([ -n "${NOMPI:-}" ] && echo 0 || echo 1)" MODEL="$2" "$BIN/train" "$BIN/train_naive"
}
one() {  # one <command> <run folder> <train options>. The command may be several words (mpirun ... train).
    local cmd=$1 run=$2
    shift 2
    $cmd --data data/cifar10_train.bin --steps "$STEPS" --out "$run" "$@" ${ARGS:-}
}
pair() {  # pair <binary> <run folder> <train options>: one run without and one with the profile
    local bin=$1 run=$2
    shift 2
    one "$bin" "$run" "$@" && one "$bin" "${run}_prof" "$@" --profile 1 || echo "FAILED: $run"
    rm -f "$OUT"/*/block*.bin
}
sweep() {  # sweep <output folder> <micro-batch sizes> <block counts>: parts 1 and 2 with the programs in $BIN
    local micro B
    OUT=$1
    mkdir -p "$OUT"
    for micro in $2; do
        for B in $3; do
            pair "$BIN/train" "$OUT/B${B}_m${micro}" --blocks "$B" --micro "$micro"
        done
    done
    pair "$BIN/train" "$OUT/B1_m${V}_fuse" --blocks 1 --micro "$V" --fuse 1
    pair "$BIN/train_naive" "$OUT/B1_m${V}_naive" --blocks 1 --micro "$V"
    [ "$MODE" != big ] || pair "$BIN/train" "$OUT/B1_m${V}_tf32" --blocks 1 --micro "$V" --tf32 1
}
# MPS: the control daemon of this user, with its files under /tmp so that no other program finds it.
MPS_DIR=/tmp/${USER:-$(id -un)}/blockflow-mps
mps_start() {
    command -v nvidia-cuda-mps-control > /dev/null || { echo "MPS: nvidia-cuda-mps-control not found, MPS runs skipped"; return 1; }
    mkdir -p "$MPS_DIR/pipe" "$MPS_DIR/log"
    export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
    echo quit | nvidia-cuda-mps-control > /dev/null 2>&1 || true  # a daemon left over from an earlier run
    rm -f "$MPS_DIR"/log/*.log
    if nvidia-cuda-mps-control -d; then
        trap mps_stop EXIT
        return 0
    fi
    echo "MPS could not be started by this user, MPS runs skipped"
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    return 1
}
mps_stop() {
    echo quit | nvidia-cuda-mps-control > /dev/null 2>&1 || true
    sleep 2
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    trap - EXIT
}
share() {  # share <n> [<folder suffix> <train options>]: part 3 for n blocks, into the folder of the last sweep
    local n=$1 tag=${2:-}
    shift $(($# > 1 ? 2 : 1))
    if [ -n "${NOMPI:-}" ] || ! command -v mpirun > /dev/null; then
        echo "part 3 skipped for $n blocks: it needs mpirun and the MPI build"
        return
    fi
    [ -e "$OUT/B${n}_m$V$tag/summary.json" ] ||
        one "$BIN/train" "$OUT/B${n}_m$V$tag" --blocks "$n" --micro "$V" "$@" || echo "FAILED: $OUT/B${n}_m$V$tag"
    one "$MPIRUN -np $n $BIN/train" "$OUT/S${n}_m$V$tag" --blocks "$n" --micro "$V" "$@" || echo "FAILED: $OUT/S${n}_m$V$tag"
    if mps_start; then  # a server.log in the run folder shows that the processes really went through MPS
        one "timeout 600 $MPIRUN -x CUDA_MPS_PIPE_DIRECTORY -x CUDA_MPS_LOG_DIRECTORY -np $n $BIN/train" \
            "$OUT/S${n}_m$V${tag}_mps" --blocks "$n" --micro "$V" "$@" || echo "FAILED: $OUT/S${n}_m$V${tag}_mps (log: $MPS_DIR/log)"
        mps_stop
        cp "$MPS_DIR"/log/*.log "$OUT/S${n}_m$V${tag}_mps/" 2> /dev/null || true
    fi
    rm -f "$OUT"/*/block*.bin
}

mkdir -p results
# A copy of this job that still waits in another partition is not needed once this one runs.
[ -z "${SLURM_JOB_ID:-}" ] ||
    scancel --user="${USER:-$(id -un)}" --name="${SLURM_JOB_NAME:-blockflow-profile}" --state=PENDING 2> /dev/null || true
{
    [ -r data/cifar10_train.bin ] || { echo "missing data/cifar10_train.bin"; exit 1; }
    echo "machine: $(hostname), $(date)"
    echo "cpu: $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) cores"
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader)"
    echo "other jobs on the gpu: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
    if [ "$MODE" = tries ]; then
        build "" ""
        OUT=results/tries
        mkdir -p "$OUT"
        for micro in 32 8; do  # the backward reductions of modulation and gates with a thread block per 32 features
            pair "$BIN/train" "$OUT/B1_m$micro" --blocks 1 --micro "$micro"
            pair "$BIN/train" "$OUT/B1_m${micro}_wide" --blocks 1 --micro "$micro" --wide 1
        done
        one "$BIN/train" "$OUT/B2_m64" --blocks 2 --micro 64 || echo "FAILED: $OUT/B2_m64"
        share 2                 # 2 blocks at once against in turn (B2_m32), as on Dec. 7
        share 2 _wide --wide 1  # the same with the block-wide reductions: does MPS still find idle capacity?
        python3 python/analyze_profile.py "$OUT"/B1_* || true
    elif [ "$MODE" = big ]; then
        build "" ""
        sweep results/big_S "${MICROS:-32 64 128 256}" 1
        share 2
        share 4
        build _B2 "-DMODEL_HIDDEN=768 -DMODEL_HEADS=12"
        sweep results/big_B "${MICROS_B:-32 64 128}" 1
        python3 python/analyze_profile.py results/big_S/B* || true
        python3 python/analyze_profile.py results/big_B/B* || true
    else
        build "" ""
        sweep results/profile "${MICROS:-8 16 32 64}" "${BLOCKS:-1 4}"
        share 2
        share 4
        python3 python/analyze_profile.py results/profile/B* || true
    fi
} 2>&1 | tee "results/profile_$(hostname -s)${MODE:+_$MODE}.log"
