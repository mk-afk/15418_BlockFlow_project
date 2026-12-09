#!/bin/bash
# Layout sweep on one node with four GPUs, written for NCSA Delta. scripts/ncsa_submit.sh builds the
# programs on the login node and submits this job. By hand, from the project folder:
#   sbatch --account=<account> scripts/ncsa_bench.sbatch
# With more GPUs in the job, the larger layouts are added: 6 GPUs (6 blocks, or 3 blocks with 2
# replicas) and 8 GPUs (4x2, 2x4, 1x8). For one node with eight A100s (ncsa_submit.sh does this):
#   sbatch --account=<account> --partition=gpuA100x8 --job-name=blockflow-bench8 --ntasks-per-node=8 \
#          --cpus-per-task=8 --gpus-per-node=8 --export=ALL,OUT=results/ncsa8 scripts/ncsa_bench.sbatch
# Two nodes with four GPUs each also work (--nodes=2), with the network between the nodes.
# Without Slurm, on any machine with several GPUs: GPU_ARCH=native OUT=results/cloud bash scripts/ncsa_bench.sbatch
# 1. Same layouts and settings as scripts/ghc_multi.sh: the blocks in turn on 1 GPU, then every layout
#    of 2, 3 and 4 GPUs (and 6 and 8 if the job has them) with the MPI all-reduce.
# 2. With NCCL under build/nccl (ncsa_submit.sh gets it), the layouts with replicas again with the NCCL
#    all-reduce.
# 3. Two and four blocks at the same time on one GPU, to compare with the same blocks in turn: as plain
#    processes (time slices), then through NVIDIA's Multi-Process Service if the job can start it.
# Output: $OUT/P<P>_B<B>_D<D>[_nccl|_share|_mps]/summary.json (OUT is results/ncsa by default),
# $OUT/hardware.txt, the table of analyze_bench.py, and blockflow-bench-<job>.out where sbatch was called.
#SBATCH --job-name=blockflow-bench
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=200g
#SBATCH --time=01:00:00
#SBATCH --output=blockflow-bench-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
OUT=${OUT:-results/ncsa}
STEPS=${STEPS:-30}
LIMIT=${LIMIT:-900}  # seconds for one run, so that a run that hangs does not use up the job
BIN=build/gpu
mkdir -p "$OUT"
# A copy of this job that still waits in another partition is not needed once this one runs.
[ -z "${SLURM_JOB_ID:-}" ] ||
    scancel --user="${USER:-$(id -un)}" --name="${SLURM_JOB_NAME:-blockflow-bench}" --state=PENDING 2> /dev/null || true
{   # a record of the node. None of these lines may stop the job.
    hostname
    date
    lscpu | sed -n 's/^Model name: *//p' || true
    nvidia-smi --query-gpu=index,name,memory.total,memory.used,compute_mode --format=csv,noheader || true
    nvcc --version | tail -n 1 || true
    mpicxx --version | head -n 1 || true
    nvidia-smi topo -m || true
    (set +u; module list) || true
} 2>&1 | tee "$OUT/hardware.txt" || true
[ -e data/cifar10_train.bin ] ||
    { echo "data/cifar10_train.bin is missing: python3 python/prepare_data.py cifar10 data/cifar10_train.bin"; exit 1; }
make gpu || echo "the MPI programs could not be built"

# srun starts MPI programs inside a Slurm job, with a plugin that has to match the MPI library. The
# launchers are tried in turn: one passes only if two ranks see each other and each has its own GPU.
GPN=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L 2> /dev/null | grep -c "^GPU" || true)}  # GPUs per node
[ "${GPN:-0}" -ge 1 ] 2> /dev/null || GPN=1
GPUS=$((GPN * ${SLURM_JOB_NUM_NODES:-1}))
echo "GPUs in this job: $GPUS on ${SLURM_JOB_NUM_NODES:-1} node(s)"
run() {  # run <ranks> <command>: one rank per GPU, on as few nodes as possible
    local n=$1
    shift
    local nodes=$(((n + GPN - 1) / GPN))
    case $LAUNCH in
    srun*) timeout "$LIMIT" $LAUNCH --nodes="$nodes" --ntasks="$n" --ntasks-per-node="$((n < GPN ? n : GPN))" \
        --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" "$@" ;;
    mpirun) timeout "$LIMIT" mpirun -np "$n" "$@" ;;
    *) [ "$n" = 1 ] && timeout "$LIMIT" "$@" ;;
    esac
}
shared() {  # shared <ranks> <command>: all ranks on one GPU
    local n=$1
    shift
    case $LAUNCH in
    srun*) timeout "$LIMIT" $LAUNCH --nodes=1 --ntasks="$n" --gpus-per-node=1 "$@" ;;
    mpirun) CUDA_VISIBLE_DEVICES=0 timeout "$LIMIT" mpirun -np "$n" "$@" ;;
    *) return 1 ;;
    esac
}
probe() {
    local log="$OUT/probe_${LAUNCH// /_}.log"
    LIMIT=120 run 2 "$BIN/test_comm" > "$log" 2>&1 || return 1
    grep -q "2 ranks on 2 GPU(s)" "$log" && grep -q PASSED "$log"
}
LAUNCH=none
for try in "srun" "srun --mpi=pmix" "srun --mpi=pmi2" "mpirun"; do
    command -v "${try%% *}" > /dev/null || continue
    LAUNCH=$try
    if probe; then break; fi
    LAUNCH=none
done
if [ "$LAUNCH" = none ]; then
    echo "no launcher starts two ranks on two GPUs, see $OUT/probe_*.log"
    echo "only the layouts with one GPU run, with the programs built without MPI"
    BIN=build/serial
    make BUILD="$BIN" USE_MPI=0 "$BIN/train"
fi
echo "launcher: $LAUNCH"

sweep() {  # sweep <suffix of the run folders> <P,B,D> ...
    local tag=$1 P B D
    shift
    for layout in "$@"; do
        IFS=, read -r P B D <<< "$layout"
        run "$P" "$BIN/train" --data data/cifar10_train.bin --blocks "$B" --replicas "$D" --steps "$STEPS" \
            --out "$OUT/P${P}_B${B}_D${D}$tag" ${ARGS:-} | grep -v "^step" || echo "FAILED: P=$P B=$B D=$D$tag"
    done
}
# Layouts by number of GPUs. B must divide the 12 layers, and D the 512 images of a step.
# The layouts with more blocks than GPUs (2,3,1 and so on) give two blocks to some GPUs: load imbalance.
ONE="1,1,1 1,2,1 1,3,1 1,4,1 1,6,1"
MANY="2,1,2 2,2,1 2,3,1 3,3,1 3,4,1 4,1,4 4,2,2 4,4,1 4,6,1"
REPL="2,1,2 4,1,4 4,2,2"
[ "$GPUS" -lt 6 ] || { MANY="$MANY 6,6,1 6,3,2"; REPL="$REPL 6,3,2"; }
[ "$GPUS" -lt 8 ] || { ONE="$ONE 1,12,1"; MANY="$MANY 8,4,2 8,2,4 8,1,8 8,12,1"; REPL="$REPL 8,4,2 8,2,4 8,1,8"; }
sweep "" $ONE
[ "$LAUNCH" = none ] || sweep "" $MANY

NCCL=${NCCL_HOME:-$PWD/build/nccl/nvidia/nccl}
if [ "$LAUNCH" = none ]; then
    :
elif [ -e "$NCCL/include/nccl.h" ]; then
    [ -e "$NCCL/lib/libnccl.so" ] || ln -s libnccl.so.2 "$NCCL/lib/libnccl.so"
    export LD_LIBRARY_PATH="$NCCL/lib:${LD_LIBRARY_PATH:-}"
    if make BUILD=build/gpu_nccl USE_NCCL=1 NCCL_INC="$NCCL/include" NCCL_LIB="$NCCL/lib" build/gpu_nccl/train; then
        BIN=build/gpu_nccl sweep _nccl $REPL
    else
        echo "the NCCL build failed: replicas were timed with the MPI all-reduce only"
    fi
else
    echo "no NCCL under $NCCL: replicas were timed with the MPI all-reduce only"
fi

if [ "$LAUNCH" != none ]; then
    for n in 2 4; do
        shared "$n" "$BIN/train" --data data/cifar10_train.bin --blocks "$n" --replicas 1 --steps "$STEPS" \
            --out "$OUT/P${n}_B${n}_D1_share" ${ARGS:-} | grep -v "^step" || echo "FAILED: $n blocks at once on one GPU"
    done
    # The same through MPS. The daemon belongs to this job and sees only the first GPU. Its logs are
    # copied into the run folders: a server.log there shows that the processes really went through MPS.
    MPS_DIR=/tmp/${USER:-$(id -un)}/blockflow-mps-${SLURM_JOB_ID:-0}
    mkdir -p "$MPS_DIR/pipe" "$MPS_DIR/log"
    if command -v nvidia-cuda-mps-control > /dev/null &&
        CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log nvidia-cuda-mps-control -d; then
        export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
        mps_run() {  # mps_run <ranks> <command>: the clients see the GPU of the daemon, not the GPUs of the job
            local n=$1
            shift
            case $LAUNCH in
            srun*) timeout 300 $LAUNCH --nodes=1 --ntasks="$n" --gpus-per-node=1 "$@" ;;
            *) timeout 300 env -u CUDA_VISIBLE_DEVICES mpirun -np "$n" "$@" ;;
            esac
        }
        for n in 2 4; do
            mps_run "$n" "$BIN/train" --data data/cifar10_train.bin --blocks "$n" --replicas 1 --steps "$STEPS" \
                --out "$OUT/P${n}_B${n}_D1_mps" ${ARGS:-} | grep -v "^step" || echo "FAILED: $n blocks at once on one GPU with MPS"
            cp "$MPS_DIR"/log/*.log "$OUT/P${n}_B${n}_D1_mps/" 2> /dev/null || true
        done
        echo quit | nvidia-cuda-mps-control || true
        unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    else
        echo "MPS could not be started in this job: no MPS runs"
    fi
fi
if [ -e tests/data/dits.bin ] && [ -x build/gpu/test_dit ]; then  # the gradient checks on this GPU
    ./build/gpu/test_dit tests/data/dits.bin | tail -n 1 || echo "FAILED: test_dit"
    ./build/gpu/test_dit tests/data/dits.bin fuse | tail -n 1 || echo "FAILED: test_dit fuse"
    ./build/gpu/test_dit tests/data/dits.bin wide | tail -n 1 || echo "FAILED: test_dit wide"
    echo "test_dit with TF32 (errors above the tolerance of 32-bit products are expected):"
    ./build/gpu/test_dit tests/data/dits.bin tf32 | tail -n 1 || true
fi
python3 python/analyze_bench.py "$OUT"/P* || true
