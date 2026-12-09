#!/bin/bash
# NCSA Delta, on a login node, from the project folder:
#   ./scripts/ncsa_submit.sh <account>      the command "accounts" lists the names
# Builds every program first, so that a build problem shows up now and not after the wait in the queue.
# Then it gets CIFAR-10, NCCL and the python packages for the FID, and submits the jobs:
#   bench     scripts/ncsa_bench.sbatch   one node with four GPUs, 1 hour
#   bench8    scripts/ncsa_bench.sbatch   one node with eight A100s (partition gpuA100x8), 1 hour
#   profile   scripts/profile.sh big      one GPU, 1 hour
#   quality   scripts/quality.sh          CIFAR-10 with 1, 2 and 3 blocks, one GPU and 8 hours per layout
# JOBS="bench bench8 profile quality" selects the jobs. PART="gpuA100x4,gpuA40x4" lists the partitions that a
# job may start in. An interactive partition takes one job of at most 1 hour per user and may start
# sooner:   PART=gpuA100x4-interactive JOBS=bench ./scripts/ncsa_submit.sh <account>
# A second copy of bench or profile is fine: the copy that starts first cancels the one that waits.
# NOFID=1 leaves out the python packages for the FID (several GB on disk). DRY=1 prints the sbatch
# commands and submits nothing. The script can be run again, finished parts are not repeated.
set -o pipefail
cd "$(dirname "$0")/.."
ACCOUNT=${1:-}
[ -n "$ACCOUNT" ] ||
    { echo "usage: ./scripts/ncsa_submit.sh <account>      (the command \"accounts\" lists the names)"; exit 1; }
JOBS=${JOBS:-bench bench8 profile quality}
PART=${PART:-gpuA100x4,gpuA40x4}
step() { echo; echo "== $*"; }
have() { command -v "$1" > /dev/null 2>&1; }

step "compilers"
have nvcc || module load cuda
have mpicxx || have CC || module load openmpi
have nvcc || { echo "nvcc was not found. Load the CUDA module (module avail cuda) and run this script again."; exit 1; }
if ! have mpicxx && have CC; then export MPICXX=CC; fi  # the Cray compiler wrapper
cuda=$(dirname "$(dirname "$(command -v nvcc)")")
if [ -z "${CUDA_LIB:-}" ]; then
    # The cuBLAS library that belongs to the headers nvcc uses. It may sit apart from nvcc (math_libs of the
    # NVIDIA HPC SDK, which can hold several CUDA versions).
    mkdir -p build
    printf '#include <cublas_v2.h>\n' > build/cublas_probe.cu
    h=$(nvcc -M build/cublas_probe.cu 2> /dev/null | tr ' \\' '\n\n' | grep -m1 cublas_api.h || true)
    lib=$([ -z "$h" ] || find "$(dirname "$(dirname "$h")")" -maxdepth 4 -name libcublas.so 2> /dev/null | head -n 1)
    [ -n "$lib" ] || lib=$(find "$cuda" "$cuda/../.." -maxdepth 6 -name libcublas.so 2> /dev/null | head -n 1)
    [ -z "$lib" ] || export CUDA_LIB=$(cd "$(dirname "$lib")" && pwd)
    echo "cuBLAS headers: ${h:-not found}"
fi
# cuBLAS loads the rest of itself (cublasLt) from the same folder when the jobs run. They inherit this.
[ -z "${CUDA_LIB:-}" ] || export LD_LIBRARY_PATH="$CUDA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GPU_ARCH=${GPU_ARCH:-sm_80}  # code for the A100s. The A40s (sm_86) run sm_80 code as well.
nvcc --version | tail -n 1
echo "GPU code: $GPU_ARCH"
echo "MPI compiler: $(command -v "${MPICXX:-mpicxx}" || echo none), CUDA libraries: ${CUDA_LIB:-default search path}"

step "build"
make BUILD=build/serial USE_MPI=0 build/serial/train build/serial/train_naive build/serial/sample &&
    make BUILD=build/serial_B2 USE_MPI=0 MODEL="-DMODEL_HIDDEN=768 -DMODEL_HEADS=12" \
        build/serial_B2/train build/serial_B2/train_naive ||
    { echo "The build failed, so nothing was submitted."; exit 1; }
MPI=1
make gpu build/gpu/train_naive ||
    { MPI=; echo "The MPI programs did not build. The bench job is left out. The other jobs do not use MPI."; }

step "python"
python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2> /dev/null || module load python
[ -x build/venv/bin/python ] || python3 -m venv build/venv || echo "python3 -m venv failed"
if [ -x build/venv/bin/python ]; then
    export PATH="$PWD/build/venv/bin:$PATH"  # the jobs inherit this
    python3 -m pip install -q --no-cache-dir numpy pillow matplotlib || echo "numpy, pillow and matplotlib could not be installed"
fi
python3 --version

step "data"
[ -e data/cifar10_train.bin ] || python3 python/prepare_data.py cifar10 data/cifar10_train.bin ||
    { echo "CIFAR-10 could not be prepared. Copy data/cifar10_train.bin from another machine and run this again."
      exit 1; }
ls -l data/cifar10_train.bin

if [ -n "$MPI" ]; then
    step "NCCL"
    NCCL=$PWD/build/nccl/nvidia/nccl
    v=$(nvcc --version | sed -n 's/.*release \([0-9]*\).*/\1/p')
    [ -e "$NCCL/include/nccl.h" ] || python3 -m pip install -q --no-cache-dir --target build/nccl "nvidia-nccl-cu${v:-12}"
    if [ -e "$NCCL/include/nccl.h" ]; then
        [ -e "$NCCL/lib/libnccl.so" ] || ln -s libnccl.so.2 "$NCCL/lib/libnccl.so"
        make BUILD=build/gpu_nccl USE_NCCL=1 NCCL_INC="$NCCL/include" NCCL_LIB="$NCCL/lib" build/gpu_nccl/train ||
            echo "The NCCL build failed: replicas will be timed with the MPI all-reduce only."
    else
        echo "NCCL could not be installed: replicas will be timed with the MPI all-reduce only."
    fi
fi

if [ -z "${NOFID:-}" ] && [[ " $JOBS " == *" quality "* ]]; then
    step "python packages for the FID (this takes a few minutes)"
    python3 -m pip install -q --no-cache-dir torch torchvision clean-fid && python3 python/fid_eval.py --prefetch ||
        echo "No FID on this cluster: the quality jobs train and sample. The FID comes later from the samples.npy files."
    [ -e tests/data/dits.bin ] || ! python3 -c "import torch" 2> /dev/null || make testdata > /dev/null 2>&1 || true
fi

step "jobs"
submit() {  # submit <partitions> <job name> <sbatch options> <script> <arguments>
    local part=$1 name=$2 id
    shift 2
    if [ -n "${DRY:-}" ]; then
        echo "sbatch --account=$ACCOUNT --partition=$part --job-name=$name $*"
        return
    fi
    id=$(sbatch --parsable --account="$ACCOUNT" --partition="$part" --job-name="$name" "$@") ||
        { [ "$part" != "${part%%,*}" ] &&
          id=$(sbatch --parsable --account="$ACCOUNT" --partition="${part%%,*}" --job-name="$name" "$@"); } ||
        { echo "sbatch did not take $name"; return 1; }
    echo "$name: job $id"
}
one_gpu="--nodes=1 --ntasks=1 --cpus-per-task=16 --gpus-per-node=1 --mem=60g"
for job in $JOBS; do
    case $job in
    bench)
        if [ -n "$MPI" ]; then submit "$PART" blockflow-bench scripts/ncsa_bench.sbatch; else echo "bench: left out, see above"; fi ;;
    bench8)
        if [ -n "$MPI" ]; then
            submit "${PART8:-gpuA100x8}" blockflow-bench8 --nodes=1 --ntasks-per-node=8 --cpus-per-task=8 --gpus-per-node=8 \
                --mem=200g --export=ALL,OUT=results/ncsa8 scripts/ncsa_bench.sbatch
        else
            echo "bench8: left out, see above"
        fi ;;
    profile)
        submit "$PART" blockflow-profile $one_gpu --time=01:00:00 scripts/profile.sh big ;;
    quality)
        for B in ${LAYOUTS:-1 2 3}; do
            submit "$PART" "blockflow-quality-B$B" $one_gpu --time="${QTIME:-08:00:00}" --export="ALL,LAYOUTS=$B" scripts/quality.sh
        done ;;
    *) echo "unknown job $job" ;;
    esac
done
echo
echo "squeue -u \$USER --start     the jobs and the start times that Slurm expects"
echo "Results: results/ncsa/ (bench), results/ncsa8/ (bench8), results/big_S/ and results/big_B/ (profile),"
echo "runs/cifar_B*/ (quality),"
echo "and one blockflow-*.out file per job in this folder."
