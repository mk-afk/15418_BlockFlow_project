#!/bin/bash
# Layout sweep across several single-GPU GHC machines: this one plus the ones named, MPI over Ethernet.
#   ./scripts/ghc_multi.sh ghc29 ghc61 ghc59      4 GPUs: the P = B x D layouts with P = 2, 3 and 4
#   ./scripts/ghc_multi.sh ghc29                  2 GPUs (the same runs as ghc_pair.sh)
# For each machine it opens a shared ssh login if none is open (it asks for your password once per
# machine), checks that the GPU is idle, and copies this directory there. Then it runs test_comm and
# 30 training steps per layout. The one-GPU baselines of ghc_check.sh are reused, or measured if missing.
# Output: results/ghc/P<P>_B<B>_D<D>/summary.json, the table of analyze_bench.py, results/ghc/ghc_multi.log.
# FORCE=1 runs even if a GPU is busy (the timings are then not valid), ARGS adds trainer options.
#   ./scripts/ghc_multi.sh comm ghc61 ghc12 ghc40   the layouts with replicas again, with the gradient sent
#                                                   as bfloat16, with each all-reduce algorithm of Open MPI
#                                                   forced, and with the segmented ring in pieces of 64 KB, 1 MB,
#                                                   and 8 MB, into results/ghc_comm/ (about 30 minutes)
#   ./scripts/ghc_multi.sh best ghc61 ghc12 ghc40   layouts with two blocks on every GPU, without and with the
#                                                   all-reduce of one block running while the GPU trains the other
#                                                   (train --overlap 1), and 4 replicas with the ring and bfloat16
#                                                   together, into results/ghc_best/ (about 15 minutes). With one
#                                                   machine named it runs the two-GPU pair only (about 6 minutes)
#   ./scripts/ghc_multi.sh probe ghc61 [ghc12 ghc40]  why is the overlapped all-reduce of two replicas slow? The
#                                                   layouts of "best" with two replicas, overlapped, with the
#                                                   ring, with bfloat16, and with malloc kept on the heap, into
#                                                   results/ghc_probe/ (about 10 minutes with one machine named,
#                                                   15 with three)
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=layouts
case "${1:-}" in comm | best | probe) MODE=$1; shift ;; esac
[ $# -ge 1 ] && [ $# -le 3 ] || { echo "usage: $0 [comm|best|probe] <machine> [<machine> [<machine>]]"; exit 1; }
USER=${USER:-$(id -un)}
OUT=results/ghc
[ "$MODE" = layouts ] || OUT=results/ghc_$MODE
SOCK=/tmp/$USER
CFG=$SOCK/blockflow_ssh.cfg
mkdir -p "$OUT" "$SOCK"
export HWLOC_COMPONENTS=-gl LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}

# Every ssh that mpirun or this script starts goes through the shared login of its machine. mpirun
# may call a machine by the first part of its name, so the short and the full name share one login.
export OMPI_MCA_plm_rsh_args="-F $CFG" OMPI_MCA_plm_rsh_no_tree_spawn=1
HOSTS=()
: > "$CFG"
for h in "$@"; do
    case "$h" in *.*) ;; *) h=$h.ghc.andrew.cmu.edu ;; esac
    # This machine always takes part. Named again, it would run two ranks on its one GPU.
    [ "${h%%.*}" != "$(hostname -s)" ] || { echo "$h is this machine: name only the other machines"; exit 1; }
    HOSTS+=("$h")
    printf 'Host %s %s\n  HostName %s\n  ControlPath %s/cm-%s\n' "${h%%.*}" "$h" "$h" "$SOCK" "$h" >> "$CFG"
done
printf 'Host *\n  StrictHostKeyChecking accept-new\n' >> "$CFG"
for h in "${HOSTS[@]}"; do
    ssh -F "$CFG" -O check "$h" 2> /dev/null || ssh -F "$CFG" -M -fN "$h"
done
{
    for f in data/cifar10_train.bin; do [ -r "$f" ] || { echo "missing $f"; exit 1; }; done
    make gpu
    idle() {  # name, utilization and memory of one GPU: idle means under 10 % and under 300 MiB
        echo "$1: $2"
        echo "$2" | awk -F', ' '{exit !($2 < 10 && $3 < 300)}' || { [ -n "${FORCE:-}" ] || { echo "the GPU of $1 is busy (FORCE=1 runs anyway)"; exit 1; }; }
    }
    Q="nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader,nounits"
    idle "$(hostname)" "$($Q)"
    for h in "${HOSTS[@]}"; do
        idle "$h" "$(ssh -F "$CFG" -o BatchMode=yes "$h" "$Q")"
        ssh -F "$CFG" -o BatchMode=yes "$h" "mkdir -p '$PWD'"
        rsync -a --exclude runs -e "ssh -F $CFG" ./ "$h:$PWD/"
        dev=$(ip -o route get "$(getent hosts "$h" | awk '{print $1; exit}')" 2> /dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p' || true)
        echo "link to $h: ${dev:-unknown}, $(cat "/sys/class/net/$dev/speed" 2> /dev/null || echo unknown) Mb/s"
    done
    ALL="$(hostname)$(printf ',%s' "${HOSTS[@]}")"
    MPI="$(command -v mpirun) -x PATH -x LD_LIBRARY_PATH -x HWLOC_COMPONENTS"

    # run <P> <B> <D> <steps> <folder suffix> <mpirun options> <train options>
    run() {
        $MPI $6 -np "$1" --host "$(echo "$ALL" | cut -d, -f1-"$1")" ./build/gpu/train --data data/cifar10_train.bin \
            --blocks "$2" --replicas "$3" --steps "$4" --out "$OUT/P$1_B$2_D$3$5" $7 ${ARGS:-} ||
            echo "FAILED: P=$1 B=$2 D=$3$5"
    }
    ALG="--mca coll_tuned_use_dynamic_rules 1 --mca coll_tuned_allreduce_algorithm"

    if [ "$MODE" = best ]; then
        NP=$((${#HOSTS[@]} + 1))
        [ "$NP" -ge 4 ] || NP=2
        # test_comm also checks that the overlapped all-reduce gives the bits of the blocking one on these GPUs
        $MPI -np "$NP" --host "$(echo "$ALL" | cut -d, -f1-"$NP")" ./build/gpu/test_comm
        for B in 1 2 4; do  # one-GPU baselines of this session
            [ "$B" != 4 ] || [ "$NP" = 4 ] || continue
            ./build/gpu/train --data data/cifar10_train.bin --blocks "$B" --steps 20 --out "$OUT/P1_B${B}_D1" ${ARGS:-}
        done
        # Two blocks on every GPU and two replicas of each block. Blocking: gradient, all-reduce, gradient,
        # all-reduce. Overlapped: the all-reduce of one block runs while the GPU computes the other gradient.
        # The overlap uses two threads per rank, and mpirun would bind each of two ranks to one core, so no
        # run of this mode is bound to cores.
        NB="--bind-to none"
        run 2 2 2 30 "" "$NB" ""
        run 2 2 2 30 _overlap "$NB" "--overlap 1"
        if [ "$NP" = 4 ]; then
            run 4 4 2 30 "" "$NB" ""
            run 4 4 2 30 _overlap "$NB" "--overlap 1"
            # 2 blocks x 4 replicas send three times the bytes of 2 blocks x 2 replicas, so with the ring and bfloat16
            run 4 2 4 30 _ring_bf16 "$NB $ALG 4" "--allreduce bf16"
            run 4 2 4 30 _ring_bf16_overlap "$NB $ALG 4" "--allreduce bf16 --overlap 1"
            run 4 2 2 30 _bf16 "$NB" "--allreduce bf16"  # the fastest layout of 2 blocks on 4 GPUs of Dec. 8
            run 4 1 4 20 _bf16 "$NB" "--allreduce bf16"  # 4 replicas as bfloat16: the default, then the ring
            run 4 1 4 20 _ring_bf16 "$NB $ALG 4" "--allreduce bf16"
        fi
        rm -f "$OUT"/P*/block*.bin
        python3 python/analyze_bench.py "$OUT"/P*
        exit 0
    fi

    if [ "$MODE" = probe ]; then
        # On Dec. 8 the all-reduce of two replicas (Open MPI's default algorithm, 32-bit) took 1.9 times as long
        # beside the compute as alone, and the ring with bfloat16 among four replicas did not. Three guesses, one
        # run each: the algorithm (ring), the number format (bfloat16), and the memory that the default algorithm
        # takes in every call (heap: malloc never asks the kernel for fresh pages and never gives them back).
        NP=$((${#HOSTS[@]} + 1))
        [ "$NP" -ge 4 ] || NP=2
        NB="--bind-to none"
        HEAP="$NB -x MALLOC_MMAP_MAX_ -x MALLOC_TRIM_THRESHOLD_ -x GLIBC_TUNABLES"
        # layout <P> <B>: the baseline on one GPU, then 2 replicas per block without and with the overlap
        layout() {
            ./build/gpu/train --data data/cifar10_train.bin --blocks "$2" --steps 20 --out "$OUT/P1_B$2_D1" ${ARGS:-}
            run "$1" "$2" 2 30 "" "$NB" ""
            run "$1" "$2" 2 30 _overlap "$NB" "--overlap 1"
            (export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=1073741824 \
                GLIBC_TUNABLES=glibc.malloc.mmap_max=0:glibc.malloc.trim_threshold=1073741824  # for this run only
             run "$1" "$2" 2 30 _overlap_heap "$HEAP" "--overlap 1")
            run "$1" "$2" 2 30 _ring "$NB $ALG 4" ""
            run "$1" "$2" 2 30 _ring_overlap "$NB $ALG 4" "--overlap 1"
            run "$1" "$2" 2 30 _bf16 "$NB" "--allreduce bf16"
            run "$1" "$2" 2 30 _bf16_overlap "$NB" "--allreduce bf16 --overlap 1"
        }
        layout 2 2
        [ "$NP" != 4 ] || layout 4 4
        rm -f "$OUT"/P*/block*.bin
        python3 python/analyze_bench.py "$OUT"/P*
        exit 0
    fi

    if [ "$MODE" = comm ]; then
        for B in 1 2; do
            ./build/gpu/train --data data/cifar10_train.bin --blocks "$B" --steps 30 --out "$OUT/P1_B${B}_D1" ${ARGS:-}
        done
        # Open MPI 4.1 picks Rabenseifner's algorithm (6) for these sizes. The others: recursive doubling (3),
        # ring (4), and the segmented ring (5), which sends each ring step in pipelined pieces. Without a
        # piece size (SEG) Open MPI runs the segmented ring as the plain ring.
        SEG="--mca coll_tuned_allreduce_algorithm_segmentsize"
        run 2 1 2 30 "" "" ""
        run 2 1 2 30 _bf16 "" "--allreduce bf16"
        if [ ${#HOSTS[@]} -ge 3 ]; then
            run 4 2 2 100 "" "" ""               # 100 steps: the losses of the two runs are compared as well
            run 4 2 2 100 _bf16 "" "--allreduce bf16"
            run 4 1 4 20 "" "" ""
            run 4 1 4 20 _bf16 "" "--allreduce bf16"
            run 4 1 4 20 _ring "$ALG 4" ""
            for kb in 64 1024 8192; do  # pieces of 64 KB, 1 MB and 8 MB
                run 4 1 4 20 "_segring${kb}k" "$ALG 5 $SEG $((kb * 1024))" ""
            done
            run 4 1 4 20 _recdoubling "$ALG 3" ""
            run 4 1 4 20 _rabenseifner "$ALG 6" ""  # forced: should match the default
            run 4 2 2 20 _ring "$ALG 4" ""
            run 4 2 2 20 _segring1024k "$ALG 5 $SEG 1048576" ""
        fi
        rm -f "$OUT"/P*/block*.bin
        python3 python/analyze_bench.py "$OUT"/P*
        exit 0
    fi

    for B in 1 2 3 4 6; do  # one-GPU baselines: the same blocks trained in turn on this machine
        [ -e "$OUT/P1_B${B}_D1/summary.json" ] && [ -z "${RERUN:-}" ] && continue
        ./build/gpu/train --data data/cifar10_train.bin --blocks "$B" --steps 30 --out "$OUT/P1_B${B}_D1" ${ARGS:-}
    done
    NP=$((${#HOSTS[@]} + 1))
    for P in $(seq 2 "$NP"); do
        RUN="$MPI -np $P --host $(echo "$ALL" | cut -d, -f1-"$P")"
        # B,D pairs. Three GPUs run only blocks, because 512 images do not split into 3 replicas. The last
        # layout of each P has more blocks than GPUs, so some GPUs train two blocks in turn (load imbalance).
        case $P in 2) LAYOUTS="2,1 1,2 3,1" ;; 3) LAYOUTS="3,1 4,1" ;; 4) LAYOUTS="4,1 2,2 1,4 6,1" ;; esac
        [ "$P" = 3 ] || $RUN ./build/gpu/test_comm
        for l in $LAYOUTS; do
            B=${l%,*}; D=${l#*,}
            $RUN ./build/gpu/train --data data/cifar10_train.bin --blocks "$B" --replicas "$D" --steps 30 \
                --out "$OUT/P${P}_B${B}_D${D}" ${ARGS:-}
        done
    done
    rm -f "$OUT"/P*/block*.bin
    python3 python/analyze_bench.py "$OUT"/P*
} 2>&1 | tee "$OUT/ghc_multi.log"
