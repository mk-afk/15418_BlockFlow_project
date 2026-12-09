// train.cu - hybrid block/data-parallel flow-matching training of DiT-S/2.
//
//   ./train --data data/cifar10_train.bin                                        1 GPU, end-to-end
//   ./train --data data/cifar10_train.bin --blocks 2                             1 GPU, 2 blocks in turn
//   mpirun -np 2 --host a,b ./train --data data/cifar10_train.bin --blocks 2     2 machines, one block on each
//   mpirun -np 4 ./train --data data/cifar10_train.bin --blocks 2 --replicas 2   4 GPUs: 2 blocks x 2 replicas
//
// Options: --blocks B (1), --replicas D (ranks / B), --batch images per block per step (512),
//          --micro images per GPU per micro-batch (32: the full model then uses 3.8 GB of an 8 GB GPU),
//          --steps (1000, the total when a run is resumed), --snapshot S (5000: steps between saved snapshots),
//          --out DIR (runs/default), --resume DIR (continues from the checkpoint in DIR, a run folder or one of
//          its step<S> snapshots, with the same data, layout, batch, and micro-batch),
//          --profile 1 (time breakdown by kind of work on rank 0. It waits for the GPU after every group
//          of kernels, so its step times are slightly higher than those of a normal run),
//          --fuse 1 (the bias of a linear layer is added by the kernel that reads its output, which
//          saves one pass over the activations per linear layer. The results are the same),
//          --tf32 1 (matrix products on the tensor cores of an A100 or newer GPU, with inputs rounded
//          to 10 bits of mantissa. The results change slightly),
//          --wide 1 (two backward reductions with a thread block per image. The results are the same),
//          --allreduce bf16 (the gradients travel as bfloat16, half the bytes. The results change slightly),
//          --overlap 1 (for replicas with two or more blocks per GPU, as in mpirun --bind-to none -np 4 ...
//          --blocks 2 --replicas 4: the all-reduce of a block runs in a second thread while the GPU trains
//          the next block. The results are the same).
// Writes <out>/block<b>.bin at the end and <out>/step<S>/block<b>.bin every --snapshot steps
// (readable by python/blockflow/ckpt.py), <out>/log.jsonl (log.resume-step<S>.jsonl for a resumed run), and
// <out>/summary.json with the layout, parameter count, all-reduce volume and per-phase time per step.
#include "train_checkpoint.cuh"
#include <sched.h>

// DiT-S/2: each of the B blocks gets MODEL_DEPTH / B layers. A larger model for scaling runs is a build
// option: make ... MODEL="-DMODEL_HIDDEN=768 -DMODEL_HEADS=12" is DiT-B/2.
#define MODEL_PATCH 2
#ifndef MODEL_HIDDEN
#define MODEL_HIDDEN 384
#endif
#ifndef MODEL_DEPTH
#define MODEL_DEPTH 12
#endif
#ifndef MODEL_HEADS
#define MODEL_HEADS 6
#endif
#define MODEL_NAME (MODEL_HIDDEN == 384 && MODEL_DEPTH == 12 ? "DiT-S/2" : MODEL_HIDDEN == 768 && MODEL_DEPTH == 12 ? "DiT-B/2" : "DiT")
#define LOG_EVERY 50
#define SNAPSHOT_EVERY 5000
#define TIMING_WARMUP 5  // steps left out of summary.json

int main(int argc, char** argv) {
    Comm comm;
    int overlap = 0;  // read before MPI starts, which then has to allow calls from a second thread
    for (int i = 1; i + 1 < argc; i += 2)
        if (!strcmp(argv[i], "--overlap")) overlap = atoi(argv[i + 1]) != 0;
    comm_init(&comm, &argc, &argv, overlap);
    const int root = comm.world_rank == 0;
    const char *data_path = NULL, *out = "runs/default", *resume = NULL;
    int B = 1, D = -1, batch = 512, micro = 32, steps = 1000, profile = 0, snapshot = SNAPSHOT_EVERY;
    for (int i = 1; i < argc; i += 2) {
        const char* k = argv[i];
        if (i + 1 >= argc) {
            if (root) fprintf(stderr, "missing value for %s\n", k);
            return 1;
        }
        const char* v = argv[i + 1];
        if (!strcmp(k, "--data")) data_path = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--blocks")) B = atoi(v);
        else if (!strcmp(k, "--replicas")) D = atoi(v);
        else if (!strcmp(k, "--batch")) batch = atoi(v);
        else if (!strcmp(k, "--micro")) micro = atoi(v);
        else if (!strcmp(k, "--steps")) steps = atoi(v);
        else if (!strcmp(k, "--profile")) profile = atoi(v);
        else if (!strcmp(k, "--fuse")) g_fuse_bias = atoi(v);
        else if (!strcmp(k, "--tf32")) g_tf32 = atoi(v);
        else if (!strcmp(k, "--wide")) g_wide = atoi(v);
        else if (!strcmp(k, "--allreduce") && (!strcmp(v, "fp32") || !strcmp(v, "bf16"))) comm.bf16 = !strcmp(v, "bf16");
        else if (!strcmp(k, "--overlap")) overlap = atoi(v) != 0;
        else if (!strcmp(k, "--snapshot")) snapshot = atoi(v) > 0 ? atoi(v) : SNAPSHOT_EVERY;
        else if (!strcmp(k, "--resume")) resume = v;
        else {
            if (root && !strcmp(k, "--allreduce")) fprintf(stderr, "--allreduce takes fp32 or bf16, not '%s'\n", v);
            else if (root) fprintf(stderr, "unknown option %s\n", k);
            return 1;
        }
    }
    if (!data_path || B < 1 || batch < 1 || micro < 1 || steps < 1) {
        if (root) fprintf(stderr, "usage: train --data FILE [--blocks 1 --replicas P/B --batch 512 --micro 32 --steps 1000 --snapshot 5000 --out DIR --resume DIR --profile 0 --fuse 0 --tf32 0 --wide 0 --allreduce fp32|bf16 --overlap 0]\n");
        return 1;
    }
    if (D < 0) D = comm.world_size >= B ? comm.world_size / B : 1;
    if (MODEL_DEPTH % B) {
        if (root) fprintf(stderr, "%d layers cannot be split into %d blocks\n", MODEL_DEPTH, B);
        return 1;
    }
    if (comm_layout(&comm, B, D)) return 1;
    ctx_init();

    Dataset data;
    dataset_load(&data, data_path);
    DiTConfig cfg = {};
    cfg.img_size = data.H; cfg.in_ch = data.C; cfg.num_classes = data.num_classes;
    cfg.patch = MODEL_PATCH; cfg.hidden = MODEL_HIDDEN; cfg.depth = MODEL_DEPTH / B; cfg.heads = MODEL_HEADS;
    cfg.mlp_ratio = 4; cfg.freq_dim = 256; cfg.t_scale = 1000.0f;
    Trainer tr;
    trainer_init(&tr, &comm, &data, &cfg, batch, micro);
    const char* no_overlap = overlap ? trainer_overlap(&tr) : NULL;
    TrainingProgress progress = {};
    if (resume) {
        progress = trainer_load_checkpoint(&tr, resume);
        if (steps <= progress.step)
            checkpoint_error(resume, "--steps must be a total target greater than the checkpoint step");
        if (root) printf("Resuming from step %d in %s\n", progress.step, resume);
    }

    const char* backend = D == 1 ? "none" : COMM_BACKEND;
    const size_t np_block = tr.models[0].num_params;
    const double ar_bytes = ring_allreduce_bytes(np_block, D, comm.bf16 ? 2 : 4);
    const char* mpi_alg = getenv("OMPI_MCA_coll_tuned_allreduce_algorithm");  // set by mpirun --mca ... (Open MPI)
    const char* mpi_seg = getenv("OMPI_MCA_coll_tuned_allreduce_algorithm_segmentsize");  // bytes per piece
    cudaDeviceProp prop;
    cudaCheck(cudaGetDeviceProperties(&prop, comm.device));
    if (root) {
        printf("BlockFlow train | %d ranks on %d GPU(s) of %d machine(s), %s | B=%d blocks x D=%d replicas (%d groups) | all-reduce: %s%s%s%s%s%s%s\n",
               comm.world_size, comm.gpus, comm.hosts, prop.name, B, D, comm.G, backend, D > 1 && comm.bf16 ? ", bfloat16" : "",
               D > 1 && mpi_alg ? ", Open MPI algorithm " : "", D > 1 && mpi_alg ? mpi_alg : "",
               D > 1 && mpi_alg && mpi_seg ? " in pieces of " : "", D > 1 && mpi_alg && mpi_seg ? mpi_seg : "",
               D > 1 && mpi_alg && mpi_seg ? " bytes" : "");
        if (comm.gpus < comm.world_size)
            printf("note: ranks share a GPU, so the step times do not measure a %d-GPU run\n", comm.world_size);
        if (tr.overlap) {
            printf("the all-reduce of a block runs while the GPU trains the next block (--overlap 1)\n");
            cpu_set_t cpus;  // mpirun binds each of up to two ranks to one core, which the two threads would share
            if (sched_getaffinity(0, sizeof(cpus), &cpus) == 0 && CPU_COUNT(&cpus) < 2)
                printf("note: this process may use one core only. Start it with mpirun --bind-to none\n");
        }
        if (no_overlap) printf("note: --overlap 1 changes nothing here: %s\n", no_overlap);
        printf("%s (hidden %d, %d heads) on %dx%dx%d images: %d layers per block, %zu params per block, %.1f MB all-reduce per rank per block step\n",
               MODEL_NAME, MODEL_HIDDEN, MODEL_HEADS, cfg.img_size, cfg.img_size, cfg.in_ch, cfg.depth, np_block, ar_bytes / 1e6);
        printf("batch %d per block = %d replicas x %d micro x %d accumulation, %d steps%s\n", batch, D, micro, tr.accum,
               steps - progress.step, resume ? " remaining" : "");
    }
    char path[1024];
    snprintf(path, sizeof(path), "mkdir -p '%s'", out);  // on every rank: machines may not share a disk
    if (system(path) != 0 && root) fprintf(stderr, "warning: could not create %s\n", out);
    comm_barrier_world(&comm);
    FILE* log = NULL;
    if (root) {  // a resumed run keeps the log of the run before it. Steps and times go on from the checkpoint
        if (resume) snprintf(path, sizeof(path), "%s/log.resume-step%d.jsonl", out, progress.step);
        else snprintf(path, sizeof(path), "%s/log.jsonl", out);
        log = fopen_check(path, "w");
    }

    double t_start = wall_ms(), t_log = t_start;
    int last_log = progress.step;
    PhaseTimes warm = {};
    double warm_exchange = 0.0;
    g_prof.on = profile && root;
    g_prof.last = wall_ms();
    for (int step = progress.step; step < steps; step++) {
        if (step - progress.step == TIMING_WARMUP) {
            trainer_drain(&tr);  // the timed steps start with no all-reduce in flight, and pay for all of their own
            warm = tr.times;
            warm_exchange = comm.ms_exchange;
            prof_reset();
        }
        trainer_step(&tr, step);
        const int logs = (step + 1) % LOG_EVERY == 0 || step + 1 == steps;
        const int saves = (step + 1) % snapshot == 0 || step + 1 == steps;
        if (logs || saves) trainer_drain(&tr);  // --overlap 1: before this rank calls MPI or saves weights
        if (logs) {
            double loss[MAX_BLOCKS] = {0}, mine[MAX_BLOCKS];
            trainer_read_losses(&tr, step + 1 - last_log, mine);
            if (comm.replica == 0)
                for (int i = 0; i < tr.nblocks; i++) loss[tr.models[i].block_id] = mine[i];
            comm_sum_world(&comm, loss, B);
            double now = wall_ms(), ms = (now - t_log) / (step + 1 - last_log);
            if (root) {
                printf("step %6d | %8.1f ms/step | loss", step + 1, ms);
                fprintf(log, "{\"step\": %d, \"time_s\": %.3f, \"ms_per_step\": %.3f, \"loss\": [", step + 1,
                        progress.elapsed_s + (now - t_start) / 1000.0, ms);
                for (int b = 0; b < B; b++) {
                    printf(" b%d %.4f", b, loss[b]);
                    fprintf(log, "%s%.6f", b ? ", " : "", loss[b]);
                }
                printf("\n");
                fprintf(log, "]}\n");
                fflush(log);
                fflush(stdout);
            }
            t_log = now;
            last_log = step + 1;
        }
        if (saves) {  // weights, EMA, AdamW moments, and random state, so that --resume can continue from here
            int final = step + 1 == steps;
            char dir[1024];
            if (final) snprintf(dir, sizeof(dir), "%s", out);
            else snprintf(dir, sizeof(dir), "%s/step%d", out, step + 1);
            if (!final) {
                snprintf(path, sizeof(path), "mkdir -p '%s/step%d'", out, step + 1);
                if (system(path) != 0 && root) fprintf(stderr, "warning: could not create a snapshot directory\n");
                comm_barrier_world(&comm);
            }
            trainer_save_checkpoint(&tr, dir, progress.elapsed_s + (wall_ms() - t_start) / 1000.0);
        }
    }
    cudaCheck(cudaDeviceSynchronize());

    // summary: ms per step after the warm-up, mean and max over ranks (the slowest rank sets the pace)
    PhaseTimes t = tr.times;
    long timed = t.steps - warm.steps;
    double ph[4] = {0, 0, 0, 0};
    if (timed > 0) {
        ph[0] = (t.compute - warm.compute) / timed;
        ph[1] = (t.allreduce - warm.allreduce) / timed;
        ph[2] = (t.optimizer - warm.optimizer) / timed;
        ph[3] = (t.step_wall - warm.step_wall) / timed;
    }
    double mean[4], mx[4];
    memcpy(mean, ph, sizeof(ph));
    memcpy(mx, ph, sizeof(ph));
    // the network part of the all-reduce: time inside MPI_Allreduce (the rest is copies and conversions)
    double ex_mean[1] = {timed > 0 ? (comm.ms_exchange - warm_exchange) / timed : 0.0}, ex_max[1] = {ex_mean[0]};
    comm_sum_world(&comm, mean, 4);
    comm_max_world(&comm, mx, 4);
    comm_sum_world(&comm, ex_mean, 1);
    comm_max_world(&comm, ex_max, 1);
#if defined(USE_MPI) && !defined(USE_NCCL)
    const int staged = D > 1;  // the exchange goes through MPI_Allreduce on the host
#else
    const int staged = 0;
#endif
    size_t free_b = 0, total_b = 0;
    cudaCheck(cudaMemGetInfo(&free_b, &total_b));
    double mem[1] = {(double)(total_b - free_b) / 1e9};
    comm_max_world(&comm, mem, 1);
    if (root) {
        for (int i = 0; i < 4; i++) mean[i] /= comm.world_size;
        ex_mean[0] /= comm.world_size;
        double ips = mx[3] > 0 ? 1000.0 * batch * B / mx[3] : 0.0;
        printf("ms per step over %ld steps (mean / max over ranks): compute %.1f / %.1f, all-reduce %.1f / %.1f, "
               "optimizer %.1f / %.1f, step %.1f / %.1f | %.0f images/s | %.2f GB in use\n",
               timed, mean[0], mx[0], mean[1], mx[1], mean[2], mx[2], mean[3], mx[3], ips, mem[0]);
        if (staged && tr.overlap)
            printf("MPI_Allreduce ran for %.1f / %.1f ms per step (mean / max over ranks) beside the compute. The all-reduce time above is what the step waited for it, with the copies\n",
                   ex_mean[0], ex_max[0]);
        else if (staged)
            printf("all-reduce inside MPI_Allreduce (mean / max over ranks): %.1f / %.1f ms, the rest is copies and conversions\n",
                   ex_mean[0], ex_max[0]);
        if (g_prof.on && timed > 0) {  // exclusive wall time per kind of work on this rank
            double in_step = 0.0;
            for (int i = 0; i < PF_OUTSIDE; i++) in_step += g_prof.ms[i];
            printf("time breakdown on rank 0 (ms per step, share of the step), profiled step %.1f ms:\n", in_step / timed);
            for (int i = 0; i < PF_OUTSIDE; i++)
                printf("  %-32s %9.1f  %5.1f%%\n", PROF_NAMES[i], g_prof.ms[i] / timed, 100.0 * g_prof.ms[i] / in_step);
        }
        snprintf(path, sizeof(path), "%s/summary.json", out);
        FILE* f = fopen_check(path, "w");
        fprintf(f,
                "{\"device\": \"%s\", \"world_size\": %d, \"gpus\": %d, \"hosts\": %d, \"blocks\": %d, \"replicas\": %d, \"groups\": %d,\n"
                " \"backend\": \"%s\", \"params_per_block\": %zu, \"allreduce_bytes_per_rank_per_block_step\": %.0f,\n"
                " \"batch_per_block\": %d, \"micro_batch\": %d, \"accumulation\": %d, \"steps\": %d, \"start_step\": %d, \"timed_steps\": %ld,\n"
                " \"ms_mean\": {\"compute\": %.4f, \"allreduce\": %.4f, \"optimizer\": %.4f, \"step\": %.4f},\n"
                " \"ms_max\": {\"compute\": %.4f, \"allreduce\": %.4f, \"optimizer\": %.4f, \"step\": %.4f},\n"
                " \"images_per_second\": %.3f, \"device_memory_gb_max\": %.3f, \"fuse\": %d, \"row_threads\": %d, \"tf32\": %d,\n"
                " \"model\": \"%s\", \"hidden\": %d, \"heads\": %d, \"depth\": %d, \"wide\": %d,\n"
                " \"allreduce_dtype\": \"%s\", \"mpi_allreduce_algorithm\": \"%s\", \"mpi_allreduce_segment_bytes\": \"%s\", \"overlap\": %d",
                prop.name, comm.world_size, comm.gpus, comm.hosts, B, D, comm.G, backend, np_block, ar_bytes, batch, micro, tr.accum, steps,
                progress.step, timed,
                mean[0], mean[1], mean[2], mean[3], mx[0], mx[1], mx[2], mx[3], ips, mem[0], g_fuse_bias, ROW_THREADS, g_tf32,
                MODEL_NAME, MODEL_HIDDEN, MODEL_HEADS, MODEL_DEPTH, g_wide, comm.bf16 ? "bfloat16" : "float32",
                mpi_alg ? mpi_alg : "default", mpi_seg ? mpi_seg : "default", tr.overlap);
        if (staged) fprintf(f, ",\n \"allreduce_exchange_ms\": {\"mean\": %.4f, \"max\": %.4f}", ex_mean[0], ex_max[0]);
        if (g_prof.on && timed > 0) {
            fprintf(f, ",\n \"profile_ms\": {");
            for (int i = 0; i < PF_OUTSIDE; i++) fprintf(f, "%s\"%s\": %.4f", i ? ", " : "", PROF_NAMES[i], g_prof.ms[i] / timed);
            fprintf(f, "}");
        }
        fprintf(f, "}\n");
        fclose(f);
        fclose(log);
    }
    trainer_free(&tr);
    dataset_free(&data);
    ctx_destroy();
    comm_finalize(&comm);
    return 0;
}
