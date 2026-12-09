// trainer.cuh - the dataset on the GPU and one optimizer step of hybrid block/data-parallel training.
// Shared by train.cu and test_comm.cu, so the parallel test runs the real training step.
#pragma once
#include "comm.h"
#include "dit.cuh"
#if defined(USE_MPI) && !defined(USE_NCCL)
#include <thread>
#define COMM_OVERLAP 1  // the all-reduce can run in a second thread (train --overlap 1)
#else
#define COMM_OVERLAP 0
#endif

// Training hyperparameters (DiT defaults; python/train_ref.py uses the same values).
#define LR 1e-4f
#define ADAM_BETA1 0.9f
#define ADAM_BETA2 0.999f
#define ADAM_EPS 1e-8f
#define WEIGHT_DECAY 0.0f
#define EMA_MAX_DECAY 0.9999f  // EMA decay after optimizer step s: min(EMA_MAX_DECAY, (1 + s) / (10 + s))
#define LOGNORM_MEAN 0.0       // training times t = sigmoid(z), z ~ N(LOGNORM_MEAN, LOGNORM_STD^2)
#define LOGNORM_STD 1.0
#define TRAIN_SEED 0ULL

// ------------------------------------------------------------------ dataset (format: python/blockflow/data.py)
#define DATA_MAGIC 4180001
typedef struct {
    int N, C, H, W, num_classes;
    unsigned char* d_images;  // (N, C, H, W) uint8 on the device
    unsigned char* labels;    // (N) on the host
} Dataset;

static void dataset_load(Dataset* d, const char* path) {
    int hdr[16];
    FILE* f = fopen_check(path, "rb");
    fread_check(hdr, sizeof(int), 16, f, "dataset header");
    if (hdr[0] != DATA_MAGIC) {
        fprintf(stderr, "%s: not a BlockFlow dataset (see python/prepare_data.py)\n", path);
        exit(EXIT_FAILURE);
    }
    d->N = hdr[2]; d->C = hdr[3]; d->H = hdr[4]; d->W = hdr[5]; d->num_classes = hdr[6];
    size_t nimg = (size_t)d->N * d->C * d->H * d->W;
    d->labels = (unsigned char*)malloc_check(d->N);
    unsigned char* tmp = (unsigned char*)malloc_check(nimg);
    fread_check(d->labels, 1, d->N, f, "labels");
    fread_check(tmp, 1, nimg, f, "images");
    fclose(f);
    cudaCheck(cudaMalloc(&d->d_images, nimg));
    cudaCheck(cudaMemcpy(d->d_images, tmp, nimg, cudaMemcpyHostToDevice));
    free(tmp);
}
static void dataset_free(Dataset* d) {
    cudaCheck(cudaFree(d->d_images));
    free(d->labels);
}

// ------------------------------------------------------------------ trainer
typedef struct {  // fixed global batch for tests: replica r uses samples [r*micro*accum, (r+1)*micro*accum)
    const int *idx, *y;
    const float* t;
    const float* d_noise;  // device, (global batch, C, H, W)
} BatchOverride;

typedef struct {  // milliseconds summed over steps and over this rank's blocks
    double compute, allreduce, optimizer, step_wall;
    long steps;
} PhaseTimes;

typedef struct {
    Comm* comm;
    Dataset* data;
    DiTConfig cfg;  // specialist config (depth = total depth / B)
    int global_batch, micro, accum, nblocks;
    DiT models[MAX_BLOCKS];
    Acts acts;
    Rng rng;
    // Batch descriptors alternate between two pinned slots; a slot is refilled only after the event behind
    // its previous asynchronous copies has completed, so the host never overwrites data the GPU has not read.
    int *h_idx[2], *h_y[2], *d_idx;
    float* h_t[2];
    cudaEvent_t slot_ev[2];
    int slot;
    float* d_loss;  // per owned block: sum of per-step mean losses since the last read
    cudaEvent_t ev[5];
    PhaseTimes times;
    const BatchOverride* override_batch;
    // train --overlap 1 (trainer_overlap): the all-reduce of a block runs in a second thread while the GPU
    // trains the next block of this rank. At most one all-reduce is in flight.
    int overlap;
    int pending[MAX_BLOCKS];  // the averaged gradient of the block is not applied yet
    int ov_block;             // owned block whose all-reduce is in flight
    void* ov_thread;          // its std::thread, or NULL
} Trainer;

static void trainer_init(Trainer* tr, Comm* comm, Dataset* data, const DiTConfig* cfg, int global_batch, int micro) {
    memset(tr, 0, sizeof(*tr));
    tr->comm = comm;
    tr->data = data;
    tr->cfg = *cfg;
    config_finalize(&tr->cfg);
    tr->global_batch = global_batch;
    tr->micro = micro;
    int per_replica = global_batch / comm->D;
    if (global_batch % comm->D || micro < 1 || per_replica % micro) {
        fprintf(stderr, "batch %d must split into %d replicas x whole micro-batches of %d\n", global_batch, comm->D, micro);
        exit(EXIT_FAILURE);
    }
    tr->accum = per_replica / micro;
    tr->nblocks = comm->nowned;
    for (int i = 0; i < tr->nblocks; i++) {
        int b = comm->owned[i];
        dit_build(&tr->models[i], &tr->cfg, b, comm->B, LOGNORM_MEAN, LOGNORM_STD, 1);
        dit_init_weights(&tr->models[i], mix_seed(TRAIN_SEED, 7919 + b));  // same weights on every replica of b
    }
    acts_alloc(&tr->acts, &tr->cfg, micro);
    tr->rng.state = mix_seed(TRAIN_SEED, 104729 + comm->world_rank);  // different data on every rank
    for (int j = 0; j < 2; j++) {
        cudaCheck(cudaMallocHost(&tr->h_idx[j], micro * sizeof(int)));
        cudaCheck(cudaMallocHost(&tr->h_y[j], micro * sizeof(int)));
        cudaCheck(cudaMallocHost(&tr->h_t[j], micro * sizeof(float)));
        cudaCheck(cudaEventCreateWithFlags(&tr->slot_ev[j], cudaEventDisableTiming));
    }
    cudaCheck(cudaMalloc(&tr->d_idx, micro * sizeof(int)));
    cudaCheck(cudaMalloc(&tr->d_loss, MAX_BLOCKS * sizeof(float)));
    cudaCheck(cudaMemset(tr->d_loss, 0, MAX_BLOCKS * sizeof(float)));
    for (int i = 0; i < 5; i++) cudaCheck(cudaEventCreate(&tr->ev[i]));
}

static void trainer_drain(Trainer* tr);
static void trainer_free(Trainer* tr) {
    trainer_drain(tr);
    for (int i = 0; i < tr->nblocks; i++) dit_free(&tr->models[i]);
    acts_free(&tr->acts);
    for (int j = 0; j < 2; j++) {
        cudaCheck(cudaFreeHost(tr->h_idx[j]));
        cudaCheck(cudaFreeHost(tr->h_y[j]));
        cudaCheck(cudaFreeHost(tr->h_t[j]));
        cudaCheck(cudaEventDestroy(tr->slot_ev[j]));
    }
    cudaCheck(cudaFree(tr->d_idx));
    cudaCheck(cudaFree(tr->d_loss));
    for (int i = 0; i < 5; i++) cudaCheck(cudaEventDestroy(tr->ev[i]));
}

// Picks micro-batch k for block model m (images, labels, times in the block's interval) and copies it to the
// device. Returns the fixed noise of a BatchOverride, or NULL to generate noise on the GPU.
static const float* trainer_load_batch(Trainer* tr, DiT* m, int k) {
    int n = tr->micro, sl = tr->slot;
    tr->slot ^= 1;
    cudaCheck(cudaEventSynchronize(tr->slot_ev[sl]));
    int *h_idx = tr->h_idx[sl], *h_y = tr->h_y[sl];
    float* h_t = tr->h_t[sl];
    const float* noise = NULL;
    if (tr->override_batch) {
        const BatchOverride* ob = tr->override_batch;
        int start = tr->comm->replica * n * tr->accum + k * n;
        for (int j = 0; j < n; j++) {
            h_idx[j] = ob->idx[start + j];
            h_y[j] = ob->y[start + j];
            h_t[j] = ob->t[start + j];
        }
        noise = ob->d_noise + (long)start * tr->data->C * tr->data->H * tr->data->W;
    } else {
        for (int j = 0; j < n; j++) {
            h_idx[j] = (int)(rng_next(&tr->rng) % (uint64_t)tr->data->N);
            h_y[j] = tr->data->labels[h_idx[j]];
            h_t[j] = sample_block_time(&tr->rng, m->q_lo, m->q_hi, LOGNORM_MEAN, LOGNORM_STD);
        }
    }
    cudaStream_t s = g_ctx.stream;
    cudaCheck(cudaMemcpyAsync(tr->d_idx, h_idx, n * sizeof(int), cudaMemcpyHostToDevice, s));
    cudaCheck(cudaMemcpyAsync(tr->acts.y, h_y, n * sizeof(int), cudaMemcpyHostToDevice, s));
    cudaCheck(cudaMemcpyAsync(tr->acts.t, h_t, n * sizeof(float), cudaMemcpyHostToDevice, s));
    cudaCheck(cudaEventRecord(tr->slot_ev[sl], s));
    return noise;
}

// The gradient of owned block i for this step, over this rank's share of the batch.
static void trainer_gradient(Trainer* tr, int i, int step) {
    Acts* a = &tr->acts;
    Comm* c = tr->comm;
    DiT* m = &tr->models[i];
    cudaStream_t s = g_ctx.stream;
    const int n = tr->micro;
    const long tok = (long)n * tr->cfg.T * tr->cfg.P;
    dit_zero_grad(m);
    for (int k = 0; k < tr->accum; k++) {
        const float* noise = trainer_load_batch(tr, m, k);
        uint64_t seed = mix_seed(mix_seed(TRAIN_SEED, (uint64_t)m->block_id * 1000003ULL + c->world_rank),
                                 (uint64_t)step * 4099ULL + k);
        LAUNCH(k_make_batch, GRID(tok), BS, 0, s)(a->xp, a->target, tr->data->d_images, tr->d_idx, a->t, noise,
                                                 seed, n, tr->data->C, tr->data->H, tr->data->W, tr->cfg.patch);
        kernelCheck();
        dit_forward(m, a, n);
        dit_loss(m, a, n, 1.0f / tr->accum, 1.0f / tr->accum, tr->d_loss + i);
        dit_backward(m, a, n);
    }
}

#if COMM_OVERLAP
// ---- train --overlap 1. The order of the work on each block is that of the blocking step: gradient, all-reduce,
// update, next gradient. Only the waiting moves: the all-reduce of a block runs in a second thread while the GPU
// computes the gradient of the next block, and the update of a block is applied when its turn comes again. The
// replicas of a group start their all-reduces in the same order, and no two threads are inside MPI at once.
static void trainer_ov_join(Trainer* tr) {  // waits for the all-reduce in flight
    std::thread* th = (std::thread*)tr->ov_thread;
    if (!th) return;
    double t0 = wall_ms();
    th->join();
    delete th;
    tr->ov_thread = NULL;
    tr->times.allreduce += wall_ms() - t0;
}
// Applies the averaged gradient of owned block i, if one is waiting. Its all-reduce must have ended.
// Records ev[1] behind the copy to the device and ev[2] behind the update.
static void trainer_ov_update(Trainer* tr, int i) {
    DiT* m = &tr->models[i];
    cudaStream_t s = g_ctx.stream;
    if (tr->pending[i]) {
        prof_enter(PF_ALLREDUCE);
        comm_ar_unpack(tr->comm, i, m->grads, m->num_params, s);
    }
    cudaCheck(cudaEventRecord(tr->ev[1], s));
    if (tr->pending[i]) {
        prof_enter(PF_OPT);
        dit_adamw(m, LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPS, WEIGHT_DECAY);
        dit_ema_update(m, fminf(EMA_MAX_DECAY, (1.0f + m->step) / (10.0f + m->step)));
    }
    cudaCheck(cudaEventRecord(tr->ev[2], s));
    tr->pending[i] = 0;
}
static void trainer_step_overlap(Trainer* tr, int step) {
    Comm* c = tr->comm;
    cudaStream_t s = g_ctx.stream;
    double t0 = wall_ms();
    for (int i = 0; i < tr->nblocks; i++) {
        DiT* m = &tr->models[i];
        if (tr->ov_thread && tr->ov_block == i) trainer_ov_join(tr);  // only with one block per rank
        cudaCheck(cudaEventRecord(tr->ev[0], s));
        trainer_ov_update(tr, i);  // the update of the previous step
        prof_enter(PF_BATCH);
        trainer_gradient(tr, i, step);
        prof_enter(PF_ALLREDUCE);
        cudaCheck(cudaEventRecord(tr->ev[3], s));
        comm_ar_pack(c, i, m->grads, m->num_params, s);  // waits until the gradient is in host memory
        cudaCheck(cudaEventRecord(tr->ev[4], s));
        cudaCheck(cudaEventSynchronize(tr->ev[4]));
        trainer_ov_join(tr);  // the all-reduce of the block before this one
        tr->ov_block = i;
        tr->ov_thread = new std::thread(comm_ar_exchange, c, i, m->num_params);
        tr->pending[i] = 1;
        prof_enter(PF_OUTSIDE);
        float ms[4];
        for (int e = 0; e < 4; e++) cudaCheck(cudaEventElapsedTime(&ms[e], tr->ev[e], tr->ev[e + 1]));
        tr->times.allreduce += ms[0] + ms[3];  // copies, conversions, and (in trainer_ov_join) the waiting
        tr->times.optimizer += ms[1];
        tr->times.compute += ms[2];
    }
    tr->times.step_wall += wall_ms() - t0;
    tr->times.steps++;
}
#endif

// Ends the all-reduce in flight and applies every update that is waiting (train --overlap 1). To be called
// before this rank calls MPI or reads weights, gradients, or times. Its time counts as time of a step.
static void trainer_drain(Trainer* tr) {
#if COMM_OVERLAP
    if (!tr->overlap) return;
    double t0 = wall_ms();
    prof_enter(PF_ALLREDUCE);
    trainer_ov_join(tr);
    for (int i = 0; i < tr->nblocks; i++) {
        if (!tr->pending[i]) continue;
        cudaCheck(cudaEventRecord(tr->ev[0], g_ctx.stream));
        trainer_ov_update(tr, i);
        cudaCheck(cudaEventSynchronize(tr->ev[2]));
        float ms[2];
        for (int e = 0; e < 2; e++) cudaCheck(cudaEventElapsedTime(&ms[e], tr->ev[e], tr->ev[e + 1]));
        tr->times.allreduce += ms[0];
        tr->times.optimizer += ms[1];
    }
    prof_enter(PF_OUTSIDE);
    tr->times.step_wall += wall_ms() - t0;
#else
    (void)tr;
#endif
}

// Turns on the overlapped all-reduce where it can help. Returns NULL, or what is missing.
static const char* trainer_overlap(Trainer* tr) {
    if (tr->comm->D == 1) return "there are no replicas";
    if (tr->nblocks < 2) return "this GPU trains one block, so it has nothing to compute during an all-reduce";
#if COMM_OVERLAP
    if (!tr->comm->threads) return "the MPI library does not allow calls from a second thread";
    tr->overlap = 1;
    return NULL;
#else
    return "it needs the MPI build without NCCL";
#endif
}

// One optimizer step for every block this rank owns; accumulates per-phase times.
static void trainer_step(Trainer* tr, int step) {
#if COMM_OVERLAP
    if (tr->overlap) return trainer_step_overlap(tr, step);
#endif
    Comm* c = tr->comm;
    cudaStream_t s = g_ctx.stream;
    double t0 = wall_ms();
    for (int i = 0; i < tr->nblocks; i++) {
        DiT* m = &tr->models[i];
        prof_enter(PF_BATCH);
        cudaCheck(cudaEventRecord(tr->ev[0], s));
        trainer_gradient(tr, i, step);
        prof_enter(PF_ALLREDUCE);
        cudaCheck(cudaEventRecord(tr->ev[1], s));
        comm_allreduce_mean(c, m->grads, m->num_params, s);
        prof_enter(PF_OPT);
        cudaCheck(cudaEventRecord(tr->ev[2], s));
        dit_adamw(m, LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPS, WEIGHT_DECAY);
        dit_ema_update(m, fminf(EMA_MAX_DECAY, (1.0f + m->step) / (10.0f + m->step)));
        cudaCheck(cudaEventRecord(tr->ev[3], s));
        cudaCheck(cudaEventSynchronize(tr->ev[3]));
        prof_enter(PF_OUTSIDE);
        float ms[3];
        for (int e = 0; e < 3; e++) cudaCheck(cudaEventElapsedTime(&ms[e], tr->ev[e], tr->ev[e + 1]));
        tr->times.compute += ms[0];
        tr->times.allreduce += ms[1];
        tr->times.optimizer += ms[2];
    }
    tr->times.step_wall += wall_ms() - t0;
    tr->times.steps++;
}

// Mean loss per owned block since the previous call, averaged over the group's replicas.
static void trainer_read_losses(Trainer* tr, int steps_since, double* out) {
    float h[MAX_BLOCKS];
    cudaCheck(cudaMemcpy(h, tr->d_loss, tr->nblocks * sizeof(float), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemset(tr->d_loss, 0, MAX_BLOCKS * sizeof(float)));
    for (int i = 0; i < tr->nblocks; i++) out[i] = h[i] / (steps_since > 0 ? steps_since : 1);
    comm_sum_group(tr->comm, out, tr->nblocks);
    for (int i = 0; i < tr->nblocks; i++) out[i] /= tr->comm->D;
}
