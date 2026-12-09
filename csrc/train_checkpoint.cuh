// The v2 header and raw/EMA weights remain readable by both samplers.
// Training metadata uses reserved header slots. AdamW and RNG state follow the weights.
#pragma once
#include "trainer.cuh"

#define TRAIN_STATE_VERSION 1

typedef struct {
    int step;
    double elapsed_s;
} TrainingProgress;

[[noreturn]] static void checkpoint_error(const char* path, const char* what) {
    fprintf(stderr, "%s: %s\n", path, what);
#ifdef USE_MPI
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
    exit(EXIT_FAILURE);
}

static std::string block_checkpoint_path(const char* dir, int block) {
    return std::string(dir) + "/block" + std::to_string(block) + ".bin";
}

static void training_layout_header(const Trainer* tr, int* hdr) {
    int layout[] = {TRAIN_STATE_VERSION, tr->comm->world_size, tr->comm->D,
                    tr->global_batch, tr->micro, tr->data->N};
    memcpy(hdr + 17, layout, sizeof(layout));
}

static void trainer_save_checkpoint(const Trainer* tr, const char* dir, double elapsed_s) {
    Comm* comm = tr->comm;
    uint64_t snapshot = 0;
    if (comm->world_rank == 0) {
        struct timespec now;
        if (clock_gettime(CLOCK_REALTIME, &now) != 0) checkpoint_error(dir, "could not identify snapshot");
        snapshot = (uint64_t)now.tv_sec * 1000000000ULL + (uint64_t)now.tv_nsec;
    }
    std::vector<uint64_t> rngs(comm->D, tr->rng.state);
#ifdef USE_MPI
    MPI_Bcast(&snapshot, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    if (comm->D > 1)
        MPI_Allgather(&tr->rng.state, 1, MPI_UINT64_T, rngs.data(), 1, MPI_UINT64_T, comm->group_comm);
#endif
    if (comm->replica == 0) {
        for (int i = 0; i < tr->nblocks; i++) {
            const DiT* m = &tr->models[i];
            std::string path = block_checkpoint_path(dir, m->block_id);
            std::string tmp = path + ".tmp." + std::to_string(snapshot);
            int hdr[64] = {};
            double dh[16] = {};
            dit_checkpoint_header(m, hdr, dh);
            training_layout_header(tr, hdr);
            dh[7] = elapsed_s;

            FILE* f = fopen(tmp.c_str(), "wb");
            if (!f) checkpoint_error(tmp.c_str(), "could not open checkpoint for writing");
            fwrite_check(hdr, sizeof(int), 64, f);
            fwrite_check(dh, sizeof(double), 16, f);
            size_t bytes = m->num_params * sizeof(float);
            void* buf = malloc_check(bytes);
            const float* arrays[] = {m->params, m->ema, m->m, m->v};
            for (const float* array : arrays) {
                cudaCheck(cudaMemcpy(buf, array, bytes, cudaMemcpyDeviceToHost));
                fwrite_check(buf, 1, bytes, f);
            }
            fwrite_check(&snapshot, sizeof(snapshot), 1, f);
            fwrite_check(rngs.data(), sizeof(uint64_t), rngs.size(), f);
            free(buf);
            if (fclose(f) != 0 || rename(tmp.c_str(), path.c_str()) != 0)
                checkpoint_error(path.c_str(), "could not publish checkpoint");
        }
    }
    comm_barrier_world(comm);
}

static TrainingProgress trainer_load_checkpoint(Trainer* tr, const char* dir) {
    TrainingProgress progress = {};
    uint64_t snapshot = 0;
    uint64_t rng = 0;
    for (int i = 0; i < tr->nblocks; i++) {
        DiT* m = &tr->models[i];
        std::string path = block_checkpoint_path(dir, m->block_id);
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) checkpoint_error(path.c_str(), "missing checkpoint block");
        int hdr[64], expected[64] = {};
        double dh[16], expected_dh[16] = {};
        if (fread(hdr, sizeof(int), 64, f) != 64 || fread(dh, sizeof(double), 16, f) != 16)
            checkpoint_error(path.c_str(), "incomplete checkpoint header");
        if (hdr[0] == CKPT_MAGIC && hdr[1] == CKPT_VERSION && hdr[17] == 0)
            checkpoint_error(path.c_str(), "checkpoint has weights only; resume requires a checkpoint with training state");
        dit_checkpoint_header(m, expected, expected_dh);
        training_layout_header(tr, expected);
        if (memcmp(hdr, expected, 13 * sizeof(int)) ||
            memcmp(hdr + 14, expected + 14, 9 * sizeof(int)) ||
            memcmp(dh, expected_dh, 7 * sizeof(double)) || hdr[13] < 1 || !std::isfinite(dh[7]) || dh[7] < 0)
            checkpoint_error(path.c_str(), "checkpoint does not match training configuration or layout");

        size_t bytes = m->num_params * sizeof(float);
        void* buf = malloc_check(bytes);
        float* arrays[] = {m->params, m->ema, m->m, m->v};
        for (float* array : arrays) {
            if (fread(buf, 1, bytes, f) != bytes) checkpoint_error(path.c_str(), "incomplete checkpoint tensors");
            cudaCheck(cudaMemcpy(array, buf, bytes, cudaMemcpyHostToDevice));
        }
        free(buf);
        uint64_t block_snapshot;
        std::vector<uint64_t> rngs(tr->comm->D);
        if (fread(&block_snapshot, sizeof(block_snapshot), 1, f) != 1 ||
            fread(rngs.data(), sizeof(uint64_t), rngs.size(), f) != rngs.size())
            checkpoint_error(path.c_str(), "incomplete checkpoint random state");
        fclose(f);

        m->step = hdr[13];
        uint64_t block_rng = rngs[tr->comm->replica];
        if (i == 0) {
            progress = {m->step, dh[7]};
            snapshot = block_snapshot;
            rng = block_rng;
        } else if (m->step != progress.step || block_snapshot != snapshot || block_rng != rng) {
            checkpoint_error(path.c_str(), "checkpoint blocks are from different snapshots");
        }
    }
#ifdef USE_MPI
    uint64_t expected[] = {snapshot, (uint64_t)progress.step};
    MPI_Bcast(expected, 2, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    if (expected[0] != snapshot || expected[1] != (uint64_t)progress.step)
        checkpoint_error(dir, "ranks loaded different snapshots");
#endif
    tr->rng.state = rng;
    return progress;
}
