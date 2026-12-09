# BlockFlow build. The defaults suit the GHC machines: one RTX 2080 each, CUDA 11.7, MPI but no NCCL.
#   make gpu        train, sample, test_dit, test_comm with nvcc (gradient all-reduce through MPI)
#   make test-gpu   GPU mini-tests; 4 ranks share the GPU
#   make testdata   test data for test_dit (needs python3 with torch; can be made on another machine)
#   make emu        the same programs for CPU emulation of the CUDA kernels (no GPU needed)
#   make test       CPU-emulation mini-tests
# Overrides: USE_NCCL=1 (NCCL all-reduce, for multi-GPU nodes), USE_MPI=0 (single process only),
#            GPU_ARCH=sm_80|sm_86|sm_90|native (default sm_75, which also runs on newer GPUs),
#            HOSTCXX=g++-11 (host compiler for nvcc), CUDA_INC/CUDA_LIB/NCCL_INC/NCCL_LIB for install paths,
#            BUILD=build/serial (folder for the GPU programs, to keep several builds side by side),
#            MODEL="-DMODEL_HIDDEN=768 -DMODEL_HEADS=12" (DiT-B/2 instead of DiT-S/2, for scaling runs).

NVCC     ?= nvcc
CXX      ?= g++
MPICXX   ?= mpicxx
PYTHON   ?= python3
MPIRUN   ?= mpirun
GPU_ARCH ?= sm_75
USE_MPI  ?= 1
USE_NCCL ?= 0
BUILD    ?= build/gpu
MODEL    ?=

# nvcc before CUDA 12 cannot read the headers of GCC 12 and newer. On such a machine (GHC: CUDA 11.7 and
# GCC 13) it gets g++-11, or the next older g++ that is installed, as its host compiler.
ifndef HOSTCXX
HOSTCXX := $(shell v=$$($(NVCC) --version 2> /dev/null | sed -n 's/.*release \([0-9]*\).*/\1/p'); \
    g=$$($(CXX) -dumpversion 2> /dev/null | cut -d. -f1); \
    if [ "$${v:-99}" -lt 12 ] && [ "$${g:-0}" -gt 11 ]; then for c in g++-11 g++-10 g++-9; do \
    if command -v $$c > /dev/null; then echo $$c; break; fi; done; fi)
endif
NVHOST := $(if $(HOSTCXX),-ccbin $(HOSTCXX))

HDRS  := $(wildcard csrc/*.h csrc/*.cuh)
NVFLAGS := -O3 -std=c++17 -arch=$(GPU_ARCH) -lineinfo $(MODEL) $(if $(CUDA_INC),-I$(CUDA_INC)) $(if $(NCCL_INC),-I$(NCCL_INC))
# A library folder given by hand is also stored in the program, so it starts without LD_LIBRARY_PATH.
NVLIBS  := $(foreach d,$(CUDA_LIB) $(NCCL_LIB),-L$(d) -Xlinker -rpath=$(d)) -lcublas -lpthread
ifeq ($(USE_MPI),1)
  NVPAR := -ccbin $(MPICXX) -DUSE_MPI $(if $(filter 1,$(USE_NCCL)),-DUSE_NCCL)
  NVPARLIBS := $(if $(filter 1,$(USE_NCCL)),-lnccl)
  MPIENV := $(if $(HOSTCXX),OMPI_CXX=$(HOSTCXX) MPICH_CXX=$(HOSTCXX))
else
  NVPAR := $(NVHOST)
endif
EMUFLAGS := -std=c++17 -O2 -x c++ -DBLOCKFLOW_EMU -Wall -Wno-unused-function -pthread $(MODEL)

gpu: $(BUILD)/train $(BUILD)/sample $(BUILD)/test_dit $(BUILD)/test_comm
emu: build/emu/train build/emu/sample build/emu/test_dit build/emu/test_comm

# Ablation for the report: LayerNorm and softmax with one thread per row instead of one warp per row.
$(BUILD)/train_naive: csrc/train.cu $(HDRS)
	@mkdir -p $(BUILD)
	$(MPIENV) $(NVCC) $(NVFLAGS) $(NVPAR) -DBF_NAIVE_ROWS $< -o $@ $(NVLIBS) $(NVPARLIBS)
build/emu/test_dit_naive: csrc/test_dit.cu $(HDRS)
	@mkdir -p build/emu
	$(CXX) $(EMUFLAGS) -DBF_NAIVE_ROWS $< -o $@ -lm

$(BUILD)/train $(BUILD)/test_comm: $(BUILD)/%: csrc/%.cu $(HDRS)
	@mkdir -p $(BUILD)
	$(MPIENV) $(NVCC) $(NVFLAGS) $(NVPAR) $< -o $@ $(NVLIBS) $(NVPARLIBS)
$(BUILD)/sample $(BUILD)/test_dit: $(BUILD)/%: csrc/%.cu $(HDRS)
	@mkdir -p $(BUILD)
	$(NVCC) $(NVFLAGS) $(NVHOST) $< -o $@ $(NVLIBS)
build/emu/train build/emu/test_comm: build/emu/%: csrc/%.cu $(HDRS)
	@mkdir -p build/emu
	$(MPICXX) $(EMUFLAGS) -DUSE_MPI $< -o $@ -lm
build/emu/sample build/emu/test_dit: build/emu/%: csrc/%.cu $(HDRS)
	@mkdir -p build/emu
	$(CXX) $(EMUFLAGS) $< -o $@ -lm

tests/data/%.bin: python/make_test_case.py python/blockflow/*.py
	@mkdir -p tests/data
	$(PYTHON) python/make_test_case.py --config $* --out $@
testdata: tests/data/tiny.bin tests/data/dits.bin

test: emu build/emu/test_dit_naive tests/data/tiny.bin
	./build/emu/test_dit tests/data/tiny.bin
	./build/emu/test_dit tests/data/tiny.bin fuse
	./build/emu/test_dit tests/data/tiny.bin wide
	./build/emu/test_dit_naive tests/data/tiny.bin
	$(MPIRUN) --oversubscribe -np 4 ./build/emu/test_comm

test-gpu: gpu testdata
	./$(BUILD)/test_dit tests/data/tiny.bin
	./$(BUILD)/test_dit tests/data/dits.bin
	./$(BUILD)/test_dit tests/data/dits.bin fuse
	./$(BUILD)/test_dit tests/data/dits.bin wide
	$(MPIRUN) --oversubscribe -np 4 ./$(BUILD)/test_comm

clean:
	rm -rf build

.PHONY: gpu emu test test-gpu testdata clean
