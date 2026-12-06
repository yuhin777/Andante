CUDA_INSTALL_PATH ?= /usr/local/cuda-13.2
NVCC              ?= $(CUDA_INSTALL_PATH)/bin/nvcc
CUOBJDUMP         ?= $(CUDA_INSTALL_PATH)/bin/cuobjdump
CSA_KEY_TILES     ?= 8
CSA_PROJECTION    ?= 0
NVCCFLAGS         := -DCSA_PROJECTION=$(CSA_PROJECTION) -DCSA_KEY_TILES=$(CSA_KEY_TILES) -O3 -std=c++17 -lineinfo --cudart shared -gencode 'arch=compute_120a,code=[compute_120a,sm_120a]'

HEADERS := group_plan.hpp fixture_io.hpp csa_abi.h consumer_mla.cuh native_csa.cuh andante_csa.cuh

.PHONY: all ptxinfo clean

all: driver

driver: driver.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) $< -o $@

ptxinfo: driver.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -Xptxas=-v $< -o driver

clean:
	rm -f waves projection check-prep packed-fi packed-fi-prep shipping.o packed packed-prep packed_attention.o driver *.ptx *.cubin

# FI points to the pinned FlashInfer checkout including CUTLASS and CCCL.
FI_FLAGS := -I$(FI)/include -I$(FI)/3rdparty/cutlass/include \
            -I$(FI)/3rdparty/cccl/cub -I$(FI)/3rdparty/cccl/libcudacxx/include \
            -I$(FI)/flashinfer/experimental/sm120_dsa_indexer/csrc

packed_attention.o: packed_attention.cu
	test -f "$(FI)/include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh"
	$(NVCC) $(NVCCFLAGS) --expt-relaxed-constexpr --use_fast_math $(FI_FLAGS) -c $< -o $@

packed: packed.cu $(HEADERS) packed_attention.o
	$(NVCC) $(NVCCFLAGS) $< packed_attention.o -o $@

packed-prep: packed.cu $(HEADERS) prepare/prepare.cuh prepare/kernels.cuh packed_attention.o
	$(NVCC) $(NVCCFLAGS) -DCSA_WITH_PREP $< packed_attention.o -o $@

# Generate only the ragged launch helpers in a private build directory.
.PHONY: check-fi
shipping.o: shipping.cu shipping_adapter.py check-fi
	@set -eu; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	python3 shipping_adapter.py "$(FI)" "$$tmp"; \
	$(NVCC) $(NVCCFLAGS) --expt-relaxed-constexpr --expt-extended-lambda -Xptxas=-uumn \
	  $(FI_FLAGS) -I$(FI)/3rdparty/cccl/thrust -I"$$tmp" -c $< -o $@

packed-fi packed-fi-prep: packed.cu $(HEADERS) prepare/prepare.cuh prepare/kernels.cuh packed_attention.o shipping.o
	$(NVCC) $(NVCCFLAGS) -DCSA_SHIPPING $(if $(filter packed-fi-prep,$@),-DCSA_WITH_PREP) \
	  $< shipping.o packed_attention.o -L$(CUDA_INSTALL_PATH)/lib64/stubs -lcuda -o $@

projection: prepare/projection.cu prepare/kernels.cuh prepare/prepare.cuh
	$(NVCC) $(NVCCFLAGS) -Xptxas=-v $< -o $@

check-prep: prepare/check.cu prepare/kernels.cuh prepare/prepare.cuh
	$(NVCC) $(NVCCFLAGS) -Xptxas=-v $< -o $@

waves: calibration/waves.cu calibration/bridge.cu packed.cu $(HEADERS) prepare/prepare.cuh prepare/kernels.cuh packed_attention.o
	$(NVCC) $(NVCCFLAGS) $< packed_attention.o -o $@
