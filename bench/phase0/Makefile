NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_121a
FLAGS = -O3 -std=c++17 -arch=$(ARCH) -lineinfo

all: membw gemv_w4a16 c2c_allreduce gemv_mma

membw: membw.cu
	$(NVCC) $(FLAGS) -o $@ $<

gemv_w4a16: gemv_w4a16.cu
	$(NVCC) $(FLAGS) -o $@ $<

c2c_allreduce: c2c_allreduce.cu
	$(NVCC) $(FLAGS) -o $@ $< -libverbs -lpthread

gemv_mma: gemv_mma.cu
	$(NVCC) $(FLAGS) -o $@ $<

clean:
	rm -f membw gemv_w4a16 c2c_allreduce gemv_mma
