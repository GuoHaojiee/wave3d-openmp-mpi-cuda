# Архитектура GPU: sm_60 — Tesla P100 (Polus); для cc 3.5 — sm_35
ARCH = sm_60
# Хост-компилятор для nvcc
HOST_COMP = mpicc
# mpicc из Spectrum MPI использует gcc (компилятор, поддерживаемый nvcc)
export OMPI_CC = gcc

NVCC_FLAGS = -O3 -arch=$(ARCH) -ccbin $(HOST_COMP) -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX

wave_cuda: wave_cuda.cu
	nvcc $(NVCC_FLAGS) wave_cuda.cu -o wave_cuda -lstdc++ -lm

clean:
	rm -f wave_cuda
