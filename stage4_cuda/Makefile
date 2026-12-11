wave_cuda: wave_cuda.cu
	OMPI_CXX=g++ nvcc -O3 -arch=sm_60 -ccbin mpicxx wave_cuda.cu -o wave_cuda

alt:
	nvcc -O3 -arch=sm_60 -c wave_cuda.cu -o wave_cuda.o $(shell mpicxx -showme:compile)
	OMPI_CXX=g++ mpicxx wave_cuda.o -o wave_cuda -L$(dir $(shell which nvcc))../lib64 -lcudart

clean:
	rm -f wave_cuda wave_cuda.o
