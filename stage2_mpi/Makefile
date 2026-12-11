wave_mpi: wave_mpi.cpp
	OMPI_CXX=xlC_r mpicxx -O3 -qsmp=omp wave_mpi.cpp -o wave_mpi

starling:
	mpicxx -O3 wave_mpi.cpp -o wave_mpi

local:
	mpicxx -O3 wave_mpi.cpp -o wave_mpi

clean:
	rm -f wave_mpi
