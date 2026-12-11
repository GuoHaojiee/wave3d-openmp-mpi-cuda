wave_hybrid: wave_hybrid.cpp
	OMPI_CXX=xlC_r mpicxx -O3 -qsmp=omp wave_hybrid.cpp -o wave_hybrid

starling:
	mpicxx -O3 -fopenmp wave_hybrid.cpp -o wave_hybrid

local:
	mpicxx -O3 -fopenmp wave_hybrid.cpp -o wave_hybrid

clean:
	rm -f wave_hybrid
