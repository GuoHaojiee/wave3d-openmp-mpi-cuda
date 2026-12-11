all: wave check_bind

wave: wave.cpp
	xlC_r -O3 -qsmp=omp wave.cpp -o wave

check_bind: check_bind.cpp
	xlC_r -O3 -qsmp=omp check_bind.cpp -o check_bind

local:
	g++ -O3 -fopenmp wave.cpp -o wave
	g++ -O3 -fopenmp check_bind.cpp -o check_bind

clean:
	rm -f wave check_bind
