#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <mpi.h>
#include <cuda_runtime.h>

const double PI = 3.14159265358979323846;
const int K = 20;
const double T = 0.02;

// Параметры блока процесса (передаются в ядра по значению)
struct Block {
    int nx, ny, nz;
    int ox, oy, oz;
    int k_lo, k_hi;
    double hx, hy, hz;
    double Lx, Ly, Lz;
    double at;
};

int N;
double tau;
Block b;
MPI_Comm cart;
double *d_sbuf, *d_rbuf;
double *h_sbuf, *h_rbuf;
double *d_part, *h_part;

// Проверка ошибок CUDA
void check(cudaError_t e,const char* what)
{
    if (e != cudaSuccess) {
        printf("CUDA error in %s: %s\n",what,cudaGetErrorString(e));
        MPI_Abort(MPI_COMM_WORLD,1);
    }
}

// Аналитическое решение (вариант 7)
__host__ __device__ double u_analytical(const Block& g,double x,double y,double z,double t)
{
    const double pi = 3.14159265358979323846;
    return sin(2*pi*x/g.Lx+3*pi)
          *sin(2*pi*y/g.Ly+2*pi)
          *sin(pi*z/g.Lz)
          *cos(g.at*t+pi);
}

// Индекс узла блока с учётом теневых слоёв
__host__ __device__ long id(const Block& g,int i,int j,int k)
{
    return ((long)i*(g.ny+2)+j)*(g.nz+2)+k;
}

// Слой 0: одна нить — один узел
__global__ void init_layer(double* u,Block g)
{
    int k = g.k_lo+blockIdx.x*blockDim.x+threadIdx.x;
    int j = 1+blockIdx.y*blockDim.y+threadIdx.y;
    int i = 1+blockIdx.z;
    if (k > g.k_hi || j > g.ny) return;
    u[id(g,i,j,k)] = u_analytical(g,(g.ox+i-1)*g.hx,(g.oy+j-1)*g.hy,(g.oz+k-1)*g.hz,0);
}

// Вычисление нового временного слоя: одна нить — один узел
__global__ void new_layer(const double* up,const double* uc,double* un,Block g,
                          double cx,double cy,double cz,double t2,bool first)
{
    int k = g.k_lo+blockIdx.x*blockDim.x+threadIdx.x;
    int j = 1+blockIdx.y*blockDim.y+threadIdx.y;
    int i = 1+blockIdx.z;
    if (k > g.k_hi || j > g.ny) return;
    const long sx = (long)(g.ny+2)*(g.nz+2);
    const long sy = g.nz+2;
    long c = id(g,i,j,k);
    double lap = (uc[c-sx]-2*uc[c]+uc[c+sx])*cx
                +(uc[c-sy]-2*uc[c]+uc[c+sy])*cy
                +(uc[c-1]-2*uc[c]+uc[c+1])*cz;
    if (first) un[c] = uc[c]+0.5*t2*lap;
    else un[c] = 2*uc[c]-up[c]+t2*lap;
}

// Копирование грани блока в буфер или из буфера
__global__ void face(double* u,double* buf,Block g,int dim,int layer,bool pack)
{
    int m = blockIdx.x*blockDim.x+threadIdx.x;
    int i, j, k, size;
    if (dim == 0) { size = g.ny*g.nz; i = layer; j = 1+m/g.nz; k = 1+m%g.nz; }
    else if (dim == 1) { size = g.nx*g.nz; i = 1+m/g.nz; j = layer; k = 1+m%g.nz; }
    else { size = g.nx*g.ny; i = 1+m/g.ny; j = 1+m%g.ny; k = layer; }
    if (m >= size) return;
    if (pack) buf[m] = u[id(g,i,j,k)];
    else u[id(g,i,j,k)] = buf[m];
}

// Максимальная погрешность: каждая нить обходит столбец (i, j), затем максимум по блоку нитей
__global__ void error_kernel(const double* u,Block g,double t,double* part)
{
    __shared__ double s[256];
    int c = blockIdx.x*blockDim.x+threadIdx.x;
    double e = 0;
    if (c < g.nx*g.ny) {
        int i = 1+c/g.ny, j = 1+c%g.ny;
        for (int k = g.k_lo; k <= g.k_hi; k++) {
            double exact = u_analytical(g,(g.ox+i-1)*g.hx,(g.oy+j-1)*g.hy,(g.oz+k-1)*g.hz,t);
            e = fmax(e,fabs(u[id(g,i,j,k)]-exact));
        }
    }
    s[threadIdx.x] = e;
    __syncthreads();
    for (int h = blockDim.x/2; h > 0; h /= 2) {
        if (threadIdx.x < h) s[threadIdx.x] = fmax(s[threadIdx.x],s[threadIdx.x+h]);
        __syncthreads();
    }
    if (threadIdx.x == 0) part[blockIdx.x] = s[0];
}

// Разбиение n узлов между p процессами
void split(int n,int p,int c,int& count,int& start)
{
    count = n/p+(c < n%p ? 1 : 0);
    start = c*(n/p)+std::min(c,n%p);
}

// Обмен гранями с соседними процессами: GPU -> буфер -> MPI -> буфер -> GPU
void exchange(double* u)
{
    int n[3] = {b.nx,b.ny,b.nz};
    int size[3] = {b.ny*b.nz,b.nx*b.nz,b.nx*b.ny};
    for (int d = 0; d < 3; d++) {
        int lo, hi;
        MPI_Cart_shift(cart,d,1,&lo,&hi);
        int blocks = (size[d]+255)/256;
        size_t bytes = size[d]*sizeof(double);

        face<<<blocks,256>>>(u,d_sbuf,b,d,n[d],true);
        check(cudaMemcpy(h_sbuf,d_sbuf,bytes,cudaMemcpyDeviceToHost),"copy to host");
        MPI_Sendrecv(h_sbuf,size[d],MPI_DOUBLE,hi,0,h_rbuf,size[d],MPI_DOUBLE,lo,0,cart,MPI_STATUS_IGNORE);
        if (lo != MPI_PROC_NULL) {
            check(cudaMemcpy(d_rbuf,h_rbuf,bytes,cudaMemcpyHostToDevice),"copy to device");
            face<<<blocks,256>>>(u,d_rbuf,b,d,0,false);
        }

        face<<<blocks,256>>>(u,d_sbuf,b,d,1,true);
        check(cudaMemcpy(h_sbuf,d_sbuf,bytes,cudaMemcpyDeviceToHost),"copy to host");
        MPI_Sendrecv(h_sbuf,size[d],MPI_DOUBLE,lo,1,h_rbuf,size[d],MPI_DOUBLE,hi,1,cart,MPI_STATUS_IGNORE);
        if (hi != MPI_PROC_NULL) {
            check(cudaMemcpy(d_rbuf,h_rbuf,bytes,cudaMemcpyHostToDevice),"copy to device");
            face<<<blocks,256>>>(u,d_rbuf,b,d,n[d]+1,false);
        }
    }
    check(cudaGetLastError(),"face");
}

// Максимальная погрешность по всем процессам
double max_error(const double* u,double t)
{
    int blocks = (b.nx*b.ny+255)/256;
    error_kernel<<<blocks,256>>>(u,b,t,d_part);
    check(cudaGetLastError(),"error_kernel");
    check(cudaMemcpy(h_part,d_part,blocks*sizeof(double),cudaMemcpyDeviceToHost),"copy error");
    double err = 0;
    for (int m = 0; m < blocks; m++)
        err = std::max(err,h_part[m]);
    double global_err;
    MPI_Allreduce(&err,&global_err,1,MPI_DOUBLE,MPI_MAX,cart);
    return global_err;
}

int main(int argc,char** argv)
{
    MPI_Init(&argc,&argv);
    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);

    if (argc != 5 && argc != 6) {
        if (rank == 0) printf("usage: %s Lx Ly Lz N [reorder]\n",argv[0]);
        MPI_Finalize();
        return 1;
    }
    b.Lx = atof(argv[1]);
    b.Ly = atof(argv[2]);
    b.Lz = atof(argv[3]);
    N = atoi(argv[4]);
    int reorder = (argc == 6) ? atoi(argv[5]) : 0;

    b.hx = b.Lx/N;
    b.hy = b.Ly/N;
    b.hz = b.Lz/N;
    tau = T/K;
    b.at = PI*sqrt(4/(b.Lx*b.Lx)+4/(b.Ly*b.Ly)+1/(b.Lz*b.Lz));

    // Проверка условия устойчивости
    if (tau > 1/sqrt(1/(b.hx*b.hx)+1/(b.hy*b.hy)+1/(b.hz*b.hz))) {
        if (rank == 0) printf("tau is too large, the scheme is unstable\n");
        MPI_Finalize();
        return 1;
    }

    // Выбор GPU: процессы одного узла получают разные GPU
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&node);
    int local_rank, local_size;
    MPI_Comm_rank(node,&local_rank);
    MPI_Comm_size(node,&local_size);
    int ndev = 0;
    check(cudaGetDeviceCount(&ndev),"cudaGetDeviceCount");
    if (ndev == 0) {
        printf("no GPU available\n");
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    if (ndev < local_size && rank == 0)
        printf("# warning: %d processes per node, %d visible GPUs\n",local_size,ndev);
    check(cudaSetDevice(local_rank%ndev),"cudaSetDevice");
    int leader = (local_rank == 0) ? 1 : 0, nodes;
    MPI_Allreduce(&leader,&nodes,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);

    // Трёхмерная решётка процессов, периодическая по x и y
    int dims[3] = {0,0,0};
    int periods[3] = {1,1,0};
    MPI_Dims_create(size,3,dims);
    MPI_Cart_create(MPI_COMM_WORLD,3,dims,periods,reorder,&cart);
    // При reorder = 1 номер процесса в решётке может отличаться от номера в MPI_COMM_WORLD
    MPI_Comm_rank(cart,&rank);
    int coords[3];
    MPI_Cart_coords(cart,rank,3,coords);

    // Блок процесса
    split(N,dims[0],coords[0],b.nx,b.ox);
    split(N,dims[1],coords[1],b.ny,b.oy);
    split(N+1,dims[2],coords[2],b.nz,b.oz);

    b.k_lo = (b.oz == 0) ? 2 : 1;
    b.k_hi = (b.oz+b.nz-1 == N) ? b.nz-1 : b.nz;

    // Три временных слоя в памяти GPU
    size_t bytes = (size_t)(b.nx+2)*(b.ny+2)*(b.nz+2)*sizeof(double);
    double *u0, *u1, *u2;
    check(cudaMalloc(&u0,bytes),"cudaMalloc");
    check(cudaMalloc(&u1,bytes),"cudaMalloc");
    check(cudaMalloc(&u2,bytes),"cudaMalloc");
    check(cudaMemset(u0,0,bytes),"cudaMemset");
    check(cudaMemset(u1,0,bytes),"cudaMemset");
    check(cudaMemset(u2,0,bytes),"cudaMemset");
    int face_max = std::max(b.ny*b.nz,std::max(b.nx*b.nz,b.nx*b.ny));
    check(cudaMalloc(&d_sbuf,face_max*sizeof(double)),"cudaMalloc");
    check(cudaMalloc(&d_rbuf,face_max*sizeof(double)),"cudaMalloc");
    check(cudaMallocHost(&h_sbuf,face_max*sizeof(double)),"cudaMallocHost");
    check(cudaMallocHost(&h_rbuf,face_max*sizeof(double)),"cudaMallocHost");
    int part_max = (b.nx*b.ny+255)/256;
    check(cudaMalloc(&d_part,part_max*sizeof(double)),"cudaMalloc");
    h_part = new double[part_max];

    // Сетка нитей: по k — 32 нити (соседние ячейки памяти), по j — 8, по i — блоки
    dim3 threads(32,8);
    dim3 grid((b.k_hi-b.k_lo+1+31)/32,(b.ny+7)/8,b.nx);
    const double cx = 1/(b.hx*b.hx), cy = 1/(b.hy*b.hy), cz = 1/(b.hz*b.hz);
    const double t2 = tau*tau;

    // Слой 0
    init_layer<<<grid,threads>>>(u0,b);
    check(cudaGetLastError(),"init_layer");
    exchange(u0);
    double err = max_error(u0,0);

    // Слой 1
    new_layer<<<grid,threads>>>(u0,u0,u1,b,cx,cy,cz,t2,true);
    check(cudaGetLastError(),"new_layer");
    exchange(u1);
    err = std::max(err,max_error(u1,tau));

    // Слои 2..K: замеряются вычисления на GPU и обмены (включая копирование между GPU и CPU)
    double time = 0, time_comp = 0, time_exch = 0;
    for (int n = 1; n < K; n++) {
        // Все процессы начинают шаг одновременно
        MPI_Barrier(cart);
        double t0 = MPI_Wtime();
        new_layer<<<grid,threads>>>(u0,u1,u2,b,cx,cy,cz,t2,false);
        check(cudaDeviceSynchronize(),"new_layer");
        double t1 = MPI_Wtime();
        exchange(u2);
        check(cudaDeviceSynchronize(),"exchange");
        double t3 = MPI_Wtime();
        time += t3-t0;
        time_comp += t1-t0;
        time_exch += t3-t1;

        err = std::max(err,max_error(u2,(n+1)*tau));

        double* tmp = u0;
        u0 = u1;
        u1 = u2;
        u2 = tmp;
    }

    double t_loc[3] = {time,time_comp,time_exch}, t_max[3];
    MPI_Reduce(t_loc,t_max,3,MPI_DOUBLE,MPI_MAX,0,cart);

    if (rank == 0) {
        cudaDeviceProp prop;
        int dev;
        cudaGetDevice(&dev);
        cudaGetDeviceProperties(&prop,dev);
        printf("# GPU: %s\n",prop.name);
        printf("Lx=%.2f Ly=%.2f Lz=%.2f N=%d procs=%d nodes=%d grid=%dx%dx%d reorder=%d time=%.6f comp=%.6f exch=%.6f err=%.2e\n",
               b.Lx,b.Ly,b.Lz,N,size,nodes,dims[0],dims[1],dims[2],reorder,t_max[0],t_max[1],t_max[2],err);
    }

    cudaFree(u0);
    cudaFree(u1);
    cudaFree(u2);
    cudaFree(d_sbuf);
    cudaFree(d_rbuf);
    cudaFree(d_part);
    cudaFreeHost(h_sbuf);
    cudaFreeHost(h_rbuf);
    delete[] h_part;
    MPI_Comm_free(&node);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}
