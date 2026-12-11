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
int rank;
double tau;
Block b;
MPI_Comm cart;
int lo[3], hi[3];
int fsize[3];
long foff[6];
double *d_sbuf, *d_rbuf;
double *h_sbuf, *h_rbuf;
double *d_part, *h_part;
cudaStream_t s_comm, s_comp;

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

// Новый временной слой в параллелепипеде i0..i1, j0..j1, k0..k1: одна нить — один узел
__global__ void new_layer(const double* up,const double* uc,double* un,Block g,
                          double cx,double cy,double cz,double t2,bool first,
                          int i0,int j0,int k0,int j1,int k1)
{
    int k = k0+blockIdx.x*blockDim.x+threadIdx.x;
    int j = j0+blockIdx.y*blockDim.y+threadIdx.y;
    int i = i0+blockIdx.z;
    if (k > k1 || j > j1) return;
    const long sx = (long)(g.ny+2)*(g.nz+2);
    const long sy = g.nz+2;
    long c = id(g,i,j,k);
    double lap = (uc[c-sx]-2*uc[c]+uc[c+sx])*cx
                +(uc[c-sy]-2*uc[c]+uc[c+sy])*cy
                +(uc[c-1]-2*uc[c]+uc[c+1])*cz;
    if (first) un[c] = uc[c]+0.5*t2*lap;
    else un[c] = 2*uc[c]-up[c]+t2*lap;
}

// Узлы грани блока: по номеру m в грани направления dim — индексы (i, j, k)
__device__ bool face_node(const Block& g,int dim,int layer,int m,int& i,int& j,int& k)
{
    if (dim == 0) { if (m >= g.ny*g.nz) return false; i = layer; j = 1+m/g.nz; k = 1+m%g.nz; }
    else if (dim == 1) { if (m >= g.nx*g.nz) return false; i = 1+m/g.nz; j = layer; k = 1+m%g.nz; }
    else { if (m >= g.nx*g.ny) return false; i = 1+m/g.ny; j = 1+m%g.ny; k = layer; }
    return true;
}

// Копирование грани блока в буфер или из буфера
__global__ void face(double* u,double* buf,Block g,int dim,int layer,bool pack)
{
    int m = blockIdx.x*blockDim.x+threadIdx.x;
    int i, j, k;
    if (!face_node(g,dim,layer,m,i,j,k)) return;
    if (pack) buf[m] = u[id(g,i,j,k)];
    else u[id(g,i,j,k)] = buf[m];
}

// Периодичность внутри одного процесса: грань копируется в теневой слой на GPU
__global__ void face_copy(double* u,Block g,int dim,int src,int dst)
{
    int m = blockIdx.x*blockDim.x+threadIdx.x;
    int i, j, k, i2, j2, k2;
    if (!face_node(g,dim,src,m,i,j,k)) return;
    face_node(g,dim,dst,m,i2,j2,k2);
    u[id(g,i2,j2,k2)] = u[id(g,i,j,k)];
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

// Запуск вычисления слоя в параллелепипеде (пустой параллелепипед пропускается)
void layer_box(const double* up,const double* uc,double* un,bool first,cudaStream_t s,
               int i0,int i1,int j0,int j1,int k0,int k1)
{
    if (i1 < i0 || j1 < j0 || k1 < k0) return;
    const double cx = 1/(b.hx*b.hx), cy = 1/(b.hy*b.hy), cz = 1/(b.hz*b.hz);
    dim3 threads(32,8);
    dim3 grid((k1-k0+1+31)/32,(j1-j0+1+7)/8,i1-i0+1);
    new_layer<<<grid,threads,0,s>>>(up,uc,un,b,cx,cy,cz,tau*tau,first,i0,j0,k0,j1,k1);
}

// Оболочка блока — узлы, значения которых передаются соседям
void layer_shell(const double* up,const double* uc,double* un,bool first,cudaStream_t s)
{
    int kl = b.k_lo, kh = b.k_hi;
    layer_box(up,uc,un,first,s,1,1,1,b.ny,kl,kh);
    if (b.nx > 1) layer_box(up,uc,un,first,s,b.nx,b.nx,1,b.ny,kl,kh);
    layer_box(up,uc,un,first,s,2,b.nx-1,1,1,kl,kh);
    if (b.ny > 1) layer_box(up,uc,un,first,s,2,b.nx-1,b.ny,b.ny,kl,kh);
    if (kl <= 1) layer_box(up,uc,un,first,s,2,b.nx-1,2,b.ny-1,1,1);
    if (kh >= b.nz && b.nz > 1) layer_box(up,uc,un,first,s,2,b.nx-1,2,b.ny-1,b.nz,b.nz);
}

// Внутренняя часть блока
void layer_inner(const double* up,const double* uc,double* un,bool first,cudaStream_t s)
{
    layer_box(up,uc,un,first,s,2,b.nx-1,2,b.ny-1,std::max(b.k_lo,2),std::min(b.k_hi,b.nz-1));
}

// Обмен гранями со всеми соседями: все грани упаковываются на GPU, одной пачкой
// передаются через CPU (неблокирующие MPI_Isend / MPI_Irecv) и распаковываются на GPU.
// Если сосед по направлению — сам процесс (периодичность), грань копируется на GPU.
// Направления независимы: семиточечному шаблону не нужны рёбра и углы блока.
void exchange(double* u)
{
    int n[3] = {b.nx,b.ny,b.nz};
    MPI_Request req[12];
    int nreq = 0;
    bool recv[6] = {false,false,false,false,false,false};

    for (int d = 0; d < 3; d++) {
        int blocks = (fsize[d]+255)/256;
        if (lo[d] == rank && hi[d] == rank) {
            face_copy<<<blocks,256,0,s_comm>>>(u,b,d,n[d],0);
            face_copy<<<blocks,256,0,s_comm>>>(u,b,d,1,n[d]+1);
            continue;
        }
        size_t bytes = fsize[d]*sizeof(double);
        if (lo[d] != MPI_PROC_NULL) {
            face<<<blocks,256,0,s_comm>>>(u,d_sbuf+foff[2*d],b,d,1,true);
            cudaMemcpyAsync(h_sbuf+foff[2*d],d_sbuf+foff[2*d],bytes,cudaMemcpyDeviceToHost,s_comm);
        }
        if (hi[d] != MPI_PROC_NULL) {
            face<<<blocks,256,0,s_comm>>>(u,d_sbuf+foff[2*d+1],b,d,n[d],true);
            cudaMemcpyAsync(h_sbuf+foff[2*d+1],d_sbuf+foff[2*d+1],bytes,cudaMemcpyDeviceToHost,s_comm);
        }
    }
    check(cudaStreamSynchronize(s_comm),"pack");

    for (int d = 0; d < 3; d++) {
        if (lo[d] == rank && hi[d] == rank) continue;
        if (lo[d] != MPI_PROC_NULL) {
            MPI_Irecv(h_rbuf+foff[2*d],fsize[d],MPI_DOUBLE,lo[d],2*d+1,cart,&req[nreq++]);
            MPI_Isend(h_sbuf+foff[2*d],fsize[d],MPI_DOUBLE,lo[d],2*d,cart,&req[nreq++]);
            recv[2*d] = true;
        }
        if (hi[d] != MPI_PROC_NULL) {
            MPI_Irecv(h_rbuf+foff[2*d+1],fsize[d],MPI_DOUBLE,hi[d],2*d,cart,&req[nreq++]);
            MPI_Isend(h_sbuf+foff[2*d+1],fsize[d],MPI_DOUBLE,hi[d],2*d+1,cart,&req[nreq++]);
            recv[2*d+1] = true;
        }
    }
    MPI_Waitall(nreq,req,MPI_STATUSES_IGNORE);

    for (int f = 0; f < 6; f++) {
        if (!recv[f]) continue;
        int d = f/2;
        int layer = (f%2 == 0) ? 0 : n[d]+1;
        int blocks = (fsize[d]+255)/256;
        cudaMemcpyAsync(d_rbuf+foff[f],h_rbuf+foff[f],fsize[d]*sizeof(double),cudaMemcpyHostToDevice,s_comm);
        face<<<blocks,256,0,s_comm>>>(u,d_rbuf+foff[f],b,d,layer,false);
    }
    check(cudaGetLastError(),"exchange");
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
    int size;
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);

    if (argc < 5 || argc > 7) {
        if (rank == 0) printf("usage: %s Lx Ly Lz N [reorder [overlap]]\n",argv[0]);
        MPI_Finalize();
        return 1;
    }
    b.Lx = atof(argv[1]);
    b.Ly = atof(argv[2]);
    b.Lz = atof(argv[3]);
    N = atoi(argv[4]);
    int reorder = (argc >= 6) ? atoi(argv[5]) : 0;
    int overlap = (argc >= 7) ? atoi(argv[6]) : 1;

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
    for (int d = 0; d < 3; d++)
        MPI_Cart_shift(cart,d,1,&lo[d],&hi[d]);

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

    // Буферы шести граней: грани 2d и 2d+1 — нижняя и верхняя по направлению d
    fsize[0] = b.ny*b.nz;
    fsize[1] = b.nx*b.nz;
    fsize[2] = b.nx*b.ny;
    long total = 0;
    for (int f = 0; f < 6; f++) {
        foff[f] = total;
        total += fsize[f/2];
    }
    check(cudaMalloc(&d_sbuf,total*sizeof(double)),"cudaMalloc");
    check(cudaMalloc(&d_rbuf,total*sizeof(double)),"cudaMalloc");
    check(cudaMallocHost(&h_sbuf,total*sizeof(double)),"cudaMallocHost");
    check(cudaMallocHost(&h_rbuf,total*sizeof(double)),"cudaMallocHost");
    int part_max = (b.nx*b.ny+255)/256;
    check(cudaMalloc(&d_part,part_max*sizeof(double)),"cudaMalloc");
    h_part = new double[part_max];
    check(cudaStreamCreate(&s_comm),"cudaStreamCreate");
    check(cudaStreamCreate(&s_comp),"cudaStreamCreate");

    // Слой 0
    dim3 threads(32,8);
    dim3 grid((b.k_hi-b.k_lo+1+31)/32,(b.ny+7)/8,b.nx);
    init_layer<<<grid,threads>>>(u0,b);
    check(cudaDeviceSynchronize(),"init_layer");
    exchange(u0);
    check(cudaDeviceSynchronize(),"exchange");
    double err = max_error(u0,0);

    // Слой 1
    layer_shell(u0,u0,u1,true,s_comm);
    layer_inner(u0,u0,u1,true,s_comm);
    exchange(u1);
    check(cudaDeviceSynchronize(),"layer 1");
    err = std::max(err,max_error(u1,tau));

    // Слои 2..K
    // overlap = 1: оболочка блока считается и передаётся соседям, пока внутренняя часть
    //              считается в другом потоке CUDA (вычисления совмещены с обменами);
    // overlap = 0: сначала весь слой, затем обмен — отдельно замеряются вычисления и обмены.
    double time = 0, time_comp = 0, time_exch = 0;
    for (int n = 1; n < K; n++) {
        // Все процессы начинают шаг одновременно
        MPI_Barrier(cart);
        double t0 = MPI_Wtime();
        if (overlap) {
            layer_shell(u0,u1,u2,false,s_comm);
            layer_inner(u0,u1,u2,false,s_comp);
            exchange(u2);
            check(cudaDeviceSynchronize(),"step");
        }
        else {
            layer_shell(u0,u1,u2,false,s_comm);
            layer_inner(u0,u1,u2,false,s_comm);
            check(cudaStreamSynchronize(s_comm),"layer");
            time_comp += MPI_Wtime()-t0;
            double t1 = MPI_Wtime();
            exchange(u2);
            check(cudaDeviceSynchronize(),"exchange");
            time_exch += MPI_Wtime()-t1;
        }
        time += MPI_Wtime()-t0;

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
        printf("Lx=%.2f Ly=%.2f Lz=%.2f N=%d procs=%d nodes=%d grid=%dx%dx%d reorder=%d overlap=%d time=%.6f comp=%.6f exch=%.6f err=%.2e\n",
               b.Lx,b.Ly,b.Lz,N,size,nodes,dims[0],dims[1],dims[2],reorder,overlap,t_max[0],t_max[1],t_max[2],err);
    }

    cudaStreamDestroy(s_comm);
    cudaStreamDestroy(s_comp);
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
