#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <mpi.h>
#include <cuda_runtime.h>

const double PI = 3.14159265358979323846;
const double T = 0.02;

// Параметры блока процесса (передаются в ядра по значению)
struct Block {
    int nx, ny, nz;
    int ox, oy, oz;
    int k_lo, k_hi;
    double hx, hy, hz;
};

int N;
int K = 20;
int rank;
double tau;
Block b;
MPI_Comm cart;
int lo[3], hi[3];
int fsize[3];
long foff[6];
double *d_sbuf, *d_rbuf;
double *h_sbuf, *h_rbuf;
double *d_part;
double *d_sx, *d_sy, *d_sz;
double Lx, Ly, Lz, at;

// Замеры времени (с)
double time_err = 0;
double t_pack = 0, t_d2h = 0, t_mpi = 0, t_h2d = 0, t_unpack = 0;
cudaStream_t s_comm, s_comp;

// Проверка ошибок CUDA
void check(cudaError_t e,const char* what)
{
    if (e != cudaSuccess) {
        printf("CUDA error in %s: %s\n",what,cudaGetErrorString(e));
        MPI_Abort(MPI_COMM_WORLD,1);
    }
}

// Аналитическое решение (вариант 7): u = X(x)·Y(y)·Z(z)·W(t), множители считаются на CPU
double X(double x) { return sin(2*PI*x/Lx+3*PI); }
double Y(double y) { return sin(2*PI*y/Ly+2*PI); }
double Z(double z) { return sin(PI*z/Lz); }
double W(double t) { return cos(at*t+PI); }

// Индекс узла блока с учётом теневых слоёв
__host__ __device__ long id(const Block& g,int i,int j,int k)
{
    return ((long)i*(g.ny+2)+j)*(g.nz+2)+k;
}

// Слой 0: одна нить — один узел
__global__ void init_layer(double* u,Block g,const double* sx,const double* sy,const double* sz,double w)
{
    int k = g.k_lo+blockIdx.x*blockDim.x+threadIdx.x;
    int j = 1+blockIdx.y*blockDim.y+threadIdx.y;
    int i = 1+blockIdx.z;
    if (k > g.k_hi || j > g.ny) return;
    u[id(g,i,j,k)] = sx[g.ox+i-1]*sy[g.oy+j-1]*sz[g.oz+k-1]*w;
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

// Погрешность: нить (j, k) обходит узлы по i и записывает максимум в part
// (соседние нити читают соседние по k элементы — доступ к памяти объединяется)
__global__ void error_kernel(const double* u,Block g,const double* sx,const double* sy,const double* sz,
                             double w,double* part)
{
    int nk = g.k_hi-g.k_lo+1;
    int k = g.k_lo+blockIdx.x*blockDim.x+threadIdx.x;
    int j = 1+blockIdx.y*blockDim.y+threadIdx.y;
    if (k > g.k_hi || j > g.ny) return;
    double e = 0;
    for (int i = 1; i <= g.nx; i++) {
        double exact = sx[g.ox+i-1]*sy[g.oy+j-1]*sz[g.oz+k-1]*w;
        e = fmax(e,fabs(u[id(g,i,j,k)]-exact));
    }
    part[(long)(j-1)*nk+(k-g.k_lo)] = e;
}

// Шаг редукции максимума в глобальной памяти: a[m] = max(a[m], a[m+h]), m < n-h
// (разделяемая память не используется)
__global__ void reduce_max(double* a,long n,long h)
{
    long m = (long)blockIdx.x*blockDim.x+threadIdx.x;
    if (m < n-h) a[m] = fmax(a[m],a[m+h]);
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
// При measure = true потоки синхронизируются между этапами и замеряется время каждого этапа.
void exchange(double* u,bool measure)
{
    double t0 = 0;
    if (measure) t0 = MPI_Wtime();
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
        if (lo[d] != MPI_PROC_NULL)
            face<<<blocks,256,0,s_comm>>>(u,d_sbuf+foff[2*d],b,d,1,true);
        if (hi[d] != MPI_PROC_NULL)
            face<<<blocks,256,0,s_comm>>>(u,d_sbuf+foff[2*d+1],b,d,n[d],true);
    }
    if (measure) {
        check(cudaStreamSynchronize(s_comm),"pack");
        double t = MPI_Wtime();
        t_pack += t-t0;
        t0 = t;
    }
    // Копирование упакованных граней GPU -> CPU
    for (int f = 0; f < 6; f++) {
        int d = f/2;
        if (lo[d] == rank && hi[d] == rank) continue;
        int nb = (f%2 == 0) ? lo[d] : hi[d];
        if (nb == MPI_PROC_NULL) continue;
        cudaMemcpyAsync(h_sbuf+foff[f],d_sbuf+foff[f],fsize[d]*sizeof(double),cudaMemcpyDeviceToHost,s_comm);
    }
    check(cudaStreamSynchronize(s_comm),"copy to host");
    if (measure) {
        double t = MPI_Wtime();
        t_d2h += t-t0;
        t0 = t;
    }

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
    if (measure) {
        double t = MPI_Wtime();
        t_mpi += t-t0;
        t0 = t;
    }

    // Копирование полученных граней CPU -> GPU
    for (int f = 0; f < 6; f++)
        if (recv[f])
            cudaMemcpyAsync(d_rbuf+foff[f],h_rbuf+foff[f],fsize[f/2]*sizeof(double),cudaMemcpyHostToDevice,s_comm);
    if (measure) {
        check(cudaStreamSynchronize(s_comm),"copy to device");
        double t = MPI_Wtime();
        t_h2d += t-t0;
        t0 = t;
    }
    // Распаковка в теневые слои
    for (int f = 0; f < 6; f++) {
        if (!recv[f]) continue;
        int d = f/2;
        int layer = (f%2 == 0) ? 0 : n[d]+1;
        int blocks = (fsize[d]+255)/256;
        face<<<blocks,256,0,s_comm>>>(u,d_rbuf+foff[f],b,d,layer,false);
    }
    check(cudaGetLastError(),"exchange");
    if (measure) {
        check(cudaStreamSynchronize(s_comm),"unpack");
        t_unpack += MPI_Wtime()-t0;
    }
}

// Максимальная погрешность по всем процессам
double max_error(const double* u,double t)
{
    double start = MPI_Wtime();
    int nk = b.k_hi-b.k_lo+1;
    dim3 threads(32,8);
    dim3 grid((nk+31)/32,(b.ny+7)/8);
    error_kernel<<<grid,threads>>>(u,b,d_sx,d_sy,d_sz,W(t),d_part);
    check(cudaGetLastError(),"error_kernel");
    // Сведение максимума к d_part[0]
    long n = (long)b.ny*nk;
    while (n > 1) {
        long h = (n+1)/2;
        reduce_max<<<(int)((n-h+255)/256),256>>>(d_part,n,h);
        n = h;
    }
    check(cudaGetLastError(),"reduce_max");
    double err;
    check(cudaMemcpy(&err,d_part,sizeof(double),cudaMemcpyDeviceToHost),"copy error");
    double global_err;
    MPI_Allreduce(&err,&global_err,1,MPI_DOUBLE,MPI_MAX,cart);
    time_err += MPI_Wtime()-start;
    return global_err;
}

int main(int argc,char** argv)
{
    MPI_Init(&argc,&argv);
    double t_start = MPI_Wtime();
    int size;
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);

    if (argc < 5 || argc > 8) {
        if (rank == 0) printf("usage: %s Lx Ly Lz N [reorder [K [overlap]]]\n",argv[0]);
        MPI_Finalize();
        return 1;
    }
    Lx = atof(argv[1]);
    Ly = atof(argv[2]);
    Lz = atof(argv[3]);
    N = atoi(argv[4]);
    int reorder = (argc >= 6) ? atoi(argv[5]) : 0;
    if (argc >= 7) K = atoi(argv[6]);
    int overlap = (argc >= 8) ? atoi(argv[7]) : 1;

    b.hx = Lx/N;
    b.hy = Ly/N;
    b.hz = Lz/N;
    tau = T/K;
    at = PI*sqrt(4/(Lx*Lx)+4/(Ly*Ly)+1/(Lz*Lz));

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
    // Создание контекста CUDA (замеряется отдельно, входит во время инициализации)
    double t_ctx0 = MPI_Wtime();
    check(cudaFree(0),"context");
    double time_ctx = MPI_Wtime()-t_ctx0;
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
    check(cudaMalloc(&d_part,(size_t)b.ny*(b.k_hi-b.k_lo+1)*sizeof(double)),"cudaMalloc");

    // Множители аналитического решения в узлах сетки (глобальные номера)
    double* sx = new double[N+1];
    double* sy = new double[N+1];
    double* sz = new double[N+1];
    for (int i = 0; i <= N; i++) {
        sx[i] = X(i*b.hx);
        sy[i] = Y(i*b.hy);
        sz[i] = Z(i*b.hz);
    }
    check(cudaMalloc(&d_sx,(N+1)*sizeof(double)),"cudaMalloc");
    check(cudaMalloc(&d_sy,(N+1)*sizeof(double)),"cudaMalloc");
    check(cudaMalloc(&d_sz,(N+1)*sizeof(double)),"cudaMalloc");
    check(cudaMemcpy(d_sx,sx,(N+1)*sizeof(double),cudaMemcpyHostToDevice),"copy factors");
    check(cudaMemcpy(d_sy,sy,(N+1)*sizeof(double),cudaMemcpyHostToDevice),"copy factors");
    check(cudaMemcpy(d_sz,sz,(N+1)*sizeof(double),cudaMemcpyHostToDevice),"copy factors");
    delete[] sx;
    delete[] sy;
    delete[] sz;
    // Поток обменов получает высший приоритет: блоки ядер упаковки, распаковки и оболочки
    // запускаются раньше ещё не запущенных блоков ядра внутренней части (compute capability 3.5)
    int prio_low, prio_high;
    check(cudaDeviceGetStreamPriorityRange(&prio_low,&prio_high),"cudaDeviceGetStreamPriorityRange");
    check(cudaStreamCreateWithPriority(&s_comm,cudaStreamDefault,prio_high),"cudaStreamCreateWithPriority");
    check(cudaStreamCreateWithPriority(&s_comp,cudaStreamDefault,prio_low),"cudaStreamCreateWithPriority");

    // Слой 0
    dim3 threads(32,8);
    dim3 grid((b.k_hi-b.k_lo+1+31)/32,(b.ny+7)/8,b.nx);
    init_layer<<<grid,threads>>>(u0,b,d_sx,d_sy,d_sz,W(0));
    check(cudaDeviceSynchronize(),"init_layer");
    exchange(u0,false);
    check(cudaDeviceSynchronize(),"exchange");
    double err = max_error(u0,0);

    // Слой 1
    layer_shell(u0,u0,u1,true,s_comm);
    layer_inner(u0,u0,u1,true,s_comm);
    exchange(u1,false);
    check(cudaDeviceSynchronize(),"layer 1");
    err = std::max(err,max_error(u1,tau));
    double time_init = MPI_Wtime()-t_start-time_err;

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
            exchange(u2,false);
            check(cudaDeviceSynchronize(),"step");
        }
        else {
            layer_shell(u0,u1,u2,false,s_comm);
            layer_inner(u0,u1,u2,false,s_comm);
            check(cudaStreamSynchronize(s_comm),"layer");
            time_comp += MPI_Wtime()-t0;
            double t1 = MPI_Wtime();
            exchange(u2,true);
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

    // Завершение
    cudaDeviceProp prop;
    int dev;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop,dev);
    double t_fin = MPI_Wtime();
    cudaStreamDestroy(s_comm);
    cudaStreamDestroy(s_comp);
    cudaFree(u0);
    cudaFree(u1);
    cudaFree(u2);
    cudaFree(d_sbuf);
    cudaFree(d_rbuf);
    cudaFree(d_part);
    cudaFree(d_sx);
    cudaFree(d_sy);
    cudaFree(d_sz);
    cudaFreeHost(h_sbuf);
    cudaFreeHost(h_rbuf);
    double time_fin = MPI_Wtime()-t_fin;
    double time_total = MPI_Wtime()-t_start;

    // Максимум по процессам
    double t_loc[14] = {time,time_comp,time_exch,t_pack,t_d2h,t_mpi,t_h2d,t_unpack,
                        time_init,time_ctx,time_err,time_fin,time_total,0};
    double t_max[14];
    MPI_Reduce(t_loc,t_max,14,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);

    if (rank == 0) {
        printf("# GPU: %s\n",prop.name);
        printf("Lx=%.2f Ly=%.2f Lz=%.2f N=%d K=%d procs=%d nodes=%d grid=%dx%dx%d reorder=%d overlap=%d "
               "time=%.6f comp=%.6f exch=%.6f pack=%.6f d2h=%.6f mpi=%.6f h2d=%.6f unpack=%.6f "
               "init=%.6f ctx=%.6f errt=%.6f fin=%.6f total=%.6f err=%.2e\n",
               Lx,Ly,Lz,N,K,size,nodes,dims[0],dims[1],dims[2],reorder,overlap,
               t_max[0],t_max[1],t_max[2],t_max[3],t_max[4],t_max[5],t_max[6],t_max[7],
               t_max[8],t_max[9],t_max[10],t_max[11],t_max[12],err);
    }

    MPI_Comm_free(&node);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}
