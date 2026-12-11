#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <mpi.h>
#ifdef PER_RANK
#include <sched.h>
#endif

const double PI = 3.14159265358979323846;
const double T = 0.02;

int N;
int K = 20;
double Lx, Ly, Lz;
double hx, hy, hz;
double tau;
double at;

MPI_Comm cart;
int nx, ny, nz;
int ox, oy, oz;
int k_lo, k_hi;
double *sbuf, *rbuf;

double *sx, *sy, *sz;
double time_err = 0;

// Аналитическое решение (вариант 7): u = X(x)·Y(y)·Z(z)·W(t)
double X(double x) { return sin(2*PI*x/Lx+3*PI); }
double Y(double y) { return sin(2*PI*y/Ly+2*PI); }
double Z(double z) { return sin(PI*z/Lz); }
double W(double t) { return cos(at*t+PI); }

// Индекс узла блока с учётом теневых слоёв
long id(int i,int j,int k)
{
    return ((long)i*(ny+2)+j)*(nz+2)+k;
}

// Вычисление нового временного слоя в блоке процесса
void new_layer(const double* up,const double* uc,double* un,bool first)
{
    const double cx = 1/(hx*hx), cy = 1/(hy*hy), cz = 1/(hz*hz);
    const double t2 = tau*tau;
    const long sx = (long)(ny+2)*(nz+2);
    const long sy = nz+2;
    for (int i = 1; i <= nx; i++)
        for (int j = 1; j <= ny; j++) {
            long c0 = id(i,j,0);
            for (int k = k_lo; k <= k_hi; k++) {
                long c = c0+k;
                double lap = (uc[c-sx]-2*uc[c]+uc[c+sx])*cx
                            +(uc[c-sy]-2*uc[c]+uc[c+sy])*cy
                            +(uc[c-1]-2*uc[c]+uc[c+1])*cz;
                if (first) un[c] = uc[c]+0.5*t2*lap;
                else un[c] = 2*uc[c]-up[c]+t2*lap;
            }
        }
}

// Разбиение n узлов между p процессами
void split(int n,int p,int c,int& count,int& start)
{
    count = n/p+(c < n%p ? 1 : 0);
    start = c*(n/p)+std::min(c,n%p);
}

// Копирование грани блока в буфер или из буфера
void face(double* u,double* buf,int dim,int layer,bool pack)
{
    int i0 = 1, i1 = nx, j0 = 1, j1 = ny, k0 = 1, k1 = nz;
    if (dim == 0) i0 = i1 = layer;
    if (dim == 1) j0 = j1 = layer;
    if (dim == 2) k0 = k1 = layer;
    int m = 0;
    for (int i = i0; i <= i1; i++)
        for (int j = j0; j <= j1; j++)
            for (int k = k0; k <= k1; k++) {
                if (pack) buf[m] = u[id(i,j,k)];
                else u[id(i,j,k)] = buf[m];
                m++;
            }
}

// Обмен гранями с соседними процессами
void exchange(double* u)
{
    int n[3] = {nx,ny,nz};
    int size[3] = {ny*nz,nx*nz,nx*ny};
    for (int d = 0; d < 3; d++) {
        int lo, hi;
        MPI_Cart_shift(cart,d,1,&lo,&hi);

        face(u,sbuf,d,n[d],true);
        MPI_Sendrecv(sbuf,size[d],MPI_DOUBLE,hi,0,rbuf,size[d],MPI_DOUBLE,lo,0,cart,MPI_STATUS_IGNORE);
        if (lo != MPI_PROC_NULL) face(u,rbuf,d,0,false);

        face(u,sbuf,d,1,true);
        MPI_Sendrecv(sbuf,size[d],MPI_DOUBLE,lo,1,rbuf,size[d],MPI_DOUBLE,hi,1,cart,MPI_STATUS_IGNORE);
        if (hi != MPI_PROC_NULL) face(u,rbuf,d,n[d]+1,false);
    }
}

// Максимальная погрешность по всем процессам
double max_error(const double* u,double t)
{
    double start = MPI_Wtime();
    double w = W(t);
    double err = 0;
    for (int i = 1; i <= nx; i++)
        for (int j = 1; j <= ny; j++)
            for (int k = k_lo; k <= k_hi; k++) {
                double exact = sx[ox+i-1]*sy[oy+j-1]*sz[oz+k-1]*w;
                err = std::max(err,fabs(u[id(i,j,k)]-exact));
            }
    double global_err;
    MPI_Allreduce(&err,&global_err,1,MPI_DOUBLE,MPI_MAX,cart);
    time_err += MPI_Wtime()-start;
    return global_err;
}

int main(int argc,char** argv)
{
    MPI_Init(&argc,&argv);
    double t_start = MPI_Wtime();
    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);

    if (argc < 5 || argc > 7) {
        if (rank == 0) printf("usage: %s Lx Ly Lz N [reorder [K]]\n",argv[0]);
        MPI_Finalize();
        return 1;
    }
    Lx = atof(argv[1]);
    Ly = atof(argv[2]);
    Lz = atof(argv[3]);
    N = atoi(argv[4]);
    int reorder = (argc >= 6) ? atoi(argv[5]) : 0;
    if (argc == 7) K = atoi(argv[6]);

    hx = Lx/N;
    hy = Ly/N;
    hz = Lz/N;
    tau = T/K;
    at = PI*sqrt(4/(Lx*Lx)+4/(Ly*Ly)+1/(Lz*Lz));

    // Проверка условия устойчивости
    if (tau > 1/sqrt(1/(hx*hx)+1/(hy*hy)+1/(hz*hz))) {
        if (rank == 0) printf("tau is too large, the scheme is unstable\n");
        MPI_Finalize();
        return 1;
    }

    // Множители аналитического решения в узлах сетки (глобальные номера)
    sx = new double[N+1];
    sy = new double[N+1];
    sz = new double[N+1];
    for (int i = 0; i <= N; i++) {
        sx[i] = X(i*hx);
        sy[i] = Y(i*hy);
        sz[i] = Z(i*hz);
    }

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
    split(N,dims[0],coords[0],nx,ox);
    split(N,dims[1],coords[1],ny,oy);
    split(N+1,dims[2],coords[2],nz,oz);

    k_lo = (oz == 0) ? 2 : 1;
    k_hi = (oz+nz-1 == N) ? nz-1 : nz;

    long size_local = (long)(nx+2)*(ny+2)*(nz+2);
    double* u0 = new double[size_local]();
    double* u1 = new double[size_local]();
    double* u2 = new double[size_local]();
    int face_max = std::max(ny*nz,std::max(nx*nz,nx*ny));
    sbuf = new double[face_max];
    rbuf = new double[face_max];

    // Слой 0
    double w0 = W(0);
    for (int i = 1; i <= nx; i++)
        for (int j = 1; j <= ny; j++)
            for (int k = k_lo; k <= k_hi; k++)
                u0[id(i,j,k)] = sx[ox+i-1]*sy[oy+j-1]*sz[oz+k-1]*w0;
    exchange(u0);
    double err = max_error(u0,0);

    // Слой 1
    new_layer(u0,u0,u1,true);
    exchange(u1);
    err = std::max(err,max_error(u1,tau));
    double time_init = MPI_Wtime()-t_start-time_err;

    // Слои 2..K, замеряются вычисления и обмены
    double time = 0, time_comp = 0, time_exch = 0;
    for (int n = 1; n < K; n++) {
        // Все процессы начинают шаг одновременно
        MPI_Barrier(cart);
        double start = MPI_Wtime();
        new_layer(u0,u1,u2,false);
        double mid = MPI_Wtime();
        exchange(u2);
        double end = MPI_Wtime();
        time += end-start;
        time_comp += mid-start;
        time_exch += end-mid;

        err = std::max(err,max_error(u2,(n+1)*tau));

        double* tmp = u0;
        u0 = u1;
        u1 = u2;
        u2 = tmp;
    }

    // Завершение
    double t_fin = MPI_Wtime();
    delete[] u0;
    delete[] u1;
    delete[] u2;
    delete[] sbuf;
    delete[] rbuf;
    delete[] sx;
    delete[] sy;
    delete[] sz;
    double time_fin = MPI_Wtime()-t_fin;
    double time_total = MPI_Wtime()-t_start;

    // Максимум по процессам
    double t_loc[7] = {time,time_comp,time_exch,time_init,time_err,time_fin,time_total}, t_max[7];
    MPI_Reduce(t_loc,t_max,7,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);

#ifdef PER_RANK
    // Диагностика: время вычислений и обменов каждого процесса, его координаты и ядро
    double mine[6] = {(double)coords[0],(double)coords[1],(double)coords[2],
                      (double)sched_getcpu(),time_comp,time_exch};
    double* all = new double[6*size];
    MPI_Gather(mine,6,MPI_DOUBLE,all,6,MPI_DOUBLE,0,cart);
    if (rank == 0)
        for (int r = 0; r < size; r++)
            printf("# rank %d coords %.0f %.0f %.0f cpu %.0f core %.0f comp %.3f exch %.3f\n",r,
                   all[6*r],all[6*r+1],all[6*r+2],all[6*r+3],all[6*r+3]/8,all[6*r+4],all[6*r+5]);
    delete[] all;
#endif

    if (rank == 0)
        printf("Lx=%.2f Ly=%.2f Lz=%.2f N=%d K=%d procs=%d grid=%dx%dx%d reorder=%d "
               "time=%.6f comp=%.6f exch=%.6f init=%.6f errt=%.6f fin=%.6f total=%.6f err=%.2e\n",
               Lx,Ly,Lz,N,K,size,dims[0],dims[1],dims[2],reorder,
               t_max[0],t_max[1],t_max[2],t_max[3],t_max[4],t_max[5],t_max[6],err);

    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}
