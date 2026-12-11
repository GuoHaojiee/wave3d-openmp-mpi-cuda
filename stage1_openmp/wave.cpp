#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <omp.h>

const double PI = 3.14159265358979323846;
const int K = 20;
const double T = 0.02;

int N;
double Lx, Ly, Lz;
double hx, hy, hz;
double tau;
double at;

// Аналитическое решение (вариант 7)
double u_analytical(double x,double y,double z,double t)
{
    return sin(2*PI*x/Lx+3*PI)
          *sin(2*PI*y/Ly+2*PI)
          *sin(PI*z/Lz)
          *cos(at*t+PI);
}

// Индекс узла (i, j, k) в одномерном массиве
long id(int i,int j,int k)
{
    return ((long)i*N+j)*(N+1)+k;
}

// Вычисление нового временного слоя
void new_layer(const double* up,const double* uc,double* un,bool first)
{
    const double cx = 1/(hx*hx), cy = 1/(hy*hy), cz = 1/(hz*hz);
    const double t2 = tau*tau;
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            // Периодические соседи по x и y
            int im = (i == 0) ? N-1 : i-1;
            int ip = (i == N-1) ? 0 : i+1;
            int jm = (j == 0) ? N-1 : j-1;
            int jp = (j == N-1) ? 0 : j+1;
            long c0 = id(i,j,0);
            long xm = id(im,j,0)-c0, xp = id(ip,j,0)-c0;
            long ym = id(i,jm,0)-c0, yp = id(i,jp,0)-c0;
            un[c0] = 0;
            un[c0+N] = 0;
            for (int k = 1; k < N; k++) {
                long c = c0+k;
                double lap = (uc[c+xm]-2*uc[c]+uc[c+xp])*cx
                            +(uc[c+ym]-2*uc[c]+uc[c+yp])*cy
                            +(uc[c-1]-2*uc[c]+uc[c+1])*cz;
                if (first) un[c] = uc[c]+0.5*t2*lap;
                else un[c] = 2*uc[c]-up[c]+t2*lap;
            }
        }
}

// Максимальная погрешность на слое
double max_error(const double* u,double t)
{
    double err = 0;
    #pragma omp parallel for collapse(2) reduction(max:err)
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            for (int k = 1; k < N; k++) {
                double exact = u_analytical(i*hx,j*hy,k*hz,t);
                err = std::max(err,fabs(u[id(i,j,k)]-exact));
            }
    return err;
}

int main(int argc,char** argv)
{
    if (argc != 5) {
        printf("usage: %s Lx Ly Lz N\n",argv[0]);
        return 1;
    }
    Lx = atof(argv[1]);
    Ly = atof(argv[2]);
    Lz = atof(argv[3]);
    N = atoi(argv[4]);

    hx = Lx/N;
    hy = Ly/N;
    hz = Lz/N;
    tau = T/K;
    at = PI*sqrt(4/(Lx*Lx)+4/(Ly*Ly)+1/(Lz*Lz));

    // Проверка условия устойчивости
    if (tau > 1/sqrt(1/(hx*hx)+1/(hy*hy)+1/(hz*hz))) {
        printf("tau is too large, the scheme is unstable\n");
        return 1;
    }

    long size = (long)N*N*(N+1);
    double* u0 = new double[size];
    double* u1 = new double[size];
    double* u2 = new double[size];

    // Слой 0
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            u0[id(i,j,0)] = 0;
            u0[id(i,j,N)] = 0;
            for (int k = 1; k < N; k++)
                u0[id(i,j,k)] = u_analytical(i*hx,j*hy,k*hz,0);
        }
    double err = max_error(u0,0);

    // Слой 1
    new_layer(u0,u0,u1,true);
    err = std::max(err,max_error(u1,tau));

    // Слои 2..K, замеряется только вычисление слоёв
    double time = 0;
    for (int n = 1; n < K; n++) {
        double start = omp_get_wtime();
        new_layer(u0,u1,u2,false);
        time += omp_get_wtime()-start;

        err = std::max(err,max_error(u2,(n+1)*tau));

        double* tmp = u0;
        u0 = u1;
        u1 = u2;
        u2 = tmp;
    }

    printf("Lx=%.2f Ly=%.2f Lz=%.2f N=%d threads=%d time=%.6f err=%.2e\n",
           Lx,Ly,Lz,N,omp_get_max_threads(),time,err);

    delete[] u0;
    delete[] u1;
    delete[] u2;
    return 0;
}
