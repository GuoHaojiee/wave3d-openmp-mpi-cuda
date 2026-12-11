#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <omp.h>

const double PI = 3.14159265358979323846;
const double T = 0.02;

int N;
int K = 20;
double Lx, Ly, Lz;
double hx, hy, hz;
double tau;
double at;
double *sx, *sy, *sz;
double time_err = 0;

// Аналитическое решение (вариант 7): u = X(x)·Y(y)·Z(z)·W(t)
double X(double x) { return sin(2*PI*x/Lx+3*PI); }
double Y(double y) { return sin(2*PI*y/Ly+2*PI); }
double Z(double z) { return sin(PI*z/Lz); }
double W(double t) { return cos(at*t+PI); }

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
    double start = omp_get_wtime();
    double w = W(t);
    double err = 0;
    #pragma omp parallel for collapse(2) reduction(max:err)
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            for (int k = 1; k < N; k++) {
                double exact = sx[i]*sy[j]*sz[k]*w;
                err = std::max(err,fabs(u[id(i,j,k)]-exact));
            }
    time_err += omp_get_wtime()-start;
    return err;
}

int main(int argc,char** argv)
{
    double t_start = omp_get_wtime();
    if (argc != 5 && argc != 6) {
        printf("usage: %s Lx Ly Lz N [K]\n",argv[0]);
        return 1;
    }
    Lx = atof(argv[1]);
    Ly = atof(argv[2]);
    Lz = atof(argv[3]);
    N = atoi(argv[4]);
    if (argc == 6) K = atoi(argv[5]);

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

    // Множители аналитического решения в узлах сетки
    sx = new double[N+1];
    sy = new double[N+1];
    sz = new double[N+1];
    for (int i = 0; i <= N; i++) {
        sx[i] = X(i*hx);
        sy[i] = Y(i*hy);
        sz[i] = Z(i*hz);
    }

    long size = (long)N*N*(N+1);
    double* u0 = new double[size];
    double* u1 = new double[size];
    double* u2 = new double[size];

    // Слой 0
    double w0 = W(0);
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            u0[id(i,j,0)] = 0;
            u0[id(i,j,N)] = 0;
            for (int k = 1; k < N; k++)
                u0[id(i,j,k)] = sx[i]*sy[j]*sz[k]*w0;
        }
    double err = max_error(u0,0);

    // Слой 1
    new_layer(u0,u0,u1,true);
    err = std::max(err,max_error(u1,tau));
    double time_init = omp_get_wtime()-t_start-time_err;

    // Слои 2..K, замеряется вычисление слоёв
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

    // Завершение
    double t_fin = omp_get_wtime();
    delete[] u0;
    delete[] u1;
    delete[] u2;
    delete[] sx;
    delete[] sy;
    delete[] sz;
    double time_fin = omp_get_wtime()-t_fin;
    double time_total = omp_get_wtime()-t_start;

    printf("Lx=%.2f Ly=%.2f Lz=%.2f N=%d K=%d threads=%d time=%.6f init=%.6f errt=%.6f fin=%.6f total=%.6f err=%.2e\n",
           Lx,Ly,Lz,N,K,omp_get_max_threads(),time,time_init,time_err,time_fin,time_total,err);
    return 0;
}
