#include <cstdio>
#include <sched.h>
#include <omp.h>

int main()
{
    #pragma omp parallel
    {
        int cpu = sched_getcpu();
        #pragma omp critical
        printf("# thread %d cpu %d core %d socket %d\n",omp_get_thread_num(),cpu,cpu/8,cpu/80);
    }
    return 0;
}
