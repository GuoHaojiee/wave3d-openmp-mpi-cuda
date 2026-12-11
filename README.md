# wave3d-openmp-mpi-cuda

Решение трёхмерного волнового уравнения u_tt = Δu (задание 2, вариант 7) явной трёхслойной
схемой с семиточечным оператором Лапласа — курс «Суперкомпьютерное моделирование и технологии»,
ВМК МГУ. Граничные условия: периодические по x и y, u = 0 по z.

## Ветки

- `sequential` — последовательная программа (без OpenMP и MPI);
- `parallel` — параллельные версии: OpenMP, MPI, MPI + OpenMP, MPI + CUDA (история разработки);
- `main` — итоговая версия: обе ветки, результаты расчётов и отчёт.

## Структура

| Каталог | Содержимое |
|---|---|
| `stage0_serial` | последовательная программа `wave_seq.cpp` |
| `stage1_openmp` | OpenMP-программа `wave.cpp` |
| `stage2_mpi` | MPI-программа `wave_mpi.cpp` |
| `stage3_hybrid` | MPI + OpenMP `wave_hybrid.cpp` |
| `stage4_cuda` | MPI + CUDA `wave_cuda.cu` |
| `results` | исходные выводы расчётов на IBM Polus и мини-кластере «Скворец» |
| `report` | отчёт (docx, pdf) |

В каждом каталоге `stageN_*` есть `Makefile`, сценарии постановки в очередь и файл `commands.txt`
с описанием сборки и запуска.

## Сборка и запуск на IBM Polus

```
module load SpectrumMPI
bash submit_all.sh      # сборка всех версий и постановка расчётов в очередь
bash gather.sh          # сбор результатов в all_results.txt
```

Параметры программ: `Lx Ly Lz N [K]` (последовательная, OpenMP), `Lx Ly Lz N [reorder [K]]`
(MPI, MPI + OpenMP), `Lx Ly Lz N [reorder [K [overlap]]]` (MPI + CUDA, запуск через `gpu_run.sh`).
