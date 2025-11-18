# Compiler and flags
CC = gcc
CFLAGS = -std=c17 -Wall -Wextra -pedantic

seq: conj_grad_sequential.c
	module load compiler/gcc/11 ; \
	$(CC) $(CFLAGS) -o $@ $< -lm

pth: conj_grad_pthreads.c
	module load compiler/gcc/11 ; \
	$(CC) $(CFLAGS) -o $@ $< -lm -pthread -D_GNU_SOURCE

omp: conj_grad_openmp.c
	module load compiler/gcc/11 ; \
	$(CC) $(CFLAGS) -o $@ $< -lm -fopenmp -D_GNU_SOURCE

mpi: conj_grad_mpi.c
	module load mpi/openmpi/4.1.6/gcc/11 ; \
	mpicc $(CFLAGS) -o $@ $< -lm

N_IT = 2000000000
N_THREADSS = 1 2 #3 4 #5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48# `seq 1 48`
NS = 15 # 1000 2000 #3000 4000 5000 6000 7000 8000 9000 10000 16000 20000
A_TARGETS = seq pth omp
run: seq pth omp
	# time -p
	printf "%s\t%s\t%s\t%s\t%s\t%s\n" "target" "n_threads" "n" "n_iterations" "residual" "elapsed_time"
	for A_TARGET in $(A_TARGETS); do \
		for N in $(NS); do \
			for N_THREADS in $(N_THREADSS); do \
				./$$A_TARGET -i data/ab_$$N.dat -o results/x_$${N}_res.dat \
				--n-threads $$N_THREADS \
				--n-iterations $(N_IT); \
			done; \
		done; \
	done

run-mpi: mpi
	printf "%s\t%s\t%s\t%s\t%s\t%s\n" "target" "n_threads" "n" "n_iterations" "residual" "elapsed_time" ; \
	$(foreach A_TARGET, mpi,\
		$(foreach N, $(NS),\
			$(foreach N_THREADS, $(N_THREADSS),\
				mpirun --mca orte_base_help_aggregate 0 --host login1:$(N_THREADS) $(A_TARGET) -i data/ab_$(N).dat -o results/x_$(N)_res.dat \
				--n-iterations $(N_IT) ; \
			)\
		)\
	)

N=15
N_THREADS=5
N_IT=2000000
run-pym:
# module load compiler/gcc/9
# pip install mpi4py numpy
	mpirun --host login1:$(N_THREADS) --mca orte_base_help_aggregate 0 .venv/bin/python3 conj_grad_mpi.py \
	--input data/ab_$N.dat \
	--output results/x_$(N)_res.dat \
	--n-iterations $(N_IT)

check:
	./python_workbench/check_x.sh $(N)

# Clean target to remove compiled executable
clean:
	rm -f seq pth omp mpi

.PHONY: clean