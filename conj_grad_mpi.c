#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <getopt.h>
#include <stdbool.h>
#include <assert.h>
#include <math.h> // sqrt
#include <mpi.h>

#define EPSILON 1e-7

typedef float Type;

typedef struct task
{
    int dim;
    Type *A;
    Type *b;
} task;

typedef struct thread_data_t {
    int n_rows;
    int n_cols;
    const Type* A;
    Type* x;
    Type* result;
} thread_data_t;

task read_task(FILE *fp)
{
    task t = {0};
    assert(fread(&t.dim, sizeof(t.dim), 1, fp) == 1);
    t.A = malloc(t.dim * t.dim * sizeof(Type));
    t.b = malloc(t.dim * sizeof(Type));
    {
        int n = 0;
        while (n < t.dim * t.dim) {
            n += fread(t.A + n, sizeof(Type), t.dim * t.dim - n, fp);
        }
        assert(n == t.dim * t.dim);
    }
    {
        int dim;
        int n = fread(&dim, sizeof(int), 1, fp);
        assert(n == 1);
        assert(dim == t.dim);
    }
    {
        int n = fread(t.b, sizeof(Type), t.dim, fp);
        assert(n == t.dim);
    }
    return t;
}

void write_answer(FILE* fp, int dim, Type x[dim]) {
    {
        int n = fwrite(&dim, sizeof(int), 1, fp);
        assert(n == 1);
    }
    {
        int n = fwrite(x, sizeof(Type), dim, fp);
        assert(n == dim);
    }
}

typedef struct args_t
{
    char *input;
    char *output;
    int n_iterations;
} args_t;

void print_usage(FILE *fp, const char *program_name)
{
    fprintf(fp, "Usage: %s -i <input> -o <output>\n", program_name);
    fprintf(fp, "Required options:\n");
    fprintf(fp, "  -i, --input <file>    Input file\n");
    fprintf(fp, "  -o, --output <file>   Output file\n");
    fprintf(fp, "  -n, --n-iterations <num>   Number of iterations\n");
}

args_t parse_args(int argc, char * const argv[argc])
{
    args_t args = {0};
    struct option long_options[] = {
        {"help", no_argument, NULL, 'h'},
        {"output", required_argument, NULL, 0},
        {"input", required_argument, NULL, 'i'},
        {"n-iterations", required_argument, NULL, 'n'},
        {0, 0, 0, 0} // Sentinel to mark the end of the array
    };
    int opt;
    int option_index = 0;
    while ((opt = getopt_long(argc, argv, "i:o:", long_options, &option_index)) != -1)
    {
        switch (opt)
        {
        case 'i':
            args.input = optarg;
            break;
        case 'o':
            args.output = optarg;
            break;
        case 'n':
            args.n_iterations = atoi(optarg);
            if (args.n_iterations <= 0)
            {
                fprintf(stderr, "Error: Number of iterations must be a positive integer\n");
                print_usage(stderr, argv[0]);
                exit(EXIT_FAILURE);
            }
            break;
        case 'h':
            print_usage(stdout, argv[0]);
            exit(EXIT_SUCCESS);
        case '?':
            // getopt_long already printed an error message
            print_usage(stderr, argv[0]);
            exit(EXIT_FAILURE);

        default:
            fprintf(stderr, "Unexpected argument %c(%d)\n", opt, opt);
            print_usage(stderr, argv[0]);
            exit(EXIT_FAILURE);
        }
    }

    if (!args.input || !args.output)
    {
        fprintf(stderr, "Error: Both input and output files are required\n");
        print_usage(stderr, argv[0]);
        exit(EXIT_FAILURE);
    }
    if (args.n_iterations <= 0) {
        fprintf(stderr, "Error: Positive no of iterations required\n");
        print_usage(stderr, argv[0]);
        exit(EXIT_FAILURE);
    }
    return args;
}

Type dot(int dim, const Type x[dim], const Type y[dim])
{
    Type result = 0;
    for (int i = 0; i < dim; i++) {
        result += x[i] * y[i];
    }
    return result;
}

void matvec_rowmajor(int n_rows, int n_cols, const Type A[n_rows * n_cols],
                     const Type x[n_cols], Type result[n_rows])
{
    for (int i = 0; i < n_rows; i++)
    {
        result[i] = dot(n_cols, A + i * n_cols, x);
    }
}

int min(int a, int b) {
    return a < b ? a : b;
}

// Conjugate Gradient Method
// Returns the number of iterations performed, solution stored in x
int conjugate_gradient(int n, const Type A[n * n], const Type b[n],
                       Type x[n], Type tolerance, int max_iterations)
{
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    double start_time = MPI_Wtime();


    // Allocate workspace vectors
    Type *p = (Type *)malloc(n * sizeof(Type));
    Type *Ap = (Type *)malloc(n * sizeof(Type));
    Type *r = NULL;
    Type r_norm_sq;
    Type b_norm_sq;
    if (rank == 0) {
        r = (Type *)malloc(n * sizeof(Type));

        if (!r || !p || !Ap)
        {
            // Cleanup on allocation failure
            free(r);
            free(p);
            free(Ap);
            exit(EXIT_FAILURE);
        }

        // r0 = b - A*x0
        matvec_rowmajor(n, n, A, x, Ap); // Ap <- A*x0
        for (int i = 0; i < n; i++)
        {
            r[i] = b[i] - Ap[i]; // r0 = b - A*x0
            p[i] = r[i];         // p0 = r0
        }

        // Compute initial residual norm and b norm
        r_norm_sq = dot(n, r, r);
        b_norm_sq = dot(n, b, b);

        // Check initial convergence
        if (r_norm_sq / b_norm_sq <= tolerance * tolerance)
        {
            free(r);
            free(p);
            free(Ap);
            return 0;
        }
    }
    
    // i <- rank
    // rowi = sum_{ k=0 }^{ i } { chunk_size + (k < leftover) }
    //      = chunk_size * i + sum_{ k=0 }^{ i } { k < leftover }
    //                         - - - _ _ _
    int chunk_size = n / size;
    int leftover = n % size;
    int rowi = rank * chunk_size + min(leftover, rank);
    thread_data_t data = {
        .n_cols = n,
        .n_rows = chunk_size + (rank < leftover),
        .x = p,
        .A = A + rowi * n,
        .result = Ap + rowi,
    };
    int* recvcounts = NULL;
    int* displs = NULL;
    if (rank == 0) {
        recvcounts = (int*)malloc(size * sizeof(int));
        displs = (int*)malloc(size * sizeof(int));
        for (int i = 0; i < size; i++)
        {
            recvcounts[i] = chunk_size + (i < leftover);
            displs[i] = i * chunk_size + min(leftover, i);
            // printf("%d\t%d\n", recvcounts[i], displs[i]);
        }
        
    }
    
    int k;
    bool flag = false;
    for (k = 0; k < max_iterations; k++)
    {
        // Ap = A*p_k
        // matvec_rowmajor(n, n, A, p, Ap); // Ap <- A p
        
        // load p to rank-th thread from 0
        {
            MPI_Bcast(p, n, MPI_FLOAT, 0, MPI_COMM_WORLD);
        }

        matvec_rowmajor(data.n_rows, data.n_cols, data.A, data.x, data.result);
        
        // send Ap part from each rank-th thread to 0
        {
            MPI_Gatherv(data.result, data.n_rows, MPI_FLOAT,
                Ap, recvcounts, displs, MPI_FLOAT, 0, MPI_COMM_WORLD
            );
        }

        if (rank == 0) {

            // alpha_k = (r_k^T r_k) / (p_k^T A p_k)
            const Type pAp = dot(n, p, Ap); // p_k^T A p_k
            const Type alpha = r_norm_sq / pAp;

            // x_{k+1} = x_k + alpha_k * p_k
            for (int i = 0; i < n; i++)
            {
                x[i] += alpha * p[i];
            }

            // r_{k+1} = r_k - alpha * A p_k
            for (int i = 0; i < n; i++)
            {
                r[i] -= alpha * Ap[i];
            }

            Type r_new_norm_sq = dot(n, r, r);
            // Check convergence
            if (r_new_norm_sq <= tolerance * tolerance * b_norm_sq)
            {
                r_norm_sq = r_new_norm_sq;
                flag = true;
            }

            // beta_k = (r_{k+1}^T r_{k+1}) / (r_k^T r_k)
            const Type beta = r_new_norm_sq / r_norm_sq;

            // p_{k+1} = r_{k+1} + beta * p_k
            for (int i = 0; i < n; i++)
            {
                p[i] = r[i] + beta * p[i];
            }

            r_norm_sq = r_new_norm_sq;
        }
        MPI_Bcast(&flag, 1, MPI_CXX_BOOL, 0, MPI_COMM_WORLD);
        if (flag) {
            break;
        }
    }
    // Free allocated memory
    if (rank == 0) {
        free(recvcounts);
        free(displs);
        free(r);
    }
    free(p);
    free(Ap);
    int n_iterations = k == max_iterations ? k : k + 1;
    if (rank == 0) {
        double elapsed_time = MPI_Wtime() - start_time;
        printf("%s\t%d\t%d\t%d\t%.6f\t%.6f\n", "mpi", size, n, n_iterations, sqrt(r_norm_sq / b_norm_sq), elapsed_time);
    }
    return n_iterations;
}

int main(int argc, char* argv[argc])
{
    MPI_Init(&argc, &argv);
    
    args_t args = parse_args(argc, argv);

    task t;
    {
        FILE *fp = fopen(args.input, "rb");
        if (fp == NULL)
        {
            perror("Error opening file");
            exit(EXIT_FAILURE);
        }
        t = read_task(fp);
        fclose(fp);
    }

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    Type* x = NULL;
    if (rank == 0) {
        x = malloc(t.dim * sizeof(Type));
        for (int i = 0; i < t.dim; i++)
        {
            x[i] = 0.;
        }
    }

    conjugate_gradient(t.dim, t.A, t.b, x, EPSILON, args.n_iterations);
    
    if (rank == 0) {
        FILE *fp = fopen(args.output, "wb");
        if (fp == NULL)
        {
            perror("Error opening file for write");
            exit(EXIT_FAILURE);
        }
        write_answer(fp, t.dim, x);
        fclose(fp);
    }

    if (rank == 0) {
        free(x);
    }
    free(t.A);
    free(t.b);
    MPI_Finalize();
}
