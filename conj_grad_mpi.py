import argparse
from math import exp
from typing import BinaryIO
import numpy as np
from collections import namedtuple
from mpi4py import MPI
from math import sqrt

parser = argparse.ArgumentParser(description="Conjugate Gradient Solver")
parser.add_argument("--input", help="Input file", required=True)
parser.add_argument("--output", help="Output file", required=True)
parser.add_argument("--n-iterations", help="Number of iterations", required=True, type=int)


Task = namedtuple('Task', ['A', 'b'])

EPSILON = 1e-7

Type = np.float32

def read_task(f: BinaryIO):
    n = int.from_bytes(f.read(4), byteorder="little")
    A = np.frombuffer(f.read(n * n * 4), dtype='<f4').reshape((n, n))
    n2 = int.from_bytes(f.read(4), byteorder="little")
    assert n2 == n
    b = np.frombuffer(f.read(n * 4), dtype='<f4')
    return Task(A, b)

def write_answer(f: BinaryIO, arr):
    n: int = arr.shape[0]
    arr = arr.ravel().astype('<f4')
    f.write(n.to_bytes(4, byteorder = 'little'))
    f.write(arr.tobytes())

def dot(x, y):
    return np.dot(x, y)

def matvec(A, x, result):
    n_rows, n_cols = A.shape
    assert x.shape == (n_cols,)
    assert result.shape == (n_rows,)
    for i in range(n_rows):
        result[i] = dot(A[i], x)

def conjugate_gradient(n, A, b, x, tolerance, max_iterations):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
    start_time = MPI.Wtime()
    
    # Allocate workspace vectors
    p = np.empty(n, dtype=Type)
    Ap = np.empty(n, dtype=Type)
    
    if rank == 0:
        r = np.empty(n, dtype=Type)
        
        # r0 = b - A*x0
        matvec(A, x, Ap)  # Ap <- A*x0
        
        r[:] = b - Ap # r0 = b - A*x0
        p[:] = r # p0 = r0
                
        # Compute initial residual norm and b norm
        r_norm_sq = np.dot(r, r)
        b_norm_sq = np.dot(b, b)

        # Check initial convergence
        if r_norm_sq <= tolerance * tolerance * b_norm_sq:
            return 0
    
    # Calculate row distribution
    chunk_size = n // size
    leftover = n % size
    
    # Determine local rows for this rank
    local_rows = chunk_size + (1 if rank < leftover else 0)
    row_start = rank * chunk_size + min(leftover, rank)

    # Local portion of matrix A
    local_A = A[row_start:row_start + local_rows, :]
    
    # Prepare for gatherv operation
    if rank == 0:
        recvcounts = np.zeros(size, dtype=int)
        displs = np.zeros(size, dtype=int)
        
        idxs = np.arange(size)
        recvcounts = chunk_size + (idxs < leftover)
        displs = idxs * chunk_size + np.minimum(leftover, idxs)
    else:
        recvcounts = None
        displs = None
    
    local_Ap = np.empty(local_rows, dtype=Type)
    
    k = 0
    flag = False
    for k in range(max_iterations):
        # Broadcast p to all processes
        p = comm.bcast(p, root=0)
        
        # Compute local portion of Ap
        matvec(local_A, p, local_Ap)
        
        # Gather all portions of Ap to root
        comm.Gatherv(local_Ap, [Ap, recvcounts, displs, MPI.FLOAT], root=0)
        if rank == 0:
            # alpha_k = (r_k^T r_k) / (p_k^T A p_k)
            pAp = np.dot(p, Ap)  # p_k^T A p_k
            
            alpha = r_norm_sq / pAp
            
            # x_{k+1} = x_k + alpha_k * p_k
            x += alpha * p
            
            # r_{k+1} = r_k - alpha * A p_k
            r -= alpha * Ap
            
            r_new_norm_sq = np.dot(r, r)
            
            # Check convergence
            if r_new_norm_sq <= tolerance * tolerance * b_norm_sq:
                r_norm_sq = r_new_norm_sq
                flag = True

            
            # beta_k = (r_{k+1}^T r_{k+1}) / (r_k^T r_k)
            beta = r_new_norm_sq / r_norm_sq
            
            # p_{k+1} = r_{k+1} + beta * p_k
            p[:] = r + beta * p
            
            r_norm_sq = r_new_norm_sq
        if comm.bcast(flag, root=0):
            break
    
    n_iterations = k + 1
    
    if rank == 0:
        elapsed_time = MPI.Wtime() - start_time
        residual_norm = sqrt(r_norm_sq / b_norm_sq)
        print(f"pym\t{size}\t{n}\t{n_iterations}\t{residual_norm:.6f}\t{elapsed_time:.6f}", flush=True)
    
    return n_iterations

if __name__ == "__main__":
    args = parser.parse_args()
    
    with open(args.input, mode="rb") as f:
        task = read_task(f)
    
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    n = task.b.shape[0]
    x = np.zeros(n, dtype=Type) if rank == 0 else None
    conjugate_gradient(n, task.A, task.b, x, EPSILON, args.n_iterations)
    
    # Write solution
    if rank == 0:
        with open(args.output, mode="wb") as f:
            write_answer(f, x)