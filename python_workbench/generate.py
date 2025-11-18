import argparse
from typing import BinaryIO
import numpy as np

parser = argparse.ArgumentParser(description="Generate matrix and vector of free variables")
parser.add_argument("--output-ab", help="output file path for matrix A and b", default="ab.dat")
parser.add_argument("--output-x", help="output file path for x", default="x.dat")
parser.add_argument("--dimension", type=int, help="number of variables")

def write(f: BinaryIO, arr):
    n: int = arr.shape[0]
    arr = arr.ravel().astype('<f4')
    f.write(n.to_bytes(4, byteorder = 'little'))
    f.write(arr.tobytes())

if __name__ == "__main__":
    args = parser.parse_args()
    
    random = np.random.RandomState(seed=2)
    
    dim = args.dimension
    L = np.tril(random.normal(0, 1, size=(dim, dim)))
    L[np.diag_indices(L.shape[0])] = np.abs(L.diagonal()) + np.sqrt(dim)
    x = random.uniform(-5, 5, size=dim)
    A = L @ L.T
    
    # print("cond num:", np.linalg.cond(A))
    # print("min eigenval:", min(np.linalg.eigvals(A)))
    
    b = A @ x
    
    # solves LE
    # assert np.allclose(np.linalg.solve(A, b), x, rtol=1e-2)
    # is positive definite
    # assert np.all(np.linalg.eigvals(A) >= 0)
    
    with open(args.output_ab, mode="wb") as f:
        write(f, A)
        write(f, b)
    
    with open(args.output_x, mode="wb") as f:
        write(f, x)