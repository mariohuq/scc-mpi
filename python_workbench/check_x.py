import argparse
from math import exp
from typing import BinaryIO
import numpy as np

parser = argparse.ArgumentParser(description="Check answer")
parser.add_argument("--expected-x", help="input file path for expected x", required=True)
parser.add_argument("--real-x", help="input file path for real x", required=True)

def read(f: BinaryIO):
    n = int.from_bytes(f.read(4), byteorder="little")
    x = np.frombuffer(f.read(n * 4), dtype='<f4')
    return x

if __name__ == "__main__":
    args = parser.parse_args()
    
    with open(args.expected_x, mode="rb") as f:
        expected_x = read(f)
    
    with open(args.real_x, mode="rb") as f:
        real_x = read(f)
    # print(expected_x)
    # print(real_x)
    vec = real_x - expected_x
    print(f"L1-norm = {np.linalg.norm(vec, 1)}")
    print(f"L2-norm = {np.linalg.norm(vec, 2)}")
    print(f"Linf-norm = {np.linalg.norm(vec, np.inf)}")