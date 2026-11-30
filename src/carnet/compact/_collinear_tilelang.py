"""TileLang kernels for collinear sector mixing and its adjoints."""

import tilelang
import tilelang.language as T


@tilelang.jit(target="cuda", execution_backend="tvm_ffi")
def contract(F, R, out):
    N = T.dynamic("atoms")
    xshape = (N, 2, F, R * R)
    wshape = (N, 2, 2, R, F)

    @T.prim_func
    def kernel(
        A: T.Tensor(xshape, "float32"),
        B: T.Tensor(xshape if out == 2 else wshape, "float32"),
        O: T.Tensor(wshape if out == 2 else xshape, "float32"),
    ):
        with T.Kernel(T.ceildiv(N * F, 128), R, threads=128) as (block, r):
            lane = T.get_thread_binding()
            nf = block * 128 + lane
            n = nf // F
            f = nf % F
            acc = T.alloc_local((4,), "float32")
            if n < N:
                if out == 2:
                    for i in T.unroll(4):
                        acc[i] = 0.0
                for k in T.serial(2 * r + 1):
                    j = r * r + k
                    p = A[n, 0, f, j]
                    q = A[n, 1, f, j]
                    if out == 2:
                        u = B[n, 0, f, j]
                        v = B[n, 1, f, j]
                        acc[0] += p * u
                        acc[1] += q * u
                        acc[2] += q * v
                        acc[3] += p * v
                    elif out == 0:
                        O[n, 0, f, j] = B[n, 0, 0, r, f] * p + B[n, 1, 1, r, f] * q
                        O[n, 1, f, j] = B[n, 1, 0, r, f] * q + B[n, 0, 1, r, f] * p
                    else:
                        O[n, 0, f, j] = B[n, 0, 0, r, f] * p + B[n, 0, 1, r, f] * q
                        O[n, 1, f, j] = B[n, 1, 0, r, f] * q + B[n, 1, 1, r, f] * p
                if out == 2:
                    O[n, 0, 0, r, f] = acc[0]
                    O[n, 0, 1, r, f] = acc[1]
                    O[n, 1, 0, r, f] = acc[2]
                    O[n, 1, 1, r, f] = acc[3]

    return kernel
