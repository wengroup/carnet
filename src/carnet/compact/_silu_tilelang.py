"""TileLang elementwise kernels for the first two SiLU derivatives."""

import tilelang
import tilelang.language as T


@tilelang.jit(target="cuda", execution_backend="tvm_ffi")
def _derivative(second):
    n = T.dynamic("n")

    @T.prim_func
    def main(
        X: T.Tensor((n,), "float32"),
        G: T.Tensor((n,), "float32"),
        U: T.Tensor((n,), "float32"),
        DG: T.Tensor((n,), "float32"),
        DX: T.Tensor((n,), "float32"),
    ):
        with T.Kernel(T.ceildiv(n, 256), threads=256) as block:
            i = block * 256 + T.get_thread_binding()
            if i < n:
                x = X[i]
                p = 1.0 / (1.0 + T.exp(-x))
                v = p * (1.0 - p)
                first = p + x * v
                if second:
                    DG[i] = U[i] * first
                    DX[i] = U[i] * G[i] * v * (2.0 + x * (1.0 - 2.0 * p))
                else:
                    DG[i] = G[i] * first

    return main


def launch(x, grad, result, upstream=None, dx=None):
    """Write a SiLU derivative, or both double-backward outputs."""
    second = upstream is not None
    _derivative(second)(
        x.view(-1),
        grad.view(-1),
        (upstream if second else grad).view(-1),
        result.view(-1),
        (dx if second else result).view(-1),
    )
