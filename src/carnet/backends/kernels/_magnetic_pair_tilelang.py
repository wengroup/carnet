"""TileLang event/channel tiles for the first noncollinear contraction."""

import tilelang
import tilelang.language as T


@tilelang.jit(target="cuda", execution_backend="tvm_ffi")
def kernel(F, dims, nt, slot):
    E = T.dynamic("events")
    N = T.dynamic("atoms")
    R = T.dynamic("bonds")

    @T.prim_func
    def execute(
        output: T.Tensor((N, dims[0], F), "float32"),
        features: T.Tensor((N, dims[1], F), "float32"),
        angles: T.Tensor((E, dims[2], 1), "float32"),
        weights: T.Tensor((R, dims[3], F), "float32"),
        moments: T.Tensor((N, dims[4], 1), "float32"),
        moment_weights: T.Tensor((N, dims[5], F), "float32"),
        dst: T.Tensor((E,), "int64"),
        src: T.Tensor((E,), "int64"),
        bond: T.Tensor((E,), "int64"),
        index: T.Tensor((nt, 6), "int32"),
        coef: T.Tensor((nt,), "float32"),
        start: T.Tensor((dims[slot] + 1,), "int32"),
    ):
        with T.Kernel(T.ceildiv(E, 4), T.ceildiv(F, 32), dims[slot], threads=128) as (
            be,
            bf,
            c,
        ):
            acc = T.alloc_fragment((4, 32), "float32")
            T.clear(acc)
            for k in T.serial(start[c], start[c + 1]):
                for i, j in T.Parallel(4, 32):
                    e = be * 4 + i
                    f = bf * 32 + j
                    if e < E and f < F:
                        if slot == 0:
                            acc[i, j] += (
                                coef[k]
                                * features[src[e], index[k, 1], f]
                                * angles[e, index[k, 2], 0]
                                * weights[bond[e], index[k, 3], f]
                                * moments[src[e], index[k, 4], 0]
                                * moment_weights[src[e], index[k, 5], f]
                            )
                        if slot == 1:
                            acc[i, j] += (
                                coef[k]
                                * output[dst[e], index[k, 0], f]
                                * angles[e, index[k, 2], 0]
                                * weights[bond[e], index[k, 3], f]
                                * moments[src[e], index[k, 4], 0]
                                * moment_weights[src[e], index[k, 5], f]
                            )
                        if slot == 2:
                            acc[i, j] += (
                                coef[k]
                                * output[dst[e], index[k, 0], f]
                                * features[src[e], index[k, 1], f]
                                * weights[bond[e], index[k, 3], f]
                                * moments[src[e], index[k, 4], 0]
                                * moment_weights[src[e], index[k, 5], f]
                            )
                        if slot == 3:
                            acc[i, j] += (
                                coef[k]
                                * output[dst[e], index[k, 0], f]
                                * features[src[e], index[k, 1], f]
                                * angles[e, index[k, 2], 0]
                                * moments[src[e], index[k, 4], 0]
                                * moment_weights[src[e], index[k, 5], f]
                            )
                        if slot == 4:
                            acc[i, j] += (
                                coef[k]
                                * output[dst[e], index[k, 0], f]
                                * features[src[e], index[k, 1], f]
                                * angles[e, index[k, 2], 0]
                                * weights[bond[e], index[k, 3], f]
                                * moment_weights[src[e], index[k, 5], f]
                            )
                        if slot == 5:
                            acc[i, j] += (
                                coef[k]
                                * output[dst[e], index[k, 0], f]
                                * features[src[e], index[k, 1], f]
                                * angles[e, index[k, 2], 0]
                                * weights[bond[e], index[k, 3], f]
                                * moments[src[e], index[k, 4], 0]
                            )
            if slot == 2 or slot == 4:
                sums = T.alloc_fragment((4,), "float32")
                buf = T.alloc_shared((4,), "float32")
                T.reduce_sum(acc, sums, dim=1)
                T.copy(sums, buf)
                T.sync_threads()
                tid = T.get_thread_binding()
                e = be * 4 + tid
                if tid < 4 and e < E:
                    if slot == 2:
                        T.atomic_add(angles[e, c, 0], buf[tid])
                    else:
                        T.atomic_add(moments[src[e], c, 0], buf[tid])
            else:
                for i, j in T.Parallel(4, 32):
                    e = be * 4 + i
                    f = bf * 32 + j
                    if e < E and f < F:
                        if slot == 0:
                            T.atomic_add(output[dst[e], c, f], acc[i, j])
                        if slot == 1:
                            T.atomic_add(features[src[e], c, f], acc[i, j])
                        if slot == 3:
                            T.atomic_add(weights[bond[e], c, f], acc[i, j])
                        if slot == 5:
                            T.atomic_add(moment_weights[src[e], c, f], acc[i, j])

    return execute
