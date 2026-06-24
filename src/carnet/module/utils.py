from collections import defaultdict
from pprint import pprint


def get_paths(
    L1: int,
    L2: int,
    L3: list[int],
    mode: str = "full",
    level: int = None,
    polar_only: bool = False,
    l2_even: bool = False,
    downward: bool = False,
) -> dict[int, list[tuple[int, int, int]]]:
    """Get the paths from L1 and L2 to L3.


    Args:
        L1: maximum rank of the natural tensor in the first input feature tensor.
        L2: maximum rank of the natural tensor in the second input feature tensor.
        L3: ranks of the output feature tensor.

        mode: method to select the paths. Supported modes are `full`, `camp`,
            `lite`, and `level`, and `level2`.

            In a nutshell:
            - `full` allows all paths, but can be computationally expensive.
            - `camp` and `lite` are designed to allow message passing from higher-rank
               tensors to lower-rank tensors. This is good for modeling low-rank values,
               e.g. the scalar interatomic potential energy. One is suggested to use
               `lite` instead of `camp` for symmetric behaviors (see below).
            - `level` favors interactions of between low-rank tensors and balances
               tensors of all ranks. It provides a way to limit the number of paths,
               and it is fully controllable. For good choice of `level`, see below.

            For all modes discussed below, it is required that:
            - abs(l1 - l2) <= l3 <= l1 + l2;
            - l3 should be in L3.
            And additional rules apply for each mode.

            Z = X @ Y, where l1 is the rank of X, l2 is the rank of Y, and l3 is the
            rank of Z.

            In `full` mode, there is no additional restriction on the paths.

            If mode == `level`, additional argument `level` (see below) is used to
            specify the maximum allowed sum of l1 and l2. The paths are selected
            based on:
            l1+l2 <= level.
            Note, this is not applied for l3=0 (scalars), but only for higher ranks.
            This becomes the same as the `full` mode when level is set to a value larger
            than `L1 + L2`. A good choice for `level` to start with is max(L1, L2).

            For the `level2` mode, everything is the same as `level` mode, except that
            the restriction is:
            l1 + l2 + l3 <= level.
            This is similar to the `MTP` way of selecting the basis functions.

            In `camp` mode, the paths are selected in the same way as in the CAMP model.
            It requires l1 to be fully contracted, and as a result,
            l3 = l1 + l2 - 2 * l1.

            The camp mode is not symmetric, meaning that the order of the two tensors
            matters. Z = X @ Y, where X is fully contracted, and Y is not. This can
            be non-optimal since X is typically the features and Y the dyadics.

            In the `lite` mode, we make the `camp` mode symmetric, allowing:
            l3 = l1 + l2 - 2 * l1 or l3 = l1 + l2 - 2 * l2.


        level: level value for the `level` mode. Ignored for other modes.

        polar_only: If `True`, only keep paths whose output stays in the even
            (parity-conserving) sector. Use together with `l2_even` (see below). When
            `False`, no parity constraint is applied and paths are determined solely by
            `mode` (`l2_even` is ignored).

        l2_even: Parity of the rank-l2 component of the second input tensor under the
            relevant Z2 symmetry. It is used when `polar_only=True`; ignored otherwise.
            The parity is a function of rank:
              - `False`: p2 = (-1)^l2  (standard alternating grading, i.e. polar)
              - `True` : p2 = +1       (even at every rank)
            This is a generic Z2 even/odd label asserted by the caller; the identical
            bookkeeping applies to spatial inversion (polar/axial) and to time reversal
            (T-even/T-odd). We use "polar" language below for concreteness. Examples,
            for a polar vector v (e.g. position) and an axial vector m (e.g. a magnetic
            moment) -- their rank-l2 polyadics under spatial inversion (P) and time
            reversal (T):

                            P (inversion)            T (time reversal)
              v (polar)     v -> -v => (-1)^l2       v ->  v => +1
                            => l2_even=False         => l2_even=True
              m (axial)     m ->  m => +1            m -> -m => (-1)^l2
                            => l2_even=True          => l2_even=False

            So v and m swap between the two cases when going from P to T.

            Parity composition. When `polar_only=True` we assume the first input has the
            standard (polar) grading, p1 = (-1)^l1. The output parity is p3 = p1 * p2,
            and we keep only paths with p3 = (-1)^l3 (an even/polar output):
              - l2_even=False: p2 = (-1)^l2 => p3 = p1 * p2 = (-1)^(l1+l2) => keep if l1+l2-l3 even.
                (Always true for `lite` and `camp` modes by construction, so no paths are
                removed there.)
              - l2_even=True : p2 = +1  => p3 = p1 * p2 = (-1)^l1  => keep if l1-l3 even.

            To sum:
            - polar_only=False: no parity constraint.
            - polar_only=True, l2_even=False: l1 + l2 - l3 should be even.
            - polar_only=True, l2_even=True : l1 - l3 should be even.

        downward: Only paths that go from higher-rank tensors to lower-rank tensors
            are allowed. This can be useful when the goal is to propagate information
            from higher-rank tensors to lower-rank tensors.
            Specifically, the allowed paths satisfy:
            l3 <= max(l1, l2).

            This, together with `mode`, defines how the paths are selected.

    Returns:
        Dictionary of paths from L1 and L2 to L3: {l3: [(l1, l2, l3)]}, where each
        tuple is a valid path from l1 and l2 to l3.
    """

    def is_polar(l1, l2, l, l2_even):
        if l2_even:
            return (l1 + l) % 2 == 0
        else:
            return (l1 + l2 + l) % 2 == 0

    paths = defaultdict(list)

    for l1 in range(L1 + 1):
        for l2 in range(L2 + 1):
            if mode == "full":
                candidate = range(abs(l1 - l2), l1 + l2 + 1)
            elif mode == "level":
                if level is None:
                    raise ValueError("level must be specified when mode is 'level'.")
                candidate = [
                    l
                    for l in range(abs(l1 - l2), l1 + l2 + 1)
                    if l == 0  # Don't apply level restriction for l=0
                    or l1 + l2 <= level
                ]
            elif mode == "level2":
                if level is None:
                    raise ValueError("level must be specified when mode is 'level2'.")
                candidate = [
                    l
                    for l in range(abs(l1 - l2), l1 + l2 + 1)
                    if l == 0  # Don't apply level restriction for l=0
                    or l1 + l2 + l <= level
                ]
            elif mode == "camp":
                candidate = [l1 + l2 - 2 * l1] if l1 <= l2 else []
            elif mode == "lite":
                candidate = [l1 + l2 - 2 * l1] if l1 <= l2 else [l1 + l2 - 2 * l2]
            else:
                raise ValueError(f"Invalid mode: {mode}.")

            for l in candidate:
                # Only keep l in L3
                if l not in L3:
                    continue

                # Only keep downward paths
                if downward and not l <= max(l1, l2):
                    continue

                # If polar_only, only keep paths that produce polar tensors
                if polar_only and not is_polar(l1, l2, l, l2_even):
                    continue

                paths[l].append((l1, l2, l))

    return paths


if __name__ == "__main__":
    L1 = 2
    L2 = 2
    L3 = list(range(L2 + 1))

    for mode in ["full", "lite", "camp", "level", "level2"]:
        print("\n" + "#" * 80)

        for polar in [False, True]:
            print("\n" + "#" * 40)

            for l2_even in [False, True]:
                if mode in ["level"]:
                    level = L2
                elif mode in ["level2"]:
                    level = L1 + L2 + 1
                else:
                    level = None
                paths = get_paths(
                    L1,
                    L2,
                    L3,
                    mode,
                    level=level,
                    polar_only=polar,
                    l2_even=l2_even,
                    downward=True,
                )

                print("\n" + "#" * 20)
                print(f"mode: {mode}")
                print(f"polar_only: {polar}")
                print(f"l2_even: {l2_even}")
                print(f": {L1}")
                print("Number of paths:", {k: len(v) for k, v in paths.items()})
                pprint(paths)
