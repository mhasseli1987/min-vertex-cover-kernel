"""Exact minimum vertex cover for batches of small undirected graphs.

For a graph G with n vertices the minimum vertex cover size is n - alpha(G),
where alpha(G) is the maximum independent set size.  alpha(G) is the maximum
clique size of the complement graph H, found here by a bitmask branch-and-bound
search (Tomita-style MCS): each search node covers its candidate set with a
greedy colouring of H, which bounds how many more clique vertices can be added,
and branches on the vertices of the last colour class.
"""
import os


def max_clique(n, H):
    """Maximum clique size of H (n <= 40), adjacency given as bitmasks."""
    if n == 0:
        return 0

    # Static relabelling: vertices of small degree in H get low bits.  For
    # regular graphs (equal degrees) the order is the identity and the
    # adjacency rows are used as they are.  High bits are coloured first.
    order = sorted(range(n), key=lambda v: H[v].bit_count())
    if order == list(range(n)):
        A = H
    else:
        pos = [0] * n
        for i, v in enumerate(order):
            pos[v] = i
        A = [0] * n
        for i, v in enumerate(order):
            x = H[v]
            m = 0
            while x:
                b = x & -x
                m |= 1 << pos[b.bit_length() - 1]
                x ^= b
            A[i] = m
    full = (1 << n) - 1

    # Greedy clique for an initial lower bound.
    P = full
    best = 0
    while P:
        x = P
        bv = -1
        bd = -1
        while x:
            b = x & -x
            u = b.bit_length() - 1
            d = (A[u] & P).bit_count()
            if d > bd:
                bd = d
                bv = u
            x ^= b
        best += 1
        P &= A[bv]
    if best == n:
        return best

    def expand(P, size):
        nonlocal best
        # Greedy colouring of H[P].  Every colour class is an independent set
        # of H, so a clique uses at most one vertex from each class.
        classes = []
        rem = P
        while rem:
            avail = rem
            cls = 0
            while avail:
                b = 1 << (avail.bit_length() - 1)
                cls |= b
                avail &= ~(b | A[b.bit_length() - 1])
            classes.append(cls)
            rem ^= cls
        c = len(classes)
        while c:
            # Even picking one vertex from each remaining class cannot improve.
            if size + c <= best:
                return
            c -= 1
            cls = classes[c]
            while cls:
                b = 1 << (cls.bit_length() - 1)
                cls ^= b
                v = b.bit_length() - 1
                newP = P & A[v]
                P ^= b
                if newP:
                    expand(newP, size + 1)
                elif size + 1 > best:
                    best = size + 1
                    if best == n:
                        return

    expand(full, 0)
    return best


def main():
    in_dir = "/input"
    out_dir = "/output"
    names = os.listdir(in_dir)
    if not names:
        return
    src = os.path.join(in_dir, names[0])
    with open(src, "rb") as f:
        data = f.read().split()
    it = iter(data)
    t = int(next(it))
    out = []
    for _ in range(t):
        n = int(next(it))
        m = int(next(it))
        g = [0] * n
        for _ in range(m):
            u = int(next(it))
            v = int(next(it))
            g[u] |= 1 << v
            g[v] |= 1 << u
        if not any(g):
            out.append("0")
            continue
        full = (1 << n) - 1
        # alpha(G) = omega(complement(G)); bitmask adjacency collapses
        # repeated edges and reversed duplicates automatically.
        h = [full ^ (1 << v) ^ g[v] for v in range(n)]
        out.append(str(n - max_clique(n, h)))
    with open(os.path.join(out_dir, os.path.splitext(names[0])[0] + ".out"), "w") as f:
        f.write("\n".join(out))


main()
