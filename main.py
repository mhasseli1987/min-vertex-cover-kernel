"""Exact minimum vertex cover for batches of small undirected graphs.

For each graph the minimum vertex cover size is n - alpha(G), where alpha(G)
is the maximum independent set size.  alpha(G) equals the maximum clique size
of the complement graph, which is found by a bitmask branch-and-bound search
with a greedy-colouring upper bound (Tomita-style MCQ) and degree relabelling.
"""
import os


def max_clique(n, adj):
    """Maximum clique size of a graph on n <= 40 vertices given as bitmasks."""
    # Relabel vertices by ascending degree so the colouring heuristic sees
    # the densest vertices last.
    order = sorted(range(n), key=adj.__getitem__)
    pos = [0] * n
    for i, v in enumerate(order):
        pos[v] = i
    newadj = [0] * n
    for i, v in enumerate(order):
        x = adj[v]
        nm = 0
        while x:
            b = x & -x
            nm |= 1 << pos[b.bit_length() - 1]
            x ^= b
        newadj[i] = nm
    A = newadj
    full = (1 << n) - 1

    # Greedy initial clique for a tighter lower bound.
    best = 0
    P = full
    while P:
        b = P & -P
        v = b.bit_length() - 1
        # pick the candidate with most neighbours inside P
        bestv, bestc = v, -1
        x = P
        while x:
            bb = x & -x
            u = bb.bit_length() - 1
            c = (A[u] & P).bit_count()
            if c > bestc:
                bestc, bestv = c, u
            x ^= bb
        best += 1
        P &= A[bestv]

    path = []

    def expand(P, size):
        nonlocal best
        # greedy colouring: order_[i] has colour col_[i], a valid upper bound
        order_ = []
        colors_ = []
        c = 0
        rem = P
        while rem:
            c += 1
            avail = rem
            while avail:
                b = avail & -avail
                v = b.bit_length() - 1
                order_.append(v)
                colors_.append(c)
                rem ^= b
                avail &= ~(b | A[v])
        for i in range(len(order_) - 1, -1, -1):
            if size + colors_[i] <= best:
                return
            v = order_[i]
            P2 = P & A[v]
            if P2:
                expand(P2, size + 1)
            elif size + 1 > best:
                best = size + 1
            P ^= 1 << v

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
        full = (1 << n) - 1
        h = [full ^ (1 << v) ^ g[v] for v in range(n)]
        # alpha(G) = omega(complement(G))
        alpha = max_clique(n, h) if n else 0
        out.append(str(n - alpha))
    with open(os.path.join(out_dir, os.path.splitext(names[0])[0] + ".out"), "w") as f:
        f.write("\n".join(out))


main()
