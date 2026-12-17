"""Exact minimum vertex cover for batches of small undirected graphs.

A minimum vertex cover of G is the complement of a maximum independent set,
so its size is n - alpha(G).  Writing H for the complement of G, alpha(G) is
the maximum clique size of H; H is searched with a bitmask branch-and-bound
(Tomita-style MCS) whose colour classes are built as cliques of G.  Each
connected component is solved on its own: isolated vertices cost nothing,
bipartite components are sized with Koenig's theorem (maximum matching), and
the remaining components go through the clique search.
"""
import os

_BITS = [1 << i for i in range(64)]


def _max_matching(L, R, g):
    """Maximum matching size between vertex sets L and R of a bipartite
    component (Koenig: this equals the minimum vertex cover size)."""
    bl = int.bit_length
    matchR = [-1] * 64
    matchL = 0
    size = 0
    x = L
    while x:
        bv = x & -x
        v = bl(bv) - 1
        x -= bv
        avail = g[v] & R
        while avail:
            bu = avail & -avail
            u = bl(bu) - 1
            avail -= bu
            if matchR[u] < 0:
                matchR[u] = v
                matchL |= bv
                size += 1
                break
    x = L & ~matchL
    if not x:
        return size
    seen = [0]

    def augment(v):
        avail = g[v] & R & ~seen[0]
        while avail:
            bu = avail & -avail
            u = bl(bu) - 1
            avail -= bu
            seen[0] |= bu
            mv = matchR[u]
            if mv < 0 or augment(mv):
                matchR[u] = v
                return True
        return False

    while x:
        bv = x & -x
        v = bl(bv) - 1
        x -= bv
        seen[0] = 0
        if augment(v):
            size += 1
    return size


def _max_clique(C, A, g, limit):
    """Maximum clique size of H[C]; A[v] is v's neighbourhood in H and g[v]
    its neighbourhood in the original graph G (so cliques of G are
    independent sets of H and can serve as colour classes)."""
    bl = int.bit_length
    bc = int.bit_count
    bits = _BITS
    # Greedy clique in H[C] for an initial lower bound.
    P = C
    best = 0
    while P:
        x = P
        bv = -1
        bd = -1
        while x:
            b = x & -x
            u = bl(b) - 1
            x -= b
            d = bc(A[u] & P)
            if d > bd:
                bd = d
                bv = u
        best += 1
        P &= A[bv]
    if best == limit:
        return best
    buf = [[0] * 64 for _ in range(96)]

    def expand(P, size, best, depth, A=A, g=g, buf=buf, bl=bl, bits=bits, limit=limit):
        # (buf holds one colour-class row per recursion depth.)
        classes = buf[depth]
        rem = P
        cnt = 0
        # Partition P into greedy cliques of G (independent sets of H): a
        # clique of H picks at most one vertex per class, so cnt bounds how
        # many vertices can still be added.
        while rem:
            v = bl(rem) - 1
            cls = bits[v]
            cand = g[v] & rem
            while cand:
                u = bl(cand) - 1
                cls += bits[u]
                cand &= g[u]
            classes[cnt] = cls
            cnt += 1
            rem -= cls
        d = depth + 1
        while cnt:
            if size + cnt <= best:
                return best
            cnt -= 1
            cls = classes[cnt]
            while cls:
                v = bl(cls) - 1
                b = bits[v]
                cls -= b
                newP = P & A[v]
                P -= b
                if newP:
                    best = expand(newP, size + 1, best, d)
                    if best == limit:
                        return best
                elif size + 1 > best:
                    best = size + 1
        return best

    return expand(C, 0, best, 0)


def _solve_graph(n, g):
    """Exact minimum vertex cover size of the graph on 0..n-1 with
    adjacency bitmasks g."""
    if n == 0:
        return 0
    bl = int.bit_length
    bc = int.bit_count
    active = (1 << n) - 1
    full = active
    total = 0
    A = None
    while active:
        # Grow the component containing the lowest active vertex, tracking
        # the two BFS sides to test bipartiteness.
        seed = active & -active
        comp = seed
        left = seed
        right = 0
        front = seed
        on_left = True
        bip = True
        while front:
            nb = 0
            x = front
            while x:
                b = x & -x
                nb |= g[bl(b) - 1]
                x -= b
            if on_left:
                if bip and nb & left:
                    bip = False
                new = nb & active & ~comp
                right |= new
            else:
                if bip and nb & right:
                    bip = False
                new = nb & active & ~comp
                left |= new
            comp |= new
            front = new
            on_left = not on_left
        active ^= comp
        if comp & (comp - 1) == 0:
            continue
        if bip:
            total += _max_matching(left, right, g)
        else:
            if A is None:
                # Bitmask adjacency of the complement H over all vertices;
                # only bits inside comp are ever read.
                A = [full ^ (1 << v) ^ g[v] for v in range(n)]
            total += bc(comp) - _max_clique(comp, A, g, bc(comp))
    return total


def max_clique(n, H):
    """Maximum clique size of H (n <= 40), given its adjacency bitmasks."""
    if n == 0:
        return 0
    full = (1 << n) - 1
    comp = [full ^ (1 << v) ^ H[v] for v in range(n)]
    return n - _solve_graph(n, comp)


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
        out.append(str(_solve_graph(n, g)))
    with open(os.path.join(out_dir, os.path.splitext(names[0])[0] + ".out"), "w") as f:
        f.write("\n".join(out))


main()
