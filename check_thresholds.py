"""Reproduce the finite checks in Infinitesimal fibres and thresholds.

Run with Python 3.9 or later and no external packages.
All numerical comparisons use integers or fractions. The script tests the
combinatorial formulas, not the geometric inputs or priority of the results.
"""
from collections import Counter
from fractions import Fraction as F
from random import Random


def boundaries(cap):
    """Enumerate convex compact Newton boundaries once up to exchanging x and y."""
    def extend(x, y, last, path):
        if y == 0:
            swapped = tuple((v, u) for u, v in reversed(path))
            if path <= swapped:
                yield path
            return
        for dx in range(1, cap - x + 1):
            for dy in range(1, y + 1):
                if last is not None and dy * last[0] >= dx * last[1]:
                    continue
                new = (x + dx, y - dy)
                yield from extend(*new, (dx, dy), path + (new,))

    for y in range(1, cap + 1):
        yield from extend(0, y, None, ((0, y),))


def facets(path):
    """Integer triples defining the inequalities A u + B v >= C."""
    return tuple((y - v, u - x, y * u - x * v)
                 for (x, y), (u, v) in zip(path, path[1:]))


def shift_histogram(path, s):
    """Histogram of the last n for which a positive pair survives the colon.

    R/(A_s : m^n) has as many basis monomials as the sum of the histogram
    at indices >= n. The total minus this sum equals h^1 at depth n.
    """
    sides = facets(path)
    counts = Counter()
    for i in range(1, s * path[-1][0] + 1):
        for j in range(1, s * path[0][1] + 1):
            last = max((s*c - a*i - b*j) // min(a, b) for a,b,c in sides)
            if last < 0:
                break
            counts[last] += 1
    return counts


def verify_interval(delta, depth, threshold):
    a, b = (depth + 1) // 2, (depth + 2) // 2
    low = F(1, a) + F(1, b)
    high = 1 + F(1, depth)
    assert depth >= 2*delta - 1
    assert F(4*delta + 2, depth + 2) <= delta*threshold <= 2
    assert low <= threshold <= high
    return threshold == low, threshold == high


def newton_check(cap=12):
    total = low = high = 0
    for polygon in boundaries(cap):
        total += 1
        sides = facets(polygon)
        delta = min(x+y for x,y in polygon)
        threshold = min(F(a+b, c) for a,b,c in sides)
        depth = max(shift_histogram(polygon, 2)) + 1
        left, right = verify_interval(delta, depth, threshold)
        low += left
        high += right
        a, b = (depth + 1) // 2, (depth + 2) // 2
        assert left == (polygon == ((0, a), (b, 0)))
        assert right == (polygon == ((0, 1), (depth, 0)))
    print("Newton boundaries, lower and upper equality counts", total, low, high)


def pair_check():
    p, q = ((0, 2), (3, 0)), ((0, 3), (1, 1), (3, 0))
    for s in range(1, 51):
        assert shift_histogram(p,s) == shift_histogram(q,s)
    for path in (p, q):
        # Independent check at s=2 by trying every degree n shift.
        std = {(i-1,j-1) for i in range(1,2*path[-1][0]+1)
               for j in range(1,2*path[0][1]+1)
               if any(a*i+b*j <= 2*c for a,b,c in facets(path))}
        dimensions = [sum(all((i+r,j+n-r) not in std for r in range(n+1))
                          for i,j in std) for n in range(1,6)]
        assert dimensions == [3,5,7,8,8]
        assert ((0,3) not in std) == (path == p)
        print("Pair",path,"dimensions",dimensions,"y^3 annihilates",(0,3) not in std)


def cluster_check(trials=10000, seed=12122026):
    """Test valuations from blowup recurrences, independently of Newton edges.

    Each new centre is on one curve or on two adjacent curves. Positive
    point orders are constructed backwards to satisfy all proximities.
    """
    rng = Random(seed)
    left_count = right_count = 0
    for _ in range(trials):
        size = rng.randint(1,16)
        parents = [()]
        edges = []
        for i in range(1,size):
            if edges and rng.randrange(2):
                previous = edges.pop(rng.randrange(len(edges)))
            else:
                previous = (rng.randrange(i),)
            parents.append(previous)
            edges.extend((j,i) for j in previous)
        orders = [0]*size
        for i in reversed(range(size)):
            orders[i] += rng.randrange(3)
            orders[i] = max(orders[i],1)
            for j in parents[i]:
                orders[j] += orders[i]
        v, c, A = [1], [orders[0]], [2]
        for i, pred in enumerate(parents[1:], 1):
            v.append(sum(v[j] for j in pred))
            c.append(orders[i]+sum(c[j] for j in pred))
            A.append(2-len(pred)+sum(A[j] for j in pred))
        depth = max((2*y-z+x)//x for x,y,z in zip(v,c,A))
        threshold = min(F(z,y) for z,y in zip(A,c))
        assert max(v) <= orders[0]
        assert all(z >= 2*x+1 for z,x in zip(A[1:],v[1:]))
        left, right = verify_interval(orders[0], depth, threshold)
        left_count += left
        right_count += right
        a = (depth+1)//2
        extremal = (orders == [a]) if depth%2 else (
            orders == [a]+[1]*a and parents == [(),(0,)]+[(0,i) for i in range(1,a)])
        assert left == extremal
        assert right == (orders[0] == 1)
    print("Proximity clusters, lower and upper equality counts", trials, left_count, right_count)


if __name__ == "__main__":
    newton_check()
    pair_check()
    cluster_check()
