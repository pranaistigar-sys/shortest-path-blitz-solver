import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def solve(data):
    toks = data.split()
    if not toks:
        return ""
    n = int(toks[0])
    m = int(toks[1])
    q = int(toks[2])
    qi = 3 + 3 * m
    out = ["-1"] * q
    # Group queries by source, deduping repeated pairs. Tokens are grouped
    # as bytes first so repeated queries never pay int conversion; only
    # distinct (s, t) pairs are converted below.
    by_tok = {}
    idx = 0
    for s, t in zip(toks[qi::2], toks[qi + 1::2]):
        if s == t:
            out[idx] = "0"
        else:
            d = by_tok.get(s)
            if d is None:
                by_tok[s] = {t: [idx]}
            else:
                lst = d.get(t)
                if lst is None:
                    d[t] = [idx]
                else:
                    lst.append(idx)
        idx += 1
    if not by_tok or not m:
        return "\n".join(out) + "\n"
    by_src = {
        int(s): {int(t): idxs for t, idxs in d.items()}
        for s, d in by_tok.items()
    }
    del by_tok
    a = list(map(int, toks[3:qi]))
    del toks
    adj = [[] for _ in range(n)]
    for u, v, w in zip(a[0::3], a[1::3], a[2::3]):
        adj[u].append((v, w))
    maxw = max(a[2::3])
    del a
    # Fresh distance list per source is cheapest when there are few
    # sources; with many sources over a large node set, reuse one list
    # and reset only the nodes a search touched.
    fresh = len(by_src) * n <= 262144
    dist = None if fresh else [INF] * n
    run = dial if maxw <= 64 else dijkstra
    for s, targets in by_src.items():
        run(adj, n, dist, s, targets, out)
    return "\n".join(out) + "\n"


def fill(dist, targets, out):
    for t, idxs in targets.items():
        dv = dist[t]
        if dv != INF:
            ds = str(dv)
            for i in idxs:
                out[i] = ds


def dijkstra(adj, n, dist, s, targets, out):
    touched = None
    if dist is None:
        dist = [INF] * n
    else:
        touched = [s]
    dist[s] = 0
    heap = [(0, s)]
    push = heappush
    pop = heappop
    mark = bytearray(n)
    for t in targets:
        mark[t] = 1
    left = len(targets)
    while heap:
        d, u = pop(heap)
        if d != dist[u]:
            continue
        if mark[u]:
            left -= 1
            if not left:
                break
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                if touched is not None and dist[v] == INF:
                    touched.append(v)
                dist[v] = nd
                push(heap, (nd, v))
    fill(dist, targets, out)
    if touched is not None:
        for v in touched:
            dist[v] = INF


def dial(adj, n, dist, s, targets, out):
    # Bucket Dijkstra for small integer weights: nodes are bucketed by
    # tentative distance and a heap holds the nonempty bucket distances,
    # so there is no per-node heap traffic when distances tie often.
    touched = None
    if dist is None:
        dist = [INF] * n
    else:
        touched = [s]
    dist[s] = 0
    buckets = {0: [s]}
    bheap = [0]
    mark = bytearray(n)
    for t in targets:
        mark[t] = 1
    left = len(targets)
    while bheap and left:
        cur = heappop(bheap)
        for u in buckets.pop(cur):
            if dist[u] != cur:
                continue
            if mark[u]:
                left -= 1
                if not left:
                    break
            for v, w in adj[u]:
                nd = cur + w
                if nd < dist[v]:
                    if touched is not None and dist[v] == INF:
                        touched.append(v)
                    dist[v] = nd
                    b = buckets.get(nd)
                    if b is None:
                        buckets[nd] = [v]
                        heappush(bheap, nd)
                    else:
                        b.append(v)
    fill(dist, targets, out)
    if touched is not None:
        for v in touched:
            dist[v] = INF


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    try:
        for f in os.listdir(indir):
            if f.endswith(".in"):
                name = f
                break
    except OSError:
        pass
    if name is None:
        sys.stdout.write(solve(sys.stdin.buffer.read()))
        return
    with open(os.path.join(indir, name), "rb") as fh:
        data = fh.read()
    out = solve(data)
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name[:-3] + ".out")
    with open(path, "w") as fh:
        fh.write(out)
    os.chmod(path, 0o644)


if __name__ == "__main__":
    main()
