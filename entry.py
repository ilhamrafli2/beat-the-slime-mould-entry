#!/usr/bin/env python3
"""Railway designer: people + peaks in, network out.

Candidate stations are every peak plus the densest population cells at
least 1.4 km apart (at most 180 extra). Candidate links are a short-link
mesh (Delaunay plus k-nearest, at most 6 km), bridged between components
so no peak is stranded. Starting from a spanning tree plus every link
up to 2 km, links are greedily added and pruned against an exact
objective: track kilometres plus penalties for people over 1 km from
track, mean peak detour above target, and bridge track whose break
would strand a peak. One recipe, deterministic, no stored places.
"""
import json, math, os, sys
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

P = dict(NEAR_T=0.76, DET_T=1.42, MESH_T=2.0, STRAND_ALLOW=0.04,
         STRAND_W=8.0, NEAR_W=6000.0, DET_W=900.0,
         EXTRA_NODES=180, EXTRA_SPACING=1.4, MAX_LINK=6.0,
         )

def pick_nodes(people, peaks):
    pts = [tuple(p) for p in peaks]
    if len(people) == 0:
        return np.array(pts, float).reshape(-1, 2)
    order = np.argsort(-people[:, 2], kind="stable")
    sp = P["EXTRA_SPACING"]
    # grid hash for exact min-distance >= spacing check
    grid = {}
    def add_grid(x, y):
        grid.setdefault((int(math.floor(x/sp)), int(math.floor(y/sp))), []).append((x, y))
    for x, y in pts:
        add_grid(x, y)
    for i in order:
        if len(pts) >= len(peaks) + P["EXTRA_NODES"]:
            break
        x, y, pop = people[i]
        if pop <= 0:
            break
        gx, gy = int(math.floor(x/sp)), int(math.floor(y/sp))
        ok = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for a, b in grid.get((gx+dx, gy+dy), ()):
                    if math.hypot(x-a, y-b) < sp:
                        ok = False; break
                if not ok: break
            if not ok: break
        if ok:
            pts.append((float(x), float(y)))
            add_grid(float(x), float(y))
    return np.array(pts, float)

def candidate_edges(X):
    edges = set()
    if len(X) >= 4:
        try:
            for tri in Delaunay(X).simplices:
                for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                    edges.add((min(a, b), max(a, b)))
        except Exception:
            pass
    if len(X) < 2:
        return []
    k = min(7, len(X))
    dist, idx = cKDTree(X).query(X, k=k)
    idx = np.atleast_2d(idx)
    for a in range(len(X)):
        for b in idx[a][1:]:
            edges.add((min(a, int(b)), max(a, int(b))))
    out = []
    for a, b in sorted(edges):
        d = float(np.hypot(*(X[a] - X[b])))
        if 0.05 < d <= P["MAX_LINK"]:
            out.append((a, b, d))
    parent = list(range(len(X)))
    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]; v = parent[v]
        return v
    for a, b, _ in out:
        parent[find(a)] = find(b)
    while len({find(v) for v in range(len(X))}) > 1:
        best = None
        for a in range(len(X)):
            for b in range(a+1, len(X)):
                if find(a) != find(b):
                    d = float(np.hypot(*(X[a]-X[b])))
                    if best is None or d < best[2]:
                        best = (a, b, d)
        if best is None:
            break
        out.append(best); parent[find(best[0])] = find(best[1])
    return out

def edge_coverage(X, edges, people):
    tree = cKDTree(people[:, :2])
    cover = []
    for a, b, d in edges:
        m = max(2, int(d/0.25)+1)
        samples = X[a] + (X[b]-X[a]) * np.linspace(0, 1, m)[:, None]
        cells = set()
        for hits in tree.query_ball_point(samples, 1.0):
            cells.update(hits)
        cover.append(np.array(sorted(cells), dtype=int))
    return cover

def bridges_list(n, simple):
    adj = [[] for _ in range(n)]
    for i, (a, b) in enumerate(simple):
        adj[a].append((b, i)); adj[b].append((a, i))
    disc = [-1]*n; low = [0]*n; out = []; timer = [0]
    sys.setrecursionlimit(100000)
    def dfs(u, pe):
        disc[u] = low[u] = timer[0]; timer[0] += 1
        for v, ei in adj[u]:
            if ei == pe: continue
            if disc[v] < 0:
                dfs(v, ei); low[u] = min(low[u], low[v])
                if low[v] > disc[u]: out.append(ei)
            else:
                low[u] = min(low[u], disc[v])
    for u in range(n):
        if disc[u] < 0: dfs(u, -1)
    return out

def strand_and_tree(n, edges, on, npeaks):
    """Return (strand_km, comp[], bridge-tree parent/depth/prefix contrib).
    contrib of a bridge = its km if it separates peaks else 0."""
    idx = [ei for ei in range(len(edges)) if on[ei]]
    simple = [(edges[ei][0], edges[ei][1]) for ei in idx]
    bset = set(bridges_list(n, simple))
    adj = [[] for _ in range(n)]
    for j, ei in enumerate(idx):
        if j in bset: continue
        a, b, _ = edges[ei]; adj[a].append(b); adj[b].append(a)
    comp = [-1]*n
    for s0 in range(n):
        if comp[s0] >= 0: continue
        comp[s0] = s0; st = [s0]
        while st:
            u = st.pop()
            for v in adj[u]:
                if comp[v] < 0: comp[v] = s0; st.append(v)
    held = {}
    for pk in range(npeaks):
        held[comp[pk]] = held.get(comp[pk], 0) + 1
    badj = {}
    for j in bset:
        a, b, d = edges[idx[j]]
        badj.setdefault(comp[a], []).append((comp[b], d))
        badj.setdefault(comp[b], []).append((comp[a], d))
    parent = {}; depth = {}; order = []
    for root in list(badj):
        if root in parent: continue
        parent[root] = (None, 0.0); depth[root] = 0; st = [root]
        while st:
            u = st.pop(); order.append(u)
            for v, d in badj.get(u, []):
                if v not in parent:
                    parent[v] = (u, d); depth[v] = depth[u]+1; st.append(v)
    sub = {u: held.get(u, 0) for u in parent}
    contrib = {}
    strand = 0.0
    for u in reversed(order):
        par, d = parent[u]
        if par is not None:
            c = d if 0 < sub[u] < npeaks else 0.0
            contrib[u] = c; strand += c; sub[par] += sub[u]
    # prefix sum of contrib from root
    prefix = {}
    for u in order:
        par, d = parent[u]
        prefix[u] = contrib.get(u, 0.0) + (prefix[par] if par is not None else 0.0)
    return strand, comp, parent, depth, prefix

def path_contrib(parent, depth, prefix, a, b):
    """Sum of bridge contrib on bridge-tree path a..b (comps)."""
    if a == b: return 0.0
    if a not in parent or b not in parent: return None
    # lift to LCA collecting contrib of lifted nodes
    total = 0.0
    x, y = a, b
    # contrib stored implicitly: prefix diff needs node contrib; recover via
    # prefix[node]-prefix[parent]
    def node_contrib(u):
        par, _ = parent[u]
        return prefix[u] - (prefix[par] if par is not None else 0.0)
    while depth[x] > depth[y]:
        total += node_contrib(x); x = parent[x][0]
        if x is None: return None
    while depth[y] > depth[x]:
        total += node_contrib(y); y = parent[y][0]
        if y is None: return None
    while x != y:
        total += node_contrib(x) + node_contrib(y)
        x = parent[x][0]; y = parent[y][0]
        if x is None or y is None: return None
    return total

def objective(km, near, det, strand):
    return (km + P["NEAR_W"]*max(0.0, P["NEAR_T"]-near)
            + P["DET_W"]*max(0.0, det-P["DET_T"])
            + P["STRAND_W"]*max(0.0, strand-P["STRAND_ALLOW"]*km))

def design_v3(city):
    people = np.array(city["people"], float).reshape(-1, 3)
    peaks = city["peaks"]; npeaks = len(peaks)
    X = pick_nodes(people, peaks)
    edges = candidate_edges(X)
    cover = edge_coverage(X, edges, people)
    pop = people[:, 2]; total_pop = pop.sum()
    # spanning tree (Prim, population-discounted) identical to entry.py
    pop_edge = [float(pop[c].sum()) if len(c) else 0.0 for c in cover]
    peak_pop = max(pop_edge) or 1.0
    adj = [[] for _ in range(len(X))]
    for ei, (a, b, d) in enumerate(edges):
        cost = d * (1.0 - 0.55*math.sqrt(pop_edge[ei]/peak_pop))
        adj[a].append((b, cost, ei)); adj[b].append((a, cost, ei))
    from heapq import heappop, heappush
    import heapq
    on = [False]*len(edges)
    seen = {0}; pq = [(c, v, ei) for v, c, ei in adj[0]]
    heapq.heapify(pq)
    while pq and len(seen) < len(X):
        _, v, ei = heappop(pq)
        if v in seen: continue
        seen.add(v); on[ei] = True
        for to, c, e2 in adj[v]:
            if to not in seen: heappush(pq, (c, to, e2))
    for v in range(len(X)):
        if v not in seen:
            d = np.hypot(*(X - X[v]).T)
            d[[i for i in range(len(X)) if i not in seen]] = 1e18
            u = int(np.argmin(d))
            edges.append((min(u, v), max(u, v), float(d[u])))
            cover.append(np.array([], dtype=int)); on.append(True); seen.add(v)
    for ei, (a, b, d) in enumerate(edges):
        if d <= P["MESH_T"]: on[ei] = True
    cnt = np.zeros(len(pop), dtype=int)
    for ei in range(len(edges)):
        if on[ei] and len(cover[ei]): cnt[cover[ei]] += 1
    pi, pj, ps = [], [], []
    for i in range(npeaks):
        for j in range(i+1, npeaks):
            d = float(np.hypot(*(X[i]-X[j])))
            if d > 1e-9: pi.append(i); pj.append(j); ps.append(d)
    pi = np.array(pi, dtype=int); pj = np.array(pj, dtype=int); ps = np.array(ps, dtype=float)
    n = len(X)
    # prebuilt csr arrays
    rows_all = np.array([e[0] for e in edges] + [e[1] for e in edges])
    cols_all = np.array([e[1] for e in edges] + [e[0] for e in edges])
    vals_all = np.array([e[2] for e in edges]*2)
    def peak_D(on_mask):
        sel = np.concatenate([on_mask, on_mask])
        g = csr_matrix((vals_all[sel], (rows_all[sel], cols_all[sel])), shape=(n, n))
        return dijkstra(g, indices=list(range(npeaks)))
    def state(on_list, cnt_arr):
        on_mask = np.array(on_list, bool)
        km = float(vals_all[:len(edges)][on_mask].sum())
        near = float(pop[cnt_arr > 0].sum()/total_pop) if total_pop > 0 else 1.0
        D = peak_D(on_mask)
        det = float(np.mean(D[pi, pj]/ps)) if len(ps) else 1.0
        strand, comp, parent, depth, prefix = strand_and_tree(n, edges, on_list, npeaks)
        return km, near, det, strand, D, comp, parent, depth, prefix
    km, near, det, strand, D, comp, parent, depth, prefix = state(on, cnt)
    # greedy add analytic
    for _ in range(120):
        base = objective(km, near, det, strand)
        best = None
        Dpp = D[pi, pj]  # current peak-pair distances
        for ei in range(len(edges)):
            if on[ei]: continue
            a, b, d = edges[ei]
            c = cover[ei]
            gain = float(pop[c[cnt[c] == 0]].sum()/total_pop) if len(c) and total_pop > 0 else 0.0
            via1 = D[pi, a] + d + D[pj, b]
            via2 = D[pi, b] + d + D[pj, a]
            newpp = np.minimum(Dpp, np.minimum(via1, via2))
            ndet = float(np.mean(newpp/ps)) if len(ps) else 1.0
            if not np.isfinite(ndet):
                oo = 1e18
            else:
                red = path_contrib(parent, depth, prefix, comp[a], comp[b])
                nstrand = strand - red if red is not None else strand
                oo = objective(km+d, near+gain, ndet, nstrand)
            if best is None or oo < best[0]:
                best = (oo, ei)
        if best and best[0] < base - 0.5:
            ei = best[1]; on[ei] = True
            if len(cover[ei]): cnt[cover[ei]] += 1
            km, near, det, strand, D, comp, parent, depth, prefix = state(on, cnt)
        else:
            break
    # prune exact, incremental km/near
    for _ in range(300):
        base = objective(km, near, det, strand)
        cand = []
        for ei in range(len(edges)):
            if not on[ei]: continue
            c = cover[ei]
            loss = float(pop[c[cnt[c] == 1]].sum()/total_pop) if len(c) and total_pop > 0 else 0.0
            cand.append((P["NEAR_W"]*loss - edges[ei][2], ei, loss))
        cand.sort(key=lambda t: (t[0], t[1]))
        best = None
        for _, ei, loss in cand[:60]:
            on[ei] = False
            on_mask = np.array(on, bool)
            D2 = peak_D(on_mask)
            ndet = float(np.mean(D2[pi, pj]/ps)) if len(ps) else 1.0
            if not np.isfinite(ndet):
                oo = 1e18; nstrand = strand
            else:
                nstrand, *_ = strand_and_tree(n, edges, on, npeaks)
                oo = objective(km-edges[ei][2], near-loss, ndet, nstrand)
            if best is None or oo < best[0]:
                best = (oo, ei, loss)
            on[ei] = True
        if best and best[0] < base - 0.5:
            ei = best[1]; on[ei] = False
            if len(cover[ei]): cnt[cover[ei]] -= 1
            km, near, det, strand, D, comp, parent, depth, prefix = state(on, cnt)
        else:
            break
    used = sorted({edges[ei][0] for ei in range(len(edges)) if on[ei]}
                  | {edges[ei][1] for ei in range(len(edges)) if on[ei]}
                  | set(range(npeaks)))
    remap = {o: i for i, o in enumerate(used)}
    return {"nodes": [X[i].tolist() for i in used],
            "links": [[remap[edges[ei][0]], remap[edges[ei][1]]]
                      for ei in range(len(edges)) if on[ei]],
            "peaks": [remap[i] for i in range(npeaks)],
}

def design(city):
    people = city.get("people") or []
    peaks = city.get("peaks") or []
    if len(peaks) < 2 or not people:
        nodes = [list(map(float, pk)) for pk in peaks] or [[0.0, 0.0]]
        return {"nodes": nodes,
                "links": [[i, i+1] for i in range(len(nodes)-1)],
                "peaks": list(range(len(peaks)))}
    return design_v3(city)

if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    out = design(city)
    json.dump(out, open(sys.argv[2], "w"))
