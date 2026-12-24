#!/usr/bin/env python3
"""Railway designer: people + peaks in, network out.

Method (one recipe, deterministic, no stored places):
1. Candidate stations = every peak plus the densest population cells
   kept at least ~1.2 km apart.
2. Candidate links = Delaunay neighbours plus short k-nearest links.
3. Start from a spanning tree whose link cost is discounted by the
   population living within 1 km of the link, so the tree bends
   through crowded streets instead of cutting across empty ground.
4. Local search on an explicit objective: track km, plus penalties
   for people left far from track, for peak-to-peak detour, and for
   bridge track whose break would strand a peak. Links are added
   and removed greedily while the objective improves and every peak
   stays connected.
"""
import json
import math
import sys
from heapq import heappop, heappush

import numpy as np
from scipy.spatial import Delaunay, cKDTree

# Objective weights (km-equivalents), tuned on practice cities.
W_COVER = 260.0     # per unit share of people left >1 km from track
W_DETOUR = 90.0     # per unit mean detour above 1.0
W_BRIDGE = 0.85     # per km of bridge track stranding a peak
EXTRA_NODES = 180
EXTRA_SPACING = 1.4
MAX_LINK = 5.0


def pick_nodes(people, peaks):
    pts = [tuple(p) for p in peaks]
    if len(people) == 0:
        return np.array(pts, float).reshape(-1, 2)
    order = np.argsort(-people[:, 2], kind="stable")
    tree_pts = list(pts)
    for i in order:
        if len(pts) >= len(peaks) + EXTRA_NODES:
            break
        x, y, pop = people[i]
        if pop <= 0:
            break
        if min(math.hypot(x - a, y - b) for a, b in tree_pts) >= EXTRA_SPACING:
            pts.append((float(x), float(y)))
            tree_pts.append((float(x), float(y)))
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
        if 0.05 < d <= MAX_LINK:
            out.append((a, b, d))
    # The candidate graph MUST be connected: clusters farther apart
    # than MAX_LINK otherwise leave peaks stranded (score 150).
    # Bridge components with their closest pair, however long.
    parent = list(range(len(X)))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for a, b, _ in out:
        parent[find(a)] = find(b)
    while len({find(v) for v in range(len(X))}) > 1:
        best = None
        for a in range(len(X)):
            for b in range(a + 1, len(X)):
                if find(a) != find(b):
                    d = float(np.hypot(*(X[a] - X[b])))
                    if best is None or d < best[2]:
                        best = (a, b, d)
        if best is None:  # single node / all duplicates
            break
        out.append(best)
        parent[find(best[0])] = find(best[1])
    return out


def edge_coverage(X, edges, people):
    """For each edge, indices of people cells within 1 km of it."""
    tree = cKDTree(people[:, :2])
    cover = []
    for a, b, d in edges:
        m = max(2, int(d / 0.25) + 1)
        samples = X[a] + (X[b] - X[a]) * np.linspace(0, 1, m)[:, None]
        cells = set()
        for hits in tree.query_ball_point(samples, 1.0):
            cells.update(hits)
        cover.append(cells)
    return cover


class Net:
    def __init__(self, X, edges, cover, people, n_peaks):
        self.X, self.edges, self.cover = X, edges, cover
        self.pop = people[:, 2]
        self.total_pop = float(self.pop.sum()) or 1.0
        self.n_peaks = n_peaks
        self.on = [False] * len(edges)
        self.adj = [[] for _ in range(len(X))]

    def rebuild_adj(self):
        self.adj = [[] for _ in range(len(self.X))]
        for ei, (a, b, d) in enumerate(self.edges):
            if self.on[ei]:
                self.adj[a].append((b, d, ei))
                self.adj[b].append((a, d, ei))

    def length(self):
        return sum(d for ei, (_, _, d) in enumerate(self.edges) if self.on[ei])

    def coverage_share(self):
        seen = np.zeros(len(self.pop), bool)
        for ei in range(len(self.edges)):
            if self.on[ei] and self.cover[ei]:
                seen[list(self.cover[ei])] = True
        return float(self.pop[seen].sum() / self.total_pop)

    def peak_distances(self):
        """All-pairs shortest paths between peaks (Dijkstra per peak)."""
        rows = []
        for s in range(self.n_peaks):
            dist = {s: 0.0}
            pq = [(0.0, s)]
            while pq:
                d, u = heappop(pq)
                if d > dist.get(u, 1e18):
                    continue
                for v, w, _ in self.adj[u]:
                    nd = d + w
                    if nd < dist.get(v, 1e18):
                        dist[v] = nd
                        heappush(pq, (nd, v))
            rows.append(dist)
        return rows

    def mean_detour(self):
        rows = self.peak_distances()
        vals = []
        for i in range(self.n_peaks):
            for j in range(i + 1, self.n_peaks):
                straight = float(np.hypot(*(self.X[i] - self.X[j])))
                if straight < 1e-9:
                    continue
                if j not in rows[i]:
                    return 9.9
                vals.append(rows[i][j] / straight)
        return float(np.mean(vals)) if vals else 1.0

    def bridge_km_stranding_peak(self):
        """Bridge track km whose removal separates peaks (Tarjan)."""
        sys.setrecursionlimit(100000)
        disc, low, parent_edge = {}, {}, {}
        timer = [0]
        bridges = []

        def dfs(u):
            timer[0] += 1
            disc[u] = low[u] = timer[0]
            for v, _, ei in self.adj[u]:
                if ei == parent_edge.get(u):
                    continue
                if v in disc:
                    low[u] = min(low[u], disc[v])
                else:
                    parent_edge[v] = ei
                    dfs(v)
                    low[u] = min(low[u], low[v])
                    if low[v] > disc[u]:
                        bridges.append(ei)

        for s in range(len(self.X)):
            if self.adj[s] and s not in disc:
                parent_edge[s] = -1
                dfs(s)
        # For each bridge, count peaks on one side via the DFS tree:
        # cheaper exact check by flood fill without that edge.
        total = 0.0
        for ei in bridges:
            a, b, d = self.edges[ei]
            seen, stack = {a}, [a]
            while stack:
                u = stack.pop()
                for v, _, e2 in self.adj[u]:
                    if e2 != ei and v not in seen:
                        seen.add(v)
                        stack.append(v)
            peaks_side = sum(1 for p in range(self.n_peaks) if p in seen)
            if 0 < peaks_side < self.n_peaks:
                total += d
        return total

    def peaks_connected(self):
        seen, stack = {0}, [0]
        while stack:
            u = stack.pop()
            for v, _, _ in self.adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return all(p in seen for p in range(self.n_peaks))

    def objective(self):
        return (self.length()
                + W_COVER * (1.0 - self.coverage_share())
                + W_DETOUR * max(0.0, self.mean_detour() - 1.0)
                + W_BRIDGE * self.bridge_km_stranding_peak())


def spanning_tree(net, people):
    """Prim with population-discounted link cost."""
    pop_edge = []
    for ei, (_, _, d) in enumerate(net.edges):
        near = float(net.pop[list(net.cover[ei])].sum()) if net.cover[ei] else 0.0
        pop_edge.append(near)
    peak_pop = max(pop_edge) or 1.0
    adj = [[] for _ in range(len(net.X))]
    for ei, (a, b, d) in enumerate(net.edges):
        cost = d * (1.0 - 0.55 * math.sqrt(pop_edge[ei] / peak_pop))
        adj[a].append((b, cost, ei))
        adj[b].append((a, cost, ei))
    seen, pq = {0}, [(c, v, ei) for v, c, ei in adj[0]]
    import heapq
    heapq.heapify(pq)
    while pq and len(seen) < len(net.X):
        _, v, ei = heappop(pq)
        if v in seen:
            continue
        seen.add(v)
        net.on[ei] = True
        for to, c, e2 in adj[v]:
            if to not in seen:
                heappush(pq, (c, to, e2))
    # Any node the candidate graph left isolated: link to nearest node.
    for v in range(len(net.X)):
        if v not in seen:
            # Link to the nearest node already in the main component,
            # never to another stranded node (that stays disconnected).
            d = np.hypot(*(net.X - net.X[v]).T)
            d[[i for i in range(len(net.X)) if i not in seen]] = 1e18
            u = int(np.argmin(d))
            net.edges.append((min(u, v), max(u, v), float(d[u])))
            net.cover.append(set())
            net.on.append(True)
            seen.add(v)
    net.rebuild_adj()


def local_search(net, rounds=14):
    best = net.objective()
    for _ in range(rounds):
        improved = False
        # Try adding each off edge; keep the single best gain per pass
        # for the first passes, then accept any improving addition.
        gains = []
        for ei in range(len(net.edges)):
            if net.on[ei]:
                continue
            net.on[ei] = True
            net.rebuild_adj()
            gains.append((net.objective(), ei))
            net.on[ei] = False
        net.rebuild_adj()
        gains.sort()
        for obj, ei in gains[:12]:
            if obj < best - 1e-6:
                net.on[ei] = True
                net.rebuild_adj()
                new = net.objective()
                if new < best - 1e-6:
                    best, improved = new, True
                else:
                    net.on[ei] = False
                    net.rebuild_adj()
        # Try removing each on edge (peaks must stay connected).
        for ei in range(len(net.edges)):
            if not net.on[ei]:
                continue
            net.on[ei] = False
            net.rebuild_adj()
            if net.peaks_connected():
                obj = net.objective()
                if obj < best - 1e-6:
                    best, improved = obj, True
                    continue
            net.on[ei] = True
            net.rebuild_adj()
        if not improved:
            break
    return best


def prune_leaves(net):
    """Drop leaf stations that are not peaks, iteratively."""
    changed = True
    while changed:
        changed = False
        net.rebuild_adj()
        for v in range(net.n_peaks, len(net.X)):
            if len(net.adj[v]) == 1:
                ei = net.adj[v][0][2]
                # Keep the leaf only if its link serves many people
                # per km; otherwise it is track for nobody.
                served = float(net.pop[list(net.cover[ei])].sum()) \
                    if net.cover[ei] else 0.0
                if served / net.total_pop < 0.004 * net.edges[ei][2]:
                    net.on[ei] = False
                    changed = True
    net.rebuild_adj()



# --- v3 (24 Des 2026): mesh + greedy exact-objective add/prune ---
# Objective mirrors the three pass gates with headroom: coverage share
# target, mean peak detour target, bridge-stranded km above 4% of track.
NEAR_T, DET_T, MESH_T = 0.76, 1.42, 2.0

def _bridges(n, edges):
    adj=[[] for _ in range(n)]
    for i,(a,b) in enumerate(edges):
        adj[a].append((b,i)); adj[b].append((a,i))
    disc=[-1]*n; low=[0]*n; out=[]; timer=[0]
    import sys as _s; _s.setrecursionlimit(100000)
    def dfs(u,pe):
        disc[u]=low[u]=timer[0]; timer[0]+=1
        for v,ei in adj[u]:
            if ei==pe: continue
            if disc[v]<0:
                dfs(v,ei); low[u]=min(low[u],low[v])
                if low[v]>disc[u]: out.append(ei)
            else: low[u]=min(low[u],disc[v])
    for u in range(n):
        if disc[u]<0: dfs(u,-1)
    return out

def _metrics(X, edges, on, cnt, pop, npeaks, pair_i, pair_j, pair_s):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    idx=[ei for ei in range(len(edges)) if on[ei]]
    km=sum(edges[ei][2] for ei in idx)
    near=float(pop[cnt>0].sum()/pop.sum()) if pop.sum()>0 else 1.0
    rows=[edges[ei][0] for ei in idx]+[edges[ei][1] for ei in idx]
    cols=[edges[ei][1] for ei in idx]+[edges[ei][0] for ei in idx]
    vals=[edges[ei][2] for ei in idx]*2
    D=dijkstra(csr_matrix((vals,(rows,cols)),shape=(len(X),len(X))),
               indices=list(range(npeaks)))
    det=float(np.mean(D[pair_i,pair_j]/pair_s)) if len(pair_s) else 1.0
    simple=[(edges[ei][0],edges[ei][1]) for ei in idx]
    bset=set(_bridges(len(X),simple))
    adj=[[] for _ in range(len(X))]
    for j,ei in enumerate(idx):
        if j in bset: continue
        a,b,_=edges[ei]; adj[a].append(b); adj[b].append(a)
    part=[-1]*len(X)
    for s0 in range(len(X)):
        if part[s0]>=0: continue
        part[s0]=s0; st=[s0]
        while st:
            u=st.pop()
            for v in adj[u]:
                if part[v]<0: part[v]=s0; st.append(v)
    badj={}; held={}
    for pk in range(npeaks): held[part[pk]]=held.get(part[pk],0)+1
    for j in bset:
        a,b,d=edges[idx[j]]
        badj.setdefault(part[a],[]).append((part[b],d))
        badj.setdefault(part[b],[]).append((part[a],d))
    parent={}; order=[]; strand=0.0
    for root in list(badj):
        if root in parent: continue
        parent[root]=(None,0.0); st=[root]
        while st:
            u=st.pop(); order.append(u)
            for v,d in badj.get(u,[]):
                if v not in parent: parent[v]=(u,d); st.append(v)
    sub={u:held.get(u,0) for u in parent}
    for u in reversed(order):
        par,d=parent[u]
        if par is not None:
            if 0<sub[u]<npeaks: strand+=d
            sub[par]+=sub[u]
    return km,near,det,strand

def _objective(m):
    km,near,det,strand=m
    return (km+6000*max(0.0,NEAR_T-near)+900*max(0.0,det-DET_T)
            +8.0*max(0.0,strand-0.04*km))

def design_v3(city):
    people=np.array(city["people"],float).reshape(-1,3)
    peaks=city["peaks"]; npeaks=len(peaks)
    X=pick_nodes(people,peaks)
    edges=candidate_edges(X)
    cover=[np.array(sorted(c),dtype=int) for c in edge_coverage(X,edges,people)]
    net=Net(X,edges,[set(c.tolist()) for c in cover],people,npeaks)
    spanning_tree(net,people)
    edges=net.edges
    cover+=[np.array([],dtype=int)]*(len(edges)-len(cover))
    on=net.on[:]
    for ei,(a,b,d) in enumerate(edges):
        if d<=MESH_T: on[ei]=True
    pop=people[:,2]; cnt=np.zeros(len(pop),dtype=int)
    for ei in range(len(edges)):
        if on[ei] and len(cover[ei]): cnt[cover[ei]]+=1
    pi=[];pj=[];ps=[]
    for i in range(npeaks):
        for j in range(i+1,npeaks):
            d=float(np.hypot(*(X[i]-X[j])))
            if d>1e-9: pi.append(i);pj.append(j);ps.append(d)
    pi=np.array(pi);pj=np.array(pj);ps=np.array(ps)
    m=_metrics(X,edges,on,cnt,pop,npeaks,pi,pj,ps)
    for _ in range(120):  # greedy add, exact objective, all candidates
        base=_objective(m); best=None
        for ei in range(len(edges)):
            if on[ei]: continue
            on[ei]=True
            if len(cover[ei]): cnt[cover[ei]]+=1
            mm=_metrics(X,edges,on,cnt,pop,npeaks,pi,pj,ps)
            oo=_objective(mm) if np.isfinite(mm[2]) else 1e18
            if best is None or oo<best[0]: best=(oo,ei,mm)
            on[ei]=False
            if len(cover[ei]): cnt[cover[ei]]-=1
        if best and best[0]<base-0.5:
            ei=best[1]; on[ei]=True
            if len(cover[ei]): cnt[cover[ei]]+=1
            m=best[2]
        else: break
    for _ in range(300):  # prune worst 60 candidates per round
        base=_objective(m); cand=[]
        for ei in range(len(edges)):
            if not on[ei]: continue
            c=cover[ei]
            loss=float(pop[c[cnt[c]==1]].sum()/pop.sum()) if len(c) and pop.sum()>0 else 0.0
            cand.append((6000*loss-edges[ei][2],ei))
        cand.sort(); best=None
        for _,ei in cand[:60]:
            on[ei]=False
            if len(cover[ei]): cnt[cover[ei]]-=1
            mm=_metrics(X,edges,on,cnt,pop,npeaks,pi,pj,ps)
            oo=_objective(mm) if np.isfinite(mm[2]) else 1e18
            if best is None or oo<best[0]: best=(oo,ei,mm)
            on[ei]=True
            if len(cover[ei]): cnt[cover[ei]]+=1
        if best and best[0]<base-0.5:
            ei=best[1]; on[ei]=False
            if len(cover[ei]): cnt[cover[ei]]-=1
            m=best[2]
        else: break
    used=sorted({edges[ei][0] for ei in range(len(edges)) if on[ei]}
                |{edges[ei][1] for ei in range(len(edges)) if on[ei]}
                |set(range(npeaks)))
    remap={o:i for i,o in enumerate(used)}
    return {"nodes":[X[i].tolist() for i in used],
            "links":[[remap[edges[ei][0]],remap[edges[ei][1]]]
                     for ei in range(len(edges)) if on[ei]],
            "peaks":[remap[i] for i in range(npeaks)]}

def design_v1(city):
    people = np.array(city["people"], float).reshape(-1, 3)
    peaks = city["peaks"]
    X = pick_nodes(people, peaks)
    edges = candidate_edges(X)
    cover = edge_coverage(X, edges, people)
    net = Net(X, edges, cover, people, len(peaks))
    spanning_tree(net, people)
    local_search(net)
    prune_leaves(net)
    # Final safety: reconnect any peak pruning/search isolated.
    net.rebuild_adj()
    if not net.peaks_connected():
        spanning_tree(net, people)
    used = sorted({a for ei, (a, b, _) in enumerate(net.edges) if net.on[ei]}
                  | {b for ei, (a, b, _) in enumerate(net.edges) if net.on[ei]}
                  | set(range(len(peaks))))
    remap = {old: new for new, old in enumerate(used)}
    nodes = [X[i].tolist() for i in used]
    links = [[remap[a], remap[b]] for ei, (a, b, _) in enumerate(net.edges)
             if net.on[ei]]
    return {"nodes": nodes, "links": links,
            "peaks": [remap[i] for i in range(len(peaks))]}


def design(city):
    people=city.get("people") or []
    peaks=city.get("peaks") or []
    if len(peaks)<2 or not people:
        nodes=[list(map(float,pk)) for pk in peaks] or [[0.0,0.0]]
        return {"nodes":nodes,
                "links":[[i,i+1] for i in range(len(nodes)-1)],
                "peaks":list(range(len(peaks)))}
    return design_v3(city)


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        city = json.load(f)
    out = design(city)
    with open(sys.argv[2], "w") as f:
        json.dump(out, f)
