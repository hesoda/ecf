import networkx as nx
import random


def add_randomness(G, seed=None):
    edges = list(G.edges())
    if seed is not None:
        random.seed(seed)
    random.shuffle(edges)

    shuffled_graph = nx.Graph()
    shuffled_graph.add_nodes_from(G.nodes())
    shuffled_graph.add_edges_from(edges)
    return shuffled_graph


def build_violation_graph(t, delta, seed=None):
    G = nx.Graph()

    # Add vertices for each tuple
    num_tuples = t.df.shape[0]
    for i in range(num_tuples):
        G.add_node(i)

    # Check FD violations and add edges
    for fd in delta.fds:
        lhs_grouped = t.df.groupby(fd.lhs.cols)
        for _, lhs_idxs in lhs_grouped.groups.items():
            rhs_grouped = t.df.loc[lhs_idxs].groupby(fd.rhs.col)
            all_idxs = []
            for _, rhs_idxs in rhs_grouped.groups.items():
                all_idxs.append(rhs_idxs.tolist())
            for i in range(len(all_idxs)):
                for j in range(i + 1, len(all_idxs)):
                    for ii in all_idxs[i]:
                        for jj in all_idxs[j]:
                            if not G.has_edge(ii, jj):
                                G.add_edge(ii, jj)
    # add randomness
    G = add_randomness(G, seed=seed)

    return G


def find_vertex_cover(graph, weights=None, tolerance=1e-9):
    if weights is None:
        weights = {node: 1.0 for node in graph.nodes()}
    else:
        weights = {node: float(weights[node]) for node in graph.nodes()}

    residual = dict(weights)
    vertex_cover = set()
    edge_queue = [tuple(sorted(edge)) for edge in graph.edges()]
    uncovered_edges = set(edge_queue)
    incident_edges = {node: set() for node in graph.nodes()}
    for edge in uncovered_edges:
        u, v = edge
        incident_edges[u].add(edge)
        incident_edges[v].add(edge)

    while uncovered_edges:
        while edge_queue and edge_queue[-1] not in uncovered_edges:
            edge_queue.pop()
        if not edge_queue:
            raise AssertionError("Uncovered-edge queue is inconsistent")
        u, v = edge_queue.pop()
        delta = min(residual[u], residual[v])
        residual[u] -= delta
        residual[v] -= delta

        newly_tight = []
        for node in (u, v):
            if node not in vertex_cover and residual[node] <= tolerance:
                residual[node] = 0.0
                newly_tight.append(node)

        if not newly_tight:
            raise AssertionError("Weighted vertex-cover approximation made no progress")

        for node in newly_tight:
            vertex_cover.add(node)
            uncovered_edges.difference_update(incident_edges[node])

    for u, v in graph.edges():
        if u not in vertex_cover and v not in vertex_cover:
            raise AssertionError("Computed set is not a vertex cover")

    return vertex_cover


# input: a Table t, a FDSet delta
# output: (Sub-)Table (without conflicts)
def vertex_cover_approximation(t, delta, seed=None):
    violation_graph = build_violation_graph(t, delta, seed=seed)
    vertex_cover = find_vertex_cover(violation_graph, t.tuple_weight_dict())
    # remove tuple in vertex cover and get a subtable
    idxs = [i for i in range(t.df.shape[0]) if i not in vertex_cover]
    opt_t = t.get_subtable_by_positions(idxs)
    return opt_t
