"""
Shared helpers for the scaling benchmarks in this folder.

Each benchmark builds a random connected circuit with a chosen number of nodes
and edges, then times one training batch: the free solve, the clamped solve,
and one full `CoupledLearning` step (free + clamped + local parameter update).
"""
import time
import platform
import numpy as np
import pandas as pd
import torch as tc
import networkx as nx
import matplotlib.pyplot as plt
from circuit_solver import circuit as ct
from circuit_solver import elements as es
from circuit_solver import utils
from circuit_solver import learning
from circuit_solver.learning import CoupledLearning, CLTrainingConfig

# CoupledLearning wraps its loop in tqdm; one bar per timed call is noise here (and a little overhead)
learning.tqdm = lambda iterable, *args, **kwargs: iterable


def random_connected_graph(N_nodes, N_edges, seed=0):
    """
    Random connected DiGraph with exactly N_nodes nodes and N_edges edges.

    A random spanning tree guarantees connectivity; the remaining
    N_edges - (N_nodes - 1) edges are sampled uniformly from the unused pairs.
    Edges are oriented (u, v) with u < v.
    """
    max_edges = N_nodes * (N_nodes - 1) // 2
    if not (N_nodes - 1 <= N_edges <= max_edges):
        raise ValueError(f"N_edges must be in [{N_nodes - 1}, {max_edges}], got {N_edges}")
    rng = np.random.default_rng(seed)

    edges = set()
    order = rng.permutation(N_nodes)
    for i in range(1, N_nodes):
        u, v = order[i], order[rng.integers(i)]
        edges.add((min(u, v), max(u, v)))

    n_extra = N_edges - len(edges)
    if n_extra > max_edges // 2:
        # dense regime: pick from the full list of remaining pairs
        remaining = [(u, v) for u in range(N_nodes) for v in range(u + 1, N_nodes) if (u, v) not in edges]
        picks = rng.choice(len(remaining), size=n_extra, replace=False)
        edges.update(remaining[k] for k in picks)
    else:
        # sparse regime: rejection sampling
        while len(edges) < N_edges:
            u, v = rng.integers(N_nodes, size=2)
            if u != v:
                edges.add((min(u, v), max(u, v)))

    graph = nx.DiGraph()
    graph.add_nodes_from(range(N_nodes))
    graph.add_edges_from(sorted((int(u), int(v)) for u, v in edges))
    return graph


def build_model(N_nodes, N_edges, N_in=8, N_out=4, element_factory=es.Resistor, seed=0, **model_config):
    """
    Random circuit with 1 GROUND node, N_in input nodes, N_out output nodes,
    and the rest hidden (free in both phases). Every edge gets the same element.
    Extra kwargs are passed to CircuitModelConfig (e.g. use_sparse=True).
    """
    graph = random_connected_graph(N_nodes, N_edges, seed=seed)
    rng = np.random.default_rng(seed + 1)
    nodes = [int(n) for n in rng.permutation(N_nodes)]
    GROUND, x_nodes, y_nodes = nodes[:1], nodes[1:1 + N_in], nodes[1 + N_in:1 + N_in + N_out]

    element = element_factory()
    circuit = ct.Circuit(graph, {element: list(graph.edges())})
    node_type_dict = {'GROUND': GROUND, 'HIGH': [], 'LOW': [], 'x': x_nodes, 'y': y_nodes}
    return ct.CircuitModel(circuit, node_type_dict, ct.CircuitModelConfig(**model_config))


def _repeat_times(fn, n_repeats, n_warmup):
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return np.array(times)


def time_batch(model, batch_size, n_repeats=5, n_warmup=1, seed=0):
    """
    Time one batch on `model`. Returns a dict of median wall-clock seconds:
        free     -- free-phase solve (inputs clamped)
        clamped  -- clamped-phase solve (inputs + outputs clamped)
        step     -- one full CoupledLearning batch (free + clamped + update + bookkeeping)
    each with `<key>_lo` / `<key>_hi`, the fastest / slowest of the n_repeats runs,
    plus `free_evals` (see count_objective_evals).
    """
    N_in = len(model.node_type_dict['x'])
    N_out = len(model.node_type_dict['y'])
    gen = tc.Generator().manual_seed(seed)
    x = tc.randn(batch_size, N_in, generator=gen)
    y = tc.randn(batch_size, N_out, generator=gen)
    cfg = CLTrainingConfig(batch_size=batch_size, N_batches=1, eta=0.5, alpha=1e-3)

    def free():
        model.set_inputs('x')
        model(x)

    def clamped():
        model.set_inputs('x', 'y')
        model(x, y)

    def step():
        CoupledLearning(x, y, model, cfg)

    result = {}
    for key, fn in [('free', free), ('clamped', clamped), ('step', step)]:
        times = _repeat_times(fn, n_repeats, n_warmup)
        result.update({key: float(np.median(times)), f'{key}_lo': float(times.min()), f'{key}_hi': float(times.max())})
    model.reset()   # undo the parameter updates made while timing
    result['free_evals'] = count_objective_evals(model, free)
    return result


def count_objective_evals(model, solve):
    """
    Number of physical-objective evaluations made by `solve()`. LBFGS can stop
    early, so time per batch = (evals per solve) x (cost per eval); this lets
    the two be separated.
    """
    objective = model.physical_objective
    n = [0]
    def counted():
        n[0] += 1
        return objective()
    model.physical_objective = counted
    try:
        solve()
    finally:
        model.physical_objective = objective
    return n[0]


def fit_power_law(x, t, min_x=None):
    """Least-squares slope of log t vs log x (optionally only for x >= min_x)."""
    x, t = np.asarray(x, float), np.asarray(t, float)
    mask = np.ones_like(x, bool) if min_x is None else x >= min_x
    slope, intercept = np.polyfit(np.log(x[mask]), np.log(t[mask]), 1)
    return slope, np.exp(intercept)


def aggregate_seeds(df, by, timed_keys, other_keys=()):
    """
    Collapse one-row-per-seed results into one row per configuration `by`.

    For each timed key k (which has per-seed columns k, k_lo, k_hi from time_batch):
        k               -- median over seeds of the per-seed medians
        k_seed_lo/hi    -- min / max over seeds of the per-seed medians (network-to-network spread)
        k_rep_lo/hi     -- k minus / plus the median over seeds of each seed's
                           (median - fastest) / (slowest - median)  (typical repeat-to-repeat spread)
    For each key in other_keys (untimed, e.g. free_evals) only k and k_seed_lo/hi are produced.
    """
    rows = []
    for vals, g in df.groupby(list(by), sort=False):
        row = dict(zip(by, vals))
        row['n_seeds'] = len(g)
        for k in list(timed_keys) + list(other_keys):
            c = g[k].median()
            row.update({k: c, f'{k}_seed_lo': g[k].min(), f'{k}_seed_hi': g[k].max()})
            if k in timed_keys:
                row[f'{k}_rep_lo'] = c - (g[k] - g[f'{k}_lo']).median()
                row[f'{k}_rep_hi'] = c + (g[f'{k}_hi'] - g[k]).median()
        rows.append(row)
    return pd.DataFrame(rows)


def add_ratio(df, key, denom, name):
    """df[name(+_lo/_hi)] = df[key(+_lo/_hi)] / denom, for derived timings like time per evaluation."""
    for suffix in ('', '_lo', '_hi'):
        df[name + suffix] = df[key + suffix] / denom
    return df


def _vertical_bars(ax, x, lo, hi, **kwargs):
    """Vertical segments from lo to hi at each x, drawn as one NaN-separated Line2D.
    (ax.errorbar / ax.vlines use LineCollections, whose data limits are wrong on log
    x-axes in matplotlib 3.10, which stretches the x-range down to ~1.)"""
    nan = np.full(len(x), np.nan)
    xs = np.column_stack([x, x, nan]).ravel()
    ys = np.column_stack([lo, hi, nan]).ravel()
    ax.plot(xs, ys, **kwargs)


def errorbar_plot(ax, x, agg, key, fmt='o-', log=True, **kwargs):
    """
    Plot the seed-median `agg[key]` (output of aggregate_seeds) with two sets of error bars:
    thin capped bars for the seed-to-seed range, and thick translucent bars for the
    typical repeat-to-repeat range (drawn only if `key` was timed).
    """
    ax.set_xscale('log')
    if log:
        ax.set_yscale('log')
    x, c = np.asarray(x, float), np.asarray(agg[key], float)
    line, = ax.plot(x, c, fmt, **kwargs)
    style = dict(color=line.get_color(), alpha=kwargs.get('alpha', 1.))

    lo, hi = np.asarray(agg[f'{key}_seed_lo'], float), np.asarray(agg[f'{key}_seed_hi'], float)
    _vertical_bars(ax, x, lo, hi, lw=1, **style)
    ax.plot(np.r_[x, x], np.r_[lo, hi], '_', ms=7, **style)    # caps
    if f'{key}_rep_lo' in agg:
        rlo, rhi = np.asarray(agg[f'{key}_rep_lo'], float), np.asarray(agg[f'{key}_rep_hi'], float)
        _vertical_bars(ax, x, rlo, rhi, lw=5, color=style['color'], alpha=0.35 * style['alpha'])


def fit_slopes_per_seed(df, x_key, y_key, min_x=None):
    """Power-law slope of y vs x fitted separately for each seed; returns an array of slopes."""
    return np.array([fit_power_law(g[x_key], g[y_key], min_x=min_x)[0] for _, g in df.groupby('seed')])


def print_environment():
    print(f"platform : {platform.platform()}")
    print(f"processor: {platform.processor() or platform.machine()}")
    print(f"python   : {platform.python_version()}")
    print(f"torch    : {tc.__version__}  (threads={tc.get_num_threads()})")
