# circuit-solver

Model nonlinear analog resistive circuits and train them as physical neural
networks using **contrastive local learning rules** (coupled learning and
relatives).

A circuit is a graph: nodes are junctions, edges are nonlinear resistive
components. The circuit "computes" by physically relaxing to an
energy-minimizing equilibrium, and it "learns" by making *local* adjustments to
each component's parameters based on the difference between two physical states
(a free state and a target-nudged "clamped" state). No backpropagation through
the solver is required.

This is a research codebase for studying physical learning machines.

## Install

```bash
pip install -e .
```

Requires Python ≥ 3.7. Core dependencies: `numpy`, `networkx`, `scipy`,
`torch`, `matplotlib`, `tqdm` (see `pyproject.toml`).

## The three modules

| Module | What it holds |
|---|---|
| `elements.py` | Nonlinear component definitions. Each `ResistiveElement` is defined by its **cocontent** `rho(x, θ)` (the integral of the i–V curve); current `gamma`, conductance derivatives, and parameter gradients are derived automatically via `torch.func.grad`. Ships prebuilt elements: `Resistor`, `Diode`, `IdealDiode`, `AdjDiode`, `Cubic`, symmetric variants, etc. |
| `circuit.py` | `Circuit` (a `networkx.DiGraph` + element/edge bookkeeping + incidence matrix) and `CircuitModel` (a `torch.nn.Module` that **solves the equilibrium**: clamp input nodes, then optimize free-node voltages to minimize a physical objective — cocontent or squared node current). |
| `learning.py` | The training rules. Each runs a free phase and a clamped phase, then applies a local parameter update. Includes `CoupledLearning` and variants, plus `TestClassificationAccuracy`. |
| `utils.py` | Graph builders (`bipartite_network`, `grid_network`, …), node/edge index helpers, plotting, and experiment bookkeeping. |

## Quickstart

The core workflow is: **build a graph → assign elements to edges → wrap in a
`Circuit` → build a `CircuitModel` → call a learning rule** on your `(X, Y)`
data.

```python
import networkx as nx
from circuit_solver import circuit as ct
from circuit_solver import elements as es
from circuit_solver import utils
from circuit_solver.learning import CoupledLearning, CLTrainingConfig

# X: (P, N) inputs, Y: (P, M) targets  (as numpy arrays or torch tensors)
P, N, M = X.shape[0], X.shape[1], Y.shape[1]

# 1. Topology: a directed graph whose nodes we partition by role.
N_nodes = N + M
graph = nx.DiGraph()
graph.add_nodes_from(range(N_nodes))

# Reserve reference nodes, then N input ("x") and M output ("y") nodes.
GROUND, HIGH, LOW, x_nodes, y_nodes = utils.segment_array(
    graph.nodes, (None, None, None, N, M)
)  # here HIGH and LOW come out empty

# Connect every input/reference node to every output node (a crossbar).
fixed_nodes = GROUND + HIGH + LOW + x_nodes
all_edges = utils.all_pairs_between(fixed_nodes, y_nodes)
graph.add_edges_from(all_edges)

# 2. Assign a circuit element to those edges.
element = es.Resistor()                 # a trainable linear conductance
element_dict = {element: all_edges}     # {element: [edges where it lives]}
circuit = ct.Circuit(graph, element_dict)

# 3. Tell the model which node lists are which role. Values are graph nodes
#    (labels in the DiGraph), not positional indices into list(circuit.nodes()).
node_type_dict = {
    'GROUND': GROUND, 'HIGH': HIGH, 'LOW': LOW,
    'x': x_nodes, 'y': y_nodes,
}
model = ct.CircuitModel(circuit, node_type_dict, ct.CircuitModelConfig())

# 4. Train with a contrastive learning rule.
config = CLTrainingConfig(batch_size=50, N_batches=1000, eta=1.0, alpha=0.01)
history = CoupledLearning(X, Y, model, config)   # x_nodes/'x', y_nodes/'y' by default

print(history['accuracy'][-1], history['loss'][-1])
```

`history` is a dict with `'loss'`, `'accuracy'`, and one entry per element name
holding its full parameter trajectory (shape `(N_params, N_batches+1, N_edges)`).

### Running a solve directly

`model(x)` clamps the `x` nodes and relaxes the rest, returning
`(node_voltages, objective_history)`:

```python
model.set_inputs('x')          # clamp only inputs -> "free" phase
V_node, _ = model(x)           # x: (batch, N)
model.set_inputs('x', 'y')     # clamp inputs and outputs -> "clamped" phase
V_node, _ = model(x, y)
```

## Key configuration

- **`CircuitModelConfig`** — solver settings: `optimizer` (`'lbfgs'` default, or
  `'adam'`), `N_optim_steps`, `optim_lr`, `HIGH_voltage` / `LOW_voltage`,
  `use_sparse`, `use_gpu`, `dtype`.
- **`CLTrainingConfig`** (and per-rule variants) — learning settings:
  `batch_size`, `N_epochs` *or* `N_batches`, `eta` (nudge strength), `alpha`
  (learning rate), `clamp_method` (`'MSE'`, `'overclamping'`, `'cross_entropy'`,
  …), and `parameter_update_method` (`None`/`'sgd'` applies raw learning-rule
  steps; `'adam'` preconditions them with Adam, configured via
  `adam_config=AdamConfig(lr=...)`), and `seed` (batch sampling uses torch's RNG,
  so `torch.manual_seed` makes runs reproducible; `seed` gives the run its own
  generator instead).
- **Elements** carry `param_ranges` (parameters are clamped to these each step),
  `init_mode` (`'geometric_mean'`, `'constant'`, `'uniform'`, `'normal'`), and
  per-parameter `learning_rates`.

## Available learning rules (`learning.py`)

All rules share the signature `Fn(X, Y, model, config=None, **params)`: pass a
config dataclass, or its fields as keyword arguments. Each returns a `history`
dict holding the parameter trajectory per element plus per-batch `loss` and
`accuracy`. Every rule supports `parameter_update_method='adam'` and `seed`.

| Rule | Config | Phases per batch | Update for each edge |
|---|---|---|---|
| `CoupledLearning` (main) | `CLTrainingConfig` | free + clamped | `α/η · (∂ρ/∂θ(V_F) − ∂ρ/∂θ(V_C))` |
| `SymmetricCoupledLearning` | `CLTrainingConfig` | free + clamped at `y_F ± (y_C − y_F)` | `α/(2η) · (∂ρ/∂θ(V_C⁻) − ∂ρ/∂θ(V_C⁺))` |
| `CoupledLearningEtaZero` | `CLTrainingConfig` | free + outputs clamped to the targets | `−α · V_F · (V_T − V_F)`: the η → 0 limit for linear resistors |
| `NaiveCoupledLearning` | `CLTrainingConfig` | as `CoupledLearning` | `α/(2η) · (V_F² − V_C²)`, whatever the element |
| `NaiveSymmetricCoupledLearning` | `CLTrainingConfig` | as `SymmetricCoupledLearning` | `α/(4η) · (V_C⁻² − V_C⁺²)`, whatever the element |
| `GradientDescent` | `GDTrainingConfig` | free + one adjoint linear solve | exact `−α · dL/dθ` (non-local; see below) |

Here `η` (`eta`) is the nudge strength and `α` (`alpha`) the learning rate. Each
update is also multiplied by that element's per-parameter `learning_rates`.
Updates are averaged over the batch and clipped to `param_ranges`.

- The clamped targets `y_C` come from `clamp_method` (`'MSE'`,
  `'overclamping'`, `'hinge'`, the cross-entropy variants, …). For the
  coupled-learning family, `loss` (`'MSE'` or `'hinge'`) only changes what gets
  logged. `CoupledLearningEtaZero` ignores `clamp_method` and `eta`: it clamps
  outputs directly to `y`.
- The **naive** rules always use the linear-resistor form `∂ρ/∂k = V²/2`. On
  networks made only of `Resistor`s they match `CoupledLearning` /
  `SymmetricCoupledLearning` exactly. With any other element they are a
  heuristic, not the coupled-learning update.
- `TestClassificationAccuracy(X, Y, model, CLTestingConfig(...))` runs only the
  free phase and reports loss and accuracy on held-out data without changing
  parameters.

`GradientDescent` is the non-local reference baseline: it computes the *exact*
`dL/dtheta` of the free-phase loss (`loss='MSE'` or `'hinge'`) and steps against
it, so you can measure how much a local rule gives up. It runs only the free
phase — the clamped phase is replaced by one linear "adjoint circuit" solve
(implicit differentiation of the equilibrium; backprop through the solver is not
available, since the inner relaxation updates voltages outside the autograd
graph). Configure it with
`GDTrainingConfig(alpha=..., reg=..., solve_chunk_size=...)`; `reg` regularizes
the adjoint solve when elements saturate to zero differential conductance, and
`solve_chunk_size` bounds the `(batch, N_free, N_free)` memory on large
circuits.

```python
from circuit_solver.learning import GradientDescent, GDTrainingConfig
history = GradientDescent(X, Y, model, GDTrainingConfig(batch_size=50, N_batches=1000, alpha=0.5))
```

## Status / caveats

Research code under active development. Some experimental branches are
incomplete: `generate_layer_graph` in `utils.py` references undefined names
and will error if called; `hinge_clamping` and
`distance_classification_accuracy` are stubs. The actively
used paths listed above work. See `CLAUDE.md` for a deeper map.
