# Hadamard-DARTS

Sphere-to-simplex lifting for robust differentiable neural architecture
search (NAS). Full proposal: [`docs/project_proposal.tex`](docs/project_proposal.tex).

Group members: Mehdi Tahri, Marie Sourroubille, Edoardo Crispi, Alessio Barsacchi.

## Idea

Standard DARTS relaxes the discrete choice of operation on each cell edge
into a Softmax-weighted mixture, optimized jointly with the network weights
in a bi-level problem. This is known to be unstable: the continuous
supernet often does not match the discrete architecture kept at the end
(the *discretization gap*), and the search tends to drift toward
degenerate solutions (e.g. skip connections).

This project replaces the Softmax relaxation with the **Hadamard
sphere-to-simplex lift**: instead of a vector of logits `alpha`, each edge
holds a point `z` on the unit sphere `S^{K-1}`, and the operation
probabilities are `p = z ⊙ z`. This removes the simplex's inequality
constraints `p_k >= 0` entirely (`p_k = 0` is just `z_k = 0`, a finite,
reachable point) and the architecture is updated with Riemannian gradient
descent on the sphere instead of ordinary gradient descent on logits.

**Main research question:** to what extent does this reparametrization
reduce the discretization gap, and how does it affect final accuracy and
search cost, compared with standard DARTS?

Main testbed: [NAS-Bench-201](https://github.com/D-X-Y/NAS-Bench-201)
(CIFAR-10), with every candidate architecture's accuracy known in advance,
so searches can be evaluated immediately and over several seeds.

## Repository layout

```
src/hadamard_darts/
  lift/           # core math: sphere init, p = z⊙z, Riemannian grad, retraction
experiments/      # search + evaluation scripts (Week 2-3)
configs/          # per-run YAML configs
docs/             # project proposal, notes, references
tests/            # unit tests
```

The `lift` module is the one piece of the method that is fully specified
by the proposal and is implemented and tested here. The supernet, the
NAS-Bench-201 integration, and the softmax baseline are the Week 1-2
deliverables and live under `experiments/` once written.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Running tests

```bash
pytest
```

## Planning

| Week | Goal |
|---|---|
| 1 | Literature review, baseline (standard DARTS) implementation, finalize research direction |
| 2 | Hadamard lift integrated into the supernet, NAS-Bench-201 pipeline |
| 3 | Experimental evaluation: discretization gap, stability, accuracy, cost |
| 4 | Analysis, poster, report |

## References

- Q. Li, D. McKenzie, W. Yin. *From the simplex to the sphere: Faster
  constrained optimization using the Hadamard parametrization.* Information
  and Inference, 2023. (arXiv:2112.05273)
- H. Liu, K. Simonyan, Y. Yang. *DARTS: Differentiable Architecture
  Search.* ICLR 2019.
- A. Zela et al. *Understanding and Robustifying Differentiable
  Architecture Search.* ICLR 2020.
- X. Dong, Y. Yang. *NAS-Bench-201: Extending the Scope of Reproducible
  Neural Architecture Search.* ICLR 2020.
- P.-A. Absil, R. Mahony, R. Sepulchre. *Optimization Algorithms on Matrix
  Manifolds.* Princeton University Press, 2008.
