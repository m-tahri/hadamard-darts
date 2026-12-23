# Experiments

Search and evaluation scripts live here once the DARTS supernet and the
NAS-Bench-201 integration are implemented (Week 2-3 of the plan in
`docs/project_proposal.tex`):

- `search_nasbench201.py` — runs the bi-level search (Hadamard vs. softmax
  baseline) on the NAS-Bench-201 search space.
- `search_darts_space.py` — same, on the original DARTS/CIFAR-10 search
  space, time permitting.

Each run should log: discretization gap, architecture entropy over time,
selected operations, search wall-clock time, and the random seed.
