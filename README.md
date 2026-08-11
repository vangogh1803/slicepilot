# SlicePilot — Faithful Reproduction

Reproduction of **"SlicePilot: Demystifying Network Slice Placement in
Heterogeneous Cloud Infrastructures"** (Panitsas et al., arXiv:2509.18545v2).

Scope: the **Slice Placement Block (SPB)** — the disaggregated MARL (Double-DQN)
scheduler plus all six baselines (ILP, Cost-Aware, Performance-Aware, Random,
Kubernetes load balancing, Monolithic RL). The UPTCB (Module 1) and UPVSB
(Module 2) testbed blocks are represented by their data artifacts only.

## Status
- [x] Phase 1 — setup, configs, Module 1/2 schemas, synthetic dataset
- [ ] Phase 2 — data models (infrastructure, vnf, slice, request)
- [ ] Phase 3 — loader / generator
- [ ] Phase 4 — environment (state / action / reward / constraints)
- [ ] Phase 5 — unit tests
- [ ] Phase 6 — baselines
- [ ] Phase 7 — DQN agent
- [ ] Phase 8 — MARL
- [ ] Phase 9 — training
- [ ] Phase 10 — evaluation
- [ ] Phase 11 — reproduction comparison

## Quick start
```bash
pip install -r requirements.txt
python scripts/validate_configs.py      # must print RESULT: PASS
python scripts/make_sample_dataset.py   # writes 5 CSVs into data/generated/
```
## git clone to google colab:
!git clone !git clone https://github.com/<you>/slicepilot.git

%cd slicepilot

!pip install -q PuLP==2.8.0

import sys

sys.path.insert(0, '/content/slicepilot')

%cd slicepilot

!pip install -q PuLP==2.8.0

import sys

sys.path.insert(0, '/content/slicepilot')


!python -m pytest

!python scripts/train_marl.py --episodes 50000 --out results/marl_full
