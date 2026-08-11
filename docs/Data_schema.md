# Data Schema — SlicePilot reproduction

STATUS: everything in `data/generated/` is a **SYNTHETIC placeholder** carrying the
schema the final (teammate-provided) dataset is expected to have. It is NOT the
paper's data. The paper's data was collected on a physical over-the-air 5G
testbed (Module 1 = UPTCB) and an OAI stress harness (Module 2 = UPVSB).

Pipeline:

    Module 1 ──informs──▶ Module 2 ──(would inform)──▶ Module 3 / SPB
    traffic profile        lookup table                 placement, Fig. 8
      3 rows                12 rows
                              │
                              └── ✂ NOT CONNECTED IN THE PAPER.
                                  §V-A: "As a proof of concept, we assume uniform
                                  resource demands across slices using the default
                                  values provided by OAI."

The Fig. 8 reproduction reads ONLY `sample_dataset.csv` plus the fixed OAI demands
in `configs/vnfs.json`. Modules 1 and 2 are generated, validated and loadable, but
the switch that wires them into placement (`demand_source: "lookup_table"`) is OFF
for the baseline.

---
## 1. `module1_traffic_profile.csv` — MODULE 1 (UPTCB)

| column | unit | meaning | from paper? | synthetic? |
|---|---|---|---|---|
| Slice | – | eMBB / URLLC / mMTC | yes | no |
| Avg Packet Size | bytes | mean user-plane packet size | qualitative only | **YES** |
| Packet Rate | packets/s | mean packet rate | plotted only (Fig. 4) | **YES** |
| Avg Inter-arrival | s | mean inter-packet gap | plotted only (Fig. 4) | **YES** |

Invariant enforced by the validator: `Avg Inter-arrival == 1 / Packet Rate` (±5%).

Aggregation: uplink+downlink COMBINED, all applications COMBINED. Fig. 4 separates
both; this is a deliberate reduction of the schema.

Values: eMBB (1200 B, 200 pps, 0.005 s) · URLLC (150 B, 40 pps, 0.025 s) ·
mMTC (100 B, 5 pps, 0.200 s). All chosen inside the Fig. 4 axis ranges.
The URLLC row is cross-validated: Fig. 4's URLLC rate trace is 20–80 pps and its
IAT trace ~0.02–0.03 s; 1/40 = 0.025 s satisfies both.

---
## 2. `module2_vnf_resources.csv` — MODULE 2 (UPVSB lookup table)

| column | unit | meaning | from paper? |
|---|---|---|---|
| Slice | – | eMBB / URLLC / mMTC | yes |
| Users | count | active connections: 10 / 50 / 100 / 200 | yes (Fig. 5 x-axis) |
| DU_CPU, CU_CPU, UPF_CPU | percent | CPU utilization | **12 cells verbatim from the paper**, rest fitted |
| DU_RAM, CU_RAM, UPF_RAM | GiB | RAM usage | **NO — fully synthetic** |

Key = (Slice, Users). DEVIATION: the paper keys the table on
(slice type, service type, #sessions); `service_type` is dropped by project decision.

Paper-quoted CPU anchors (`source = paper_fig5`):
eMBB@50 = (DU 11.01, CU 9.18, UPF 14.15); eMBB@200 = (31.67, 31.04, 41.48);
URLLC@200 = (2.93, 1.19, 2.71); mMTC@200 = (2.77, 1.82, 2.82).
Paper bound (`source = paper_bound`): all user-plane VNFs < 1.5% at 10 connections
(stated in the mMTC paragraph) → point estimate 1.0%.
Assumed anchor (`source = assumed_anchor`): URLLC @10 = 1.0%.
All other CPU cells: power-law fit `log(cpu) = a + b·log(users)` (`source = fitted`).
All RAM cells: `ram = quota · (0.35 + 0.5·cpu/cpu_max_for_that_vnf)` (`source = synthetic`).

CPU% → cores conversion (`module2_to_cores`) uses
`cpu_pct_reference = "vnf_quota"`: `cores = pct/100 × OAI default cores`.
The paper never states what the percentage is relative to.

`module2_vnf_resources.provenance.csv` tags every cell:
`Slice, Users, column, source`.

---
## 3. `sample_dataset.csv` — slice request stream (CONSUMED BY THE ENVIRONMENT)

| column | unit | meaning | from paper? | synthetic? |
|---|---|---|---|---|
| dataset_id | – | provenance tag | no | yes |
| scenario_name | – | load_25pct / load_50pct / load_75pct | yes | no |
| scenario_num_slices | count | 5 / 10 / 15 | yes (§V-C) | no |
| scenario_id | – | trial index 0..num_trials-1 | partly ("multiple times") | count assumed |
| request_id | – | globally unique id | no | yes |
| arrival_index | – | processing order inside the scenario | yes (arrival order) | no |
| arrival_time_s | s | arrival timestamp | no | yes (cosmetic) |
| slice_type | – | eMBB / URLLC / mMTC | yes | no (multinomial .3/.2/.5) |
| service_type | – | application name | yes (§IV app list) | assignment synthetic |
| num_active_users | count | active sessions | yes (levels 10/50/100/200) | per-request draw synthetic |
| latency_budget_ms | ms | D_z = 20 / 10 / 50 | yes (§V-A) | no |
| demand_source | – | oai_default \| lookup_table \| explicit | no | yes |
| seed | – | RNG seed | no | yes |

---
## 4. `sample_vnf_demands.csv` — OPTIONAL per-request VNF demands (long format)

| column | unit | meaning | from paper? |
|---|---|---|---|
| request_id | – | FK to sample_dataset.csv | no |
| vnf_id | – | NRF/UUA/AMF/SMF/UPF/CU/DU | yes |
| cpu_cores | cores | r^cpu_v | yes (OAI defaults) |
| memory_gib | GiB | r^mem_v | yes (OAI defaults) |
| source | – | provenance tag | no |

**THIS IS THE PLUG-IN POINT FOR THE REAL DATASET.** If the file exists and
`demand_source == "explicit"`, the loader uses these rows; otherwise it falls back
to the uniform OAI defaults in `configs/vnfs.json`, exactly as the paper does. No
change to the environment or RL code is required.

---
## 5. `data/raw/` — NOT reproduced
UPTCB packet captures (packet rate / inter-arrival time; 4 h per application).
Only used to derive Module 1. Not required for the placement reproduction.