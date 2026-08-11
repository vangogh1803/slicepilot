Yes — here is the exact status.

---

## 1) Is the CPU and RAM spread similar to the graphs in the paper?

### CPU
**Partly yes, partly no — by design.**

There are **two different "graphs" in the paper**:

### A. Fig. 5 — Module 2 resource profiling (`DU/CU/UPF` vs users)
For this one:

- **Yes**, the **CPU values are aligned with the paper where the paper gives numbers**.
- We use the exact paper values for:
  - eMBB @ 50 users
  - eMBB @ 200 users
  - URLLC @ 200 users
  - mMTC @ 200 users
- The missing user levels (10, 100 and some others) are **fitted/interpolated**, not from the paper.

So for **Module 2 CPU**, the spread is:
- **paper-consistent at anchor points**
- **synthetic but monotonic** elsewhere

### B. Fig. 8(d) / 8(e) — cloud-level utilization across edge/distributed/central
For this one:

- **Not yet**, because we have **not implemented placement baselines or RL yet**
- So we **cannot yet claim** the edge/distributed/central CPU/RAM utilization bars match Fig. 8(d,e)

Right now we only built:
- the infrastructure
- slice definitions
- request objects
- synthetic request dataset
- Module 2 profiling table

We have **not yet run placement algorithms** that would produce the final utilization distributions shown in Fig. 8.

### RAM
For Module 2:
- **No**, not paper-matched, because the paper gives **no RAM numbers**
- Our `DU_RAM / CU_RAM / UPF_RAM` are **synthetic placeholders**
- They are bounded and monotonic, but **not reproduced from the paper**

### Short answer
- **Module 2 CPU:** similar to the paper at known points, synthetic in between
- **Module 2 RAM:** synthetic
- **Final cloud utilization (Fig. 8d/e):** not available yet until baselines/environment are implemented

---

## 2) How many rows or n slices are you adding?

There are **two different notions** here too.

### A. In the synthetic request dataset (`sample_dataset.csv`)
We generate scenarios exactly from the paper:

- `5 slices`
- `10 slices`
- `15 slices`

These are the paper's three evaluation loads.

And we repeat them for:

- `200 trials` each

So total rows:

- 5-slice scenario: `5 × 200 = 1000 rows`
- 10-slice scenario: `10 × 200 = 2000 rows`
- 15-slice scenario: `15 × 200 = 3000 rows`

### Total request rows
`1000 + 2000 + 3000 = 6000 rows`

So:

- **number of slices per scenario:** 5, 10, 15
- **total request rows in sample dataset:** 6000

### B. In Module 2 table (`module2_vnf_resources.csv`)
This is **not slices arriving**, this is a profiling table.

Rows are:

- 3 slice types: `eMBB, URLLC, mMTC`
- 4 user levels: `10, 50, 100, 200`

So total:

- `3 × 4 = 12 rows`

### C. In Module 1 table (`module1_traffic_profile.csv`)
Rows are:

- one row per slice type
- so `3 rows`

### D. In per-request VNF demand table (`sample_vnf_demands.csv`)
Each request has **7 VNFs**
and there are **6000 requests**

So:

- `6000 × 7 = 42000 rows`

### Short answer
- **evaluation slice counts:** 5, 10, 15
- **request dataset rows:** 6000
- **Module 2 profiling rows:** 12
- **per-request VNF-demand rows:** 42000

---

## 3) Are you adding more VNFs or just the user-plane ones?

We are using **all 7 VNFs from the paper**, not only user-plane VNFs.

### Full VNF set in the slice
We include exactly:

1. `NRF`
2. `UUA` = `UDR/UDM/AUSF` bundled
3. `AMF`
4. `SMF`
5. `UPF`
6. `CU`
7. `DU`

So the placement problem currently includes:

- **control-plane VNFs:** NRF, UUA, AMF, SMF
- **user-plane VNFs:** UPF, CU, DU

### Important distinction
Only the **user-plane VNFs** appear in:

- Module 2 profiling table
- latency chain in Eq. (4)
- Fig. 5

That is faithful to the paper, because Fig. 5 profiles only:

- `DU`
- `CU`
- `UPF`

But the **actual slice placement** still includes **all 7 VNFs**, exactly as the paper says in §V-A.

### So the answer is:
- **No extra VNFs were added**
- **Not just user-plane VNFs**
- **Exactly the 7 VNFs used by the paper**

---

## Final concise summary

### 1. CPU/RAM spread similar?
- **CPU in Module 2:** yes at paper anchor points, synthetic between them
- **RAM in Module 2:** synthetic
- **Fig. 8 cloud utilization spread:** not yet produced

### 2. How many slices/rows?
- scenarios: **5, 10, 15 slices**
- total request rows: **6000**
- Module 2 rows: **12**
- VNF-demand rows: **42000**

### 3. Which VNFs?
- **exactly 7 VNFs**
- not extra
- not only user-plane
- user-plane profiling is only for `DU/CU/UPF`

If you want, I can also give you a **one-screen sanity table** comparing:
- paper numbers
- our current synthetic/profile numbers
- what is exact vs assumed vs not yet implemented

before moving to Phase 3.

```


Doubt 2
A **scenario** means one complete placement experiment with a fixed number of slice requests.

For example, the paper evaluates three workload sizes:

- Scenario A: place **5 slice requests**
- Scenario B: place **10 slice requests**
- Scenario C: place **15 slice requests**

Each slice request can be eMBB, URLLC, or mMTC.

---

# Example: one 5-slice scenario

Suppose one scenario has `scenario_num_slices = 5`.

The generator samples five slice types using the paper probabilities:

- eMBB = 0.3
- URLLC = 0.2
- mMTC = 0.5

One generated scenario could be:

| scenario_id | arrival_index | request_id | slice_type | users | latency budget |
|---:|---:|---:|---|---:|---:|
| 0 | 0 | 0 | mMTC | 10 | 50 ms |
| 0 | 1 | 1 | eMBB | 200 | 20 ms |
| 0 | 2 | 2 | mMTC | 50 | 50 ms |
| 0 | 3 | 3 | URLLC | 100 | 10 ms |
| 0 | 4 | 4 | mMTC | 10 | 50 ms |

This is **one scenario**.

The placement algorithm processes them in arrival order:

```text
1. Place request 0: mMTC slice
2. Place request 1: eMBB slice
3. Place request 2: mMTC slice
4. Place request 3: URLLC slice
5. Place request 4: mMTC slice
```

Each slice has the same 7 paper VNFs:

```text
DU, CU, UPF, AMF, SMF, NRF, UUA
```

So for this one 5-slice scenario:

```text
5 slice requests × 7 VNFs each = 35 VNF placement decisions
```

The actual RL environment acts one VNF at a time. Therefore one 5-slice scenario normally has:

```text
5 slices × 7 VNFs = 35 environment placement steps
```

assuming no invalid actions/retries.

---

# Example: one 10-slice scenario

A different scenario may contain 10 requests:

| scenario_id | arrival_index | slice_type |
|---:|---:|---|
| 1 | 0 | mMTC |
| 1 | 1 | mMTC |
| 1 | 2 | eMBB |
| 1 | 3 | URLLC |
| 1 | 4 | mMTC |
| 1 | 5 | eMBB |
| 1 | 6 | mMTC |
| 1 | 7 | URLLC |
| 1 | 8 | mMTC |
| 1 | 9 | eMBB |

This scenario has:

```text
10 slice requests × 7 VNFs = 70 VNF placement decisions
```

The environment begins with empty cloud resources:

```text
Edge:        16 CPU, 16 GiB RAM free
Distributed: 32 CPU, 32 GiB RAM free
Central:     64 CPU, 64 GiB RAM free
```

Then it sequentially places all VNFs for all ten slices. At the end, we measure:

- total deployment cost
- SLA violations
- CPU utilization of edge/distributed/central
- RAM utilization of edge/distributed/central
- decision time

That produces **one result row per algorithm per scenario trial**.

---

# Why do we repeat scenarios?

The paper says:

> “Each scenario is executed multiple times, and the reported results reflect the average performance across all trials.”

The paper does **not specify how many times**.

We currently use the explicit implementation assumption:

```json
"num_trials": 200
```

That means we create 200 different random versions of each workload size.

For the 5-slice workload:

```text
Trial 0:  [mMTC, eMBB, mMTC, URLLC, mMTC]
Trial 1:  [eMBB, mMTC, mMTC, eMBB, URLLC]
Trial 2:  [mMTC, mMTC, mMTC, URLLC, eMBB]
...
Trial 199: another 5 randomly sampled requests
```

Each trial:
- starts with a fresh empty infrastructure;
- receives a different slice-type mix;
- uses the same paper probabilities;
- is evaluated independently.

Then results are averaged:

```text
Average cost for 5 slices
Average SLA violation rate for 5 slices
Average CPU/RAM utilization for 5 slices
Average placement time for 5 slices
```

---

# Why there are 6000 rows in `sample_dataset.csv`

Each row in `sample_dataset.csv` represents **one slice request**, not one VNF and not one whole experiment.

We generate:

| Workload scenario | Slices per trial | Trials | Request rows |
|---|---:|---:|---:|
| 5-slice load | 5 | 200 | 1,000 |
| 10-slice load | 10 | 200 | 2,000 |
| 15-slice load | 15 | 200 | 3,000 |
| **Total** | — | **600** | **6,000** |

Mathematically:

```text
(5 × 200) + (10 × 200) + (15 × 200)
= 1000 + 2000 + 3000
= 6000 request rows
```

---

# What this looks like in the CSV

The first few rows could look like this:

```csv
dataset_id,scenario_name,scenario_num_slices,scenario_id,request_id,arrival_index,slice_type,num_active_users,latency_budget_ms
synthetic_v2,load_25pct,5,0,0,0,mMTC,10,50.0
synthetic_v2,load_25pct,5,0,1,1,eMBB,200,20.0
synthetic_v2,load_25pct,5,0,2,2,mMTC,50,50.0
synthetic_v2,load_25pct,5,0,3,3,URLLC,100,10.0
synthetic_v2,load_25pct,5,0,4,4,mMTC,10,50.0

synthetic_v2,load_25pct,5,1,5,0,eMBB,50,20.0
synthetic_v2,load_25pct,5,1,6,1,mMTC,100,50.0
synthetic_v2,load_25pct,5,1,7,2,URLLC,10,10.0
synthetic_v2,load_25pct,5,1,8,3,mMTC,200,50.0
synthetic_v2,load_25pct,5,1,9,4,eMBB,50,20.0
```

Notice:

- Rows `0–4` are one full 5-slice scenario: `scenario_id = 0`.
- Rows `5–9` are a new full 5-slice scenario: `scenario_id = 1`.
- In each scenario, `arrival_index` restarts at 0.
- `request_id` remains globally unique.

---

# Why the VNF demand table has 42,000 rows

Each of the 6,000 requests has 7 VNFs:

```text
6000 slice requests × 7 VNFs
= 42,000 VNF demand rows
```

For request `request_id = 0`, the VNF demand CSV has seven rows:

| request_id | vnf_id | CPU | RAM |
|---:|---|---:|---:|
| 0 | NRF | 0.15 | 0.128 |
| 0 | UUA | 0.65 | 0.896 |
| 0 | AMF | 0.25 | 0.256 |
| 0 | SMF | 0.25 | 0.256 |
| 0 | UPF | 0.50 | 0.512 |
| 0 | CU | 0.50 | 0.512 |
| 0 | DU | 3.00 | 2.000 |

That table exists so you can later replace those demands with teammate-provided per-request measurements without changing the placement environment.

---

# Important: what happens during training?

The 6,000-row CSV is primarily for **fixed, reproducible evaluation**.

Training needs 50,000 episodes according to the paper. We should not store all training scenarios permanently in the CSV. Instead, in Phase 3 we generate training scenarios dynamically:

```text
Episode 1:   generate a new scenario
Episode 2:   generate a new scenario
...
Episode 50,000: generate a new scenario
```

But each generated training scenario still follows the exact same structure:

```text
Scenario → N slice requests → each slice has 7 VNF placements
```

The key difference:

| Purpose | Source | Why |
|---|---|---|
| Training | dynamically generated scenarios | RL sees diverse workloads |
| Evaluation | fixed rows in `sample_dataset.csv` | every algorithm gets exactly the same requests |

So, a simple mental model is:

```text
A scenario = one queue of N slice requests.

N = 5, 10, or 15.

Each request = one network slice.

Each network slice = 7 VNFs to place.

Each VNF = one action by the placement algorithm.
```


⚠️ Six things the paper does not specify
A30 — Is r2 awarded even when the action is invalid?

PAPER SAYS: Eq. (10) r2(s_t, a_t) = δ2 · I(a_t) — unconditional on the outcome. Eq. (12) R_t = r1 + r2 + r3 — unconditional sum.

PAPER DOES NOT SPECIFY: whether r2 is suppressed when r1 = δ1.

IMPLEMENTATION ASSUMPTION: r2 is awarded (literal reading). Config flag reward.r2_cost_efficiency.award_on_violation: true.

WHY: Eqs. (10) and (12) are written without any conditional. A violating "central" pick yields −100 + 4 = −96, still overwhelmingly negative, so learning is unaffected. Flag exists for ablation.

A31 — Does Q_z(t) include the slice currently being placed?

PAPER SAYS: "a scalar denoting the total number of queued slices of type z at time step t".

PAPER DOES NOT SPECIFY: whether the in-progress slice counts.

IMPLEMENTATION ASSUMPTION: Yes — Q_z = slices of type z not yet fully placed, including the in-progress one. Config: state.queue_includes_in_progress: true.

WHY: A slice mid-placement still has pending work; excluding it would make Q_z drop to 0 on the last slice while 6 VNFs remain unplaced, which is misleading to the agent.

A32 — Does T_z(t) use full or remaining slice demand?

PAPER SAYS: T_z(t) = (Σ_{q∈Qz} Σ_{v∈V} r^cpu_v , Σ_{q∈Qz} Σ_{v∈V} r^mem_v).

PAPER DOES NOT SPECIFY: for the in-progress slice, whether already-placed VNFs are subtracted.

IMPLEMENTATION ASSUMPTION: Full slice demand (Σ_{v∈V}, literal). Config: state.t_z_mode: "full" (alternative "remaining").

WHY: The inner sum is written over all v ∈ V, not over unplaced VNFs. Literal reading first.

A33 — What state does the agent observe after an invalid action?

PAPER SAYS: Eq. (9) gives δ1; nothing else.

PAPER DOES NOT SPECIFY: the transition.

IMPLEMENTATION ASSUMPTION: penalize_and_stay (already declared as A20) — the NFVI is unchanged, the same VNF remains pending, so s_{t+1} == s_t. After max_retries = 5 consecutive invalid actions on the same VNF, the slice is rejected, its already-allocated VNFs are released, and the episode advances to the next request.

WHY: Without a retry cap, a greedy policy re-selecting the same infeasible cloud loops forever. Releasing on rejection keeps the resource ledger honest.

A34 — Do the three agents train together or in isolation?

PAPER SAYS: §III-C: sub-problems "can be solved independently based on slice request arrival times". Fig. 6 shows three agents each with its own replay buffer, all issuing to a shared VIM/NFVI, with an "NFVI state" arrow feeding back to all agents.

PAPER DOES NOT SPECIFY: the training protocol.

IMPLEMENTATION ASSUMPTION: shared mode by default — all three agents co-exist in one environment on mixed multinomial scenarios; each acts only on its own slice type; they interact implicitly through Ĉ(t). Config: environment.agent_scope: null. An isolated mode (agent_scope: "eMBB") is also implemented for ablation.

WHY: Fig. 6's shared-NFVI feedback arrow only makes sense if agents observe each other's resource footprint. Isolated training would leave agents blind to a partially-filled NFVI at evaluation time.

A35 — What is L_z for a partially-placed slice?

PAPER SAYS: "a row vector containing the SLA-related parameters for all slices of type z".

PAPER DOES NOT SPECIFY: the quantity, nor how partial placements are handled (already flagged as A6).

IMPLEMENTATION ASSUMPTION: L_i = max(0, D_z − consumed_latency_so_far) in ms, where consumed is the partial user-plane chain latency over VNFs placed so far. Not-yet-started slices report the full D_z. Zero-padded to Q_max = 15.

WHY: D_z is the only per-slice SLA parameter the paper defines, and the remaining budget is the decision-relevant form of it.

