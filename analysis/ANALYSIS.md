# Analysis: Aggregating Agent vs. Sharing ADMM Agent

All numbers come from `analysis/run_analysis.py`. The raw data is in `analysis/results/*.json`,
the full tables are in `analysis/results/summary.txt`, and the plots are in `analysis/plots/`.

Reproduce:
```
python analysis/run_analysis.py run agg
python analysis/run_analysis.py run admm
python analysis/run_analysis.py plot
```

## Measurement setup

- **Reference:** the central solver `ED_solve` (all units committed) from the previous sessions.
- **Solution quality:** operating cost + deviation cost of the plan, and the relative gap
  `(cost - central) / central`. Commitment cost is left out, because unit commitment is not part of this session.
- **Run-time:** measured with `time.perf_counter()` **inside the leader**, from the start of a round
  until the final plan is decided. This is the solving time of the algorithm, not the observer's step time.
  Each plan experiment is repeated 3 times and reported as mean ± standard deviation.
- **Communication:** every algorithm message is sent through `send()`, which counts it per agent
  (leader election + planning; messages to the observer/device are not counted).
- **Convergence:** the ADMM leader stores the total cost after every iteration (`cost_history`).
- **Full runs:** the complete simulation with the observer, the target randomized by ±20 %
  (`max_rel_rand = 0.2`), 5 seeds, re-planning at every step. Reference: the central ED solved
  with the randomized target known in advance ("hindsight").
- **Important limitation:** all agents run in **one Python process**. The ADMM x-updates of
  the agents therefore run **one after another**, not in parallel. On real distributed hardware an
  ADMM iteration would take roughly the time of one local solve, not N of them.
- **ADMM settings (default):** ρ = 0.5, tolerance = 0.01, max. 200 iterations, every round starts from zero.

## 1. Solution quality (given scenarios, initial plan)

| Scenario | Central | Aggregating | ADMM | Gap ADMM |
|---|---|---|---|---|
| 0 | 123.00 | 123.00 | 124.28 | 1.04 % |
| 1 | 524.00 | 524.00 | 524.34 | 0.06 % |

- The **aggregating agent is optimal** (gap 0 %), because the leader solves the full problem exactly.
- **ADMM is near-optimal.** The remaining gap depends on the stopping tolerance (section 5).

## 2. Convergence (ADMM) – `plots/convergence.png`

| Scenario | Iterations until stop | Within 1 % of central after |
|---|---|---|
| 0 | 37 | not reached with tolerance 0.01 (final gap 1.04 %); 0.63 % with tolerance 0.001 |
| 1 | 78 | 25 iterations |

- The cost drops fast in the first ~10 iterations, then slowly approaches the optimum.
- Scenario 1 shows **damped oscillation** (iterations 10–35): the agents overshoot and correct, and
  the dual variable u slowly settles. It converges, but not monotonically.

## 3. Run-time

| | Aggregating | ADMM |
|---|---|---|
| Initial plan, scenario 0 | 0.031 ± 0.011 s | 0.696 ± 0.017 s |
| Initial plan, scenario 1 | 0.020 ± 0.004 s | 2.452 ± 0.009 s |
| Re-plan per step (full runs, mean / max) scenario 0 | 0.014 / 0.023 s | 0.447 / 0.791 s |
| Re-plan per step (full runs, mean / max) scenario 1 | 0.016 / 0.041 s | 1.856 / 3.271 s |

- The aggregating agent re-plans **well within the 0.1 s** of the default step time (0.2 s).
- ADMM needs 20–100 iterations per re-plan and does **not** fit into 0.1 s; `STEP_TIME_S` is 6 s for ADMM.

## 4. Communication – `plots/messages_per_agent.png`, `plots/topology.png`

| Initial plan | Aggregating total / busiest agent | ADMM total / busiest agent |
|---|---|---|
| Scenario 0 (3 agents) | 16 / 6 | 162 / 78 |
| Scenario 1 (6 agents) | 47 / 10 | 822 / 164 |

- Aggregating: data goes up once and the plan goes down once, so about 2 messages per tree edge
  plus the election.
- ADMM: **every iteration** goes down and up the tree, so messages ≈ 2·(N−1)·iterations.
  That is 10–20× more messages.
- **Load distribution:** agents with many children (the leader, inner tree nodes) send the most.
  In a **star** or **complete** graph the leader has 8 children and sends 352 of 712–824 messages
  (ADMM), so the load is concentrated at the coordinator. In a **line** or **ring** the load is spread more evenly.

## 5. Scalability – `plots/scalability_devices.png`, `plots/scalability_steps.png`, `plots/topology.png`

**Number of devices (ring, 10 steps):**

| Devices | Agg time | ADMM time | ADMM iterations | Agg messages | ADMM messages |
|---|---|---|---|---|---|
| 3 | 0.020 s | 0.68 s | 37 | 16 | 162 |
| 9 | 0.036 s | 2.30 s | 42 | 88 | 752 |
| 15 | 0.053 s | 3.87 s | 42 | 196 | 1358 |

- ADMM's iteration count stays almost constant (37–42), so its run-time grows **linearly** with the number
  of devices (here, because the local solves run one after another in one process).
  In parallel, it would stay almost constant.
- Aggregating stays fast here, because the central LP is small. For large systems the leader's single
  solve and the growing message size become the bottleneck.

**Target length (3 devices):** aggregating 0.018 → 0.055 s, ADMM 0.39 → 1.31 s for 5 → 40 steps.
The local problems grow, but the iteration count stays between 25 and 44.

**Topology (9 devices):** run-time and solution quality are the same for all topologies, because the
algorithms only use the spanning tree. Only the **number of messages** changes: more edges means more
election messages (complete: 160 vs. star: 48 for aggregating). The tree shape decides which agent is the busiest.

## 6. Parameter sensitivity (ADMM) – `plots/rho_sensitivity.png`

| ρ | Iterations sc. 0 | Gap sc. 0 | Iterations sc. 1 | Gap sc. 1 |
|---|---|---|---|---|
| 0.1 | 43 | 0.03 % | 200 (max) | 0.23 % |
| 0.25 | 29 | 0.52 % | 110 | 0.09 % |
| 0.5 | 37 | 1.04 % | 78 | 0.06 % |
| 1.0 | 25 | 2.32 % | 67 | 0.05 % |
| 2.0 | 31 | 2.56 % | 67 | 0.00 % |
| 5.0 | 58 | 2.61 % | 72 | 0.08 % |

- **Small ρ:** agents follow their own cost more, so the solutions are more accurate but agreement is slow
  (scenario 1 hits the 200-iteration limit).
- **Large ρ:** agents agree quickly, and the stopping test passes before the cost is optimal
  (gap up to 2.6 % in scenario 0).
- No single ρ is best for both scenarios. ρ = 0.5 is a compromise.

| Tolerance | Iterations sc. 0 | Gap sc. 0 | Iterations sc. 1 | Gap sc. 1 |
|---|---|---|---|---|
| 0.1 | 14 | 3.00 % | 49 | 0.06 % |
| 0.01 | 37 | 1.04 % | 78 | 0.06 % |
| 0.001 | 47 | 0.63 % | 101 | 0.00 % |

A smaller tolerance means more iterations (more time and messages) and a smaller gap.

## 7. Full runs with randomized target (±20 %, 5 seeds) – `plots/full_runs.png`, `plots/replan_times.png`

| Scenario | Aggregating cost | ADMM cost | Hindsight (central, target known) | Gap agg / ADMM |
|---|---|---|---|---|
| 0 | 139.87 ± 6.12 | 139.49 ± 2.82 | 137.31 | 1.83 % / 1.60 % |
| 1 | 561.57 ± 193.96 | 547.20 ± 184.65 | 537.47 | 4.27 % / 1.93 % |

All battery state-of-charge constraints were met in every run.

**Surprising result:** with a randomized target, ADMM is on average **slightly better** than the
"optimal" aggregating agent. This is **not a bug**: we simulated central re-planning (ED_solve on the
remaining target at every step) offline and got exactly the aggregating agent's costs (e.g. 604.15 and
150.01). The reason:
- Both agents plan with the **un-randomized future target**. An optimal plan for that target is
  not optimal for the target that really comes.
- The exact LP picks an **extreme (corner) solution**, e.g. using the fuel cell fully early.
  When the real target is different, there is no reserve left (fuel or ramp limit).
- ADMM's quadratic penalty spreads the power more evenly over devices and steps. This is
  slightly worse for the nominal target, but more robust to the deviations.
  (In seed 1 of scenario 1: aggregating 658.9, ADMM 599.9, hindsight 560.7.)

## 8. Best and worst cases

| | Aggregating | ADMM |
|---|---|---|
| **Best case** | small systems, tight time limit: optimal, ~0.02 s, few messages | system where the target can be met by everyone sharing a little (scenario 1: within 1 % after 25 iterations); uncertain targets (more robust plans) |
| **Worst case** | **star / complete topology**: all messages pass the leader. **Very large systems**: one leader solves everything (single point of failure, bottleneck). Uncertain targets: corner solutions without reserve | **badly chosen ρ** (ρ = 0.1 in scenario 1 hits 200 iterations; ρ ≥ 1 in scenario 0 stops 2.5 % above the optimum). **Tight time limits**: 0.1 s is far too short. **Star topology**: the coordinator sends ~half of all messages |

## Takeaways

1. **Aggregating** = optimal, very fast, few messages, but central control: single point of failure, all data revealed to the leader, (1 : m).
2. **Sharing ADMM** = near-optimal (gap ≤ 1 % with default settings), keeps device data private, every agent decides itself, but needs 25–100 iterations: 10–20× more messages and ~100× more run-time in our single-process setup.
3. ADMM's quality and speed depend strongly on **ρ and the stopping tolerance**.
4. Under uncertainty, "optimal for the forecast" is not optimal for the real outcome: ADMM's smoother plans were more robust.
