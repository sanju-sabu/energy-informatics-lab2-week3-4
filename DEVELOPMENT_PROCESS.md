# Development Process – Lab 2, Sessions 3 + 4

## Overview

| Step | What | Result |
|---|---|---|
| A | Leader election (smallest ID wins, flooding) | every agent agrees on `con_0` |
| B | Spanning tree (parent = neighbour that delivered the winning ID) and collecting all device states at the leader (convergecast) | leader knows all devices |
| C | Leader solves the central ED with `ED_solve` | same cost as the central solver (123.0 / 524.0) |
| D | Schedules sent down the tree (broadcast) | every agent applies its own row |
| E | Redispatch: new round for every target update, tagged with `t` | re-plan in ~0.01 s (< 0.1 s limit) |
| F | Sharing ADMM agent, leader used as coordinator | within 0.7 % / 0.03 % of the central cost |
| G | Analysis script and plots | `analysis/` |

Both agents were copied from `decentral_agent_stub.py` (`aggregating_agent.py`, `decentral_agent.py`).
`run_decentral.py` takes a 3rd argument (`agg` / `admm`) instead of editing the import line by hand.

---

## Difficulties

1. **Understanding the message flow of mango and the observer.**
   Agents can only reach their device through the observer (`StateRequestMsg` / `SetScheduleMsg`),
   and the observer only starts stepping after every agent answered `NotifyReadyRequestMsg`.
   We first had to trace this flow before we could decide when the leader may start planning.

2. **No global knowledge in the agents.** An agent only knows its neighbours, so the leader
   cannot simply message every agent. We built a spanning tree from the election: the neighbour
   that delivered the smallest ID becomes the parent. All later communication (collecting states,
   sending schedules, ADMM sums) uses this tree.

3. **When is the election finished?** Min-ID flooding has no local termination detection.
   At first we relied on the election being faster than the observer's `NotifyReadyRequestMsg`.
   The analysis runs showed this is not always true (bug 6 below), so every agent now waits
   `ELECTION_WAIT_S = 0.5` s before the first plan. This is still a timing assumption: with a
   very slow network the wait would have to be longer (known limitation).

4. **Overlapping rounds in the redispatch.** A new target update can arrive while agents are still
   re-planning. All algorithm messages therefore carry the round `t`, reports are stored per round,
   and an agent ignores plans that are older than the plan it already uses.

5. **Choosing the agent ID.** `self.aid` (e.g. `"con_2"`) is not set in `__init__` yet, only in
   `on_register`, so `my_id` and `leader_id` are set there.

6. **Sending own data types.** New messages need `@json_serializable @dataclass` and
   `SCENARIO_CODEC.add_serializer(...)`. Device states inside messages work because the state
   classes already provide serializers.

7. **ADMM local model.** The x-update is the single-device ED plus a quadratic penalty.
   `appsi_highs` rejects quadratic objectives, so we use `pyo.SolverFactory("highs")`.
   We reuse `add_device_constraints` from the given `pyomo_solver.py` and the same "+1 dummy step"
   as `ED_solve`, so the battery can still reach its final state of charge.

8. **ADMM run-time vs. step time.** A full ADMM run needs 20–95 iterations per re-plan
   (0.5–2.9 s in scenario 1), far more than the 0.1 s of the default step time. Following the task
   description, `STEP_TIME_S` is increased to 6.0 s for ADMM. A warm start (reusing x, z, u of the
   previous round) reduced re-plans to 1–5 iterations, but was removed again to keep the
   implementation close to plain Sharing ADMM; it is a possible improvement.

---

## Bugs, root causes and fixes

| # | Bug | Root cause | Fix |
|---|---|---|---|
| 1 | Code change had no effect, output identical to before | edited file in the editor was not saved | save the file, check with `Select-String` that the new lines exist |
| 2 | Leader's plan was overwritten by nonsense schedules during redispatch | the template's placeholder `solve_ED_decentral` was still called in `reschedule` and wrote its own schedule after the leader's plan | removed the placeholder solver, `reschedule` only starts a new collection round |
| 3 | Some agents were listed as children of the wrong parent | an agent can hear a larger ID first (e.g. `con_2` hears `1` before `0`) and register with the wrong parent | when the parent changes, send `ChildMsg(False)` to the old parent and `ChildMsg(True)` to the new one |
| 4 | Old plan could replace a newer one | slow round `t` finished after round `t+1` | tag every message with `t`, keep `latest_plan_t`, ignore older plans |
| 5 | ADMM agent solved with an outdated device state | the leader's `XUpdateMsg` for round `t` can arrive before the agent's own `StateReplyMsg` | one `asyncio.Future` per round (`state_ready[t]`); the x-update waits until the state of round `t` is fresh |
| 6 | With 6+ agents the leader sometimes planned without all agents (`ValueError: 5 is not in list`), the run hung | the observer's `NotifyReadyRequestMsg` arrived before the min-ID election had finished, so some parents did not know all their children yet (no termination detection) | before the first plan every agent waits `ELECTION_WAIT_S = 0.5` s; tested on 6 and 15 agents with ring, line and complete topologies |
| 7 | Analysis: second run of a scenario started with already stepped devices | the observer steps `problem.devices` in place | every run uses `deepcopy(problem)` |
| 8 | Analysis: running both agents in one process would mix up messages | both agent files register `LeaderMsg` / `ChildMsg` under the same name in `SCENARIO_CODEC` | the analysis script imports only one agent type per process (`run agg`, `run admm`) |

---

## Observations

- Scenario 1 always has a deviation cost of 300: both batteries start empty and must end empty,
  and the fuel cells can only ramp by 10 per step, so the target of 80 can not be reached.
  The central solver has the same deviation, so this is not a bug.
- The optimal schedule is not unique (scenario 1): the aggregating agent sometimes returns other
  schedules than the central solver, but always with the same cost.
- ADMM sends many more messages than the aggregating agent (every iteration goes down and up
  the tree), but no agent needs to know the device data of the others.
