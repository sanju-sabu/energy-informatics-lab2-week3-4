"""
Analysis of the aggregating agent and the Sharing ADMM agent (session3_4.pdf, section 3).

Usage (from the project folder):
    python analysis/run_analysis.py run agg      -> analysis/results/agg.json
    python analysis/run_analysis.py run admm     -> analysis/results/admm.json
    python analysis/run_analysis.py plot         -> analysis/plots/*.png + analysis/results/summary.txt

Only ONE agent type is imported per run, because both agent files register
message classes with the same names (LeaderMsg, ChildMsg) in SCENARIO_CODEC.

Two kinds of experiments:
  1. plan experiments: only the initial plan (round t = -1). Fast, used for
     solution quality, convergence, run-time, messages, scalability and rho.
  2. full runs: the complete simulation with the observer and a randomized
     target (redispatch every step), over several seeds.

What is measured as "run-time": the leader's time.perf_counter() from the start
of a round until the final plan is decided. This is the solving time of the
algorithm, not the step time of the observer. All agents run in ONE Python
process, so the ADMM x-updates of the agents run one after another, not in parallel.
"""
import sys
import os
import io
import json
import asyncio
import contextlib
import statistics
from copy import deepcopy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import networkx as nx
from mango import AgentAddress, create_tcp_container, activate, custom_topology, per_node

from src.sim_environment.devices.ideal import (
    IdealDevice, IdealLoadState, IdealBatteryState, IdealFuelCellState,
)
from src.sim_environment.optimization_problem import SchedulingProblem
from src.sim_environment.pyomo_solver import ED_solve
from src.sim_environment.messages import SCENARIO_CODEC, SetDoneMsg
from src.agent_setups.HIL_observer import DummyHILObserver
from scenarios.decentral_scenarios import get_test_scenarios

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
PLOTS_DIR = os.path.join(HERE, "plots")

HOST = "127.0.0.1"
REPEATS = 3                 # each plan experiment is repeated this often (mean and spread)
SEEDS = [0, 1, 2, 3, 4]     # seeds for the full runs with randomized target
RHO_VALUES = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
TOLERANCE_VALUES = [0.1, 0.01, 0.001]

# every run gets new ports, so a closed container never blocks the next run
next_port = [6000]


def new_ports():
    next_port[0] += 2
    return next_port[0], next_port[0] + 1


# ------------------------------------
# Scenarios for the scalability experiments
# ------------------------------------
def make_problem(n_groups, n_steps):
    """
    n_groups times the devices of scenario 0 (load, battery, fuel cell).
    The target of scenario 0 is scaled with n_groups and repeated to n_steps.
    """
    base_target = [30, 20, 10, 0, -10, -20, -30, -40, -50, 0]
    target = [base_target[t % len(base_target)] * n_groups for t in range(n_steps)]

    devices = []
    for _ in range(n_groups):
        devices.append(IdealDevice(IdealLoadState(-30), 0.5))
        devices.append(IdealDevice(IdealBatteryState(100, 0.5, -20, 20), 0.7))
        devices.append(IdealDevice(IdealFuelCellState(100, 20, 10), 0.7))
    return SchedulingProblem(target, devices, 5, 0.0)


def make_topology(kind, n):
    if kind == "line":
        return nx.path_graph(n)
    if kind == "ring":
        return nx.watts_strogatz_graph(n, 2, 0)
    if kind == "ring_k4":
        return nx.watts_strogatz_graph(n, 4, 0)
    if kind == "star":
        return nx.star_graph(n - 1)
    if kind == "complete":
        return nx.complete_graph(n)
    raise ValueError(kind)


def central_cost(problem, target=None):
    if target is None:
        target = problem.target
    n = len(problem.devices)
    _, cost = ED_solve(problem.devices, [True] * n, target, problem.c_dev)
    return cost


def plan_cost(problem, schedules):
    # operating + deviation cost of the planned schedules (same as the ED objective)
    cost = 0
    for t in range(len(problem.target)):
        total = 0
        for i, device in enumerate(problem.devices):
            total += schedules[i][t]
            cost += device.c_op * abs(schedules[i][t])
        cost += problem.c_dev * abs(problem.target[t] - total)
    return cost


# ------------------------------------
# Running the agents
# ------------------------------------
async def run_agents(agent_class, problem, topology, step_time_s, seed, full_run):
    # the observer steps its devices, so every run gets its own copy of the problem
    problem = deepcopy(problem)
    obs_port, con_port = new_ports()
    n = len(problem.devices)

    obs_container = create_tcp_container(addr=(HOST, obs_port), codec=SCENARIO_CODEC)
    con_addresses = [AgentAddress((HOST, con_port), f"con_{i}") for i in range(n)]
    obs = DummyHILObserver(con_addresses, step_time_s, problem, seed)
    obs_container.register(obs, suggested_aid="Observer")
    obs_address = AgentAddress((HOST, obs_port), "Observer")

    con_container = create_tcp_container(addr=(HOST, con_port), codec=SCENARIO_CODEC)
    agents = []
    for i in range(n):
        agent = agent_class(obs_address, deepcopy(problem.devices[i]), problem.target, problem.c_dev)
        con_container.register(agent, suggested_aid=f"con_{i}")
        agents.append(agent)

    for i, node in enumerate(per_node(custom_topology(topology))):
        node.add(agents[i])

    async with activate(obs_container, con_container):
        if full_run:
            await asyncio.gather(obs.start_syncing(), obs.done, *[a.done for a in agents])
        else:
            # only the initial plan: wait until every agent is ready, then stop
            await obs.wait_for_agents_ready()
            await asyncio.sleep(0.05)
            for address in con_addresses:
                await obs.send_message(SetDoneMsg(), address)
            await asyncio.gather(*[a.done for a in agents])

    return obs, agents


def run_quiet(coroutine):
    # the agents print a lot, keep the analysis output readable
    with contextlib.redirect_stdout(io.StringIO()):
        return asyncio.run(coroutine)


def plan_experiment(agent_class, problem, topology):
    obs, agents = run_quiet(run_agents(agent_class, problem, topology, 0.2, 0, full_run=False))
    leader = [a for a in agents if a.parent is None][0]
    schedules = [list(s) for s in obs.controller_schedules]
    result = {
        "cost": plan_cost(problem, schedules),
        "time": leader.round_durations[-1],
        "messages": [a.sent_messages for a in agents],
    }
    if hasattr(leader, "cost_history"):
        result["cost_history"] = leader.cost_history[-1]
    return result


def repeated_plan(agent_class, problem, topology):
    runs = [plan_experiment(agent_class, problem, topology) for _ in range(REPEATS)]
    result = runs[0]
    result["times"] = [r["time"] for r in runs]
    return result


def full_run(agent_class, problem, topology, step_time_s, seed):
    obs, agents = run_quiet(run_agents(agent_class, problem, topology, step_time_s, seed, full_run=True))
    with contextlib.redirect_stdout(io.StringIO()):
        total_cost, soc_ok = obs.evaluate()
    leader = [a for a in agents if a.parent is None][0]
    # commitment cost is not part of this session: compare only operating + deviation cost
    commitment = sum(d.commitment_cost for d in obs.devices if any(d.stepped_powers))
    # best possible cost if the randomized target had been known in advance (central ED)
    hindsight = central_cost(problem, obs.randomized_target)
    return {
        "seed": seed,
        "total_cost": total_cost - commitment,
        "hindsight_cost": hindsight,
        "soc_ok": bool(soc_ok),
        "replan_times": [leader.round_durations[t] for t in sorted(leader.round_durations) if t >= 0],
        "messages": [a.sent_messages for a in agents],
    }


# ------------------------------------
# All experiments for one agent type
# ------------------------------------
def run_all(agent_type):
    if agent_type == "agg":
        from src.agent_setups.aggregating_agent import DecentralAgent
        step_time_s = 0.2
    else:
        from src.agent_setups import decentral_agent
        from src.agent_setups.decentral_agent import DecentralAgent
        step_time_s = 6.0

    results = {"agent": agent_type}

    # 1. the two given scenarios: quality, run-time, messages, convergence
    print("given scenarios ...")
    results["scenarios"] = {}
    for nr, (problem, topology) in enumerate(get_test_scenarios()):
        r = repeated_plan(DecentralAgent, problem, topology)
        r["central"] = central_cost(problem)
        results["scenarios"][nr] = r
        print(f"  scenario {nr}: cost {r['cost']:.2f} (central {r['central']:.2f})")

    # 2. scalability: number of devices (ring)
    print("scalability: devices ...")
    results["devices"] = []
    for n_groups in [1, 2, 3, 4, 5]:
        problem = make_problem(n_groups, 10)
        r = repeated_plan(DecentralAgent, problem, make_topology("ring", 3 * n_groups))
        r["n_devices"] = 3 * n_groups
        r["central"] = central_cost(problem)
        results["devices"].append(r)
        print(f"  {3 * n_groups} devices: time {statistics.mean(r['times']):.3f} s")

    # 3. scalability: length of the target schedule (3 devices, ring)
    print("scalability: target length ...")
    results["steps"] = []
    for n_steps in [5, 10, 20, 40]:
        problem = make_problem(1, n_steps)
        r = repeated_plan(DecentralAgent, problem, make_topology("ring", 3))
        r["n_steps"] = n_steps
        r["central"] = central_cost(problem)
        results["steps"].append(r)
        print(f"  {n_steps} steps: time {statistics.mean(r['times']):.3f} s")

    # 4. scalability: topology / number of edges (9 devices)
    print("scalability: topology ...")
    results["topology"] = []
    for kind in ["line", "ring", "ring_k4", "star", "complete"]:
        problem = make_problem(3, 10)
        topology = make_topology(kind, 9)
        r = repeated_plan(DecentralAgent, problem, topology)
        r["kind"] = kind
        r["n_edges"] = topology.number_of_edges()
        r["central"] = central_cost(problem)
        results["topology"].append(r)
        print(f"  {kind}: messages {sum(r['messages'])}")

    # 5. parameter sensitivity (ADMM only): rho and tolerance
    if agent_type == "admm":
        print("parameter sensitivity ...")
        results["rho"] = []
        results["tolerance"] = []
        for nr, (problem, topology) in enumerate(get_test_scenarios()):
            for rho in RHO_VALUES:
                decentral_agent.RHO = rho
                r = repeated_plan(DecentralAgent, problem, topology)
                r["scenario"] = nr
                r["rho"] = rho
                r["central"] = central_cost(problem)
                results["rho"].append(r)
                print(f"  scenario {nr} rho {rho}: {len(r['cost_history'])} iterations")
            decentral_agent.RHO = 0.5
            for tolerance in TOLERANCE_VALUES:
                decentral_agent.TOLERANCE = tolerance
                r = repeated_plan(DecentralAgent, problem, topology)
                r["scenario"] = nr
                r["tolerance"] = tolerance
                r["central"] = central_cost(problem)
                results["tolerance"].append(r)
                print(f"  scenario {nr} tolerance {tolerance}: {len(r['cost_history'])} iterations")
            decentral_agent.TOLERANCE = 0.01

    # 6. full runs with randomized target (20 %) and redispatch every step
    print("full runs with randomized target ...")
    results["full"] = {}
    for nr, (problem, topology) in enumerate(get_test_scenarios()):
        problem.max_rel_rand = 0.2
        results["full"][nr] = []
        for seed in SEEDS:
            r = full_run(DecentralAgent, problem, topology, step_time_s, seed)
            results["full"][nr].append(r)
            print(f"  scenario {nr} seed {seed}: total {r['total_cost']:.2f} (hindsight {r['hindsight_cost']:.2f})")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"{agent_type}.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(f"saved analysis/results/{agent_type}.json")


# ------------------------------------
# Plots and summary table
# ------------------------------------
def mean_std(values):
    if len(values) < 2:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def gap(cost, central):
    return 100 * (cost - central) / central


def iterations_to_1_percent(history, central):
    for k, cost in enumerate(history):
        if abs(cost - central) / central <= 0.01:
            return k + 1
    return None


def make_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(os.path.join(RESULTS_DIR, "agg.json")) as f:
        agg = json.load(f)
    with open(os.path.join(RESULTS_DIR, "admm.json")) as f:
        admm = json.load(f)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    lines = []

    # --- solution quality, run-time, messages on the given scenarios
    lines.append("1. Given scenarios (initial plan)")
    lines.append("scenario | agent | cost | central | gap % | time mean s | time std s | messages total | max per agent")
    for nr in ["0", "1"]:
        for name, res in [("agg", agg), ("admm", admm)]:
            r = res["scenarios"][nr]
            m, s = mean_std(r["times"])
            lines.append(f"{nr} | {name} | {r['cost']:.2f} | {r['central']:.2f} | {gap(r['cost'], r['central']):.2f} | "
                         f"{m:.3f} | {s:.3f} | {sum(r['messages'])} | {max(r['messages'])}")

    # --- convergence
    lines.append("")
    lines.append("2. ADMM convergence (initial plan)")
    plt.figure(figsize=(7, 4))
    for nr in ["0", "1"]:
        r = admm["scenarios"][nr]
        history = r["cost_history"]
        plt.plot(range(1, len(history) + 1), history, label=f"ADMM scenario {nr}")
        plt.axhline(r["central"], linestyle="--", color="gray")
        lines.append(f"scenario {nr}: {len(history)} iterations, within 1 % of central after "
                     f"{iterations_to_1_percent(history, r['central'])} iterations")
    plt.yscale("log")
    plt.xlabel("ADMM iteration")
    plt.ylabel("total cost (log)")
    plt.title("ADMM convergence (dashed = central optimum)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "convergence.png"), dpi=150)
    plt.close()

    # --- messages per agent
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, nr in zip(axes, ["0", "1"]):
        n = len(agg["scenarios"][nr]["messages"])
        x = list(range(n))
        ax.bar([i - 0.2 for i in x], agg["scenarios"][nr]["messages"], width=0.4, label="aggregating")
        ax.bar([i + 0.2 for i in x], admm["scenarios"][nr]["messages"], width=0.4, label="ADMM")
        ax.set_xticks(x)
        ax.set_xticklabels([f"con_{i}" for i in x])
        ax.set_yscale("log")
        ax.set_title(f"Messages per agent, scenario {nr}")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "messages_per_agent.png"), dpi=150)
    plt.close()

    # --- scalability plots (time, messages, gap) for devices, steps, topology
    def scal_plot(key, x_key, x_label, filename, title):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        for name, res in [("aggregating", agg), ("ADMM", admm)]:
            rows = res[key]
            xs = [r[x_key] for r in rows]
            times = [mean_std(r["times"]) for r in rows]
            axes[0].errorbar(xs, [t[0] for t in times], yerr=[t[1] for t in times], marker="o", label=name)
            axes[1].plot(xs, [sum(r["messages"]) for r in rows], marker="o", label=name)
            axes[2].plot(xs, [gap(r["cost"], r["central"]) for r in rows], marker="o", label=name)
        axes[0].set_ylabel("run-time [s]")
        axes[1].set_ylabel("messages (total)")
        axes[1].set_yscale("log")
        axes[2].set_ylabel("gap to central [%]")
        for ax in axes:
            ax.set_xlabel(x_label)
        axes[0].legend()
        fig.suptitle(title)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=150)
        plt.close()

    scal_plot("devices", "n_devices", "number of devices", "scalability_devices.png", "Scalability: number of devices (ring)")
    scal_plot("steps", "n_steps", "length of target schedule", "scalability_steps.png", "Scalability: target length (3 devices)")

    for key, x_key, title in [("devices", "n_devices", "3. Scalability: devices"),
                              ("steps", "n_steps", "4. Scalability: target length")]:
        lines.append("")
        lines.append(title)
        lines.append(f"{x_key} | agent | time mean s | time std s | messages | gap % | ADMM iterations")
        for name, res in [("agg", agg), ("admm", admm)]:
            for r in res[key]:
                m, s = mean_std(r["times"])
                iters = len(r["cost_history"]) if "cost_history" in r else "-"
                lines.append(f"{r[x_key]} | {name} | {m:.3f} | {s:.3f} | {sum(r['messages'])} | "
                             f"{gap(r['cost'], r['central']):.2f} | {iters}")

    # topology (bar chart, categories)
    lines.append("")
    lines.append("5. Topology (9 devices)")
    lines.append("topology | edges | agent | time mean s | messages | max per agent | gap %")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    kinds = [r["kind"] for r in agg["topology"]]
    x = list(range(len(kinds)))
    for offset, (name, res) in zip([-0.2, 0.2], [("aggregating", agg), ("ADMM", admm)]):
        axes[0].bar([i + offset for i in x], [sum(r["messages"]) for r in res["topology"]], width=0.4, label=name)
        axes[1].bar([i + offset for i in x], [max(r["messages"]) for r in res["topology"]], width=0.4, label=name)
        for r in res["topology"]:
            lines.append(f"{r['kind']} | {r['n_edges']} | {name} | {mean_std(r['times'])[0]:.3f} | "
                         f"{sum(r['messages'])} | {max(r['messages'])} | {gap(r['cost'], r['central']):.2f}")
    labels = [f"{r['kind']}\n({r['n_edges']} edges)" for r in agg["topology"]]
    for ax, title in zip(axes, ["messages (total)", "messages of the busiest agent"]):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_yscale("log")
        ax.set_title(title)
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "topology.png"), dpi=150)
    plt.close()

    # --- rho and tolerance sensitivity
    lines.append("")
    lines.append("6. ADMM parameter sensitivity")
    lines.append("scenario | rho | iterations | gap % | time mean s")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for nr in [0, 1]:
        rows = [r for r in admm["rho"] if r["scenario"] == nr]
        rhos = [r["rho"] for r in rows]
        axes[0].plot(rhos, [len(r["cost_history"]) for r in rows], marker="o", label=f"scenario {nr}")
        axes[1].plot(rhos, [gap(r["cost"], r["central"]) for r in rows], marker="o", label=f"scenario {nr}")
        axes[2].plot(rhos, [mean_std(r["times"])[0] for r in rows], marker="o", label=f"scenario {nr}")
        for r in rows:
            lines.append(f"{nr} | {r['rho']} | {len(r['cost_history'])} | {gap(r['cost'], r['central']):.2f} | "
                         f"{mean_std(r['times'])[0]:.3f}")
    for ax, label in zip(axes, ["iterations", "gap to central [%]", "run-time [s]"]):
        ax.set_xscale("log")
        ax.set_xlabel("rho")
        ax.set_ylabel(label)
    axes[0].legend()
    fig.suptitle("ADMM: sensitivity to the penalty parameter rho")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "rho_sensitivity.png"), dpi=150)
    plt.close()

    lines.append("scenario | tolerance | iterations | gap % | time mean s")
    for r in admm["tolerance"]:
        lines.append(f"{r['scenario']} | {r['tolerance']} | {len(r['cost_history'])} | "
                     f"{gap(r['cost'], r['central']):.2f} | {mean_std(r['times'])[0]:.3f}")

    # --- full runs with randomized target
    lines.append("")
    lines.append("7. Full runs, randomized target (20 %), seeds " + str(SEEDS) + ", cost = operating + deviation (no commitment)")
    lines.append("scenario | agent | total cost mean | std | hindsight mean | gap to hindsight % | "
                 "re-plan time mean s | max s | messages total mean | soc ok")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, nr in zip(axes, ["0", "1"]):
        for offset, (name, res) in zip([-0.2, 0.2], [("aggregating", agg), ("ADMM", admm)]):
            rows = res["full"][nr]
            ax.bar([s + offset for s in range(len(rows))], [r["total_cost"] for r in rows], width=0.4, label=name)
            totals = [r["total_cost"] for r in rows]
            hind = [r["hindsight_cost"] for r in rows]
            times = [t for r in rows for t in r["replan_times"]]
            gaps = [gap(a, b) for a, b in zip(totals, hind)]
            lines.append(f"{nr} | {name} | {mean_std(totals)[0]:.2f} | {mean_std(totals)[1]:.2f} | "
                         f"{statistics.mean(hind):.2f} | {statistics.mean(gaps):.2f} | "
                         f"{statistics.mean(times):.3f} | {max(times):.3f} | "
                         f"{statistics.mean([sum(r['messages']) for r in rows]):.0f} | "
                         f"{all(r['soc_ok'] for r in rows)}")
        rows = agg["full"][nr]
        ax.plot(range(len(rows)), [r["hindsight_cost"] for r in rows], "k_", markersize=20, label="central, target known")
        ax.set_xlabel("seed")
        ax.set_ylabel("operating + deviation cost")
        ax.set_title(f"Randomized target, scenario {nr}")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "full_runs.png"), dpi=150)
    plt.close()

    # re-plan time distribution
    plt.figure(figsize=(6, 3.5))
    data = []
    labels = []
    for nr in ["0", "1"]:
        for name, res in [("agg", agg), ("ADMM", admm)]:
            data.append([t for r in res["full"][nr] for t in r["replan_times"]])
            labels.append(f"{name}\nsc {nr}")
    plt.boxplot(data, labels=labels)
    plt.yscale("log")
    plt.ylabel("re-plan time per step [s]")
    plt.title("Redispatch time per step (all seeds)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "replan_times.png"), dpi=150)
    plt.close()

    text = "\n".join(lines)
    with open(os.path.join(RESULTS_DIR, "summary.txt"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run_all(sys.argv[2])
    else:
        make_plots()
