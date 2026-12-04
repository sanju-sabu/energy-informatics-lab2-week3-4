"""
Simple analysis of the two agents.

Run it in three steps (one agent per run, because both agent files
register messages with the same names):

    python analysis.py agg     -> runs all tests with the aggregating agent
    python analysis.py admm    -> runs all tests with the ADMM agent
    python analysis.py plot    -> makes the plots from both result tables

Everything is saved in the folder analysis_output/.
"""
import sys
import os
import io
import csv
import asyncio
import contextlib
import statistics
from copy import deepcopy

import networkx as nx
from mango import AgentAddress, create_tcp_container, activate, custom_topology, per_node

from src.sim_environment.devices.ideal import IdealDevice, IdealLoadState, IdealBatteryState, IdealFuelCellState
from src.sim_environment.optimization_problem import SchedulingProblem
from src.sim_environment.pyomo_solver import ED_solve
from src.sim_environment.messages import SCENARIO_CODEC, SetDoneMsg
from src.agent_setups.HIL_observer import DummyHILObserver
from scenarios.decentral_scenarios import get_test_scenarios

OUT = "analysis_output"
REPEATS = 3
HOST = "127.0.0.1"
port = 6000  # every run gets new ports


# ------------------------------------
# Test problems
# ------------------------------------
def make_problem(n_groups, n_steps):
    # n_groups copies of the scenario 0 devices (load, battery, fuel cell)
    base = [30, 20, 10, 0, -10, -20, -30, -40, -50, 0]
    target = [base[t % 10] * n_groups for t in range(n_steps)]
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
    if kind == "star":
        return nx.star_graph(n - 1)
    if kind == "complete":
        return nx.complete_graph(n)


def central_cost(problem, target):
    _, cost = ED_solve(problem.devices, [True] * len(problem.devices), target, problem.c_dev)
    return cost


def plan_cost(problem, schedules):
    # operating cost + deviation cost of a plan
    cost = 0
    for t in range(len(problem.target)):
        total = 0
        for i, device in enumerate(problem.devices):
            total += schedules[i][t]
            cost += device.c_op * abs(schedules[i][t])
        cost += problem.c_dev * abs(problem.target[t] - total)
    return cost


# ------------------------------------
# Running the agents once
# ------------------------------------
async def run_agents(Agent, problem, topology, step_time_s, seed, only_first_plan):
    global port
    port += 2
    n = len(problem.devices)

    obs_container = create_tcp_container(addr=(HOST, port), codec=SCENARIO_CODEC)
    con_addresses = [AgentAddress((HOST, port + 1), f"con_{i}") for i in range(n)]
    obs = DummyHILObserver(con_addresses, step_time_s, problem, seed)
    obs_container.register(obs, suggested_aid="Observer")

    con_container = create_tcp_container(addr=(HOST, port + 1), codec=SCENARIO_CODEC)
    agents = []
    for i in range(n):
        agent = Agent(AgentAddress((HOST, port), "Observer"), deepcopy(problem.devices[i]), problem.target, problem.c_dev)
        con_container.register(agent, suggested_aid=f"con_{i}")
        agents.append(agent)
    for i, node in enumerate(per_node(custom_topology(topology))):
        node.add(agents[i])

    async with activate(obs_container, con_container):
        if only_first_plan:
            # stop as soon as every agent has its first schedule
            await obs.wait_for_agents_ready()
            await asyncio.sleep(0.05)
            for address in con_addresses:
                await obs.send_message(SetDoneMsg(), address)
            await asyncio.gather(*[a.done for a in agents])
        else:
            await asyncio.gather(obs.start_syncing(), obs.done, *[a.done for a in agents])
    return obs, agents


def run(Agent, problem, topology, step_time_s=0.2, seed=0, only_first_plan=True):
    # the observer changes the devices while it runs, so it gets a copy of the problem;
    # the agents print a lot, so we hide their output here
    with contextlib.redirect_stdout(io.StringIO()):
        obs, agents = asyncio.run(run_agents(Agent, deepcopy(problem), topology, step_time_s, seed, only_first_plan))
    return obs, agents


def first_plan_row(Agent, test, x, problem, topology):
    # one row of the result table for the first plan
    obs, agents = run(Agent, problem, topology)
    leader = [a for a in agents if a.parent is None][0]
    messages = [a.sent_messages for a in agents]
    return {
        "test": test, "x": x,
        "cost": plan_cost(problem, obs.controller_schedules),
        "central": central_cost(problem, problem.target),
        "time": leader.last_plan_time,
        "messages": sum(messages),
        "max_messages": max(messages),
        "iterations": getattr(leader, "last_iterations", None),
    }


# ------------------------------------
# All tests for one agent
# ------------------------------------
def run_tests(agent_type):
    if agent_type == "agg":
        from src.agent_setups.aggregating_agent import DecentralAgent as Agent
        step_time_s = 0.2
    else:
        from src.agent_setups import decentral_agent
        from src.agent_setups.decentral_agent import DecentralAgent as Agent
        step_time_s = 6.0

    rows = []
    scenarios = get_test_scenarios()

    # 1. the given scenarios: quality, time, messages
    for nr, (problem, topology) in enumerate(scenarios):
        for _ in range(REPEATS):
            rows.append(first_plan_row(Agent, "scenario", nr, problem, topology))
        print("scenario", nr, "done")

    # 2. more devices (ring)
    for n_groups in [1, 2, 3, 4, 5]:
        for _ in range(REPEATS):
            rows.append(first_plan_row(Agent, "devices", 3 * n_groups, make_problem(n_groups, 10), make_topology("ring", 3 * n_groups)))
        print(3 * n_groups, "devices done")

    # 3. longer targets (3 devices, ring)
    for n_steps in [5, 10, 20, 40]:
        for _ in range(REPEATS):
            rows.append(first_plan_row(Agent, "steps", n_steps, make_problem(1, n_steps), make_topology("ring", 3)))
        print(n_steps, "steps done")

    # 4. other topologies (9 devices)
    for kind in ["line", "ring", "star", "complete"]:
        for _ in range(REPEATS):
            rows.append(first_plan_row(Agent, "topology", kind, make_problem(3, 10), make_topology(kind, 9)))
        print(kind, "done")

    # 5. ADMM only: parameters, scenario 1
    if agent_type == "admm":
        problem, topology = scenarios[1]
        for rho in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
            decentral_agent.RHO = rho
            rows.append(first_plan_row(Agent, "rho", rho, problem, topology))
        decentral_agent.RHO = 0.5
        for tolerance in [0.1, 0.01, 0.001]:
            decentral_agent.TOLERANCE = tolerance
            rows.append(first_plan_row(Agent, "tolerance", tolerance, problem, topology))
        decentral_agent.TOLERANCE = 0.01
        # convergence: stop ADMM after k iterations and look at the cost
        for k in [5, 10, 20, 30, 40, 50, 60, 70, 80]:
            decentral_agent.MAX_ITER = k
            rows.append(first_plan_row(Agent, "convergence", k, problem, topology))
        decentral_agent.MAX_ITER = 200
        print("parameters done")

    # 6. full runs with a random target (+-20 %), compared with the best plan in hindsight
    for nr, (problem, topology) in enumerate(scenarios):
        problem.max_rel_rand = 0.2
        for seed in range(5):
            obs, agents = run(Agent, problem, topology, step_time_s, seed, only_first_plan=False)
            with contextlib.redirect_stdout(io.StringIO()):
                obs.evaluate()
            devices, powers = obs.get_devices_and_powers()
            _, device_costs, deviation_costs, _ = obs.final_problem.get_cumulative_by_timestep(powers)
            rows.append({
                "test": f"noisy{nr}", "x": seed,
                "cost": sum(device_costs) + sum(deviation_costs),
                "central": central_cost(problem, obs.randomized_target),
            })
        print("noisy scenario", nr, "done")

    os.makedirs(OUT, exist_ok=True)
    names = ["test", "x", "cost", "central", "time", "messages", "max_messages", "iterations"]
    with open(f"{OUT}/{agent_type}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {OUT}/{agent_type}.csv")


# ------------------------------------
# Plots
# ------------------------------------
def read_rows(agent_type, test):
    with open(f"{OUT}/{agent_type}.csv") as f:
        return [r for r in csv.DictReader(f) if r["test"] == test]


def gap(row):
    # how many % more expensive than the central solution
    return (float(row["cost"]) / float(row["central"]) - 1) * 100


def mean_by_x(rows, key):
    # average the repeated runs that have the same x
    xs = []
    for r in rows:
        if r["x"] not in xs:
            xs.append(r["x"])
    means = [statistics.mean(float(r[key]) for r in rows if r["x"] == x) for x in xs]
    return xs, means


def make_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 20, "lines.linewidth": 4, "lines.markersize": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    AGG, ADMM = "#8C8C8C", "#1D63AE"   # grey = aggregating, blue = ADMM

    # summary table in the console
    for agent_type in ["agg", "admm"]:
        for nr in ["0", "1"]:
            rows = [r for r in read_rows(agent_type, "scenario") if r["x"] == nr]
            times = [float(r["time"]) for r in rows]
            print(f"{agent_type} scenario {nr}: gap {gap(rows[0]):.2f} %, time {statistics.mean(times):.3f} s "
                  f"(spread {statistics.stdev(times):.3f}), messages {rows[0]['messages']} "
                  f"(busiest agent {rows[0]['max_messages']}), iterations {rows[0]['iterations']}")
        for nr in ["0", "1"]:
            rows = read_rows(agent_type, f"noisy{nr}")
            print(f"{agent_type} noisy scenario {nr}: {statistics.mean(gap(r) for r in rows):.2f} % more than hindsight")

    # 1. convergence
    rows = read_rows("admm", "convergence")
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot([int(r["x"]) for r in rows], [gap(r) for r in rows], "o-", color=ADMM)
    ax.axhline(1, color=AGG, linestyle="--", linewidth=2.5)
    ax.set_xlabel("ADMM iterations (stopped after)")
    ax.set_ylabel("gap to optimum [%]")
    fig.tight_layout(); fig.savefig(f"{OUT}/convergence.png", dpi=150); plt.close(fig)

    # 2. more devices: time
    fig, ax = plt.subplots(figsize=(13, 5))
    for agent_type, color, name in [("admm", ADMM, "ADMM"), ("agg", AGG, "Aggregating")]:
        xs, times = mean_by_x(read_rows(agent_type, "devices"), "time")
        ax.plot([int(x) for x in xs], times, "o-", color=color, label=name)
    ax.set_xlabel("number of devices"); ax.set_ylabel("time per plan [s]"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/scalability.png", dpi=150); plt.close(fig)

    # 3. topology: busiest agent
    xs, busiest = mean_by_x(read_rows("admm", "topology"), "max_messages")
    fig, ax = plt.subplots(figsize=(13, 5))
    bars = ax.bar(xs, busiest, color=ADMM, width=0.6)
    for b, v in zip(bars, busiest):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.0f}", ha="center", fontweight="bold")
    ax.set_ylabel("messages of the\nbusiest agent (ADMM)")
    fig.tight_layout(); fig.savefig(f"{OUT}/topology.png", dpi=150); plt.close(fig)

    # 4. rho
    rows = read_rows("admm", "rho")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    labels = [r["x"] for r in rows]
    a1.plot(labels, [int(r["iterations"]) for r in rows], "o-", color=ADMM)
    a1.set_title("iterations"); a1.set_xlabel("ρ")
    a2.plot(labels, [gap(r) for r in rows], "o-", color=ADMM)
    a2.set_title("gap to optimum [%]"); a2.set_xlabel("ρ")
    fig.tight_layout(); fig.savefig(f"{OUT}/rho.png", dpi=150); plt.close(fig)

    # 5. random target
    fig, ax = plt.subplots(figsize=(13, 5))
    for i, (agent_type, color, name) in enumerate([("agg", AGG, "Aggregating"), ("admm", ADMM, "ADMM")]):
        values = [statistics.mean(gap(r) for r in read_rows(agent_type, f"noisy{nr}")) for nr in [0, 1]]
        bars = ax.bar([nr + (i - 0.5) * 0.34 for nr in [0, 1]], values, 0.34, color=color, label=name)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f} %", ha="center", fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["scenario 0", "scenario 1"])
    ax.set_ylabel("extra cost vs.\nbest plan [%]"); ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{OUT}/random_target.png", dpi=150); plt.close(fig)
    print(f"plots saved in {OUT}/")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ["agg", "admm", "plot"]:
        print("use: python analysis.py agg | admm | plot")
    elif sys.argv[1] == "plot":
        make_plots()
    else:
        run_tests(sys.argv[1])
