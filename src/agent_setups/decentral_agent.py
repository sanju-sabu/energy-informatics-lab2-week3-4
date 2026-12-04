"""
DecentralAgent: Sharing ADMM (Boyd, Section 7.3) with a coordinator.

Problem (sharing problem 7.11, see hint in session3_4.pdf):
    minimize   sum_i f_i(x_i)  +  g( sum_i x_i )
    x_i = power schedule of device i over all time steps
    f_i = sum_t c_op * |x_i(t)|  + the device constraints
    g   = c_dev * sum_t |P_target(t) - sum_i x_i(t)|

Every agent solves ONLY the problem of its own device (x-update).
The leader (smallest ID, same election as the aggregating agent) is the coordinator:
it only gets the sum of all x and does the z- and u-update with a fixed rho.

One ADMM iteration k:
  1. leader sends w = zbar - xbar - u down the tree                  (XUpdateMsg)
  2. every agent:  x = argmin f_i(x) + rho/2 * sum_t (x(t) - x_old(t) - w(t))^2
  3. the sums of all x travel up the tree to the leader              (XSumMsg)
  4. leader:       xbar = sum / N
                   zbar = P/N + S_{c_dev/rho}(u + xbar - P/N)
                   u    = u + xbar - zbar
  5. converged -> leader sends final=True, every agent uses its x as schedule
     otherwise -> next iteration
"""
from mango import Agent, sender_addr
from mango.messages.codecs import json_serializable
from dataclasses import dataclass
from copy import deepcopy
import asyncio
import time
import pyomo.environ as pyo

from src.sim_environment.pyomo_solver import add_device_constraints, p_name, c_name
from src.sim_environment.messages import (
    SCENARIO_CODEC,
    TargetUpdateMsg,
    SetDoneMsg,
    SetScheduleMsg,
    NotifyReadyRequestMsg,
    NotifyReadyMsg,
    StateRequestMsg,
    StateReplyMsg,
)

# ------------------------------------
# ADMM parameters
# ------------------------------------
RHO = 0.5          # fixed penalty parameter rho
TOLERANCE = 0.01   # stop when the residuals are below this (power units)
MAX_ITER = 200     # stop at the latest after this many iterations

# min-ID flooding has no termination detection: before the first plan,
# every agent waits this long so the election and the tree are finished
ELECTION_WAIT_S = 0.5


# ------------------------------------
# Messages
# ------------------------------------
@json_serializable
@dataclass
class LeaderMsg:
    # the smallest agent number the sender currently knows
    leader_id: int


SCENARIO_CODEC.add_serializer(*LeaderMsg.__serializer__())


@json_serializable
@dataclass
class ChildMsg:
    # True: "I am your child now", False: "I am not your child anymore"
    is_child: bool


SCENARIO_CODEC.add_serializer(*ChildMsg.__serializer__())


@json_serializable
@dataclass
class XUpdateMsg:
    # t: round (time step) this belongs to, -1 = initial plan
    t: int
    # k: ADMM iteration number
    k: int
    # w = zbar - xbar - u, one value per time step (the same for every agent)
    w: list[float]
    # True: ADMM is finished, use your last x as your schedule
    final: bool


SCENARIO_CODEC.add_serializer(*XUpdateMsg.__serializer__())


@json_serializable
@dataclass
class XSumMsg:
    t: int
    k: int
    # sum of the x of me and of everyone below me in the tree
    x_sum: list[float]
    # how many agents are in this sum
    count: int
    # their operating cost (only to print the total cost at the leader)
    op_cost: float


SCENARIO_CODEC.add_serializer(*XSumMsg.__serializer__())


# ------------------------------------
# ADMM math
# ------------------------------------
def local_x_update(device, v, rho):
    """
    x-update of one agent: the single-device ED model plus a quadratic penalty
        x = argmin  sum_t c_op * |x(t)|  +  rho/2 * sum_t (x(t) - v(t))^2
    """
    n_steps = len(v)

    # +1 dummy step, like ED_solve, so the battery can reach its final state of charge
    model = pyo.ConcreteModel()
    model = add_device_constraints(model, device, n_steps + 1, 0)
    p = getattr(model, p_name(0))   # power p[t]
    c = getattr(model, c_name(0))   # operating cost c[t] = c_op * |p[t]|

    operating_cost = sum(c[t] for t in range(n_steps))
    penalty = (rho / 2) * sum((p[t] - v[t]) ** 2 for t in range(n_steps))
    model.goal = pyo.Objective(expr=operating_cost + penalty, sense=pyo.minimize)

    # appsi_highs rejects quadratic objectives, "highs" does not
    pyo.SolverFactory("highs").solve(model)

    x = [pyo.value(p[t]) for t in range(n_steps)]
    op_cost = sum(pyo.value(c[t]) for t in range(n_steps))
    return x, op_cost


def soft_threshold(a, kappa):
    # S_kappa(a): move a towards 0 by kappa, stop at 0
    if a > kappa:
        return a - kappa
    if a < -kappa:
        return a + kappa
    return 0.0


class DecentralAgent(Agent):
    def __init__(self, device_address, device, target, c_dev):
        super().__init__()
        self.device_address = device_address
        self.device = device
        self.target = deepcopy(target)
        self.c_dev = c_dev

        self.device_schedule = [0] * len(target)

        # leader election
        self.my_id = None
        self.leader_id = None
        self.parent = None
        self.children = []

        # ADMM: my own latest x_i
        self.x = []
        # newest round t I work on, older rounds are ignored
        self.current_t = -1
        # my own result per (t, k): (x, op_cost)
        self.my_results = {}
        # the XSumMsg of my children per (t, k)
        self.child_sums = {}
        # newest round whose final plan I already use
        self.latest_plan_t = None
        # one future per round t: done when my device state for round t is fresh
        self.state_ready = {}

        # leader only: the shared ADMM variables of the current round
        self.xbar = []
        self.zbar = []
        self.u = []
        self.round_start_time = {}
        # leader only: how long each round took (analysis: run-time)
        self.round_durations = {}
        # leader only: total cost after every iteration, per round (analysis: convergence)
        self.cost_history = {}

        # analysis: how many messages this agent sent
        self.sent_messages = 0

        # various futures objects for control flow
        self.init_schedule_done = asyncio.Future()
        self.done = asyncio.Future()
        self.state_request_fut = asyncio.Future()

    def send(self, msg, receiver):
        # all algorithm messages go through here so we can count them
        self.sent_messages += 1
        self.schedule_instant_message(msg, receiver)

    # ------------------------------------
    # Leader election: smallest ID wins, parents form a tree
    # ------------------------------------
    def on_register(self):
        # "con_2" -> 2
        self.my_id = int(self.aid.split("_")[1])
        self.leader_id = self.my_id

    def on_start(self):
        print(f"{self.aid} neighbors: {[n.aid for n in self.neighbors()]}")
        self.send_leader_to_neighbors()

    def send_leader_to_neighbors(self):
        for neighbor in self.neighbors():
            self.send(LeaderMsg(self.leader_id), neighbor)

    def handle_leader_msg(self, content, sender):
        if content.leader_id < self.leader_id:
            self.leader_id = content.leader_id
            old_parent = self.parent
            self.parent = sender
            self.send_leader_to_neighbors()
            if old_parent != self.parent:
                if old_parent is not None:
                    self.send(ChildMsg(False), old_parent)
                self.send(ChildMsg(True), self.parent)

    def handle_child_msg(self, content, sender):
        if content.is_child:
            self.children.append(sender)
        elif sender in self.children:
            self.children.remove(sender)

    def is_leader(self):
        return self.parent is None

    # ------------------------------------
    # Message dispatch
    # ------------------------------------
    def handle_message(self, content, meta):
        sender = sender_addr(meta)

        if isinstance(content, SetDoneMsg):
            print(f"{self.aid}: sent {self.sent_messages} messages")
            self.done.set_result(True)

        if isinstance(content, TargetUpdateMsg):
            self.schedule_instant_task(self.handle_target_update(content, meta))

        if isinstance(content, NotifyReadyRequestMsg):
            self.schedule_instant_task(self.start_after_election())
            self.schedule_instant_task(self.handle_ready_request(sender))

        if isinstance(content, StateReplyMsg):
            self.schedule_instant_task(self.handle_state_reply(content))

        if isinstance(content, LeaderMsg):
            self.handle_leader_msg(content, sender)

        if isinstance(content, ChildMsg):
            self.handle_child_msg(content, sender)

        if isinstance(content, XUpdateMsg):
            self.schedule_instant_task(self.handle_x_update(content))

        if isinstance(content, XSumMsg):
            self.handle_x_sum(content)

    async def start_after_election(self):
        # give the election time to finish, then start the initial plan (round -1);
        # the device states from the start are known, so round -1 needs no state request
        await asyncio.sleep(ELECTION_WAIT_S)
        self.get_state_ready(-1).set_result(True)
        if self.is_leader():
            self.start_round(-1)

    def get_state_ready(self, t):
        if t not in self.state_ready:
            self.state_ready[t] = asyncio.Future()
        return self.state_ready[t]

    # ------------------------------------
    # Leader (coordinator): start a round, z- and u-update
    # ------------------------------------
    def start_round(self, t):
        self.current_t = t
        self.round_start_time[t] = time.perf_counter()
        self.cost_history[t] = []

        # every round starts from zero
        n = len(self.target[max(t, 0):])
        self.xbar = [0.0] * n
        self.zbar = [0.0] * n
        self.u = [0.0] * n

        self.send_x_update(t, 0, final=False)

    def send_x_update(self, t, k, final):
        w = []
        for step in range(len(self.zbar)):
            w.append(self.zbar[step] - self.xbar[step] - self.u[step])
        # the leader handles its own message like everyone else
        self.schedule_instant_task(self.handle_x_update(XUpdateMsg(t, k, w, final)))

    def leader_step(self, t, k, x_sum, count, op_cost):
        if t != self.current_t:
            return  # an older round, a newer target already arrived

        target = self.target[max(t, 0):]
        n_agents = count

        # xbar-update
        self.xbar = [x_sum[step] / n_agents for step in range(len(target))]

        # z-update (closed form for each time step)
        zbar_old = self.zbar
        self.zbar = []
        for step in range(len(target)):
            p_per_agent = target[step] / n_agents
            a = self.u[step] + self.xbar[step] - p_per_agent
            self.zbar.append(p_per_agent + soft_threshold(a, self.c_dev / RHO))

        # u-update
        for step in range(len(target)):
            self.u[step] = self.u[step] + self.xbar[step] - self.zbar[step]

        # total cost of the current x of all agents
        deviation_cost = 0
        for step in range(len(target)):
            deviation_cost += self.c_dev * abs(target[step] - x_sum[step])
        total_cost = op_cost + deviation_cost
        self.cost_history[t].append(total_cost)

        # residuals: do the agents agree (primal) and does zbar still move (dual)?
        primal = 0
        dual = 0
        for step in range(len(target)):
            primal = max(primal, abs(n_agents * (self.xbar[step] - self.zbar[step])))
            dual = max(dual, abs(n_agents * (self.zbar[step] - zbar_old[step])))

        if (primal < TOLERANCE and dual < TOLERANCE) or k + 1 >= MAX_ITER:
            duration = time.perf_counter() - self.round_start_time[t]
            self.round_durations[t] = duration
            print(f"t={t}: ADMM {k + 1} iterations, cost = {total_cost:.1f}, took {duration:.3f} s")
            self.send_x_update(t, k + 1, final=True)
        else:
            self.send_x_update(t, k + 1, final=False)

    # ------------------------------------
    # Every agent: x-update and sending the sums up the tree
    # ------------------------------------
    async def handle_x_update(self, msg):
        # wait until my device state for this round is fresh
        await self.get_state_ready(msg.t)

        if msg.t < self.current_t:
            return  # an older round, ignore it
        self.current_t = msg.t

        # pass the message on to my children
        for child in self.children:
            self.send(msg, child)

        if msg.final:
            self.use_schedule(msg.t)
            return

        # x_old: my x from the last iteration, zeros in the first iteration
        n = len(msg.w)
        if msg.k == 0:
            x_old = [0.0] * n
        else:
            x_old = self.x
        v = [x_old[step] + msg.w[step] for step in range(n)]
        self.x, op_cost = local_x_update(self.device, v, RHO)

        self.my_results[(msg.t, msg.k)] = (self.x, op_cost)
        self.try_send_sum_up(msg.t, msg.k)

    def handle_x_sum(self, content):
        key = (content.t, content.k)
        if key not in self.child_sums:
            self.child_sums[key] = []
        self.child_sums[key].append(content)
        self.try_send_sum_up(content.t, content.k)

    def try_send_sum_up(self, t, k):
        key = (t, k)
        # wait for my own x and for the sums of all my children
        if key not in self.my_results:
            return
        reports = self.child_sums.get(key, [])
        if len(reports) < len(self.children):
            return

        x, op_cost = self.my_results.pop(key)
        self.child_sums.pop(key, None)

        x_sum = list(x)
        count = 1
        for report in reports:
            for step in range(len(x_sum)):
                x_sum[step] += report.x_sum[step]
            count += report.count
            op_cost += report.op_cost

        if self.is_leader():
            self.leader_step(t, k, x_sum, count, op_cost)
        else:
            self.send(XSumMsg(t, k, x_sum, count, op_cost), self.parent)

    def use_schedule(self, t):
        if self.latest_plan_t is not None and t < self.latest_plan_t:
            return
        self.latest_plan_t = t

        start = max(t, 0)
        self.device_schedule[start:] = self.x

        if not self.init_schedule_done.done():
            self.init_schedule_done.set_result(True)
        else:
            self.schedule_instant_task(self.update_device_schedule())

    # ------------------------------------
    # Observer communication (from the template)
    # ------------------------------------
    async def handle_target_update(self, content, meta):
        self.target[content.t] = content.value
        remaining_target = self.target[content.t:]
        await self.reschedule(remaining_target, content.t)

    async def handle_ready_request(self, sender):
        await self.init_schedule_done
        await self.update_device_schedule()
        msg = NotifyReadyMsg()
        await self.send_message(msg, sender)

    async def handle_state_reply(self, content):
        self.device.state = content.state
        if not self.state_request_fut.done():
            self.state_request_fut.set_result(True)

    async def update_device_schedule(self):
        msg = SetScheduleMsg(self.device_schedule)
        self.schedule_instant_message(msg, self.device_address)

    async def get_device_state(self):
        if self.state_request_fut.done():
            self.state_request_fut = asyncio.Future()
        msg = StateRequestMsg()
        await self.send_message(msg, self.device_address)
        await self.state_request_fut

    """
    Rescheduling: get the fresh device state for round t,
    then the leader starts ADMM again for the remaining target.
    """

    async def reschedule(self, remaining_target, t):
        await self.get_device_state()
        self.get_state_ready(t).set_result(True)
        if self.is_leader():
            self.start_round(t)
