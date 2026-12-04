from mango import Agent, sender_addr
from mango.messages.codecs import json_serializable
from dataclasses import dataclass
from src.sim_environment.optimization_problem import SchedulingProblem
from copy import deepcopy
from src.sim_environment.pyomo_solver import ED_solve
import asyncio
import time
from itertools import compress

from src.sim_environment.devices.abstract import AbstractState
from src.sim_environment.devices.ideal import IdealDevice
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

# min-ID flooding has no termination detection: before the first plan,
# every agent waits this long so the election and the tree are finished
ELECTION_WAIT_S = 0.5


# ------------------------------------
# New message types for the aggregating agent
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
class DeviceInfoMsg:
    # t: the round (time step) this belongs to, -1 = initial plan
    t: int
    # one entry per agent: agent number, device state, operating cost factor
    ids: list[int]
    states: list[AbstractState]
    c_ops: list[float]


SCENARIO_CODEC.add_serializer(*DeviceInfoMsg.__serializer__())


@json_serializable
@dataclass
class ScheduleMsg:
    # t: the round (time step) this plan belongs to, -1 = initial plan
    t: int
    # the leader's plan: schedules[i] belongs to agent number ids[i]
    ids: list[int]
    schedules: list[list[float]]


SCENARIO_CODEC.add_serializer(*ScheduleMsg.__serializer__())


class DecentralAgent(Agent):
    def __init__(self, device_address, device, target, c_dev):
        super().__init__()
        self.device_address = device_address
        self.device = device
        self.target = deepcopy(target)
        self.c_dev = c_dev

        self.device_schedule = [0] * len(target)

        # leader election: filled in on_register, when the agent knows its name
        self.my_id = None
        self.leader_id = None
        # the neighbor that told me about the leader (my way to the leader)
        self.parent = None
        # the neighbors that chose me as their parent
        self.children = []

        # collecting device information (Stage B), kept separately per round t
        self.rounds_started = set()
        self.child_reports = {}

        # newest round whose plan I already use (Stage E)
        self.latest_plan_t = None
        # leader only: when each round started, to measure re-planning time
        self.round_start_time = {}
        # leader only: how long each round took (analysis: run-time)
        self.round_durations = {}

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

    def on_register(self):
        # self.aid is e.g. "con_2" -> my_id = 2
        self.my_id = int(self.aid.split("_")[1])
        # at the start, the smallest number I know is my own
        self.leader_id = self.my_id

    def on_start(self):
        print(f"{self.aid} at: {self.addr}")
        print(f"{self.aid} neighbors: {self.neighbors()}")
        print(f"{self.aid}: my_id = {self.my_id}, leader_id = {self.leader_id}")
        self.send_leader_to_neighbors()

    # ------------------------------------
    # Leader election (smallest ID wins)
    # ------------------------------------
    def send_leader_to_neighbors(self):
        msg = LeaderMsg(self.leader_id)
        for neighbor in self.neighbors():
            self.send(msg, neighbor)

    def handle_leader_msg(self, content, sender):
        if content.leader_id < self.leader_id:
            self.leader_id = content.leader_id
            old_parent = self.parent
            self.parent = sender
            print(f"{self.aid}: leader is now con_{self.leader_id}, parent = {self.parent.aid}")
            self.send_leader_to_neighbors()

            # tell the old and the new parent about the change
            if old_parent != self.parent:
                if old_parent is not None:
                    self.send(ChildMsg(False), old_parent)
                self.send(ChildMsg(True), self.parent)

    def handle_child_msg(self, content, sender):
        if content.is_child:
            self.children.append(sender)
        elif sender in self.children:
            self.children.remove(sender)
        print(f"{self.aid}: children = {[child.aid for child in self.children]}")

    # ------------------------------------
    # Collecting device information at the leader (Stage B)
    # ------------------------------------
    async def start_after_election(self):
        # give the election time to finish, then start the initial plan (round -1)
        await asyncio.sleep(ELECTION_WAIT_S)
        self.start_collection(-1)

    def start_collection(self, t):
        self.rounds_started.add(t)
        if self.parent is None:
            self.round_start_time[t] = time.perf_counter()
        self.try_send_info_up(t)

    def handle_device_info_msg(self, content):
        # store the report under its round t
        if content.t not in self.child_reports:
            self.child_reports[content.t] = []
        self.child_reports[content.t].append(content)
        self.try_send_info_up(content.t)

    def try_send_info_up(self, t):
        # wait until my own round t started and every child has reported for t
        if t not in self.rounds_started:
            return
        reports = self.child_reports.get(t, [])
        if len(reports) < len(self.children):
            return

        # bundle: my own device first, then everything my children sent
        bundle = DeviceInfoMsg(t, [self.my_id], [self.device.state], [self.device.c_op])
        for report in reports:
            bundle.ids.extend(report.ids)
            bundle.states.extend(report.states)
            bundle.c_ops.extend(report.c_ops)
        # this round is finished for me, forget its reports
        self.child_reports.pop(t, None)

        if self.parent is None:
            # no parent: I am the leader and now know every device
            self.leader_solve(bundle)
        else:
            self.send(bundle, self.parent)

    # ------------------------------------
    # The leader solves the central ED problem (Stage C)
    # ------------------------------------
    def leader_solve(self, info):
        # initial plan (t = -1): whole target, otherwise only the steps from t on
        start = max(info.t, 0)
        target = self.target[start:]

        # rebuild one device object per agent from its state and c_op
        devices = []
        for i in range(len(info.ids)):
            devices.append(IdealDevice(info.states[i], info.c_ops[i]))

        # unit commitment is not part of this lab: every device is used
        committed_units = [True] * len(devices)

        schedules, cost = ED_solve(devices, committed_units, target, self.c_dev)

        duration = time.perf_counter() - self.round_start_time.pop(info.t)
        self.round_durations[info.t] = duration
        print(f"t={info.t}: leader planned {len(target)} steps, "
              f"cost = {cost:.1f}, took {duration:.3f} s")

        self.distribute_schedules(info.t, info.ids, schedules)

    # ------------------------------------
    # Sending the plan down the tree (Stage D)
    # ------------------------------------
    def distribute_schedules(self, t, ids, schedules):
        # ignore a plan that is older than the one I already use
        if self.latest_plan_t is not None and t < self.latest_plan_t:
            return
        self.latest_plan_t = t

        # take my own schedule out of the plan, it covers the steps from t on
        my_index = ids.index(self.my_id)
        start = max(t, 0)
        self.device_schedule[start:] = schedules[my_index]

        if not self.init_schedule_done.done():
            # the first plan is my initial schedule -> now I can answer "ready"
            self.init_schedule_done.set_result(True)
        else:
            # a re-plan during the run -> send it to my device right away
            self.schedule_instant_task(self.update_device_schedule())

        # pass the plan on to my children
        msg = ScheduleMsg(t, ids, schedules)
        for child in self.children:
            self.send(msg, child)

    def handle_schedule_msg(self, content):
        self.distribute_schedules(content.t, content.ids, content.schedules)

    # ------------------------------------
    # All about message handling
    # ------------------------------------
    def handle_message(self, content, meta):
        # dispatch incoming messages, add handlers for your algorithm's messages here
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

        if isinstance(content, DeviceInfoMsg):
            self.handle_device_info_msg(content)

        if isinstance(content, ScheduleMsg):
            self.handle_schedule_msg(content)

    async def handle_target_update(self, content, meta):
        self.target[content.t] = content.value
        remaining_target = self.target[content.t :]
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

    # ------------------------------------
    # ------------------------------------
    async def update_device_schedule(self):
        msg = SetScheduleMsg(self.device_schedule)
        self.schedule_instant_message(msg, self.device_address)

    async def get_device_state(self):
        # keep a pending request so overlapping reschedules all receive the reply
        if self.state_request_fut.done():
            self.state_request_fut = asyncio.Future()
        msg = StateRequestMsg()
        await self.send_message(msg, self.device_address)
        await self.state_request_fut

    """
    Implement your rescheduling logic for the agent here.

    Input:
    - <remaining_target> - the updated schedule with the steps already executed being removed.

    i.e. if the initial schedule was [1, 2, 3, 4, 5], then this function will be called with:
    - [1 + r_1, 2, 3, 4, 5],    t=0
    - [2 + r_2, 3, 4, 5],       t=1
    - [3 + r_3, 4, 5],          t=2
    - [4 + r_4, 5],             t=3
    - [5 + r_5],                t=4

    Timing: the observer applies the schedules 0.5 * STEP_TIME_S (run_decentral.py) after
    sending the target update. If your agent is slower, the device runs its old schedule
    for that step and the next update may arrive while you still reschedule, so tag the
    messages of your algorithm with t.
    """

    async def reschedule(self, remaining_target, t):
        # get my device's current state, then start collection round t;
        # the leader re-plans the remaining steps and sends the plan down
        await self.get_device_state()
        self.start_collection(t)