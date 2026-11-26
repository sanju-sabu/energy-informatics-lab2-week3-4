from mango import Agent, sender_addr
from src.sim_environment.optimization_problem import SchedulingProblem
from copy import deepcopy
from src.sim_environment.pyomo_solver import ED_solve
import asyncio
from itertools import compress

from src.sim_environment.messages import (
    TargetUpdateMsg,
    SetDoneMsg,
    SetScheduleMsg,
    NotifyReadyRequestMsg,
    NotifyReadyMsg,
    StateRequestMsg,
    StateReplyMsg,
)


class DecentralAgent(Agent):
    def __init__(self, device_address, device, target, c_dev):
        super().__init__()
        self.device_address = device_address
        self.device = device
        self.target = deepcopy(target)
        self.c_dev = c_dev

        self.device_schedule = [0] * len(target)

        # various futures objects for control flow
        self.init_schedule_done = asyncio.Future()
        self.done = asyncio.Future()
        self.state_request_fut = asyncio.Future()

        # for dumb testing
        self.counter = 0

    def on_register(self):
        pass

    def on_start(self):
        print(f"{self.aid} at: {self.addr}")
        print(f"{self.aid} neighbors: {self.neighbors()}")
        self.schedule_instant_task(self.create_initial_schedule())

    # ------------------------------------
    # All about message handling
    # ------------------------------------
    def handle_message(self, content, meta):
        # dispatch incoming messages, add handlers for your algorithm's messages here
        sender = sender_addr(meta)

        if isinstance(content, SetDoneMsg):
            self.done.set_result(True)

        if isinstance(content, TargetUpdateMsg):
            self.schedule_instant_task(self.handle_target_update(content, meta))

        if isinstance(content, NotifyReadyRequestMsg):
            self.schedule_instant_task(self.handle_ready_request(sender))

        if isinstance(content, StateReplyMsg):
            self.schedule_instant_task(self.handle_state_reply(content))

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
    TODO:
    - Call your schedule solver here and save the initial schedule.
    - Add messages to handle_message as necessary for your chosen algorithm.
    """

    async def create_initial_schedule(self):
        self.device_schedule = await self.solve_ED_decentral(self.target)
        self.init_schedule_done.set_result(True)

    async def solve_ED_decentral(self, target):
        # something deliberately stupid just to see
        # that each agent sets things on the correct device
        # TODO: Implement a proper solver :)
        self.counter += 1
        if self.device.state.p_max > 0:
            return [self.device.state.p_max - self.counter] * len(target)
        else:
            return [self.device.state.p_min + self.counter] * len(target)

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
        await self.get_device_state()
        new_schedule = await self.solve_ED_decentral(remaining_target)
        self.device_schedule[t:] = new_schedule
        await self.update_device_schedule()
