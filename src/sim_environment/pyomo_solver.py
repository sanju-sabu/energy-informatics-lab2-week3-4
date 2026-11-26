# import both here to save a headache below
from src.sim_environment.devices.ideal import *

from src.sim_environment.devices.hil import IdealBatteryState as HILBatteryState
from src.sim_environment.devices.hil import IdealLoadState as HILLoadState
from src.sim_environment.devices.hil import IdealFuelCellState as HILFuelState

from src.sim_environment.optimization_problem import SchedulingProblem
import logging
import pyomo.environ as pyo
from itertools import compress, product
from copy import deepcopy

def is_battery(obj):
    return isinstance(obj, IdealBatteryState) or isinstance(obj, HILBatteryState)

def is_load(obj):
    return isinstance(obj, IdealLoadState) or isinstance(obj, HILLoadState)

def is_fuel_cell(obj):
    return isinstance(obj, IdealFuelCellState) or isinstance(obj, HILFuelState)


def p_name(device_number):
    return f"p_{device_number}"


def c_name(device_number):
    return f"c_{device_number}"


def p_abs_name(device_number):
    return f"p_abs_{device_number}"


def const_list_name(device_number):
    return f"constraints_{device_number}"


def add_device_constraints(model, device, n_steps, device_number):
    # add the power variable
    p_var = pyo.Var(
        range(n_steps),
        domain=pyo.Reals,
        bounds=(device.state.p_min, device.state.p_max),
        initialize=0,
    )
    setattr(model, p_name(device_number), p_var)

    const_list = pyo.ConstraintList()
    setattr(model, const_list_name(device_number), const_list)

    # add constraints from state
    # sets necessary variables with getattr/setattr and its device_number
    if is_load(device.state):
        add_state_constraint = add_load_state_constraints
    elif is_battery(device.state):
        add_state_constraint = add_battery_state_constraints
    elif is_fuel_cell(device.state):
        add_state_constraint = add_fuel_cell_state_constraints
    else:
        logging.error(
            f"Tried adding constraints for unknown state type {type(device.state)}"
        )

    model = add_state_constraint(device.state, model, n_steps, device_number)

    # add cost constraint
    c_var = pyo.Var(range(n_steps), domain=pyo.NonNegativeReals, initialize=0)
    setattr(model, c_name(device_number), c_var)

    p_abs_var = pyo.Var(range(n_steps), domain=pyo.NonNegativeReals)
    setattr(model, p_abs_name(device_number), p_abs_var)

    pn = p_name(device_number)
    cl = const_list_name(device_number)
    p_var = getattr(model, pn)
    const_list = getattr(model, cl)

    for t in range(n_steps):
        # NOTE: this abs construction works only because we are minimizing costs!
        const_list.add(expr=p_abs_var[t] >= p_var[t])
        const_list.add(expr=p_abs_var[t] >= -p_var[t])
        const_list.add(expr=c_var[t] == p_abs_var[t] * device.c_op)

    setattr(model, pn, p_var)
    setattr(model, cl, const_list)
    return model


def add_load_state_constraints(load_state, model, n_steps, device_number):
    # don't need to add anything because bounds keep the range in check already
    return model


def add_fuel_cell_state_constraints(fuel_state, model, n_steps, device_number):
    pn = p_name(device_number)
    cl = const_list_name(device_number)
    p_var = getattr(model, pn)
    const_list = getattr(model, cl)

    # add fuel amount variable
    def fuel_var_name(device_number):
        return f"fuel_{device_number}"

    fuel_var = pyo.Var(
        range(n_steps),
        domain=pyo.NonNegativeReals,
        bounds=(0, fuel_state.fuel_amount),
    )
    setattr(model, fuel_var_name(device_number), fuel_var)

    # initial rate of change constraint from p_prev(!)
    const_list.add(expr=p_var[0] <= fuel_state.p_prev + fuel_state.change_max)
    const_list.add(expr=p_var[0] >= fuel_state.p_prev - fuel_state.change_max)
    
    for t in range(n_steps - 2):
        # fuel evolution constraint
        const_list.add(expr=fuel_var[t + 1] == fuel_var[t] - p_var[t])

        # rate of change constraint
        const_list.add(expr=p_var[t + 1] <= p_var[t] + fuel_state.change_max)
        const_list.add(expr=p_var[t + 1] >= p_var[t] - fuel_state.change_max)

    for t in range(n_steps):
        # no magic with fuel
        const_list.add(expr=fuel_var[t] >= p_var[t])

    # initial fuel value
    const_list.add(expr=fuel_var[0] == fuel_state.fuel_amount)

    setattr(model, pn, p_var)
    setattr(model, cl, const_list)
    return model


def add_battery_state_constraints(bat_state, model, n_steps, device_number):
    pn = p_name(device_number)
    cl = const_list_name(device_number)
    p_var = getattr(model, pn)
    const_list = getattr(model, cl)
    setattr(model, const_list_name(device_number), const_list)

    # add battery level variable
    def bat_var_name(device_number):
        return f"bat_level_{device_number}"

    bat_var = pyo.Var(
        range(n_steps),
        domain=pyo.NonNegativeReals,
        bounds=(0, bat_state.size),
    )
    setattr(model, bat_var_name(device_number), bat_var)

    # soc evolution
    for t in range(n_steps - 1):
        const_list.add(expr=bat_var[t + 1] == bat_var[t] - p_var[t])

    # initial and final energy
    const_list.add(expr=bat_var[0] == bat_state.soc * bat_state.size)
    const_list.add(expr=bat_var[n_steps-1] == bat_state.final_soc * bat_state.size)

    setattr(model, pn, p_var)
    setattr(model, cl, const_list)
    return model


def add_problem_constraints(model, problem):
    n_steps = len(problem.target)
    p_vars = []
    for i, _ in enumerate(problem.devices):
        p_vars.append(getattr(model, p_name(i)))

    model.problem_constraints = pyo.ConstraintList()
    model.p_total = pyo.Var(range(n_steps), domain=pyo.Reals)

    model.problem_cost = pyo.Var(
        range(n_steps), domain=pyo.NonNegativeReals, initialize=0
    )

    model.p_abs_diff = pyo.Var(
        range(n_steps), domain=pyo.NonNegativeReals, initialize=0
    )

    for t in range(n_steps-1):
        model.problem_constraints.add(
            expr=model.p_total[t] == sum([p[t] for p in p_vars])
        )
        # NOTE: this abs construction works only because we are minimizing costs!
        model.problem_constraints.add(
            expr=model.p_abs_diff[t] >= (model.p_total[t] - problem.target[t])
        )
        model.problem_constraints.add(
            expr=model.p_abs_diff[t] >= -(model.p_total[t] - problem.target[t])
        )
        model.problem_constraints.add(
            expr=model.problem_cost[t] == model.p_abs_diff[t] * problem.c_dev
        )

    return model


def get_pyomo_model(problem):
    n_steps = len(problem.target)

    model = pyo.ConcreteModel()
    c_vars = []

    # constraints
    for i, device in enumerate(problem.devices):
        model = add_device_constraints(model, device, n_steps, i)
        c_vars.append(getattr(model, c_name(i)))
    model = add_problem_constraints(model, problem)

    oi = []
    for c in c_vars:
        oi.append(sum(c[t] for t in range(n_steps-1)))

    oi.append(sum(model.problem_cost[t] for t in range(n_steps-1)))
    o = sum(oi)

    # o = sum(
    #     [
    #         model.c_0[t] + model.c_1[t] + model.c_2[t] + model.problem_cost[t]
    #         for t in range(n_steps)
    #     ]
    # )

    model.goal = pyo.Objective(expr=o, sense=pyo.minimize)

    return model


def ED_solve(devices, committed_units, target, c_dev):
    updated_devices = deepcopy(devices)
    for i, used in enumerate(committed_units):
        if not used:
            updated_devices[i].state.p_min = 0
            updated_devices[i].state.p_max = 0

    # copy the target: the dummy step appended below must not change the caller's list
    p = SchedulingProblem(list(target), updated_devices, c_dev, 0.0, None)
    # do some last index shenanigans to get around the 
    # abs value for soc constraint entirely
    p.target.append(0)

    model = get_pyomo_model(p)
    # model.pprint()

    # check all of these are linear
    # for c in model.component_objects(pyo.Constraint):
    #     assert all([c[a].expr.polynomial_degree() == 1 for a in c])
    
    pyo.SolverFactory("appsi_highs").solve(model)
    power_schedules = []

    for i, d in enumerate(p.devices):
        p_var = getattr(model, p_name(i))
        data = list(p_var.extract_values().values())[:-1]
        power_schedules.append(data)

    schedule_cost = pyo.value(model.goal)

    # print(f"Pyomo says total cost is: {pyo.value(model.goal)}")
    # print("Schedules are: ")
    # for i in range(len(power_schedules)):
    #     power_schedules[i] = power_schedules[i][:-1]
    #     print(power_schedules[i])
    return power_schedules, schedule_cost

def UC_solve(devices, target, c_dev):
    # selecting all units as the base case to improve on
    device_commitment_costs = [x.commitment_cost for x in devices]

    min_perm = [True for _ in range(len(devices))]
    min_cost = ED_solve(devices, min_perm, target, c_dev)[1] + sum(device_commitment_costs)
    
    for permutation in product([True, False], repeat=len(devices)):
        perm_devices = list(compress(devices, permutation))
        if not basic_feasibility(perm_devices, target):
            continue

        commitment_cost = sum(list(compress(device_commitment_costs, permutation)))
        _, schedule_cost = ED_solve(devices, permutation, target, c_dev)
        perm_cost = commitment_cost + schedule_cost

        if perm_cost < min_cost:
            min_cost = perm_cost
            min_perm = permutation 

    return min_perm

def basic_feasibility(devices, target):
    for v in target:
        if v < 0 and sum([x.state.p_min for x in devices]) > v:
            return False

        if v > 0 and sum([x.state.p_max for x in devices]) < v:
            return False

    return True