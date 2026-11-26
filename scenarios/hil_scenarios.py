from src.sim_environment.optimization_problem import *
from copy import deepcopy
import sys

#------------------------------
# Other sim params also moved here so they are all in one place!
#------------------------------
# NOTE: switch these two imports to swap between linear devices on python side
# and pure data container devices that get updated from HIL (and do nothing otherwise!)
# from src.sim_environment.devices.hil import *

if len(sys.argv) > 2 and sys.argv[2] == "ideal":
    from src.sim_environment.devices.ideal import *
else:
    from src.sim_environment.devices.hil import *

HIL_IP = "10.51.6.151"
STEP_TIME_S = 0.3
SCENARIO_NR = 0
RNG_SEED = 1

#------------------------------
# Set HIL device specs according to what is running "in hardware" here.
# New controllers still use the same p_min, p_max, soc, etc.
#------------------------------
HIL_LOAD_P_MIN = -2 * 10**6

HIL_FUEL_AMOUNT = 100 * 10**6
HIL_FUEL_P_MAX = 1 * 10**6

HIL_BAT_SIZE = 12000 * 200 
HIL_BAT_SOC_INIT = 0.5
HIL_BAT_P_MIN = -1 * 10**6

# NOTE: We need this assumption to hold for the implemented HIL communication to
# function properly. Asymmetric nominal powers are not covered at the moment.
HIL_BAT_P_MAX = -1 * HIL_BAT_P_MIN


def get_hil_device_specs(c_load, c_fuel, c_bat):
    #------------------------------
    # Make the device objects.
    #------------------------------
    l = IdealDevice(IdealLoadState(HIL_LOAD_P_MIN), c_load)
    b = IdealDevice(IdealBatteryState(HIL_BAT_SIZE, HIL_BAT_SOC_INIT, HIL_BAT_P_MIN, HIL_BAT_P_MAX), c_bat)
    f = IdealDevice(IdealFuelCellState(HIL_FUEL_AMOUNT, HIL_FUEL_P_MAX), c_fuel)

    return [l, deepcopy(l),  b, deepcopy(b), f, deepcopy(f)]


def get_hil_scenarios():
    #-----------------------------------
    # dummy scenario, 100% packet loss rates between agents
    #-----------------------------------
    c_load = 0.5
    c_other = 0.7
    c_dev = 10

    target = [0.9 * 10**4 * x for x in [60, 40, 20, 0, -20, -40, -60, -80, -100, 0, 0, 0, 0]]
    c_dev = 10
    max_rel_rand = 0.1
    devices = get_hil_device_specs(c_load, c_other, c_other)

    p0 = deepcopy(SchedulingProblem(target, devices, c_dev, max_rel_rand))

    adj0 = [
        [0, 1, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0]
    ]
    # device i will stop changing power output after this time step
    # -1 means its never stopped
    d_fail_time0 = [-1, -1, -1, -1, -1 , -1]

    # drop rate for hil device state requests
    hil_drop_rate0 = [0, 0, 0, 0, 0, 0]

    # controller i will stop working after this time step
    # -1 means its never stopped
    c_fail_time0 = [-1, -1, -1, -1, -1 , -1]

    s0 = (STEP_TIME_S, adj0, p0, d_fail_time0, hil_drop_rate0, c_fail_time0)

    #-----------------------------------
    # dummy scenario, no losses
    #-----------------------------------
    c_load = 0.5
    c_other = 0.7
    c_dev = 10

    target = [0.9 * 10**4 * x for x in [60, 40, 20, 0, -20, -40, -60, -80, -100, 0, 0, 0, 0]]
    c_dev = 10
    max_rel_rand = 0.1
    devices = get_hil_device_specs(c_load, c_other, c_other)

    p1 = deepcopy(SchedulingProblem(target, devices, c_dev, max_rel_rand))

    adj1 = [
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0]
    ]

    d_fail_time1 = [-1, -1, -1, -1, -1 , -1]
    hil_drop_rate1 = [-1, -1, -1, -1, -1 , -1]
    c_fail_time1 = [-1, -1, -1, -1, -1 , -1]

    s1 = (STEP_TIME_S, adj1, p1, d_fail_time1, hil_drop_rate1, c_fail_time1)

    #-----------------------------------
    # circle topology with some losses
    #-----------------------------------
    c_load = 0.5
    c_other = 0.7
    c_dev = 10

    target = [0.9 * 10**4 * x for x in [60, 40, 20, 0, -20, -40, -60, -80, -100, 0, 0, 0, 0]]
    c_dev = 10
    max_rel_rand = 0.1
    devices = get_hil_device_specs(c_load, c_other, c_other)

    p2 = deepcopy(SchedulingProblem(target, devices, c_dev, max_rel_rand))

    dr = 0.1
    adj2 = [
        [0, dr, -1, -1, -1, dr],
        [0, 0, dr, -1, -1, -1],
        [0, 0, 0, dr, -1, -1],
        [0, 0, 0, 0, dr, -1],
        [0, 0, 0, 0, 0, dr],
        [0, 0, 0, 0, 0, 0],
    ]

    d_fail_time2 = [-1, -1, -1, -1, -1 , -1]
    hil_drop_rate2 = [-1, -1, -1, -1, -1 , -1]
    c_fail_time2 = [-1, -1, -1, -1, -1 , -1]

    s2 = (STEP_TIME_S, adj2, p2, d_fail_time2, hil_drop_rate2, c_fail_time2)

    #-----------------------------------
    # circle topology with major losses
    #-----------------------------------
    c_load = 0.5
    c_other = 0.7
    c_dev = 10

    target = [0.9 * 10**4 * x for x in [60, 40, 20, 0, -20, -40, -60, -80, -100, 0, 0, 0, 0]]
    c_dev = 10
    max_rel_rand = 0.1
    devices = get_hil_device_specs(c_load, c_other, c_other)

    p3 = deepcopy(SchedulingProblem(target, devices, c_dev, max_rel_rand))

    dr = 0.7
    adj3 = [
        [0, dr, -1, -1, -1, dr],
        [0, 0, dr, -1, -1, -1],
        [0, 0, 0, dr, -1, -1],
        [0, 0, 0, 0, dr, -1],
        [0, 0, 0, 0, 0, dr],
        [0, 0, 0, 0, 0, 0],
    ]

    d_fail_time3 = [-1, -1, -1, -1, -1 , -1]
    hil_drop_rate3 = [-1, -1, -1, -1, -1 , -1]
    c_fail_time3 = [-1, -1, -1, -1, -1 , -1]

    s3 = (STEP_TIME_S, adj3, p3, d_fail_time3, hil_drop_rate3, c_fail_time3)

    return [s0, s1, s2, s3]