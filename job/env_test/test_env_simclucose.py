import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from envs.SimGlucose.t1denv import T1DEnv

from envs.utils import ControlSpace
from envs.SimGlucose.utils.load_args import load_arguments
from agent.Model_based.model_based_design_glucose import ModelbasedAgent
from agent.Model_based.EKF import BergmanEKF

import numpy as np


args = load_arguments(overrides=["experiment.name=test2", "agent=ppo", "env.patient_id=1",
                                 "agent.debug=True", "hydra/job_logging=disabled"])

env = T1DEnv(args=args.env, mode='training', worker_id=0)

controlspace = ControlSpace(control_space_type="normal", insulin_min=env.action_space.low[0],  # todo double check the control space, sac and ppo uss exponential??
                            insulin_max=env.action_space.high[0])


observation = env.reset()

random_action = np.random.sample()
agent = ModelbasedAgent(action_low=env.action_space.low, action_high=1.0)

dt = 5
# noise covariances
Q = np.diag([1e-6, 1e-6, 1e-6])
R = np.array([[0.0]])  # glucose sensor noise (mg/dL)^2

ekf = BergmanEKF(dt, Q, R,
                 p1=0.01, p2=0.0142, p3=0.00003, n=0.2,
                 Gb=138, Ib=7)
# pid_ctrller = PIDController(0.001, 0.00001,0.001, target=140)
# in control loop

print('Starting simulation...')
estimated_state = np.array([env.control_state[0], 0., env.control_state[1]])  # initial state estimate

for _ in range(1000):
    # action = env.action_space.sample()  # get RL action here should be (-1, 1)
    # pump_action = controlspace.map(action)  # map RL action => control space (pump)
    tracking_error = env.control_state - env.model_based_equilibrium
    # tracking_error = estimated_state - env.model_based_equilibrium

    # tracking_error[1] = 0
    # tracking_error[1] = 0.0  # zero out the insulin on board component for model based design
    # tracking_error[2] = 0.0  # zero out the meal component for model based design
    pump_action = agent.get_action(tracking_error).squeeze()
    # pump_action = pid_ctrller.get_action(env.control_state[0])
    observation, reward, is_done, info = env.step(pump_action)  # take an env step
    # print(observation)
    print(env.control_state)

    x_est = ekf.step(env.control_state[0], pump_action)
    G_hat, X_hat, I_hat = x_est
    estimated_state = np.array([G_hat + ekf.Gb, X_hat, env.control_state[2]])
    # print("Estimation error", estimated_state - env.control_state)

    if is_done:
        # print("Episode finished, resetting environment.")
        print(info)
    env.render()
    # print("state", env.control_state)
    # print(f'Latest glucose level: {info["cgm"].CGM:.2f} mg/dL, administered insulin: {pump_action:.2f} U.')
# OR simply use agent.run() to train the agent.
print('Done')