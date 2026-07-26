import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from envs.Glucose import Glucose, GlucoseConfig, GlucoseHistoryWindow
from agent.Model_based.model_based_design_glucose import ModelbasedAgent
import numpy as np
history_buffer = GlucoseHistoryWindow(window_size=12)
config = GlucoseConfig()
config.TaskParams.change_dynamics = True


env = Glucose(config, render_mode="human", max_steps=100)


controller = ModelbasedAgent(action_low=0, action_high=0.5)

for i in range(1):

    obs, info = env.reset()
    # print("reset observation", obs)
    # print("model_params", info['model_params'])
    reward_list = []
    for step in range(500):
        action = controller.get_action(env.state - env.model_based_equilibrium).squeeze()
        obs, reward, term,  info = env.step(action)
        print("step:", step, "action:", action, "reward:", reward, "term:", term)
        # print(obs)
        reward_list.append(reward)
    env.render()
    print("episode reward:", np.sum(reward_list))
print("test finished")

#
