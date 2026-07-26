import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from envs.BiGlucose import BiGlucose

env = BiGlucose(render_mode="human", max_steps=200)
print("action_space:", env.action_space)
print("observation_space:", env.observation_space)
print(env.action_space.low, env.action_space.high)
obs, info = env.reset()

while True:
    action = env.action_space.sample()
    obs, reward, term, trun, info = env.step(action)
    if term or trun:
        print("term", term)
        env.render()
        break

print("test finished")

