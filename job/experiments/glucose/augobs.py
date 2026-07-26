from agent.OffPolicyRL.ReplayBuffer import ReplayMemory
from agent.utils import log_info, setup_logger
from tqdm import tqdm
import numpy as np
import copy
logger = setup_logger()

def train(agent, env, writer, cfg):
    training_info = {}
    global_step = 0
    replay_mem = ReplayMemory(size=cfg.AgentParams.replay_buffer_size)
    progress = tqdm(total=cfg.AgentParams.total_training_steps)
    evaluate_flag = False
    obs_dim_t = env.observation_space.shape[0]
    action_dim_t = env.action_space.shape[0]

    while global_step < cfg.AgentParams.total_training_steps:
        obs, c_gt = env.reset(seed=cfg.JobParams.seed, options={"mode": "train"})
        episodic_return = []
        obs_buffer = [obs] * cfg.GymParams.TaskParams.context_horizon
        obs_buffer = np.array(obs_buffer).flatten()
        action_buffer = [np.zeros(action_dim_t)] * (cfg.GymParams.TaskParams.context_horizon - 1)
        action_buffer = np.array(action_buffer).flatten()
        aug_obs = np.concatenate([obs_buffer, action_buffer], axis=-1)
        for _ in range(cfg.GymParams.TaskParams.max_episode_steps):

            if global_step < cfg.AgentParams.learning_starts:
                action = env.action_space.sample().squeeze()
            else:
                action = agent.get_action(aug_obs, mode='train').squeeze()

            next_obs, rewards, terminations, truncations, infos = env.step(action)

            obs_buffer = np.concatenate([obs_buffer[obs_dim_t:], next_obs], axis=-1)
            action_buffer = np.concatenate([action_buffer[action_dim_t:], np.array([action]).flatten()], axis=-1)
            aug_obs_next = np.concatenate([obs_buffer, action_buffer], axis=-1)

            replay_mem.add([np.array(aug_obs), action, rewards, np.array(aug_obs_next), terminations])

            aug_obs = copy.deepcopy(aug_obs_next)
            episodic_return.append(rewards)
            global_step += 1

            if global_step > cfg.AgentParams.learning_starts:
                mini_batch = replay_mem.sample(cfg.AgentParams.batch_size)
                agent_info = agent.optimize(mini_batch)
                log_info(writer, global_step, agent_info, 'agent', period=100)

            if global_step % cfg.GymParams.TaskParams.evaluation_period == 0:
                evaluate_flag = True

            if global_step % 50000 == 0:
                agent.save_weights(cfg.JobParams.output_path + '/agent_model/')

            if terminations:
                break

        if evaluate_flag:
            evaluate(agent, env, writer, cfg, global_step)
            evaluate_flag = False

        training_info['episodic_return'] = sum(episodic_return)
        training_info['episodic_length'] = len(episodic_return)
        training_info['episodic_ave_return'] = np.mean(episodic_return)
        progress.update(training_info['episodic_length'])
        progress.set_description(f"Step: {global_step}, Return: {training_info['episodic_return']:.2f}")
        writer.add_scalar("training/episodic_return", training_info['episodic_return'], global_step)
        writer.add_scalar("training/episodic_length", training_info['episodic_length'], global_step)
        writer.add_scalar("training/episodic_ave_return", training_info['episodic_ave_return'], global_step)


def evaluate(agent, env, writer, cfg, global_step):
    logger.info("Start evaluating the agent...")
    multi_rollout_return = []
    num_rollouts = 3
    all_steps = 0
    trajectory_vis_plot = True

    obs_dim_t = env.observation_space.shape[0]
    action_dim_t = env.action_space.shape[0]

    for episode in range(cfg.GymParams.TaskParams.num_episodes_to_run):
        accumulated_r = []

        for _ in range(num_rollouts):
            obs, c_gt = env.reset(seed=cfg.JobParams.seed, options={"mode": "test"})
            obs_buffer = [obs] * cfg.GymParams.TaskParams.context_horizon
            obs_buffer = np.array(obs_buffer).flatten()
            action_buffer = [np.zeros(action_dim_t)] * (cfg.GymParams.TaskParams.context_horizon - 1)
            action_buffer = np.array(action_buffer).flatten()
            aug_obs = np.concatenate([obs_buffer, action_buffer], axis=-1)
            episodic_return = []

            for _ in range(cfg.GymParams.TaskParams.max_episode_steps):

                action = agent.get_action(aug_obs, mode='test').squeeze()
                next_obs, r, terminations, truncations, infos = env.step(action)
                obs_buffer = np.concatenate([obs_buffer[obs_dim_t:], next_obs], axis=-1)
                action_buffer = np.concatenate([action_buffer[action_dim_t:], np.array([action]).flatten()], axis=-1)
                aug_obs_next = np.concatenate([obs_buffer, action_buffer], axis=-1)
                aug_obs = copy.deepcopy(aug_obs_next)
                episodic_return.append(r)
                all_steps += 1

                if terminations:
                    break

            if trajectory_vis_plot:
                fig = env.vis_trajectory()
                writer.add_figure("evaluation/Trajectory_plot", fig, global_step=global_step, close=True)
                trajectory_vis_plot = False

            accumulated_r.append(sum(episodic_return))

        multi_rollout_return.append(np.mean(accumulated_r))

    return_mean = np.mean(multi_rollout_return)
    return_std = np.std(multi_rollout_return)
    normalized_return = return_mean / all_steps
    returns_cv = return_std / return_mean  # coefficient of variation (dimensionless)
    writer.add_scalar("evaluation/episodic_return", return_mean, global_step)
    writer.add_scalar("evaluation/episodic_ave_return", normalized_return, global_step)
    writer.add_scalar("evaluation/episodic_cv", returns_cv, global_step)