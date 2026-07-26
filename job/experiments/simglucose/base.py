import copy

from agent.OffPolicyRL.ReplayBuffer import ReplayMemory
from agent.utils import log_info, setup_logger
from tqdm import tqdm
import numpy as np
logger = setup_logger()

def interaction_step(obs, agent, env, mode='train'):
    action = agent.get_action(obs, mode=mode).squeeze()
    pump_action = agent.action_mapper.map(action)
    next_obs, rewards, terminations, infos = env.step(pump_action)
    return action, next_obs, rewards, terminations, infos

def train(agent, env, writer, cfg):
    training_info = {}
    global_step = 0
    replay_mem = ReplayMemory(size=cfg.AgentParams.replay_buffer_size)
    progress = tqdm(total=cfg.AgentParams.total_training_steps)
    evaluate_flag = False
    ep = 0
    accumulated_term = 0

    while global_step < cfg.AgentParams.total_training_steps:
        obs = env.reset()
        episodic_return = []
        tracking_error = env.get_tracking_error()
        obs_aug = np.append(obs, tracking_error)

        for _ in range(cfg.GymParams.TaskParams.max_episode_steps):

            action, next_obs, reward, terminations, infos = interaction_step(obs_aug, agent, env, mode='train')
            # add tracking error in the observation for fair comparison against model-based baseline
            next_tracking_error = env.get_tracking_error()
            next_obs_aug = np.append(next_obs, next_tracking_error)
            replay_mem.add([obs_aug, action, reward, next_obs_aug, terminations])

            obs_aug = copy.deepcopy(next_obs_aug)
            episodic_return.append(reward)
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
                accumulated_term += 1
                break

        ep += 1

        if evaluate_flag:
            evaluate(agent, env, writer, cfg, global_step, ep)
            evaluate_flag = False

        training_info['episodic_return'] = sum(episodic_return)
        training_info['episodic_length'] = len(episodic_return)
        training_info['episodic_ave_return'] = np.mean(episodic_return)
        training_info['acc_termination'] = accumulated_term

        log_info(writer, global_step, training_info, 'training', period=1) # step-wise logging
        log_info(writer, ep, training_info, 'training_ep', period=1)  # episodic logging

        progress.update(training_info['episodic_length'])
        progress.set_description(f"Step: {global_step}, Return: {training_info['episodic_return']:.2f}")



def evaluate(agent, env, writer, cfg, global_step=1, global_episode=1):
    logger.info("Start evaluating the agent...")
    multi_rollout_return = []
    multi_rollout_performance = []
    num_rollouts = 1
    multi_rollout_episodic_length = []
    eval_info = {}
    for episode in range(cfg.GymParams.TaskParams.num_episodes_to_run):
        accumulated_r = []
        accumulate_performance_score = []
        episodic_length = []

        for _ in range(num_rollouts):
            obs = env.reset()
            episodic_return = []
            tracking_error = env.get_tracking_error()
            obs_aug = np.append(obs, tracking_error)

            for _ in range(cfg.GymParams.TaskParams.max_episode_steps):

                action, next_obs, reward, terminations, infos = (
                    interaction_step(obs_aug, agent, env, mode='test'))

                performance_score = env.get_performance_score()
                accumulate_performance_score.append(performance_score)
                tracking_error = env.get_tracking_error()
                next_obs_aug = np.append(next_obs, tracking_error)
                obs_aug = copy.deepcopy(next_obs_aug)
                episodic_return.append(reward)

                if terminations:
                    break

            accumulated_r.append(sum(episodic_return))
            episodic_length.append(len(episodic_return))

        multi_rollout_return.append(np.mean(accumulated_r))
        multi_rollout_performance.append(np.mean(accumulate_performance_score))
        multi_rollout_episodic_length.append(np.mean(episodic_length))

    eval_info['episodic_return'] = np.mean(multi_rollout_return)
    eval_info['episodic_cv'] = np.std(multi_rollout_return) / np.mean(multi_rollout_return)
    eval_info['performance_mean'] = np.mean(multi_rollout_performance)
    eval_info['performance_std'] = np.std(multi_rollout_performance)
    eval_info['episodic_length'] = np.mean(multi_rollout_episodic_length)

    log_info(writer, global_step, eval_info, 'eval', period=1)  # step-wise logging
    log_info(writer, global_episode, eval_info, 'eval_ep', period=1)  # step-wise logging


def evaluate_steps_based(agent, env, writer, cfg, global_step=1, global_episode=1):
    logger.info("Start evaluating the agent...")
    multi_rollout_return = []
    multi_rollout_performance = []
    num_rollouts = 1
    multi_rollout_episodic_length = []
    eval_info = {}
    total_steps = 0
    total_terminations = 0
    while total_steps < cfg.AgentParams.total_training_steps:
        accumulated_r = []
        accumulate_performance_score = []
        episodic_length = []

        for _ in range(num_rollouts):
            obs = env.reset()
            episodic_return = []
            tracking_error = env.get_tracking_error()
            obs_aug = np.append(obs, tracking_error)

            for _ in range(cfg.GymParams.TaskParams.max_episode_steps):

                action, next_obs, reward, terminations, infos = (
                    interaction_step(obs_aug, agent, env, mode='test'))

                performance_score = env.get_performance_score()
                accumulate_performance_score.append(performance_score)
                tracking_error = env.get_tracking_error()
                next_obs_aug = np.append(next_obs, tracking_error)
                obs_aug = copy.deepcopy(next_obs_aug)
                episodic_return.append(reward)
                total_steps += 1
                if terminations:
                    total_terminations += 1
                    break

            accumulated_r.append(sum(episodic_return))
            episodic_length.append(len(episodic_return))

        multi_rollout_return.append(np.mean(accumulated_r))
        multi_rollout_performance.append(np.mean(accumulate_performance_score))
        multi_rollout_episodic_length.append(np.mean(episodic_length))

    eval_info['episodic_return'] = np.mean(multi_rollout_return)
    eval_info['episodic_cv'] = np.std(multi_rollout_return) / np.mean(multi_rollout_return)
    eval_info['performance_mean'] = np.mean(multi_rollout_performance)
    eval_info['performance_std'] = np.std(multi_rollout_performance)
    eval_info['episodic_length'] = np.mean(multi_rollout_episodic_length)

    log_info(writer, global_step, eval_info, 'eval', period=1)  # step-wise logging
    log_info(writer, global_episode, eval_info, 'eval_ep', period=1)  # step-wise logging
    log_info(writer, global_step, {'acc_termination': total_terminations}, 'training', period=1)
