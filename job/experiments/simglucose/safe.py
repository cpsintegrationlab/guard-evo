import copy

from agent.OffPolicyRL.ReplayBuffer import ReplayMemory
from agent.utils import log_info, setup_logger
from tqdm import tqdm
import numpy as np

logger = setup_logger()

def interaction_step(obs, rl_agent, safe_agent, env, mode='train'):

    tracking_error = env.get_tracking_error()

    if safe_agent.safety_switch_on(env.get_tracking_error()):
        safe_agent.remaining_safe_step = safe_agent.safe_duty_steps

    if safe_agent.remaining_safe_step > 0:
        # use safe policy for n steps to avoid frequent switching
        action = safe_agent.get_action(tracking_error).squeeze()
        safe_agent.remaining_safe_step -= 1
        nominal_action = rl_agent.action_mapper.inverse_map(action)
        # map back to nominal action in [-1, 1] for off-policy RL training
        pump_action = action
    else:
        action = rl_agent.get_action(obs, mode=mode).squeeze()
        nominal_action = action
        pump_action = rl_agent.action_mapper.map(action)

    next_obs, rewards, terminations, infos = env.step(pump_action)
    return nominal_action, next_obs, rewards, terminations, infos


def interaction_step_residual(obs, rl_agent, safe_agent, env, mode='train'):
    tracking_error = env.get_tracking_error()

    if safe_agent.safety_switch_on(env.get_tracking_error()):
        safe_agent.remaining_safe_step = safe_agent.safe_duty_steps

    if safe_agent.remaining_safe_step > 0:
        # use safe policy for n steps to avoid frequent switching
        action = safe_agent.get_action(tracking_error).squeeze()
        safe_agent.remaining_safe_step -= 1
        nominal_action = np.zeros_like(action) # in this case nominal action would be zero for off-policy RL training
        pump_action = action
    else:
        rl_action = rl_agent.get_action(obs, mode=mode).squeeze()
        nominal_action = rl_action
        action_prior = safe_agent.get_action(tracking_error).squeeze()
        pump_action = np.clip(rl_agent.action_mapper.map(rl_action) + action_prior,
                              0, rl_agent.action_mapper.pump_max)

    next_obs, rewards, terminations, infos = env.step(pump_action)
    return nominal_action, next_obs, rewards, terminations, infos

def train(rl_agent, safe_agent, env, writer, cfg, inter_mode='standard'):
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
        tracking_error = env.control_state - env.model_based_equilibrium
        obs_aug = np.append(obs, tracking_error)
        safe_agent.reset()

        for _ in range(cfg.GymParams.TaskParams.max_episode_steps):

            if inter_mode == 'standard':
                nominal_action, next_obs, rewards, terminations, infos \
                    = interaction_step(obs_aug, rl_agent, safe_agent, env, mode='train')
            elif inter_mode == 'residual':
                nominal_action, next_obs, rewards, terminations, infos \
                    = interaction_step_residual(obs_aug, rl_agent, safe_agent, env, mode='train')
            else:
                raise ValueError("Unsupported training mode!")

            next_tracking_error = env.get_tracking_error()
            next_obs_aug = np.append(next_obs, next_tracking_error)
            replay_mem.add([obs_aug, nominal_action, rewards, next_obs_aug, terminations])

            obs_aug = copy.deepcopy(next_obs_aug)
            episodic_return.append(rewards)
            global_step += 1

            if replay_mem.get_size() > cfg.AgentParams.learning_starts:
                mini_batch = replay_mem.sample(cfg.AgentParams.batch_size)
                agent_info = rl_agent.optimize(mini_batch)
                log_info(writer, global_step, agent_info, 'agent', period=100)

            if global_step % cfg.GymParams.TaskParams.evaluation_period == 0:
                evaluate_flag = True

            if global_step % 50000 == 0:
                rl_agent.save_weights(cfg.JobParams.output_path + '/agent_model/')

            if terminations:
                accumulated_term += 1
                break

        ep += 1

        if evaluate_flag:
            evaluate(rl_agent, safe_agent, env, writer, cfg, global_step, ep, inter_mode)
            evaluate_flag = False

        safe_intervention_rate = safe_agent.trigger_time / len(episodic_return)

        training_info['episodic_return'] = sum(episodic_return)
        training_info['episodic_length'] = len(episodic_return)
        training_info['episodic_ave_return'] = np.mean(episodic_return)
        training_info['acc_termination'] = accumulated_term
        training_info['trigger_rate'] = safe_intervention_rate

        log_info(writer, global_step, training_info, 'training', period=1) # step-wise logging
        log_info(writer, ep, training_info, 'training_ep', period=1)  # episodic logging

        if cfg.GymParams.TaskParams.self_paced_exploration:
            safe_agent.update_level(safe_intervention_rate)
            training_info['safety_level'] = safe_agent.safety_level

        progress.update(training_info['episodic_length'])
        progress.set_description(f"Step: {global_step}, Return: {training_info['episodic_return']:.2f}")

def evaluate(rl_agent, safe_agent, env, writer, cfg, global_step, global_episode, inter_mode):
    logger.info("Start evaluating the agent...")
    multi_rollout_return = []
    multi_rollout_performance = []
    multi_rollout_safety_trigger = []
    multi_rollout_episodic_length = []
    num_rollouts = 1
    eval_info = {}

    for episode in range(cfg.GymParams.TaskParams.num_episodes_to_run):
        accumulated_r = []
        accumulate_performance_score = []
        safe_trigger_rate_list = []
        episodic_length = []

        for _ in range(num_rollouts):
            obs= env.reset()
            episodic_return = []
            tracking_error = env.get_tracking_error()
            obs_aug = np.append(obs, tracking_error)
            safe_agent.reset()

            for _ in range(cfg.GymParams.TaskParams.max_episode_steps):

                if inter_mode == 'standard':
                    nominal_action, next_obs, rewards, terminations, infos \
                        = interaction_step(obs_aug, rl_agent, safe_agent, env, mode='train')
                elif inter_mode == 'residual':
                    nominal_action, next_obs, rewards, terminations, infos \
                        = interaction_step_residual(obs_aug, rl_agent, safe_agent, env, mode='train')
                else:
                    raise ValueError("Unsupported training mode!")

                performance_score = env.get_performance_score()
                accumulate_performance_score.append(performance_score)
                tracking_error = env.control_state - env.model_based_equilibrium
                next_obs_aug = np.append(next_obs, tracking_error)
                obs_aug = copy.deepcopy(next_obs_aug)
                episodic_return.append(rewards)

                if terminations:
                    break

            accumulated_r.append(sum(episodic_return))
            safe_trigger_rate_list.append(safe_agent.trigger_time / len(episodic_return))
            episodic_length.append(len(episodic_return))

        multi_rollout_return.append(np.mean(accumulated_r))
        multi_rollout_episodic_length.append(np.mean(episodic_length))
        multi_rollout_performance.append(np.mean(accumulate_performance_score))
        multi_rollout_safety_trigger.append(np.mean(safe_trigger_rate_list))

    eval_info['episodic_return'] = np.mean(multi_rollout_return)
    eval_info['episodic_cv'] = np.std(multi_rollout_return) / np.mean(multi_rollout_return)
    eval_info['performance_mean'] = np.mean(multi_rollout_performance)
    eval_info['performance_std'] = np.std(multi_rollout_performance)
    eval_info['trigger_rate'] = np.mean(multi_rollout_safety_trigger)
    eval_info['episodic_length'] = np.mean(multi_rollout_episodic_length)

    log_info(writer, global_step, eval_info, 'eval', period=1)  # step-wise logging
    log_info(writer, global_episode, eval_info, 'eval_ep', period=1)  # step-wise logging
