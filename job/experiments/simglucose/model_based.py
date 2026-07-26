from agent.utils import setup_logger, log_info
import numpy as np

logger = setup_logger()

def interaction_step(agent, env):
    tracking_error = env.get_tracking_error()
    action = agent.get_action(tracking_error).squeeze()
    next_obs, rewards, terminations, infos = env.step(action)
    return action, next_obs, rewards, terminations, infos

def evaluate(agent, env, writer, cfg, global_step=1, global_episode=1):
    # this is multi-rollouts based evaluation
    logger.info("Start evaluating the agent...")
    multi_rollout_return = []
    multi_rollout_performance = []
    multi_rollout_episodic_length = []

    num_rollouts = 1
    eval_info = {}
    for episode in range(cfg.GymParams.TaskParams.num_episodes_to_run):
        accumulated_r = []
        accumulate_performance_score = []
        episodic_length = []

        for _ in range(num_rollouts):
            _ = env.reset()
            episodic_return = []

            for _ in range(cfg.GymParams.TaskParams.max_episode_steps):

                action, next_obs, reward, terminations, infos \
                    = interaction_step(agent, env)

                performance_score = env.get_performance_score()
                accumulate_performance_score.append(performance_score)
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



def evaluate_step_based(agent, env, writer, cfg, global_step=1, global_episode=1):
    # this is step_based evaluation
    logger.info("Start evaluating the agent...")
    multi_rollout_return = []
    multi_rollout_performance = []
    multi_rollout_episodic_length = []

    num_rollouts = 1
    eval_info = {}
    total_steps = 0
    total_terminations = 0
    while total_steps < cfg.AgentParams.total_training_steps:
        accumulated_r = []
        accumulate_performance_score = []
        episodic_length = []

        for _ in range(num_rollouts):
            _ = env.reset()
            episodic_return = []

            for _ in range(cfg.GymParams.TaskParams.max_episode_steps):

                action, next_obs, reward, terminations, infos \
                    = interaction_step(agent, env)

                performance_score = env.get_performance_score()
                accumulate_performance_score.append(performance_score)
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





