import numpy as np
import tensorflow as tf
import random
import os
import logging
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.ticker import NullFormatter


def clip_or_wrap_func(a, a_min, a_max, clip_or_wrap):
    if clip_or_wrap == 0:
        return np.clip(a, a_min, a_max)
    return (a - a_min) % (a_max - a_min) + a_min


class ActionNoise:
    def __init__(self, action_dim, bounds, clip_or_wrap):
        self.action_dim = action_dim
        self.bounds = bounds
        self.clip_or_wrap = clip_or_wrap

    def sample(self) -> np.ndarray:
        pass

    def clip_or_wrap_action(self, action):
        if len(action) == 1:
            return clip_or_wrap_func(action, self.bounds[0], self.bounds[1], self.clip_or_wrap)
        return np.array([clip_or_wrap_func(a, self.bounds[0][k], self.bounds[1][k], self.clip_or_wrap[k]) for k, a in
                         enumerate(action)])

    def add_noise(self, action):
        sample = self.sample()
        action = self.clip_or_wrap_action(action + sample)
        return action


class OrnsteinUhlenbeckActionNoise(ActionNoise):

    def __init__(self, action_dim, bounds=(-1, 1), clip_or_wrap=0, mu=0, theta=0.15, sigma=0.1, dt=0.04):
        super().__init__(action_dim, bounds, clip_or_wrap)
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.dt = dt
        self.X = np.ones(self.action_dim) * self.mu

    def reset(self):
        self.X = np.ones(self.action_dim) * self.mu

    def sample(self):
        dx = self.theta * (self.mu - self.X) * self.dt
        dx = dx + self.sigma * np.random.randn(len(self.X)) * np.sqrt(self.dt)
        self.X = self.X + dx
        return self.X


def seed_everything(seed):
    """Set the seed for all random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def setup_logger():
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def setup_environment(cfg):
    """Configure environment settings based on GPU availability."""
    if not cfg.JobParams.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        physical_devices = tf.config.list_physical_devices('GPU')
        try:
            tf.config.experimental.set_memory_growth(physical_devices[0], True)
            # tf.config.optimizer.set_jit(True)  # Enable XLA
            # os.environ['TF_XLA_FLAGS'] = '--tf_xla_auto_jit=2 --tf_xla_cpu_global_jit'
            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce verbosity
        except Exception as e:
            exit(f"GPU allocation failed: {e}")


def log_info(writer, global_step, info_dict, prefix, period=500):
    """Log information to Tensorboard."""
    if global_step % period == 0:
        for key, value in info_dict.items():
            writer.add_scalar(f"{prefix}/{key}", value, global_step)
    else:
        return


class ContextSampler:
    def __init__(self,
                 scales_dict,
                 c_axis,
                 grid_size=3,
                 key_method='tuple',
                 decimal_places=2,
                 log_window=0):

        """ A context sampler for continuous or discrete sampling of context scales.

        Args:
            scales_dict (dict): dictionary containing scale ranges for 'train' and 'val' sets.
            c_axis (np.ndarray): binary array indicating active/inactive dimensions.
            grid_size (int): number of grid points for discrete sampling.
            key_method (str): method to build hashable key for contextual replay buffer.
            decimal_places (int): number of decimal places to round the scale values.
            log_window (int): window size for logging curriculum-based sampling.
            log_eval (bool): if True, log evaluation stats.
        """

        self.scale_min_train = scales_dict['train'][0]
        self.scale_max_train = scales_dict['train'][1]
        self.scale_min_val = scales_dict['val'][0]
        self.scale_max_val = scales_dict['val'][1]

        self.c_axis = c_axis
        self.c_axis_inv = (c_axis == 0)
        self.key_method = key_method

        # used for discrete sampling
        self.grid_size = grid_size
        self.decimal_places = decimal_places

        self.total_num_contexts = len(self.get_all_contexts())
        print(f'Total number of contexts: {self.total_num_contexts}')

        self.context_index = 0  # this is for round robin sampling
        self.round_robin_train_instances = None
        self.round_robin_val_instances = None

        # logging for curriculum-based sampling
        if log_window > 0:
            self.log_window = log_window
            self.info_dict = {}

    def sample(self, mode="discrete", train=True, return_key=True):
        """
        Sample a context scale vector.

        NOTE: use curriculum-based sampling only in discrete(training) mode.

        Args:
            mode (str): 'continuous', 'discrete', or 'curriculum'.
            train (bool): if True, sample from train range; else from val range.
            return_key (bool): if True, also return the context key.
            curriculum_info (dict): optional, pass info_dict for curriculum-based sampling.

        Returns:
            scale_vec (np.ndarray): the sampled scale vector.
            c_key (tuple): the context key (only if return_key=True).
        """

        if mode == "continuous":
            scale_vec, c_key = self._sample_continuous(train, return_key)
        elif mode == "discrete":
            scale_vec, c_key = self._sample_discrete(train, return_key)
        elif mode == "curriculum":
            scale_vec, c_key = self._sample_curriculum()
        elif mode == "roundrobin":
            if self.round_robin_train_instances is None:
                self.round_robin_train_instances = self._create_round_robin_instances(train=True)
            if self.round_robin_val_instances is None:
                self.round_robin_val_instances = self._create_round_robin_instances(train=False)
            scale_vec, c_key = self._sample_round_robin(train, return_key)
        else:
            raise ValueError(
                "Invalid sampling mode. Choose from {'continuous', 'discrete', 'curriculum','roundrobin'}.")

        return scale_vec if not return_key else (scale_vec, c_key)

    def _sample_continuous(self, train=True, return_key=True):
        if train:
            scale_min, scale_max = self.scale_min_train, self.scale_max_train
        else:
            scale_min, scale_max = self.scale_min_val, self.scale_max_val
        scale_vec = np.random.uniform(scale_min, scale_max, size=len(self.c_axis))
        scale_vec = np.round(scale_vec, decimals=self.decimal_places)
        scale_vec[self.c_axis_inv] = 1.0  # set scale=1.0 for inactive dimensions
        return scale_vec if not return_key else (scale_vec, self._build_key(scale_vec))

    def _sample_discrete(self, train=True, return_key=True):
        if train:
            scale_min, scale_max = self.scale_min_train, self.scale_max_train
        else:
            scale_min, scale_max = self.scale_min_val, self.scale_max_val
        grid_vals = np.linspace(scale_min, scale_max, self.grid_size)
        scale_vec = np.random.choice(grid_vals, size=len(self.c_axis), replace=True)
        scale_vec = np.round(scale_vec, decimals=self.decimal_places)
        scale_vec[self.c_axis_inv] = 1.0
        return scale_vec if not return_key else (scale_vec, self._build_key(scale_vec))

    def _sample_round_robin(self, train=True, return_key=True):
        if train:
            all_instances = self.round_robin_train_instances
        else:
            all_instances = self.round_robin_val_instances

        scale_vec = all_instances[self.context_index % len(all_instances)]
        scale_vec = np.round(scale_vec, decimals=self.decimal_places)
        self.context_index += 1
        return scale_vec if not return_key else (scale_vec, self._build_key(scale_vec))

    def _create_round_robin_instances(self, train):
        if train:
            scale_min, scale_max = self.scale_min_train, self.scale_max_train
        else:
            scale_min, scale_max = self.scale_min_val, self.scale_max_val

        scale_min = [scale_min] * len(self.c_axis)
        scale_max = [scale_max] * len(self.c_axis)
        grid_vals = np.linspace(scale_min, scale_max, self.grid_size)
        all_instances = np.stack(np.meshgrid(*grid_vals.transpose()), axis=-1).reshape(-1, len(self.c_axis))
        all_instances[:, self.c_axis_inv] = 1.0
        all_instances = np.unique(all_instances, axis=0)
        return all_instances

    def _sample_curriculum(self,
                           performance_threshold_ratio=0.8,
                           harder_context_ratio=0.3):
        """
        Sample a context scale based on a simple reward-based curriculum.

        Steps:
            1. Identify the maximum average reward among all known contexts.
            2. Define a threshold = performance_threshold_ratio * max_avg_R.
            3. Split contexts into 'solved' (>= threshold) and 'unsolved' (< threshold).
            4. Sample from 'unsolved' with probability `harder_context_ratio`,
            otherwise sample from 'solved'.
            5. If no contexts are solved (early training) or no contexts are unsolved
            (agent is very good), fall back to uniform sampling among all.

        Args:
            performance_threshold_ratio (float): fraction of the max reward used as a threshold.
            harder_context_ratio (float): probability to sample from unsolved (harder) contexts.

        Heuristic:
            - If harder_context_ratio is small, the agent will focus more on easier contexts.
            - If harder_context_ratio is large, the agent will focus more on harder contexts.

        Returns:
            np.ndarray: The chosen context scale vector.
        """

        # Fallback to discrete sampling if: 1) no info_dict, 2) not enough contexts
        if not self.info_dict:
            return self._sample_discrete(train=True, return_key=True)
        all_context_keys = list(self.info_dict.keys())
        if len(all_context_keys) < self.total_num_contexts:
            return self._sample_discrete(train=True, return_key=True)

        # 1. Find maximum average reward
        max_reward = max(self.info_dict[k]['ave_epi_R'] for k in all_context_keys)

        # 2. Define the performance threshold
        threshold = performance_threshold_ratio * max_reward

        # 3. Split into 'solved' vs. 'unsolved'
        solved_keys = []
        unsolved_keys = []
        for c_key in all_context_keys:
            if self.info_dict[c_key]['ave_epi_R'] >= threshold:
                solved_keys.append(c_key)
            else:
                unsolved_keys.append(c_key)

        # 4 & 5. Sample logic
        if len(solved_keys) == 0 or len(unsolved_keys) == 0:
            # If none are solved or all are solved, pick uniformly at random
            chosen_key = random.choice(all_context_keys)
        else:
            # Otherwise pick unsolved with probability `harder_context_ratio`
            if np.random.rand() < harder_context_ratio:
                chosen_key = random.choice(unsolved_keys)
            else:
                chosen_key = random.choice(solved_keys)

        # Convert the chosen context key (tuple) to a numpy array
        scale_vec = np.array(chosen_key, dtype=np.float32)
        scale_vec = np.round(scale_vec, decimals=self.decimal_places)

        return scale_vec, chosen_key

    def _build_key(self, scale_vec):
        """Build a hashable key for contextual replay buffer."""
        if self.key_method == 'round':
            scale_rounded = np.round(scale_vec, decimals=self.decimal_places)
            c_key = tuple(scale_rounded.tolist())
        elif self.key_method == 'tuple':
            c_key = tuple(scale_vec.tolist())
        else:
            raise ValueError("Invalid key_method. Choose from {'round', 'tuple'}.")
        return c_key

    def _update(self, episode_return, c_key):
        """
        Args:
            episode_return (float): The return (reward) from this episode.
            c_key (tuple): The context key corresponding to this episode.
        """

        if c_key not in self.info_dict:
            self.info_dict[c_key] = {
                'returns': [],
                'ave_epi_R': 0.0,
                'std_epi_R': 0.0,
                'count': 0
            }

        self.info_dict[c_key]['returns'].append(episode_return)
        self.info_dict[c_key]['count'] += 1

        if len(self.info_dict[c_key]['returns']) > self.log_window:
            self.info_dict[c_key]['returns'].pop(0)

        returns_array = np.array(self.info_dict[c_key]['returns'], dtype=np.float32)
        self.info_dict[c_key]['ave_epi_R'] = float(returns_array.mean())
        self.info_dict[c_key]['std_epi_R'] = float(returns_array.std())

    def get_all_contexts(self):
        """Generate all possible contexts for the given c_axis.
           NOTE: only works for discrete sampling."""

        if self.grid_size <= 0:
            raise ValueError("Grid size must be greater than 0.")

        grid_vals = np.linspace(self.scale_min_train, self.scale_max_train, self.grid_size)
        scale_dim = len(self.c_axis)
        all_contexts = []
        for combo in np.array(np.meshgrid(*[grid_vals] * scale_dim)).T.reshape(-1, scale_dim):
            scale_vec = np.round(combo, decimals=self.decimal_places)
            scale_vec[self.c_axis_inv] = 1.0
            # discard if scale_vec is already in all_contexts
            if not any(np.allclose(scale_vec, context) for context in all_contexts):
                all_contexts.append(scale_vec.tolist())

        return all_contexts

    def _get_stats(self, tabular=False):
        if self.log_window == 0:
            return None
        if tabular:
            from tabulate import tabulate
            headers = ["Context", "Ave. Return", "Std. Return", "Count"]
            table = [[str(k), v['ave_epi_R'], v['std_epi_R'], v['count']] for k, v in self.info_dict.items()]
            print(tabulate(table, headers=headers))
            return
        else:
            return self.info_dict

    def _reset_stats(self):
        self.info_dict = {}


def tnse_vis(model, data_buffer, num_samples=100, output_path=None, step=None):
    """ t-SNE visualization of the latent space embeddings. """

    context_list = data_buffer.storage.keys()
    context_list = sorted(context_list)

    # create color scale by sorting context_list
    color_scale = np.linspace(0, 1, len(context_list))
    # colors = plt.cm.viridis(color_scale)
    colors = plt.cm.tab10(color_scale)

    Z_embedded = []
    Z_label = []
    for c in context_list:
        X, Y = data_buffer.sample_by_context(num_samples, c)
        z = model.sample_z(X, return_type=np.array)
        Z_embedded.append(z)
        Z_label.append(np.argmax(Y, axis=1))
    Z_embedded_raw = np.concatenate(Z_embedded, axis=0)
    Z_label = np.concatenate(Z_label, axis=0)

    perplexity = [5, 20, 50, 100]
    (fig, subplots) = plt.subplots(1, len(perplexity), figsize=(15, 5))  # 1 row, 4 columns

    for j, perp in enumerate(perplexity):
        tsne = TSNE(n_components=2, perplexity=perp, random_state=42)
        Z_embedded = tsne.fit_transform(Z_embedded_raw)
        ax = subplots[j]
        ax.set_title(f"Perplexity {perp}")
        for i in range(len(context_list)):
            ax.scatter(Z_embedded[Z_label == i, 0], Z_embedded[Z_label == i, 1], color=colors[i],
                       label=f'c={context_list[i]}', alpha=0.4)
        ax.legend(loc='upper right')
        ax.axis('tight')
        ax.xaxis.set_major_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(NullFormatter())

    plt.tight_layout()
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    if step is not None:
        plt.savefig(os.path.join(output_path, f"tsne_{step}.png"))
    else:
        plt.savefig(os.path.join(output_path, "tsne.png"))
    plt.close()


def add_ellipses(ax, means, covs,
                 color,
                 alpha=0.4):
    """ Add ellipses to a 2D plot. """

    def ellipse_coords(cov):
        u, v = np.linalg.eig(cov)
        width = np.sqrt(5.991 * u[0])  # 95% confidence interval
        height = np.sqrt(5.991 * u[1])  # 95% confidence interval
        angle = np.arctan2(v[1, 1], v[1, 0])

        return width, height, angle

    width, height, angle = ellipse_coords(covs)

    ep = Ellipse(xy=(means[0], means[1]),
                 width=width,
                 height=height,
                 angle=np.degrees(angle),
                 color=color,
                 alpha=alpha,
                 fill=False,
                 linewidth=1.5,
                 zorder=2)
    ax.add_artist(ep)


def plot_embeddings(model,
                    data_buffer,
                    embedding_dim=3,
                    num_samples=100,
                    output_path=None,
                    step=None,
                    plot_cov=True,
                    highlight=None):
    """
    Scatter plot of the embeddings when embedding_dim <= 3.
    """

    context_list = data_buffer.storage.keys()
    context_list = sorted(context_list)
    color_scale = np.linspace(0, 1, len(context_list))
    colors = plt.cm.viridis(color_scale)
    # colors = plt.cm.tab10(color_scale)

    Z_embedded, Z_mean, Z_cov, Z_label = [], [], [], []

    for c in context_list:
        X, Y = data_buffer.sample_by_context(num_samples, c)
        z_distribution = model.encode(X)  # tfp.Distribution
        z_means = z_distribution.mean().numpy()  # [B, D]
        z_covs = z_distribution.covariance().numpy()  # [B, D, D]
        z = z_distribution.sample().numpy()  # [B, D]

        Z_embedded.append(z)
        Z_mean.append(z_means)
        Z_cov.append(z_covs)
        Z_label.append(np.argmax(Y, axis=1))

    Z_embedded = np.concatenate(Z_embedded, axis=0)
    Z_mean = np.concatenate(Z_mean, axis=0)
    Z_cov = np.concatenate(Z_cov, axis=0)
    Z_label = np.concatenate(Z_label, axis=0)

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    if embedding_dim == 2:
        fig, ax = plt.subplots(figsize=(4, 4))
        for i in range(len(context_list)):
            # plot the samples
            # ax.scatter(Z_embedded[Z_label == i, 0], Z_embedded[Z_label == i, 1], color=colors[i],
            #            label=f'c={context_list[i]}', alpha=0.3)

            # plot the means
            ax.scatter(Z_mean[Z_label == i, 0],
                       Z_mean[Z_label == i, 1],
                       color=colors[i],
                       label=r'$L={}$'.format(context_list[i][2]),
                       alpha=0.5,
                       edgecolors='black',
                       linewidths=0.5,
                       zorder=3)  # zorder=3 to plot on top of ellipses

            if plot_cov:
                for j in range(len(Z_cov[Z_label == i])):
                    add_ellipses(ax,
                                 Z_mean[Z_label == i][j],
                                 Z_cov[Z_label == i][j],
                                 color=colors[i], alpha=0.3)

            if highlight == i:
                center_x, center_y = Z_mean[Z_label == i][:, 0].mean(), Z_mean[Z_label == i][:,
                                                                        1].mean()  # find the subregion center
                # ax.annotate(text=None, xy=(center_x, center_y), zorder=4) # zorder=4 to plot on top of ellipses

                axins = ax.inset_axes([0.5, 0.5, 0.4, 0.4])  # zoom-in subregion
                axins.scatter(Z_mean[Z_label == i, 0], Z_mean[Z_label == i, 1], color=colors[i], alpha=0.5)
                if plot_cov:
                    for j in range(len(Z_cov[Z_label == i])):
                        add_ellipses(axins,
                                     Z_mean[Z_label == i][j],
                                     Z_cov[Z_label == i][j],
                                     color=colors[i], alpha=0.3)

                axins.set_xlim(center_x - 0.5, center_x + 0.5)
                axins.set_ylim(center_y - 0.5, center_y + 0.5)
                axins.set_xticks([])
                axins.set_yticks([])
                ax.indicate_inset_zoom(axins)

        x_min, x_max = np.min(Z_mean[:, 0]), np.max(Z_mean[:, 0])
        y_min, y_max = np.min(Z_mean[:, 1]), np.max(Z_mean[:, 1])
        x_range = x_max - x_min
        y_range = y_max - y_min

        ratio = 0.2
        x_min -= ratio * x_range
        x_max += ratio * x_range
        y_min -= ratio * y_range
        y_max += ratio * y_range

        # x_min, x_max = -2.0, 2.0
        # y_min, y_max = -2.0, 2.0

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

        # ax.set_xlabel('z1', fontsize=18)
        # ax.set_ylabel('z2', fontsize=18)

        # show larger ticks
        ax.tick_params(axis='both', which='major', labelsize=18)

        # legend
        # ax.legend(fontsize=14,
        #           loc='lower left',
        #           frameon=True)

        fig.tight_layout()

        if step is not None:
            plt.savefig(os.path.join(output_path, f"embeddings_{step}.png"))
        else:
            plt.savefig(os.path.join(output_path, "embeddings.png"))
        plt.close()

    elif embedding_dim == 3:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        for i in range(len(context_list)):
            # ax.scatter(Z_embedded[Z_label == i, 0], Z_embedded[Z_label == i, 1], Z_embedded[Z_label == i, 2],
            #            color=colors[i], label=f'c={context_list[i]}', alpha=0.3)
            ax.scatter(Z_mean[Z_label == i, 0], Z_mean[Z_label == i, 1], Z_mean[Z_label == i, 2],
                       color=colors[i], label=f'c={context_list[i]}', alpha=0.7)
        ax.legend()
        ax.axis('tight')
        if step is not None:
            plt.savefig(os.path.join(output_path, f"embeddings_{step}.png"))
        else:
            plt.savefig(os.path.join(output_path, "embeddings.png"))
        plt.close()

    else:
        raise ValueError("Invalid embedding dimension. Choose from {2, 3}.")


def plot_rewards(data_buffer, context_sampler):
    """ Plot heatmap of rewards for contexts. """
    pass