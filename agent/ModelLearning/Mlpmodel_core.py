import numpy as np
import os
from tensorflow.keras.layers import Input, Dense, Concatenate
from tensorflow.keras import Model
import tensorflow as tf
import dataclasses
from dataclasses import field

LOG_STD_MAX = 2
LOG_STD_MIN = -5


@dataclasses.dataclass
class NeuralModelConfig:
    learning_rate: float = 0.001
    layer_norm: bool = False
    model_path: str = ''
    model_based_learning_period: int = 1
    model_learning_period: int = 1
    epochs: int = 5
    model_rollout_horizon: int = 10
    learning_starts: int = 512
    hidden_units: list = field(default_factory=lambda: [256, 256, 64])
    model_mode: str = 'mse'  # 'mse' or 'gaussian', 'ensemble'
    batch_size: int = 512
    n_traj_seg_to_eval = 50
    n_steps_to_eval: int = 5000


def build_mse_model(input_dim, output_dim, hidden_units, layer_norm):
    input_layer = tf.keras.layers.Input(shape=(input_dim,), name='input_layer')
    for i in range(len(hidden_units)):
        x = tf.keras.layers.Dense(hidden_units[i], activation='relu', name=f'dense_{i}')(input_layer)
        if layer_norm:
            x = tf.keras.layers.LayerNormalization()(x)
    output_layer = tf.keras.layers.Dense(output_dim, activation='linear', name='output_layer')(x)
    model = tf.keras.Model(inputs=input_layer, outputs=output_layer, name='mse_model')
    return model

def build_gaussian_model(input_dim, output_dim, hidden_units, layer_norm):
    """
    Outputs concatenated [mu, log_var] where each is shape (output_dim,).
    """
    inputs = tf.keras.layers.Input(shape=(input_dim,), name='input_layer')
    x = inputs
    for i, h in enumerate(hidden_units):
        x = tf.keras.layers.Dense(h, activation='relu', name=f'dense_{i}')(x)
        if layer_norm:
            x = tf.keras.layers.LayerNormalization(name=f'ln_{i}')(x)

    # Mean head
    mu = tf.keras.layers.Dense(output_dim, activation='linear', name='mu')(x)

    # Log-variance head (we'll clip for stability)
    log_var = tf.keras.layers.Dense(output_dim, activation='linear', name='log_var')(x)

    outputs = tf.keras.layers.Concatenate(name='gaussian_params')([mu, log_var])
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name='gaussian_model')
    return model


class DynamicModel:
    def __init__(self, input_dim, output_dim, learning_rate, layer_norm, hidden_units, model_path=''):

        self.model_path = model_path
        self._loss = tf.keras.losses.MeanSquaredError()
        self._optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        self.model = build_mse_model(input_dim, output_dim, hidden_units, layer_norm)
        self.model.summary()
        if self.model_path != '':
            self.model.load_weights(self.model_path)

    @tf.function
    def _optimize(self, inputs, labels):
        with tf.GradientTape() as tape:
            predictions = self.model(inputs)
            loss = self._loss(labels, predictions)
        gradients = tape.gradient(loss, self.model.trainable_variables)
        self._optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        return loss

    def optimize(self, minibatch):
        x_batch = minibatch[0]
        y_batch = minibatch[1]
        loss = self._optimize(x_batch, y_batch)

        training_info = {
                         "training_loss": loss.numpy().mean()
                         }
        return training_info

    def predict(self, inputs, mode="mean"):
        if len(np.shape(inputs)) < 2:
            # tensorflow requires the inputs has the dim of batch_size
            inputs = np.expand_dims(inputs, axis=0)
        return self.model(inputs).numpy().squeeze()  # squeeze to kill batch_size

    def eval(self, predictions, labels):
        loss = self._loss(labels, predictions)
        return loss.numpy().mean()

    def save_weights(self, path):
        if not os.path.exists(path):
            os.makedirs(path)
        self.model.save_weights(os.path.join(path, "model.weights.h5"))


class DynamicModelGaussian:
    """
        Gaussian probabilistic dynamics:
            p(y | x) = N(mu(x), diag(sigma(x)^2))
        Trained by negative log-likelihood (NLL).
        """

    def __init__(self, input_dim, output_dim, learning_rate, layer_norm, hidden_units, model_path=''):
        self.model_path = model_path
        self.output_dim = int(output_dim)

        self.model = build_gaussian_model(input_dim, self.output_dim, hidden_units, layer_norm)
        self._optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        self._mse_loss = tf.keras.losses.MeanSquaredError()
        self.model.summary()
        if self.model_path:
            self.model.load_weights(self.model_path)

    def _split_params(self, params):
        """
        params shape: (B, 2*D) or (2*D,)
        returns mu, log_var each shape (B, D) or (D,)
        """
        mu, log_var = tf.split(params, num_or_size_splits=2, axis=-1)
        log_std = 0.5 * log_var
        log_std = tf.clip_by_value(log_std, LOG_STD_MIN, LOG_STD_MAX)
        log_var = 2.0 * log_std

        return mu, log_var

    @tf.function
    def _nll_loss(self, y_true, mu, log_var):
        """
        Diagonal Gaussian NLL up to constant:
            0.5 * sum_i [ (y-mu)^2 / exp(log_var) + log_var ]
        Returns scalar loss averaged over batch.
        """
        inv_var = tf.exp(-log_var)
        sq = tf.square(y_true - mu)
        per_dim = sq * inv_var + log_var
        per_sample = 0.5 * tf.reduce_sum(per_dim, axis=-1)
        return tf.reduce_mean(per_sample)

    @tf.function
    def _optimize(self, inputs, labels):
        with tf.GradientTape() as tape:
            params = self.model(inputs, training=True)
            mu, log_var = self._split_params(params)
            loss = self._nll_loss(labels, mu, log_var)

        grads = tape.gradient(loss, self.model.trainable_variables)
        self._optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        return loss

    def optimize(self, minibatch):
        x_batch = minibatch[0]
        y_batch = minibatch[1]
        x_batch = tf.convert_to_tensor(x_batch, dtype=tf.float32)
        y_batch = tf.convert_to_tensor(y_batch, dtype=tf.float32)
        loss = self._optimize(x_batch, y_batch)
        return {"training_loss": float(loss.numpy())}

    def predict(self, inputs, mode="test", return_std=False):
        """
        mode:
          - "mean": return mu
          - "sample": return a sample from N(mu, sigma^2)
        If n_samples > 1 and mode="sample", returns shape (n_samples, D).
        """
        if len(np.shape(inputs)) < 2:
            inputs = np.expand_dims(inputs, axis=0)

        params = self.model(inputs, training=False)
        mu, log_var = self._split_params(params)
        mu = mu.numpy().squeeze()
        std = np.sqrt(np.exp(log_var.numpy().squeeze()))
        return (mu, std) if return_std else mu

    def eval(self, predictions, labels):
        loss = self._mse_loss(labels, predictions)
        return loss.numpy().mean()

    def save_weights(self, path):
        if not os.path.exists(path):
            os.makedirs(path)
        self.model.save_weights(os.path.join(path, "model.weights.h5"))


