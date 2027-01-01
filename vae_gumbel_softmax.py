"""Variational autoencoder with a Gumbel-Softmax (Concrete) categorical latent.

The encoder outputs logits for `num_cat_dists` independent categorical latent
variables with `num_classes` classes each. During training the latent is
sampled with the Gumbel-Softmax relaxation (optionally straight-through), and
the KL term is the analytic KL between the categorical posterior q(y|x) and a
uniform categorical prior. The model is trained on dynamically binarized MNIST
with a Bernoulli likelihood.
"""
import argparse
import csv
import os
import time

import matplotlib

matplotlib.use('Agg')

import numpy as np
import tensorflow as tf
from tqdm import tqdm, trange

from plot_utils import plot_samples, plot_squares

MNIST_URL = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz'
MNIST_SHA256 = '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'

current_time = time.strftime('%Y-%m-%d-%H-%M-%S')

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
# Directory parameters
parser.add_argument('--data_dir', default=os.path.join(os.getcwd(), 'data'), help='Directory for data')
parser.add_argument('--log_dir', default=os.path.join(os.getcwd(), 'log'), help='Directory for the metrics log')
parser.add_argument('--results_dir', default=os.path.join(os.getcwd(), 'results'), help='Directory for result images')
parser.add_argument('--checkpoint_dir', default=os.path.join(os.getcwd(), 'checkpoint', current_time),
                    help='Directory for checkpoints')

# Model parameters
parser.add_argument('--batch_size', type=int, default=100, help='Minibatch size')
parser.add_argument('--num_iters', type=int, default=50000, help='Number of training iterations')
parser.add_argument('--learning_rate', type=float, default=0.001, help='Initial learning rate')
parser.add_argument('--lr_decay', type=float, default=0.9,
                    help='Multiply the learning rate by this factor every anneal_every steps')
parser.add_argument('--num_classes', type=int, default=10, help='Number of classes K of each categorical latent variable')
parser.add_argument('--num_cat_dists', type=int, default=20, help='Number of categorical latent variables N')
parser.add_argument('--init_temp', type=float, default=1.0, help='Initial Gumbel-Softmax temperature')
parser.add_argument('--min_temp', type=float, default=0.5, help='Minimum Gumbel-Softmax temperature')
parser.add_argument('--anneal_rate', type=float, default=0.00003,
                    help='Temperature anneal rate: tau = max(init_temp * exp(-rate * step), min_temp)')
parser.add_argument('--anneal_every', type=int, default=1000,
                    help='Update the temperature and learning rate every this many steps')
parser.add_argument('--straight_through', action=argparse.BooleanOptionalAction, default=False,
                    help='Straight-through Gumbel-Softmax')
parser.add_argument('--eval_every', type=int, default=5000, help='Evaluate the test ELBO every this many steps')
parser.add_argument('--checkpoint_every', type=int, default=10000, help='Save a checkpoint every this many steps')
parser.add_argument('--seed', type=int, default=0, help='Random seed')

FLAGS = None

IMAGE_DIM = 784


def sample_gumbel(shape, eps=1e-20):
    """Samples standard Gumbel noise: -log(-log(U)), U ~ Uniform(0, 1)."""
    U = tf.random.uniform(shape, minval=0, maxval=1)
    return -tf.math.log(-tf.math.log(U + eps) + eps)


def gumbel_softmax(logits, temperature, hard=False):
    """Draws a Gumbel-Softmax sample over the last axis of `logits`.

    `logits` are unnormalized log-probabilities. softmax((log(pi) + g) / tau)
    is invariant to adding a constant to log(pi), so the unnormalized logits
    can be used directly in place of normalized log-probabilities.
    """
    y = tf.nn.softmax((logits + sample_gumbel(tf.shape(logits))) / temperature)

    if hard:
        # Straight-through: one-hot sample in the forward pass, gradient of
        # the relaxed sample in the backward pass.
        y_hard = tf.one_hot(tf.argmax(y, axis=-1), tf.shape(logits)[-1], dtype=y.dtype)
        y = tf.stop_gradient(y_hard - y) + y

    return y


def sample_categorical(logits):
    """Draws an exact one-hot categorical sample with the Gumbel-max trick."""
    z = tf.argmax(logits + sample_gumbel(tf.shape(logits)), axis=-1)
    return tf.one_hot(z, tf.shape(logits)[-1], dtype=logits.dtype)


class GumbelSoftmaxVAE(tf.keras.Model):

    def __init__(self, num_cat_dists, num_classes):
        super().__init__()
        self.N = num_cat_dists
        self.K = num_classes
        # Variational posterior q(y|x), i.e. the encoder: 784-512-256-(N*K)
        self.encoder = tf.keras.Sequential([
            tf.keras.Input(shape=(IMAGE_DIM,)),
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dense(self.N * self.K),
        ])
        # Generative model p(x|y), i.e. the decoder: (N*K)-256-512-784
        self.decoder = tf.keras.Sequential([
            tf.keras.Input(shape=(self.N * self.K,)),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.Dense(IMAGE_DIM),
        ])

    def encode(self, x):
        # Unnormalized logits of N separate K-categorical distributions,
        # shape (batch_size, N, K).
        return tf.reshape(self.encoder(x), [-1, self.N, self.K])

    def decode(self, y):
        # Bernoulli logits, shape (batch_size, 784).
        return self.decoder(tf.reshape(y, [-1, self.N * self.K]))


def kl_to_uniform(logits_y):
    """Analytic KL(q(y|x) || uniform categorical), summed over all N variables."""
    log_q_y = tf.nn.log_softmax(logits_y, axis=-1)
    q_y = tf.exp(log_q_y)
    K = tf.cast(tf.shape(logits_y)[-1], logits_y.dtype)
    return tf.reduce_sum(q_y * (log_q_y + tf.math.log(K)), axis=[1, 2])


def bernoulli_log_likelihood(x, logits_x):
    """log p(x|y) for binary x, summed over the 784 pixels."""
    return -tf.reduce_sum(
        tf.nn.sigmoid_cross_entropy_with_logits(labels=x, logits=logits_x), axis=1)


def elbo(model, x, tau, hard=False, discrete=False):
    """Per-example ELBO. With discrete=True the latent is an exact categorical
    sample, which gives a valid lower bound on log p(x) for evaluation."""
    logits_y = model.encode(x)
    if discrete:
        y = sample_categorical(logits_y)
    else:
        y = gumbel_softmax(logits_y, tau, hard=hard)
    recons = bernoulli_log_likelihood(x, model.decode(y))
    kl = kl_to_uniform(logits_y)
    return recons - kl, recons, kl


def load_mnist(data_dir):
    path = tf.keras.utils.get_file('mnist.npz', MNIST_URL, file_hash=MNIST_SHA256,
                                   cache_dir=data_dir, cache_subdir='')
    with np.load(path) as f:
        x_train, x_test = f['x_train'], f['x_test']
    x_train = x_train.reshape(-1, IMAGE_DIM).astype(np.float32) / 255.
    x_test = x_test.reshape(-1, IMAGE_DIM).astype(np.float32) / 255.
    return x_train, x_test


def binarize(x):
    """Dynamic binarization: each pixel is ~ Bernoulli(intensity)."""
    return tf.cast(tf.random.uniform(tf.shape(x)) < x, x.dtype)


def evaluate(model, x_test, tau, batch_size):
    elbos, recons, kls = [], [], []
    for i in range(0, len(x_test), batch_size):
        e, r, k = elbo(model, x_test[i:i + batch_size], tau, discrete=True)
        elbos.append(e.numpy()); recons.append(r.numpy()); kls.append(k.numpy())
    return (float(np.mean(np.concatenate(elbos))),
            float(np.mean(np.concatenate(recons))),
            float(np.mean(np.concatenate(kls))))


def train():
    tf.random.set_seed(FLAGS.seed)
    x_train, x_test = load_mnist(FLAGS.data_dir)
    # Fixed binarization of the test set so evaluations are comparable.
    rng = np.random.RandomState(FLAGS.seed)
    x_test = (rng.uniform(size=x_test.shape) < x_test).astype(np.float32)

    dataset = (tf.data.Dataset.from_tensor_slices(x_train)
               .shuffle(len(x_train), seed=FLAGS.seed)
               .repeat()
               .batch(FLAGS.batch_size, drop_remainder=True)
               .map(binarize)
               .prefetch(tf.data.AUTOTUNE))

    model = GumbelSoftmaxVAE(FLAGS.num_cat_dists, FLAGS.num_classes)
    optimizer = tf.keras.optimizers.Adam(learning_rate=FLAGS.learning_rate)
    tau = tf.Variable(FLAGS.init_temp, trainable=False, dtype=tf.float32, name='temperature')
    step = tf.Variable(0, trainable=False, dtype=tf.int64, name='step')

    ckpt = tf.train.Checkpoint(model=model, optimizer=optimizer, tau=tau, step=step)
    manager = tf.train.CheckpointManager(ckpt, FLAGS.checkpoint_dir, max_to_keep=3)

    @tf.function
    def train_step(x):
        with tf.GradientTape() as tape:
            e, r, k = elbo(model, x, tau, hard=FLAGS.straight_through)
            loss = -tf.reduce_mean(e)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss, tf.reduce_mean(r), tf.reduce_mean(k)

    log_path = os.path.join(FLAGS.log_dir, 'metrics.csv')
    with open(log_path, 'w', newline='') as log_file:
        log = csv.writer(log_file)
        log.writerow(['step', 'temperature', 'learning_rate', 'train_loss',
                      'test_elbo', 'test_recons', 'test_kl'])

        e0, r0, k0 = evaluate(model, x_test, tau, FLAGS.batch_size)
        print('Step 0 | test ELBO {:.2f} (recons {:.2f}, KL {:.2f})'.format(e0, r0, k0))
        log.writerow([0, float(tau.numpy()), FLAGS.learning_rate, '', e0, r0, k0])

        it = iter(dataset)
        running = []
        i = 0
        try:
            pbar = trange(1, FLAGS.num_iters + 1)
            for i in pbar:
                loss, _, _ = train_step(next(it))
                step.assign(i)
                running.append(float(loss))

                if i % FLAGS.anneal_every == 0:
                    tau.assign(max(FLAGS.init_temp * np.exp(-FLAGS.anneal_rate * i), FLAGS.min_temp))
                    optimizer.learning_rate.assign(optimizer.learning_rate * FLAGS.lr_decay)
                    pbar.set_postfix(loss='{:.2f}'.format(np.mean(running[-FLAGS.anneal_every:])),
                                     tau='{:.3f}'.format(float(tau.numpy())))

                if i % FLAGS.eval_every == 0 or i == FLAGS.num_iters:
                    train_loss = float(np.mean(running))
                    running = []
                    e, r, k = evaluate(model, x_test, tau, FLAGS.batch_size)
                    lr = float(optimizer.learning_rate.numpy())
                    tqdm.write('Step {} | tau {:.3f} | lr {:.2e} | train loss {:.2f} | '
                               'test ELBO {:.2f} (recons {:.2f}, KL {:.2f})'.format(
                                   i, float(tau.numpy()), lr, train_loss, e, r, k))
                    log.writerow([i, float(tau.numpy()), lr, train_loss, e, r, k])
                    log_file.flush()

                if i % FLAGS.checkpoint_every == 0:
                    manager.save(checkpoint_number=i)
        except KeyboardInterrupt:
            print('\nInterrupted at step {}'.format(i))

    path = manager.save(checkpoint_number=int(step.numpy()))
    print('Saved checkpoint {}'.format(path))
    print('Metrics written to {}'.format(log_path))
    plot_vae_gumbel(model, x_test)


def plot_vae_gumbel(model, x_test, nr_images_per_side=8):
    n = nr_images_per_side ** 2
    originals = x_test[:n]
    # Reconstructions: decoder mean for an exact categorical sample of q(y|x).
    y = sample_categorical(model.encode(originals))
    reconstructions = tf.sigmoid(model.decode(y)).numpy()
    plot_squares(originals, reconstructions, nr_images_per_side, FLAGS.results_dir)

    # Samples from the generative model: y ~ uniform categorical prior.
    prior_logits = tf.zeros([n, FLAGS.num_cat_dists, FLAGS.num_classes])
    samples = tf.sigmoid(model.decode(sample_categorical(prior_logits))).numpy()
    plot_samples(samples, nr_images_per_side, FLAGS.results_dir)
    print('Images written to {}'.format(FLAGS.results_dir))


def main():
    global FLAGS
    FLAGS = parser.parse_args()
    for d in (FLAGS.log_dir, FLAGS.data_dir, FLAGS.checkpoint_dir, FLAGS.results_dir):
        os.makedirs(d, exist_ok=True)
    train()


if __name__ == '__main__':
    main()
