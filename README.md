# VAE with Gumbel-Softmax

TensorFlow 2 implementation of a Variational Autoencoder with a Gumbel-Softmax (Concrete) categorical latent, trained on binarized MNIST. Refer to the following papers:

* [Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144) by Jang, Gu and Poole
* [The Concrete Distribution: A Continuous Relaxation of Discrete Random Variables](https://arxiv.org/abs/1611.00712) by Maddison, Mnih and Teh
* [REBAR: Low-variance, unbiased gradient estimates for discrete latent variable models](https://arxiv.org/abs/1703.07370) by Tucker, Mnih, Maddison, Lawson and Sohl-Dickstein

Also included is a Jupyter notebook that shows how the Gumbel-Max trick for sampling discrete variables relates to Concrete distributions.

## Table of Contents
* [Installation](#installation)
* [Training](#training)
* [Docker](#docker)
* [Notebook](#notebook)
* [Results](#results)
* [Citing VAE-Gumbel-Softmax](#citing-vae-gumbel-softmax)

## Installation

Requires Python 3.10 or newer and TensorFlow 2.16 or newer (tested with Python 3.14, TensorFlow 2.22.1 and NumPy 2.5.5 on macOS arm64 and on Linux with CUDA). Create a virtual environment inside the repository and install the dependencies:

```shell
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The model is a small MLP, so CPU training is fast (about 190 iterations per second on an Apple M5 Max). For CUDA on Linux, install TensorFlow with its bundled CUDA libraries, and the script then runs on the GPU without any change (tested on an RTX 5090, about 380 iterations per second):

```shell
pip install "tensorflow[and-cuda]" -r requirements.txt
```

## Training

Train on MNIST (downloaded to `data/` on first run):

```shell
python vae_gumbel_softmax.py
```

The script prints the test ELBO every `--eval_every` steps and writes

* `log/metrics.csv`: temperature, learning rate, training loss and test ELBO, reconstruction and KL terms,
* `checkpoint/<timestamp>/`: TensorFlow checkpoints,
* `results/original.png`, `results/recons.png`, `results/combined.png`: test images and their reconstructions,
* `results/samples.png`: samples decoded from the uniform categorical prior.

Run `python vae_gumbel_softmax.py --help` for all options, for example `--num_iters`, `--num_cat_dists`, `--num_classes`, `--straight_through`, `--init_temp`, `--min_temp` and `--anneal_rate`.

The training loss is the negative ELBO with relaxed Gumbel-Softmax samples. The reported test ELBO uses exact categorical samples of q(y|x), so it is a valid lower bound on log p(x) for the discrete model.

## Docker

Train using Docker (CPU):

```shell
docker build -t vae-gs .
docker run vae-gs
```

## Notebook

```shell
pip install -r requirements-notebook.txt
jupyter notebook notebooks/concrete_distribution.ipynb
```

The last section of the notebook plots `log/metrics.csv` and the images in `results/`, so run the training script first.

## Results

### Hyperparameters
```
Batch Size:                         100
Number of Iterations:               50000
Learning Rate:                      0.001, multiplied by 0.9 every 1000 steps
Latent:                             20 categorical variables with 10 classes each
Initial Temperature:                1.0
Minimum Temperature:                0.5
Anneal Rate:                        0.00003, temperature updated every 1000 steps
Straight-Through Gumbel-Softmax:    False
KL-divergence:                      Analytic, categorical posterior vs. uniform categorical prior
```

### Test ELBO

Test ELBO on the binarized MNIST test set (10,000 images), estimated with one exact categorical sample per image, from a run of the default settings (`python vae_gumbel_softmax.py`, about 11 minutes on an Apple M5 Max CPU):

| Step | Temperature | Test ELBO (nats) | Reconstruction | KL |
|-----:|------------:|-----------------:|---------------:|---:|
| 0 | 1.000 | -544.82 | -544.31 | 0.52 |
| 5,000 | 0.861 | -121.11 | -103.03 | 18.08 |
| 10,000 | 0.741 | -112.97 | -93.93 | 19.03 |
| 25,000 | 0.500 | -104.36 | -83.68 | 20.68 |
| 50,000 | 0.500 | -102.68 | -81.86 | 20.82 |

For reference, the Gumbel-Softmax paper reports a negative ELBO of 101.5 for the same 784-512-256-(20x10)-256-512-784 architecture.

### MNIST
| Ground Truth 	| Reconstructions 	| Prior Samples 	|
|:------------:	|:---------------:	|:-------------:	|
|![](results/original.png) | ![](results/recons.png)| ![](results/samples.png)|

### Citing VAE-Gumbel-Softmax
If you use VAE-Gumbel-Softmax in a scientific publication, I would appreciate references to the source code.

Biblatex entry:

```latex
@misc{VAEGumbelSoftmax,
  author = {Thangarasa, Vithursan},
  title = {VAE-Gumbel-Softmax},
  year = {2017},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/vithursant/VAE-Gumbel-Softmax}}
}
```
