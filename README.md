# Simple VAEs

Clean, config-driven implementations of **Variational Autoencoders** and **Conditional Variational Autoencoders** built on HuggingFace Transformers. Experiment with different architectures, loss functions, and datasets through YAML configs and Jupyter notebooks -- no CLI scripts, no boilerplate.

## What's inside

- **Single model, two modes** -- `VaeModel` handles both VAE and CVAE. Set `condition_dim > 0` and you get a conditional model; leave it at 0 and labels are ignored entirely.
- **Five reconstruction losses** -- BCE, MSE, MAE, Continuous Bernoulli ([arXiv:1907.06845](https://arxiv.org/abs/1907.06845)), and Optimal Variance ([arXiv:2006.13202](https://arxiv.org/abs/2006.13202)). Swap with one line in a YAML config.
- **Two latent modes** -- Flat latent vectors (MNIST, CIFAR) or spatial latent maps (ImageNet). Controlled by `flat_latent`.
- **17 ready-made configs** across MNIST, CIFAR-10, and ImageNet-1k.
- **Visualization toolkit** -- Latent manifold grids, reconstruction comparisons, latent interpolation, posterior scatter plots, and normality diagnostics.

## Quick start

### Install

Requires Python >= 3.12 and [uv](https://github.com/astral-sh/uv).

```bash
uv sync                    # base dependencies
uv sync --extra dev        # + Jupyter
uv sync --extra cpu        # + PyTorch (CPU)
uv sync --extra cu128      # + PyTorch (CUDA 12.8)
```

The CUDA extras (`cu126`, `cu128`, `cu129`) and `cpu` conflict with each other -- pick one.

### Run an experiment

```bash
uv run jupyter lab
```

Then open a notebook in `notebooks/`, load a config, train, and explore.

## Project structure

```
src/
  vae.py              # VaeConfig, VaeEncoder, VaeDecoder, VaeModel
  losses.py           # ContinuousBernoulliLoss, OptimalVarianceLoss
  visualization.py    # Manifold, reconstruction, interpolation, posterior plots
contrib/
  configs/
    mnist/            # 8 configs: {c}vae_{bce,mse,cont_bern,optim_var}.yaml
    cifar/            # 8 configs: {c}vae_{bce,mse,cont_bern,optim_var}.yaml
    imagenet/         # 1 config:  vae_bce.yaml
notebooks/
  vae_mnist_playground.ipynb
  cvae_mnist_playground.ipynb
  vae_cifar_playground.ipynb
  cvae_cifar_playground.ipynb
  vae_imagenet1k_playground.ipynb
```

## Architecture

### VaeModel

`VaeModel` extends HuggingFace `PreTrainedModel` with `config_class = VaeConfig`. The full loss is:

```
loss = recon_loss + kl_beta * KL(q(z|x) || p(z))
```

where `kl_beta` controls the KL weight (important for avoiding KL vanishing on complex datasets).

**Encoder**: Stack of `Conv2d + BatchNorm2d + LeakyReLU(0.01)`. Outputs `mu` and `logvar` via a linear layer (flat latent) or 1x1 conv (spatial latent). In CVAE mode, one-hot labels are concatenated with the encoder features before the projection.

**Decoder**: Stack of `ConvTranspose2d + BatchNorm2d + LeakyReLU(0.01)` with an extra `Conv2d(3x3)` refinement after each transpose conv. Ends with `Sigmoid` or `Tanh`. In CVAE mode, labels are concatenated with the latent vector before projection.

**Spatial dimensions** are computed automatically via `@cached_property` on the encoder and decoder, so no manual size calculation is needed.

### VaeConfig key fields

| Field | Description | Default |
|---|---|---|
| `in_channels` | Input image channels | `1` |
| `image_size` | Input spatial size `[H, W]` | `[28, 28]` |
| `latent_dim` | Latent vector dimension | `2` |
| `flat_latent` | `True` = 1D latent vector, `False` = spatial latent map | `True` |
| `condition_dim` | `0` = VAE, `>0` = CVAE (number of classes) | `0` |
| `encoder_conv` | List of conv layer dicts | (see defaults) |
| `decoder_conv` | List of transpose conv layer dicts | (see defaults) |
| `recon_loss` | `"bce"`, `"mse"`, `"mae"`, `"cont_bern"`, `"optim_var"` | `"bce"` |
| `output_activation` | `"sigmoid"` or `"tanh"` | `"sigmoid"` |
| `kl_beta` | Weight for the KL term | `1.0` |

### Reconstruction losses

| Loss | Use when | Notes |
|---|---|---|
| `bce` | Pixel values in [0, 1] | Standard binary cross-entropy |
| `mse` | Pixel values in [-1, 1] (use `tanh` output) | L2 reconstruction |
| `mae` | Robust to outliers | L1 reconstruction |
| `cont_bern` | Pixel values in [0, 1] | Adds log-normalizing constant correction to BCE ([arXiv:1907.06845](https://arxiv.org/abs/1907.06845)) |
| `optim_var` | Pixel values in [-1, 1] (use `tanh` output) | Learns optimal variance from MSE itself, no hand-tuning ([arXiv:2006.13202](https://arxiv.org/abs/2006.13202)) |

## Config-driven experiments

Every experiment is defined by a YAML config. Example (`contrib/configs/mnist/vae_bce.yaml`):

```yaml
hf_dataset: "ylecun/mnist"

vae_config:
  in_channels: 1
  image_size: [28, 28]
  latent_dim: 2
  condition_dim: 0

  encoder_conv:
    - {in_channels: 1, out_channels: 8, kernel_size: 3, stride: 2, padding: 1}
    - {in_channels: 8, out_channels: 32, kernel_size: 3, stride: 2, padding: 1}
    - {in_channels: 32, out_channels: 128, kernel_size: 3, stride: 2, padding: 1}
    - {in_channels: 128, out_channels: 256, kernel_size: 3, stride: 2, padding: 1}
    - {in_channels: 256, out_channels: 512, kernel_size: 2, stride: 1, padding: 0}

  decoder_conv:
    - {in_channels: 512, out_channels: 256, kernel_size: 2, stride: 1, padding: 0, output_padding: 0}
    - {in_channels: 256, out_channels: 128, kernel_size: 3, stride: 2, padding: 1, output_padding: 1}
    - {in_channels: 128, out_channels: 32, kernel_size: 3, stride: 2, padding: 1, output_padding: 0}
    - {in_channels: 32, out_channels: 8, kernel_size: 3, stride: 2, padding: 1, output_padding: 1}
    - {in_channels: 8, out_channels: 1, kernel_size: 3, stride: 2, padding: 1, output_padding: 1}

  recon_loss: bce
  output_activation: sigmoid
  kl_beta: 0.001

training_arguments:
  output_dir: "experiments/vae/mnist/bce"
  num_train_epochs: 100
  learning_rate: 1.e-3
  lr_scheduler_type: cosine
  warmup_steps: 0.1
  per_device_train_batch_size: 256
```

### Available configs

| Dataset | VAE | CVAE |
|---|---|---|
| **MNIST** (1ch, 28x28, latent_dim=2) | `bce`, `mse`, `cont_bern`, `optim_var` | `bce`, `mse`, `cont_bern`, `optim_var` |
| **CIFAR-10** (3ch, 32x32, latent_dim=128) | `bce`, `mse`, `cont_bern`, `optim_var` | `bce`, `mse`, `cont_bern`, `optim_var` |
| **ImageNet-1k** (3ch, 256x256, latent_dim=256, spatial) | `bce` | -- |

## Visualization

`src/visualization.py` provides utilities for Jupyter notebooks:

| Function | What it does |
|---|---|
| `build_manifold` | Generate a 2D latent manifold grid by sampling from the inverse CDF of N(0,1) and decoding each point |
| `merge_manifold` | Stitch a 2D image grid into a single PIL Image |
| `display_reconstruction` | Show originals (top) vs reconstructions (bottom) side by side |
| `display_sample` | Show a row of decoded samples |
| `interpolate` | Linear interpolation between two latent vectors, decode each step |
| `merge_interpolation` | Stitch interpolation frames into a single row |
| `plot_posterior` | Scatter plot of q(z\|x) colored by class labels |
| `plot_multivariate_standard_normal` | Diagnostic: histograms of per-dimension means/stds, Q-Q plot, and marginal distributions overlaid with N(0,1) PDF |

### Example outputs

<!-- Replace these paths with your actual image files -->

**Latent manifold (MNIST, 2D)**  
![Latent manifold](docs/mnist_2d_manifold.jpeg)

**Posterior q(z|x) colored by digit class**  
![Posterior](docs/mnist_2d_posterior.jpeg)

**Latent interpolation between two cifar car images**  
![Interpolation](docs/interpolation.jpeg)

**Reconstruction: original (top) vs reconstructed (bottom)**  
![Reconstruction](docs/reconstruction.jpeg)

**Multivariate normal diagnostic**  
![Normality check](docs/normality_check.jpeg)

## Adding a new experiment

1. Create `contrib/configs/<dataset>/vae_<loss>.yaml` (copy an existing one as template).
2. Set `encoder_conv` / `decoder_conv` to produce matching spatial dimensions. The `@cached_property` size calculators handle this automatically given correct specs.
3. Open or create a notebook that loads the config, instantiates `VaeConfig` and `VaeModel`, and uses HuggingFace `Trainer` for training.

## Key implementation details

- **Reparameterization trick**: `z = mu + eps * exp(0.5 * logvar)` where `eps ~ N(0, I)`.
- **KL divergence**: Computed analytically as `-0.5 * sum(1 + logvar - mu^2 - exp(logvar))`, summed over the latent dimension and averaged over the batch.
- **CVAE conditioning**: One-hot labels are concatenated with encoder features (before mu/logvar projection) and with decoder latent vectors (before the latent projection). This is the standard concat-based conditioning approach.
- **KL beta**: MNIST uses `kl_beta=0.001`, while CIFAR-10 and ImageNet use `kl_beta=0.00003`. The lower value on complex datasets prevents KL vanishing.

## Dependencies

- [PyTorch](https://pytorch.org/) -- model implementation
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) -- `PreTrainedModel`, `Trainer`, `TrainingArguments`
- [HuggingFace Datasets](https://huggingface.co/docs/datasets) -- dataset loading
- [scipy](https://scipy.org/) -- Normal distribution inverse CDF for manifold generation
- [matplotlib](https://matplotlib.org/) + [seaborn](https://seaborn.pydata.org/) -- visualization
- [Pillow](https://python-pillow.org/) -- image stitching

## References

- Kingma & Welling, *Auto-Encoding Variational Bayes*, [arXiv:1312.6114](https://arxiv.org/abs/1312.6114)
- Sohn et al., *Learning Structured Output Representation using Deep Conditional Generative Models*, NeurIPS 2015
- Loaiza-Ganem & Cunningham, *The Continuous Bernoulli: Fixing a Pervasive Error in VAEs*, [arXiv:1907.06845](https://arxiv.org/abs/1907.06845)
- Liptsitz et al., *Scaling Autoregressive Models to High-Dimensional Data*, [arXiv:2006.13202](https://arxiv.org/abs/2006.13202)
