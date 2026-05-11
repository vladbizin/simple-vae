import torch
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from typing import Optional
from PIL import Image
from scipy import stats
from transformers import PreTrainedModel
from scipy.stats import Normal
from torchvision.transforms.functional import to_pil_image


def build_manifold(model: PreTrainedModel, mesh_size: int = 19, labels: Optional[torch.Tensor] = None, inverse_transform: torch.nn.Module = torch.nn.Identity()) -> list[list[Image.Image]]:
    if labels is not None:
        labels = labels.to(model.device)

    normal_dist = Normal(mu=0, sigma=1)
    probs_linspace = np.linspace(1 / (1 + mesh_size), 1 - 1 / (1 + mesh_size), num=mesh_size)

    img_mesh = []
    for p_1 in probs_linspace:
        curr_img = []
        for p_2 in probs_linspace:
            p_z = torch.tensor((normal_dist.icdf(p_1), normal_dist.icdf(p_2))).unsqueeze(0).float().to(model.device)
            with torch.no_grad():
                probs = model.decoder(p_z, labels=labels)[0]
            curr_img.append(to_pil_image(inverse_transform(probs)))
        img_mesh.append(curr_img)

    return img_mesh


def merge_manifold(img_mesh: list[list[Image.Image]]) -> Image.Image:
    total_width = sum(i.size[0] for i in img_mesh[0])
    total_height = sum(i.size[1] for i in img_mesh[0])

    manifold = Image.new('L', (total_width, total_height))

    x_offset = 0
    for x_imgs in img_mesh:
        y_offset = 0
        for x_y_img in x_imgs[::-1]:
            manifold.paste(x_y_img, (x_offset, y_offset))
            y_offset += x_y_img.size[1]
        x_offset += x_y_img.size[0]


    return manifold


def display_reconstruction(original: torch.Tensor, recon: torch.Tensor, new_size: Optional[int] = None) -> Image.Image:
    if new_size is None:
        new_size = original.shape[1] # B, H, W
    num_images = len(original)
    recon_pil = Image.new('RGB', (new_size * num_images, new_size *2))
    for i in range(num_images):
        recon_pil.paste(to_pil_image(original[i]).resize((new_size, new_size), resample=Image.LANCZOS), (i * new_size, 0))
        recon_pil.paste(to_pil_image(recon[i]).resize((new_size, new_size), resample=Image.LANCZOS), (i * new_size, new_size))
    return recon_pil


def display_sample(x: torch.Tensor, new_size: Optional[int] = None) -> Image.Image:
    if new_size is None:
        new_size = x.shape[1] # B, H, W
    num_images = len(x)
    merged = Image.new('RGB', (new_size * num_images, new_size))
    for i in range(num_images):
        merged.paste(to_pil_image(x[i]).resize((new_size, new_size), resample=Image.LANCZOS), (i * new_size, 0))
    return merged


def interpolate(model, left: torch.Tensor, right: torch.Tensor, labels: torch.Tensor, inverse_transform: torch.nn.Module = torch.nn.Identity(), num_images: int = 21) -> list[Image.Image]:
    z_intermediate = left + torch.linspace(0, 1, steps=num_images).unsqueeze(1) * (right - left)
    interpolation = []
    for p_z in z_intermediate.unsqueeze(1):
        with torch.no_grad():
            probs = model.decoder(p_z.to(model.device), labels.to(model.device))[0]
            interpolation.append(to_pil_image(inverse_transform(probs)))
    return interpolation


def merge_interpolation(interpolation: list[Image.Image], new_size: Optional[int] = None) -> Image.Image:
    if new_size is None:
        new_size = interpolation[0].size[0] # H, W
    num_images = len(interpolation)
    interpolated = Image.new('RGB', (new_size * num_images, new_size))
    for i, img in enumerate(interpolation):
        interpolated.paste(img.resize((new_size, new_size), resample=Image.LANCZOS), (i * new_size, 0))

    return interpolated


def plot_multivariate_standard_normal(X: np.ndarray) -> None:
    dim_means = X.mean(axis=0)  # mean for each feature
    dim_stds = X.std(axis=0)    # std for each feature (population std)

    # === 2. Set up the figure ===
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Verification: Multivariate Standard Normal (μ=0, σ=1)', fontsize=16, fontweight='bold')

    # --- Histogram of means across dimensions ---
    sns.histplot(dim_means, bins=50, kde=True, ax=axes[0, 0], color='skyblue', edgecolor='black')
    axes[0, 0].axvline(0, color='red', linestyle='--', label='Expected μ=0')
    axes[0, 0].set_title('Distribution of Per-Dimension Means')
    axes[0, 0].set_xlabel('Mean value'); axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].legend(); axes[0, 0].grid(alpha=0.3)

    # --- Histogram of stds across dimensions ---
    sns.histplot(dim_stds, bins=30, kde=True, ax=axes[0, 1], color='lightgreen', edgecolor='black')
    axes[0, 1].axvline(1, color='red', linestyle='--', label='Expected σ=1')
    axes[0, 1].set_title('Distribution of Per-Dimension Standard Deviations')
    axes[0, 1].set_xlabel('Std value'); axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].legend(); axes[0, 1].grid(alpha=0.3)

    # --- Q-Q plot of means (check normality of sampling distribution) ---

    stats.probplot(dim_means, dist=stats.norm(loc=0, scale=1/np.sqrt(X.shape[0])), plot=axes[0, 2])
    axes[0, 2].set_title('Q-Q Plot: Per-Dimension Means\n(should be ~N(0, 1/√n))')
    axes[0, 2].grid(alpha=0.3)

    # === 3. Marginal distributions for random dimensions ===
    np.random.seed(42)  # for reproducibility
    random_dims = np.random.choice(X.shape[1], size=3, replace=False)

    for idx, dim in enumerate(random_dims):
        ax = axes[1, idx]
        sns.histplot(X[:, dim], bins=50, kde=True, stat='density',
                    ax=ax, color='orchid', edgecolor='black', line_kws={'linewidth': 2})

        # Overlay theoretical standard normal PDF
        x_vals = np.linspace(-4, 4, 200)
        ax.plot(x_vals, stats.norm.pdf(x_vals, 0, 1), 'r--', linewidth=2, label='N(0,1) PDF')

        ax.set_title(f'Marginal Distribution: Dimension {dim}')
        ax.set_xlabel('Value'); ax.set_ylabel('Density')
        ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_posterior(z_x: np.ndarray, labels: list[int], palette: str = "tab10") -> None:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=z_x[:, 0], y=z_x[:, 1], hue=labels, palette=palette, size=10, alpha=0.8);
    plt.xlabel("Latent x")
    plt.ylabel("Latent y")
    plt.title("Distribution of q(z|x) for each label")
    plt.legend(title="Labels", loc="best")
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.show()
