import math
import torch
import torch.nn as nn

from typing import List, Literal, Optional, Tuple, Dict, Any
from functools import cached_property
from dataclasses import dataclass

from transformers import PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import ModelOutput

from src.losses import ContinuousBernoulliLoss, OptimalVarianceLoss


class VaeConfig(PretrainedConfig):
    model_type = "vae"

    def __init__(
        self,

        in_channels: int = 1,
        image_size: List[int] = [28, 28],
        latent_dim: int = 2,
        flat_latent: bool = True,
        condition_dim: int = 0,

        encoder_conv: List[Dict[str, Any]] = [
            {"in_channels":   1, "out_channels":    4, "kernel_size": 3, "stride": 2, "padding": 1},
            {"in_channels":   4, "out_channels":   16, "kernel_size": 3, "stride": 2, "padding": 1},
            {"in_channels":  16, "out_channels":   64, "kernel_size": 3, "stride": 2, "padding": 1},
            {"in_channels":  64, "out_channels":  256, "kernel_size": 3, "stride": 2, "padding": 1},
            {"in_channels": 256, "out_channels": 1024, "kernel_size": 3, "stride": 1, "padding": 0},
        ],

        decoder_conv: List[Dict[str, Any]] = [
            {"in_channels": 1024, "out_channels": 256, "kernel_size": 2, "stride": 1, "padding": 0, "output_padding": 0},
            {"in_channels":  256, "out_channels":  64, "kernel_size": 3, "stride": 2, "padding": 1, "output_padding": 1},
            {"in_channels":   64, "out_channels":  16, "kernel_size": 3, "stride": 2, "padding": 1, "output_padding": 0},
            {"in_channels":   16, "out_channels":   4, "kernel_size": 3, "stride": 2, "padding": 1, "output_padding": 1},
            {"in_channels":    4, "out_channels":   1, "kernel_size": 3, "stride": 1, "padding": 1, "output_padding": 1},
        ],

        recon_loss: Literal["bce", "mse", "mae", "cont_bern", "optim_var"] = "bce",
        output_activation: Optional[Literal["tanh", "sigmoid"]] = "sigmoid",
        kl_beta: float = 1.,

        **kwargs
    ):
        super().__init__(**kwargs)
        self.in_channels = in_channels
        self.image_size = image_size
        self.latent_dim = latent_dim
        self.flat_latent = flat_latent
        self.condition_dim = condition_dim

        self.encoder_conv = encoder_conv
        self.decoder_conv = decoder_conv

        self.recon_loss = recon_loss
        self.output_activation = output_activation
        self.kl_beta = kl_beta


@dataclass
class VaeOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    recon_loss: torch.FloatTensor = None
    kl_loss: torch.FloatTensor = None
    reconstruction: torch.FloatTensor = None


class VaeEncoder(nn.Module):
    def __init__(self, config: VaeConfig):
        super().__init__()
        self.in_channels = config.in_channels
        self.image_size = config.image_size
        self.condition_dim = config.condition_dim
        self.latent_dim = config.latent_dim
        self.flat_latent = config.flat_latent
        self.conv_args = config.encoder_conv

        self.convs = nn.Sequential(*[
            layer for args in self.conv_args
            for layer in (nn.Conv2d(**args), nn.BatchNorm2d(args["out_channels"]), nn.LeakyReLU(0.01))
        ])

        if self.flat_latent:
            self.flattened_size = math.prod(self.output_shape) + self.condition_dim
            self.mu = nn.Linear(self.flattened_size, config.latent_dim)
            self.logvar = nn.Linear(self.flattened_size, config.latent_dim)
        else:
            self.mu = nn.Conv2d(self.conv_args[-1]["out_channels"] + self.condition_dim, self.latent_dim, kernel_size=1)
            self.logvar = nn.Conv2d(self.conv_args[-1]["out_channels"] + self.condition_dim, self.latent_dim, kernel_size=1)

    @cached_property
    def output_shape(self) -> Tuple[int, int, int]:
        def conv_output_size(input_size: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, **kwargs):
            numerator = input_size + 2 * padding - dilation * (kernel_size - 1) - 1
            return math.floor(numerator / stride) + 1

        out_h, out_w = self.image_size
        for conv_args in self.conv_args:
            out_h = conv_output_size(input_size=out_h, **conv_args)
            out_w = conv_output_size(input_size=out_w, **conv_args)

        return self.conv_args[-1]["out_channels"], out_h, out_w

    def forward(self, pixel_values: torch.FloatTensor, labels: Optional[torch.FloatTensor|torch.Tensor] = None) -> Tuple[torch.FloatTensor, torch.FloatTensor]:
        h = self.convs(pixel_values)
        if self.flat_latent:
            h = h.view(-1, self.flattened_size - self.condition_dim)

        if labels is not None:
            if not self.flat_latent:
                labels = labels.view(-1, self.condition_dim, 1, 1).expand(-1, self.condition_dim, *self.output_shape[1:])

            h = torch.concat((h, labels.float()), dim=1)

        return self.mu(h), self.logvar(h)


class VaeDecoder(nn.Module):
    def __init__(self, config: VaeConfig):
        super().__init__()
        self.out_channels = config.in_channels
        self.output_size = config.image_size
        self.condition_dim = config.condition_dim
        self.latent_dim = config.latent_dim
        self.flat_latent = config.flat_latent
        self.conv_args = config.decoder_conv

        self.convs = nn.Sequential(*[
            layer for args in self.conv_args
            for layer in (
                nn.ConvTranspose2d(**args), nn.BatchNorm2d(args["out_channels"]), nn.LeakyReLU(0.01),
                nn.Conv2d(args["out_channels"], args["out_channels"], 3, 1, 1, 1), nn.BatchNorm2d(args["out_channels"]), nn.LeakyReLU(0.01)
            )
        ])
        self.convs = self.convs[:-2]

        if config.output_activation == "sigmoid":
            self.convs.append(nn.Sigmoid())
        elif config.output_activation == "tanh":
            self.convs.append(nn.Tanh())

        if self.flat_latent:
            self.flattened_size = math.prod(self.input_shape)
            self.latent_proj = nn.Linear(config.latent_dim + self.condition_dim, self.flattened_size)
        else:
            self.latent_proj = nn.Conv2d(config.latent_dim + self.condition_dim, self.conv_args[0]["in_channels"], kernel_size=1)

    @cached_property
    def input_shape(self) -> Tuple[int, int, int]:
        def transpose_conv_input_size(output_size: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, output_padding: int = 0, **kwargs):
            numerator = output_size + 2 * padding - dilation * (kernel_size - 1) - output_padding - 1
            return math.ceil(numerator / stride) + 1

        in_h, in_w = self.output_size
        for args in self.conv_args[::-1]:
            in_h = transpose_conv_input_size(output_size=in_h, **args)
            in_w = transpose_conv_input_size(output_size=in_w, **args)
        return self.conv_args[0]["in_channels"], in_h, in_w

    def forward(self, z: torch.FloatTensor, labels: Optional[torch.FloatTensor|torch.Tensor] = None) -> torch.FloatTensor:
        if labels is not None:
            if not self.flat_latent:
                labels = labels.view(-1, self.condition_dim, 1, 1).expand(-1, self.condition_dim, *self.input_shape[1:])
            z = torch.concat((z, labels.float()), dim=1)

        h = self.latent_proj(z)

        if self.flat_latent:
            h = h.view(-1, *self.input_shape)

        return self.convs(h)


class VaeModel(PreTrainedModel):
    config_class = VaeConfig
    base_model_prefix = "vae"

    def __init__(self, config: VaeConfig):
        super().__init__(config)
        self.config = config
        self.kl_beta = config.kl_beta
        self.is_conditioned = bool(config.condition_dim)
        self.encoder = VaeEncoder(config)
        self.decoder = VaeDecoder(config)

        match config.recon_loss:
            case "bce":
                self.recon_loss = nn.BCELoss(reduction="mean")
            case "mse":
                self.recon_loss = nn.MSELoss(reduction="mean")
            case "mae":
                self.recon_loss = nn.L1Loss(reduction="mean")
            case "cont_bern":
                self.recon_loss = ContinuousBernoulliLoss(reduction="mean")
            case "optim_var":
                self.recon_loss = OptimalVarianceLoss(reduction="mean")


        self.post_init()

    def reparameterize(self, mu: torch.FloatTensor, logvar: torch.FloatTensor) -> torch.FloatTensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    @staticmethod
    def kl_loss(mu: torch.FloatTensor, logvar: torch.FloatTensor) -> torch.FloatTensor:
        # sum across latent dim, mean across batch
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()

    def forward(self, pixel_values: torch.FloatTensor, labels: Optional[torch.Tensor]=None, return_dict: bool = True, return_loss=True, **kwargs) -> VaeOutput:
        mu, logvar = self.encoder(pixel_values, labels=labels if self.is_conditioned else None)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decoder(z, labels=labels if self.is_conditioned else None)

        kl_loss = self.kl_loss(mu, logvar)
        recon_loss = self.recon_loss(reconstruction, pixel_values)
        loss = recon_loss + self.kl_beta * kl_loss if return_loss else None

        if not return_dict:
            return (loss, recon_loss.detach().unsqueeze(0), kl_loss.detach().unsqueeze(0), reconstruction)

        return VaeOutput(
            loss=loss,
            recon_loss=recon_loss.detach().unsqueeze(0),
            kl_loss=kl_loss.detach().unsqueeze(0),
            reconstruction=reconstruction
        )
