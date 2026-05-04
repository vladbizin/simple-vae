import math
import torch
import torch.nn as nn

from typing import List, Literal, Optional, Tuple, Dict, Any
from functools import cached_property
from dataclasses import dataclass

from transformers import PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import ModelOutput

from models.loss import ContinuousBernoulliLoss, OptimalVarianceLoss


class VaeConfig(PretrainedConfig):
    model_type = "vae"
    
    def __init__(
        self,

        input_dim: int = 1,
        input_size: List[int] = [28, 28],
        latent_dim: int = 2,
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
        self.input_dim = input_dim
        self.input_size = input_size
        self.latent_dim = latent_dim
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
        self.input_dim = config.input_dim
        self.input_size = config.input_size
        self.condition_dim = config.condition_dim
        self.conv_args = config.encoder_conv

        self.encoder = nn.Sequential(*[
            layer for args in self.conv_args
            for layer in (nn.Conv2d(**args), nn.BatchNorm2d(args["out_channels"]), nn.LeakyReLU(0.01))
        ])

        self.fc_dim = math.prod(self.enc_output_dim) + self.condition_dim
        self.fc_mu = nn.Linear(self.fc_dim, config.latent_dim)
        self.fc_logvar = nn.Linear(self.fc_dim, config.latent_dim)

    @cached_property
    def enc_output_dim(self) -> Tuple[int, int, int]:
        def conv_output_size(input_size: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, **kwargs):
            numerator = input_size + 2 * padding - dilation * (kernel_size - 1) - 1
            return math.floor(numerator / stride) + 1

        out_h, out_w = self.input_size
        for conv_args in self.conv_args:
            out_h = conv_output_size(input_size=out_h, **conv_args)
            out_w = conv_output_size(input_size=out_w, **conv_args)

        return self.conv_args[-1]["out_channels"], out_h, out_w

    def forward(self, pixel_values: torch.FloatTensor, labels: Optional[torch.FloatTensor|torch.Tensor] = None) -> Tuple[torch.FloatTensor, torch.FloatTensor]:
        h = self.encoder(pixel_values).view(-1, self.fc_dim-self.condition_dim)
        if labels is not None:
            h = torch.concat((h, labels.float()), dim=1)
        return self.fc_mu(h), self.fc_logvar(h)


class VaeDecoder(nn.Module):
    def __init__(self, config: VaeConfig):
        super().__init__()
        self.output_dim = config.input_dim
        self.output_size = config.input_size
        self.condition_dim = config.condition_dim
        self.conv_args = config.decoder_conv

        self.decoder = nn.Sequential(*[
            layer for args in self.conv_args
            for layer in (
                nn.ConvTranspose2d(**args), nn.BatchNorm2d(args["out_channels"]), nn.LeakyReLU(0.01),
                nn.Conv2d(args["out_channels"], args["out_channels"], 3, 1, 1, 1), nn.BatchNorm2d(args["out_channels"]), nn.LeakyReLU(0.01) # adds smoothness
            )
        ])
        self.decoder = self.decoder[:-2]

        if config.output_activation == "sigmoid":
            self.decoder.append(nn.Sigmoid())
        elif config.output_activation == "tanh":
            self.decoder.append(nn.Tanh())
        
        self.fc_dim = math.prod(self.dec_input_dim)
        self.fc_in = nn.Linear(config.latent_dim + self.condition_dim, self.fc_dim)

    @cached_property
    def dec_input_dim(self) -> Tuple[int, int, int]:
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
            z = torch.concat((z, labels.float()), dim=1)
        h = self.fc_in(z).view(-1, *self.dec_input_dim)
        return self.decoder(h)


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

    def forward(self, pixel_values: torch.FloatTensor, labels: torch.Tensor, return_dict: bool = True, return_loss=True, **kwargs) -> VaeOutput:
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
