import math
import torch
import torch.nn as nn

from typing import List, Literal, Optional, Tuple
from functools import cached_property
from dataclasses import dataclass

from transformers import PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import ModelOutput


class CVaeConfig(PretrainedConfig):
    model_type = "vae"
    
    def __init__(
        self,

        input_dim: int = 1,
        input_size: List[int] = [28, 28],
        latent_dim: int = 2,
        condition_dim: int = 0,

        encoder_hidden_dims: List[int] = [4, 16, 64, 256, 1024],
        encoder_kernel_sizes: List[int] = [3, 3, 3, 3, 2],
        encoder_strides: List[int] = [2, 2, 2, 2, 1],
        encoder_paddings: List[int] = [1, 1, 1, 1, 0],

        decoder_hidden_dims: List[int] = [1024, 256, 64, 16, 4],
        decoder_kernel_sizes: List[int] = [2, 3, 3, 3, 3],
        decoder_strides: List[int] = [1, 2, 2, 2, 2],
        decoder_paddings: List[int] = [0, 1, 1, 1, 1],
        decoder_output_paddings: List[int] = [0, 1, 0, 1, 1],

        recon_loss: Literal["bce", "mse", "mae"] = "bce",
        output_activation: Optional[Literal["tanh", "sigmoid"]] = "sigmoid",
        kl_beta: float = 0.0025,
        
        **kwargs
    ):
        super().__init__(**kwargs)
        self.input_dim = input_dim
        self.input_size = input_size
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        
        self.encoder_hidden_dims = encoder_hidden_dims
        self.encoder_kernel_sizes = encoder_kernel_sizes
        self.encoder_strides = encoder_strides
        self.encoder_paddings = encoder_paddings

        self.decoder_hidden_dims = decoder_hidden_dims
        self.decoder_kernel_sizes = decoder_kernel_sizes
        self.decoder_strides = decoder_strides
        self.decoder_paddings = decoder_paddings
        self.decoder_output_paddings = decoder_output_paddings

        self.recon_loss = recon_loss
        self.output_activation = output_activation
        self.kl_beta = kl_beta


@dataclass
class VaeOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    recon_loss: torch.FloatTensor = None
    kl: torch.FloatTensor = None
    reconstruction: torch.FloatTensor = None


class CVaeEncoder(nn.Module):
    def __init__(self, config: CVaeConfig):
        super().__init__()
        self.input_dim = config.input_dim
        self.input_size = config.input_size
        self.condition_dim = config.condition_dim
        self.hidden_dims = config.encoder_hidden_dims
        self.kernel_sizes = config.encoder_kernel_sizes
        self.strides = config.encoder_strides
        self.paddings = config.encoder_paddings

        channels = [config.input_dim] + config.encoder_hidden_dims
        layers = []
        for i in range(len(config.encoder_hidden_dims)):
            layers.extend([
                nn.Conv2d(channels[i], channels[i+1], self.kernel_sizes[i], self.strides[i], self.paddings[i]),
                nn.BatchNorm2d(channels[i+1]),
                nn.LeakyReLU(0.01)
            ])
        self.encoder = nn.Sequential(*layers)

        self.fc_dim = math.prod(self.enc_output_dim) + config.condition_dim
        self.fc_mu = nn.Linear(self.fc_dim, config.latent_dim)
        self.fc_logvar = nn.Linear(self.fc_dim, config.latent_dim)

    @cached_property
    def enc_output_dim(self) -> Tuple[int, int, int]:
        def conv_output_size(input_size: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1):
            numerator = input_size + 2 * padding - dilation * (kernel_size - 1) - 1
            return math.floor(numerator / stride + 1)

        out_h, out_w = self.input_size
        for i in range(len(self.kernel_sizes)):
            out_h = conv_output_size(
                input_size=out_h,
                kernel_size=self.kernel_sizes[i],
                stride=self.strides[i] if self.strides is not None else 1,
                padding=self.paddings[i] if self.paddings is not None else 0,
            )
            out_w = conv_output_size(
                input_size=out_w,
                kernel_size=self.kernel_sizes[i],
                stride=self.strides[i] if self.strides is not None else 1,
                padding=self.paddings[i] if self.paddings is not None else 0,
            )
        return self.hidden_dims[-1], out_h, out_w

    def forward(self, pixel_values: torch.FloatTensor, condition: Optional[torch.FloatTensor|torch.Tensor] = None) -> Tuple[torch.FloatTensor, torch.FloatTensor]:
        h = self.encoder(pixel_values).view(-1, self.fc_dim-self.condition_dim)
        h_c = torch.concat((h, condition.float()), dim=1)
        return self.fc_mu(h_c), self.fc_logvar(h_c)


class CVaeDecoder(nn.Module):
    def __init__(self, config: CVaeConfig):
        super().__init__()
        self.output_dim = config.input_dim
        self.latent_dim = config.latent_dim
        self.output_size = config.input_size
        self.hidden_dims = config.decoder_hidden_dims
        self.kernel_sizes = config.decoder_kernel_sizes
        self.strides = config.decoder_strides
        self.paddings = config.decoder_paddings
        self.output_paddings = config.decoder_output_paddings

        channels = config.decoder_hidden_dims + [config.input_dim]
        layers = []
        for i in range(len(config.decoder_hidden_dims)):
            layers.extend([
                nn.ConvTranspose2d(channels[i], channels[i+1], self.kernel_sizes[i], self.strides[i], self.paddings[i], self.output_paddings[i]),
                nn.BatchNorm2d(channels[i+1]),
                nn.LeakyReLU(0.01)
            ])

        layers.append(nn.Conv2d(config.input_dim, config.input_dim, 3, 1, 1))

        if config.output_activation == "sigmoid":
            layers.append(nn.Sigmoid())
        elif config.output_activation == "tanh":
            layers.append(nn.Tanh())
        
        self.decoder = nn.Sequential(*layers)
        self.fc_dim = math.prod(self.dec_input_dim)
        self.fc_in = nn.Linear(config.latent_dim + config.condition_dim, self.fc_dim)

    @cached_property
    def dec_input_dim(self) -> Tuple[int, int, int]:
        def transpose_conv_input_size(output_size: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, output_padding: int = 0):
            numerator = output_size + 2 * padding - dilation * (kernel_size - 1) - output_padding - 1
            return math.ceil(numerator / stride) + 1

        in_h, in_w = self.output_size
        for i in range(len(self.kernel_sizes)):
            in_h = transpose_conv_input_size(
                output_size=in_h,
                kernel_size=self.kernel_sizes[-1-i],
                stride=self.strides[-1-i] if self.strides is not None else 1,
                padding=self.paddings[-1-i] if self.paddings is not None else 0,
                output_padding=self.output_paddings[-1-i] if self.output_paddings is not None else 0,
            )
            in_w = transpose_conv_input_size(
                output_size=in_w,
                kernel_size=self.kernel_sizes[-1-i],
                stride=self.strides[-1-i] if self.strides is not None else 1,
                padding=self.paddings[-1-i] if self.paddings is not None else 0,
                output_padding=self.output_paddings[-1-i] if self.output_paddings is not None else 0,
            )
        return self.hidden_dims[0], in_h, in_w

    def forward(self, z: torch.FloatTensor, condition: Optional[torch.FloatTensor|torch.Tensor] = None) -> torch.FloatTensor:
        z_c = torch.concat((z, condition.float()), dim=1)
        h = self.fc_in(z_c).view(-1, *self.dec_input_dim)
        return self.decoder(h)


class CVaeModel(PreTrainedModel):
    config_class = CVaeConfig
    base_model_prefix = "vae"
    
    def __init__(self, config: CVaeConfig):
        super().__init__(config)
        self.config = config
        self.encoder = CVaeEncoder(config)
        self.decoder = CVaeDecoder(config)

        if config.recon_loss == "bce":
            self.recon_loss = nn.BCELoss()
        elif config.recon_loss == "mse":
            self.recon_loss = nn.MSELoss()
        elif config.recon_loss == "mae":
            self.recon_loss = nn.L1Loss()

        self.post_init()

    def reparameterize(self, mu: torch.FloatTensor, logvar: torch.FloatTensor) -> torch.FloatTensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    @staticmethod
    def kl(mu: torch.FloatTensor, logvar: torch.FloatTensor) -> torch.FloatTensor:
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()

    def forward(self, pixel_values: torch.FloatTensor, labels: torch.Tensor | torch.FloatTensor, return_dict: bool = True, return_loss=True, **kwargs) -> VaeOutput:
        mu, logvar = self.encoder(pixel_values, condition=labels)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decoder(z, condition=labels)
        
        kl = self.kl(mu, logvar)
        recon_loss = self.recon_loss(reconstruction, pixel_values)
        loss = recon_loss + self.config.kl_beta * kl if return_loss else None
        
        if not return_dict:
            return (loss, recon_loss.detach().unsqueeze(0), kl.detach().unsqueeze(0), reconstruction)

        return VaeOutput(
            loss=loss,
            recon_loss=recon_loss.detach().unsqueeze(0),
            kl=kl.detach().unsqueeze(0),
            reconstruction=reconstruction
        )


def main():
    import yaml
    from argparse import ArgumentParser
    from datasets import load_dataset
    from transformers import Trainer, TrainingArguments, EvalPrediction
    from torchvision.transforms import ConvertImageDtype, Compose

    # parse args and load config
    parser = ArgumentParser()
    parser.add_argument("-c", "--config", default="contrib/configs/vae_mnist.yaml", help="Path to config file")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    # prepare dataset
    dataset = load_dataset(config["hf_dataset"])
    dataset.set_format("torch")
    transform = Compose([ConvertImageDtype(torch.float32)])
    dataset = dataset.map(
        lambda item: {"pixel_values": transform(item["image"]), "labels": torch.nn.functional.one_hot(item["label"], num_classes=10)},
        remove_columns=["image", "label"]
    )

    # prepare model
    model_config = CVaeConfig(**config["cvae_config"])
    model = CVaeModel(model_config)

    # train
    def compute_metrics(eval_pred: EvalPrediction):
        return {
            "reconstruction_loss": eval_pred.predictions[0].mean(0),
            "kl": eval_pred.predictions[1].mean(0)
        }
    
    training_args = TrainingArguments(**config["trainig_arguments"])

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        compute_metrics=compute_metrics,
    )

    trainer.train()

if __name__ == "__main__":
    main()
