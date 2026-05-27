"""
A script to train a diffusion model for unconditional generation.
"""

import os
import csv
import math
import torch
import wandb
import numpy as np
from tqdm import tqdm
from pathlib import Path
import torch.optim as optim
from tqdm.notebook import tqdm
import matplotlib.pyplot as plt
from argparse import ArgumentParser
from torch.utils.data import DataLoader
from env_config import get_env


# Local imports
from data.SQG.constants import data_mean, data_std
from data.SQG.sqg_dataset import SQGDataset
from networks.diffusion_networks import SongUNet

DATA_PATH = get_env('UNCOND_DATA_PATH')


def etaz_loss(z0, z1): return z0
def eta1_loss(z0, z1): return z1
def b_loss(z0, z1): return z1 - z0


TARGET_FNS = {
    'etaz_loss': etaz_loss,
    'eta1_loss': eta1_loss,
    'b_loss': b_loss
}


def loss_fn(model, batch, target_fn):
    """
    Compute the training loss for a flow/interpolation-based model.

    The function samples a random interpolation point between Gaussian noise
    and the input batch, evaluates the model prediction at that point, and
    computes the objective against a target vector field.

    Args:
        model (Callable):
            Model that takes interpolated samples `zt` and time values `t`
            and returns predictions with shape `(B, C, H, W)`.

        batch (torch.Tensor):
            Input batch of data with shape `(B, C, H, W)` where:
                - B: batch size
                - C: number of channels
                - H: image height
                - W: image width

        target_fn (Callable):
            Function that computes the training target from `(z0, z1)`.
            It should return a tensor with shape `(B, C, H, W)`.

    Returns:
        torch.Tensor:
            Scalar loss value.

    Notes:
        The interpolation is defined as

            zt = (1 - t) * z0 + t * z1

        where `z0 ~ N(0, I)` and `t ~ Uniform(0, 1)`.
    """
    z0 = torch.randn_like(batch, device=batch.device)
    z1 = batch

    t = torch.rand(batch.shape[0], device=batch.device)
    zt = (1 - t[:, None, None, None]) * z0 + t[:, None, None, None] * z1

    pred = model(zt, t)
    target = target_fn(z0, z1)
    loss = torch.mean(0.5 * (pred - target) ** 2)

    return loss


def parse_args():
    parser = ArgumentParser(
        description="Train a diffusion model for unconditional generation.")

    # Logging arguments
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=get_env("WANDB_ENTITY"),
        help="Wandb entity",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=get_env("WANDB_PROJECT"),
        help="Wandb run project",
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default="",
        help="Wandb run name",
    )
    parser.add_argument(
        "--target_fn",
        type=str,
        default="b_loss",
        choices=["b_loss", "etaz_loss", "eta1_loss"],
        help="Which target function to use for the loss",
    )

    # Data arguments
    parser.add_argument("--nx", type=int, default=64,
                        help="Spatial resolution")
    parser.add_argument("--h", type=int, default=3,
                        help="Forecast lead time in hours")
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Path to data root. Overrides UNCOND_DATA_PATH from .env if provided.",
    )

    # Training hyperparameters
    parser.add_argument("--learning_rate", type=float,
                        default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float,
                        default=1e-4, help="Weight decay")
    parser.add_argument("--num_epochs", type=int,
                        default=50, help="Number of epochs")
    parser.add_argument("--start_factor", type=float,
                        default=0.001, help="Warmup scheduler start factor")
    parser.add_argument("--end_factor", type=float,
                        default=1.0, help="Warmup scheduler end factor")
    parser.add_argument("--total_iters", type=int,
                        default=1000, help="Warmup scheduler total iters")
    parser.add_argument("--batch_size", type=int, default=200,
                        help="Batch size for training dataloader")
    parser.add_argument("--channels", type=int, default=32,
                        help="Number of channels in the model")

    return parser.parse_args()


def train(args):
    run = wandb.init(
        entity=args.wandb_entity,
        project=args.wandb_project,
        name=args.wandb_run_name or None,
        config=vars(args)
    )

    result_path = Path(f'results/{run.name}')
    result_path.mkdir(parents=True, exist_ok=True)

    data_root = args.data_path or DATA_PATH
    if not data_root:
        raise ValueError(
            "No data path configured. Set UNCOND_DATA_PATH in .env or pass --data_path."
        )

    # --- Dataloaders with batch size from args ---
    train_data_path = os.path.join(data_root, "train")
    dataset = SQGDataset(
        train_data_path, nx=args.nx, h=args.h, standardize=True)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    print("Number of training batches:", len(dataloader), flush=True)

    validation_path = os.path.join(data_root, "val")
    val_dataset = SQGDataset(
        validation_path, nx=args.nx, h=args.h, standardize=True)
    val_dataloader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False)

    model = SongUNet(img_resolution=args.nx, in_channels=2, out_channels=2,
                     embedding_type='fourier', encoder_type='residual', decoder_type='standard',
                     channel_mult_noise=2, resample_filter=[1, 3, 3, 1], model_channels=args.channels, channel_mult=[2, 2, 2],
                     attn_resolutions=[args.nx//2,]
                     )
    print("Num params: ", sum(p.numel()
          for p in model.parameters()) / 1e6, "M", flush=True)

    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    model.to(device)
    print(f"device: {device}", flush=True)

    learning_rate = args.learning_rate
    weight_decay = args.weight_decay
    num_epochs = args.num_epochs
    target_fn = TARGET_FNS[args.target_fn]

    optimizer = optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs)
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=args.start_factor,
        end_factor=args.end_factor,
        total_iters=args.total_iters
    )

    loss_values = []
    val_loss_values = []
    best_val_loss = float('inf')

    # Setup for logging
    log_file_path = result_path / f'training_log.csv'
    with open(log_file_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Epoch', 'Average Training Loss', 'Validation Loss'])

    # Training loop
    for epoch in tqdm(range(num_epochs)):
        model.train()
        total_train_loss = 0
        for step, image in enumerate(dataloader, start=1):
            image = image.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model, image, target_fn)
            total_train_loss += loss.item()
            loss.backward()
            optimizer.step()
            warmup_scheduler.step()

            wandb.log(
                {"train/loss_step": loss.item(),
                 "train/global_step": epoch * len(dataloader) + step}
            )

        avg_train_loss = total_train_loss / len(dataloader)

        # Validation phase
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for image in tqdm(val_dataloader):
                image = image.to(device)
                loss = loss_fn(model, image, target_fn)
                total_val_loss += loss.item()
            avg_val_loss = total_val_loss / len(val_dataloader)

        # Checkpointing
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), result_path/f'best_model.pth')

        scheduler.step()

        # Generate sample
        sampler = Sampler(device=device, members=20, eps=lambda t: 0.03 *
                          (1-t), steps=100, model=model, debug=False)
        with torch.no_grad():
            sample = sampler.sample().cpu()

        # Plot sample
        fig, axs = plt.subplots(2, 3, figsize=(6, 4), constrained_layout=True)
        axs = axs.flatten()
        for i in range(6):
            axs[i].imshow(sample.numpy()[i, 0], cmap='jet', vmin=-3, vmax=3)
            axs[i].axis('off')
        plt.savefig(result_path/f'sample_epoch_{epoch+1}.png')
        plt.close(fig)

        # Plot spectrum
        truth = next(iter(val_dataloader))
        save_spectrum(sample, truth, result_path, epoch)

        loss_values.append([avg_train_loss])
        val_loss_values.append(avg_val_loss)

        with open(log_file_path, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([epoch+1, avg_train_loss, avg_val_loss])

        print(
            f'Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_train_loss:.4f}, Validation Loss: {avg_val_loss:.4f}', flush=True)

        # WANDB LOGGING
        wandb.log({
            "epoch": epoch + 1,
            "train/loss_epoch": avg_train_loss,
            "val/loss_epoch": avg_val_loss,
            "sample": wandb.Image(str(result_path/f"sample_epoch_{epoch+1}.png")),
            "spectrum": wandb.Image(str(result_path/f"spectrum_epoch_{epoch+1}.png")),
        })

        torch.save(model.state_dict(), result_path/f'final_model.pth')

    run.finish()


class Sampler():
    def __init__(self, device, members, eps, steps, model, debug=False):
        self.model = model
        self.device = device
        self.members = members

        self.beta = lambda t: t
        self.alpha = lambda t: 1 - t  # Adjusted alpha to account for prior noise
        self.beta_dot = lambda t: 1  # Derivative of beta with respect to t
        self.alpha_dot = lambda t: - 1  # Derivative of alpha with respect to t
        self.gamma = lambda t: self.alpha(
            t) * self.beta_dot(t) - self.beta(t) * self.alpha_dot(t)

        self.invert_eps = eps
        self.invert_steps = steps
        self.eps = eps
        self.steps = steps

        self.debug = debug

    # Euler-Maruyama sampling with learned b
    def sample(self, z0=None):
        eps = self.eps
        steps = self.steps

        if z0 is None:
            z0 = torch.randn((self.members, 2, 64, 64), device=self.device)

        with torch.no_grad():
            tmin, tmax = 0, 1
            zt = z0

            ts = torch.linspace(tmin, tmax, steps+1, device=self.device)[:-1]
            dt = (tmax - tmin) / steps

            if self.debug:
                enum = tqdm(ts)
            else:
                enum = ts

            zs = [zt.clone().cpu()] if self.debug else None

            for t in enum:
                beta_t, alpha_t = self.beta(t), self.alpha(t)
                beta_dot_t, gamma_t = self.beta_dot(t), self.gamma(t)

                eps_t = eps(t)

                t_tensor = torch.ones((self.members,), device=self.device) * t
                b = self.model(zt, t_tensor)

                if t < 1.0:
                    s = (beta_t * b - beta_dot_t * zt) / \
                        (alpha_t * gamma_t)  # s = (t * b - zt) / (1 - t)
                else:
                    s, eps_t = 0, 0

                dz = (b + s * eps_t) * dt
                dW = torch.randn_like(zt) * math.sqrt(2*math.fabs(dt) * eps_t)

                zt = zt + dz + dW

                if self.debug:
                    zs.append(zt.clone().cpu())

            if self.debug:
                return zt, torch.stack(zs, dim=1)
            else:
                return zt


def power_spectrum(x):
    """
    Compute 2D power spectrum for batched input.
    x shape: (B, C, H, W)
    returns: (B, H, W) averaged over channels
    """
    fft2 = torch.fft.fft2(x, norm="ortho")      # (B, C, H, W)
    fftshift = torch.fft.fftshift(fft2, dim=(-2, -1))
    psd2D = torch.abs(fftshift) ** 2
    return psd2D.mean(1)   # average over channels -> (B, H, W)


def radial_average(psd2D):
    """
    Radially average 2D power spectrum.
    psd2D shape: (B, H, W)
    returns: (B, R) radial profiles, where R = max(H,W)//2
    """
    B, H, W = psd2D.shape
    cy, cx = H // 2, W // 2
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    r = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r = r.to(torch.int64)

    R = r.max().item() + 1
    radial_profiles = []
    for b in range(B):
        tbin = torch.bincount(
            r.flatten(), weights=psd2D[b].flatten(), minlength=R)
        nr = torch.bincount(r.flatten(), minlength=R)
        radial_profiles.append(tbin / torch.clamp(nr, min=1))
    return torch.stack(radial_profiles)  # (B, R)


def save_spectrum(sample, truth, result_path, epoch):
    # Compute power spectra
    ps_truth = power_spectrum(truth)
    ps_forecast = power_spectrum(sample)

    # Radially averaged
    rad_truth = radial_average(ps_truth)       # (B, R)
    rad_forecast = radial_average(ps_forecast)

    # Plot mean spectra across batch
    fig = plt.figure(figsize=(4, 4))
    x = np.arange(0, rad_truth.shape[1])[1:-1]
    plt.loglog(x, rad_truth.mean(0).numpy()[1:-1], label="Truth")
    plt.loglog(x, rad_forecast.mean(0).numpy()[1:-1], label="Sample")
    for m in range(rad_forecast.shape[0]):
        plt.loglog(x, rad_forecast[m].numpy()[1:-1], color='gray', alpha=0.1)

    plt.xlabel("Wavenumber")
    plt.ylabel("Power")
    plt.legend()
    plt.title("Spectral Power")
    plt.savefig(result_path/f'spectrum_epoch_{epoch+1}.png')
    plt.close(fig)


if __name__ == "__main__":
    # Argument parser with the needed arguments
    args = parse_args()
    # Initiate wandb project, train the model, and log the loss and the validation loss to wandb
    train(args)
