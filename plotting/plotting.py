import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.animation as animation
import os

import data.SQG.constants as SQGConstants


def save_spectrum(rad_truth, rad_forecast, rad_prior, time, dir):
    # Plot mean spectra across batch
    plt.figure(figsize=(4, 3))
    x = np.arange(1, rad_truth.shape[1]-1)
    plt.loglog(x, rad_truth.mean(0).numpy()[1:-1], label="Truth")
    plt.loglog(x, rad_forecast.mean(0).numpy()[1:-1], label="Assimilation")
    plt.loglog(x, rad_prior.mean(0).numpy()[1:-1], label="Ens. mean")
    plt.xlabel("Wavenumber")
    plt.ylabel("Power")
    plt.legend()
    plt.title("Spectral Power")
    plt.tight_layout()

    fname = f'{dir}/spectrum_{time}.png'
    plt.savefig(fname, dpi=300)
    plt.close()
    return fname


def save_video(forecast, truth, oberrstdev, obs_p, obs_fn, dir, level=0, cmap='jet', lres=None, radar=False, observer=None):
    if observer is not None and radar:
        obs = torch.zeros_like(torch.tensor(truth))
        for ntime in range(truth.shape[0]):
            truth_t = truth[ntime] / SQGConstants.scalefact
            obs_t, obs_mask_t, _ = observer.observe(
                torch.tensor(truth_t), t=ntime)
            obs[ntime, obs_mask_t[0]] = obs_t

        truth = truth[:, level, :, :]  # shape: [time, lat, lon]
        obs = obs[:, level, :, :]  # shape: [time, lat, lon]
        obs = obs.numpy()
    else:
        truth = truth[:, level, :, :]  # shape: [time, lat, lon]
        if lres is None:
            lres = truth.shape[-1]
        obs = obs_fn(torch.tensor(truth)).reshape(
            truth.shape[0], lres, lres).numpy()
        # shape: [time, lat, lon]
        obs += np.random.randn(*obs.shape) * oberrstdev

    forecast = forecast[:, :, level, :, :]  # shape: [time, ens, lat, lon]
    rmse = ((torch.tensor(forecast[:]) - torch.tensor(truth[:]
                                                      ).unsqueeze(1)).pow(2).mean(dim=(2, 3)).sqrt())
    rmse_mean = ((torch.tensor(forecast[:]).mean(
        dim=1) - torch.tensor(truth[:])).pow(2).mean(dim=(1, 2)).sqrt())

    ens_mean = forecast.mean(axis=1)  # shape: [time, lat, lon]
    ens_std = forecast.std(axis=1)  # shape: [time, lat, lon]
    members = forecast[:, :4]  # shape: [time, ens, lat, lon]

    # TODO make this range smaller
    vmin = -20 if cmap == 'jet' else np.min(truth)
    vmax = 20 if cmap == 'jet' else np.max(truth)

    vmin_obs = np.min(obs)
    vmax_obs = np.max(obs)

    fig, axs = plt.subplots(2, 4, figsize=(13, 7), constrained_layout=True)

    # Initial images
    img = []
    titles = ['Truth', 'Obs', 'Mean', 'Std',
              'Member 1', 'Member 2', 'Member 3', 'Member 4']

    img.append(axs[0, 0].imshow(truth[0], cmap=cmap, vmin=vmin, vmax=vmax))
    img.append(axs[0, 1].imshow(
        obs[0], cmap=cmap, vmin=vmin_obs, vmax=vmax_obs))
    img.append(axs[0, 2].imshow(ens_mean[0], cmap=cmap, vmin=vmin, vmax=vmax))
    img.append(axs[0, 3].imshow(
        ens_std[0], cmap=cmap, vmin=0, vmax=ens_std.max()))

    for i in range(4):
        img.append(axs[1, i].imshow(members[0, i],
                   cmap=cmap, vmin=vmin, vmax=vmax))

    # Titles and formatting
    for i, ax in enumerate(axs.flatten()):
        ax.set_title(titles[i], fontsize=14)
        ax.axis('off')

    # --- Add static colorbars for Truth, Obs, and Std ---
    def set_cbar(im):
        ax = im.axes
        cax = inset_axes(ax,
                         width="100%",
                         height="5%",
                         loc='upper center',
                         bbox_to_anchor=(0, 0.15, 1, 1),
                         bbox_transform=ax.transAxes,
                         borderpad=0)
        cbar = plt.colorbar(im, cax=cax, orientation='horizontal')
        cbar.ax.xaxis.set_ticks_position('top')
        cbar.ax.xaxis.set_label_position('top')
        return cbar

    sutitle = f't = {0}'
    fig.suptitle(sutitle, fontsize=14)  # , y=1.1)

    def update(frame):
        img[0].set_array(truth[frame])
        img[1].set_array(obs[frame])
        img[2].set_array(ens_mean[frame])
        img[3].set_array(ens_std[frame])
        for i in range(4):
            img[4 + i].set_array(members[frame, i])

        # Update the title with the current time
        sutitle = f't={frame}'
        fig.suptitle(sutitle, fontsize=14, y=1.1)

        titles = ['Truth',
                  f'Obs, $\sigma$={oberrstdev}, p={np.round(obs_p*100, 1)}%',
                  f'Mean ({rmse_mean[frame]:.3f})',
                  'Std',
                  ]
        for i in range(4):
            titles.append(f'Member {i+1} ({rmse[frame, i]:.3f})')

        for i, ax in enumerate(axs.flatten()):
            ax.set_title(titles[i], fontsize=14)
            ax.axis('off')

        return img

    fname = f'{dir}/animation.mp4'
    ani = animation.FuncAnimation(
        fig, update, frames=truth.shape[0], interval=10, blit=True)
    ani.save(fname, writer='ffmpeg', fps=10, dpi=300)
    plt.close(fig)
    return fname
