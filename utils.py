import os
import wandb
import torch
import numpy as np
from netCDF4 import Dataset
from plotting.plotting import save_spectrum, save_video
from metrics.metrics import rmse, crps_ens, spread_skill_ratio, spread_squared, log_spectral_distance
from assimilation.observers.obsop import OBS_FNS
from assimilation.observers.observer import AvgObserver, SQGObserver


def upload_results(exp_name, args):
    """
    Uploads the results to wandb from a saved .nc file

    exp_name: str, name of the experiment file
    args: arguments used for the experiment (not read from the file)
    """
    run = wandb.init(
        entity=args.wandb_entity,
        project=args.wandb_project,
        name=exp_name,
        config=vars(args)
    )

    save_dir = wandb.run.dir  # Unique per run

    # Calculate Metrics and log metrics to wandb
    nc_filename = os.path.join('assimilation', 'results', f'{exp_name}.nc')
    nc = Dataset(nc_filename, 'r')
    scalefact = nc.scalefact  # nc.f*nc.theta0/nc.g # 0.003061224412462883
    forecast = nc['x_assim']  # shape: [time, ens, 2, lat, lon]
    truth = scalefact * nc['ground_truth']  # shape: [time, 2, lat, lon]

    # Initialize observer
    if args.obs_fn == 'avg':
        observer = AvgObserver(
            obs_fun=None,
            obs_prob=1.0,
            obs_mask=None,
            obs_sigma=args.obs_sigma,
            stationary_obs=args.fixed_obs,
            random_seed=42,
            nx=args.nx,
            ny=args.nx,
            device=args.device,
            lres=args.lres,
        )
        obs_fn = observer.obs_fn  # Get the actual observation function
        print(args.nx, args.lres)
        print('Avg obs')
    elif args.radar == True:
        obs_fn = OBS_FNS[args.obs_fn]
        args.obs_prob = args.radar_width / args.nx
        observer = SQGObserver(
            obs_fun=obs_fn,
            obs_prob=args.obs_prob,
            obs_mask=None,
            obs_sigma=args.obs_sigma,
            stationary_obs=args.fixed_obs,
            random_seed=42,
            nx=args.nx,
            ny=args.nx,
            device='cpu',
            radar=args.radar,
            radar_width=args.radar_width,
            radar_dx=args.radar_dx,
        )
    else:
        obs_fn = OBS_FNS[args.obs_fn]
        observer = SQGObserver(
            obs_fun=obs_fn,
            obs_prob=args.obs_prob,
            obs_mask=None,
            obs_sigma=args.obs_sigma,
            stationary_obs=args.fixed_obs,
            random_seed=42,
            nx=args.nx,
            ny=args.nx,
            device='cpu',
        )

    for t, (pred, gt) in enumerate(zip(forecast, truth)):
        # Convert NumPy arrays to PyTorch tensors
        pred = torch.tensor(np.array(pred), dtype=torch.float32)
        gt = torch.tensor(np.array(gt), dtype=torch.float32)

        spectral_loss, rad_truth, rad_forecast, rad_prior = log_spectral_distance(
            pred, gt, ens_dim=0)

        # RMSE
        run.log({
            "RMSE": rmse(torch.mean(pred, dim=0), gt),
            "Avg RMSE": rmse(pred, gt.unsqueeze(0)).mean(dim=0),
            "CRPS": crps_ens(pred, gt, ens_dim=0),
            "Spread Skill Ratio": spread_skill_ratio(pred, gt, ens_dim=0),
            "Spread": spread_squared(pred, ens_dim=0),
            "Spectral Distance": spectral_loss,
        }, step=t)

        if t % args.plot_every == 0:
            fname = save_spectrum(rad_truth, rad_forecast,
                                  rad_prior, time=t, dir=save_dir)
            run.log({
                "spectrum": wandb.Image(fname)
            }, step=t)
            # remove the temporary file after uploading to wandb
            try:
                if os.path.exists(fname):
                    os.remove(fname)
            except Exception:
                pass

    fname = save_video(forecast, truth, args.obs_sigma,
                       args.obs_prob, obs_fn=obs_fn, dir=save_dir, level=0, lres=args.lres, radar=args.radar, observer=observer)
    run.log({
        "animation": wandb.Video(fname, fps=10, format="mp4")
    })
    # remove the temporary file after uploading to wandb
    try:
        if os.path.exists(fname):
            os.remove(fname)
    except Exception:
        pass
    run.finish()


def init_wandb_metrics(wandb_logger, val_steps):
    """
    Set up wandb metrics to track
    """
    experiment = wandb_logger.experiment
    experiment.define_metric("val_mean_loss", summary="min")
    for step in val_steps:
        experiment.define_metric(f"val_loss_unroll{step}", summary="min")
