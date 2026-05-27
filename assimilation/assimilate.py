import os
import uuid
import torch
import numpy as np
from tqdm import tqdm
from datetime import datetime
from argparse import ArgumentParser
from netCDF4 import Dataset as NetCDFDataset

# First-party
from utils import upload_results

import data.SQG.constants as SQGConstants
from data.SQG.sqg_dataset import SQGDataset

from assimilation.methods.letkf import LETKF
from assimilation.methods.daisi import DAISI

from assimilation.observers.obsop import OBS_FNS
from assimilation.observers.observer import SQGObserver, AvgObserver

from forecasting.sqg_model import SQGModel
from env_config import get_env


def parse_args(args=None):
    """
    Parse command line arguments.

    Returns:
        args: Parsed arguments.
    """
    # Create argument parser
    parser = ArgumentParser(
        description='Data Assimilation Experiment Configuration')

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
    parser.add_argument('--exp_name', type=str, default='NEW_MODEL',
                        help='Experiment name prefix')
    parser.add_argument('--device', type=torch.device, default=None,
                        help='Device to use (e.g. "cpu", "cuda", "mps"). If None, will use GPU if available.')

    # Method selection
    parser.add_argument("--method", type=str, default='DAISI',
                        help='Data assimilation method to use (e.g. "DAISI", "LETKF")')

    # Method specific parameters

    # DAISI settings
    parser.add_argument('--model_path', type=str,
                        help='Path to the trained model')
    parser.add_argument('--n_ens', type=int, default=20,
                        help='Number of ensemble members')
    parser.add_argument('--euler_steps', type=int, default=100,
                        help='Number of Euler steps for diffusion')
    parser.add_argument('--guide_method', type=str, default='MMPS',
                        help='Guidance method to use')
    parser.add_argument('--noise', type=str, default="invert",
                        help='Noise type (e.g. "invert", or None)')
    parser.add_argument('--eps', type=float, default=0.03,
                        help='Noise during sampler')
    parser.add_argument('--invert_eps', type=float, default=0.03,
                        help='Noise during inversion')
    parser.add_argument('--tmin', type=float, default=0.3,
                        help='Min time for diffusion')
    parser.add_argument('--guidance_strength', type=float, default=1.0,
                        help='Guidance strength')
    parser.add_argument('--corrections', type=int, default=0,
                        help='Number of corrections in each step')
    parser.add_argument('--tau', type=float, default=0.0001,
                        help='Stepsize for correction')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size for processing')
    parser.add_argument('--invert_steps', type=int, default=250,
                        help='Number of steps for inversion')

    # LETKF settings
    parser.add_argument('--hcovlocal_scale', type=float, default=1500.0*1000,
                        help='Horizontal covariance localization length scale in meters')
    parser.add_argument('--covinflate1', type=float, default=0.5,
                        help='Covariance inflation factor 1')
    parser.add_argument('--covinflate2', type=float, default=-1.0,
                        help='Covariance inflation factor 2')

    # General System settings
    parser.add_argument('--data_path', type=str,
                        help='Path to the data file')
    parser.add_argument('--n_times', type=int, default=100,
                        help='Number of assimilation times to run')
    parser.add_argument('--assim_interval', type=int, default=1,
                        help='Assimilation interval (in time steps, -1 means no assimilation)')
    parser.add_argument('--obs_prob', type=float, default=0.05,
                        help='Percentage of grid points to observe')
    parser.add_argument('--fixed_obs', action='store_true',
                        help='Use fixed observation locations')
    parser.add_argument('--init_std', type=float, default=1000.0,
                        help='Initial ensemble perturbation standard deviation')
    parser.add_argument('--obs_sigma', type=float, default=3.0,
                        help='Observation error standard deviation')
    parser.add_argument('--obs_fn', type=str, default='linear',
                        help='Observation function (e.g. "linear", "arctan")')
    parser.add_argument('--experiment', type=str, default=None,
                        help='Experiment setting from named pre-configured experiment')
    parser.add_argument('--init_state', type=str, default='GT', choices=['GT', 'clim', 'None', 'GT_guide', 'GT_edit'],
                        help='Initial state for the ensemble ("GT", "clim" or "None")')
    parser.add_argument('--forward_model', type=str, default='numerical', choices=['numerical', 'none'],
                        help='Forward model type ("numerical")')
    parser.add_argument('--window', type=int, default=1,
                        help='Window size for the forward model (1 for numerical)')
    parser.add_argument('--start_time', type=int, default=0,
                        help='Start time for assimilation')
    parser.add_argument('--lres', type=int, default=None,
                        help='Resolution for avg obs')
    parser.add_argument('--radar', type=bool, default=False,
                        help='Use radar obs')
    parser.add_argument('--radar_width', type=int, default=4,
                        help='Width of radar observations')
    parser.add_argument('--radar_dx', type=int, default=4,
                        help='Spacing between radar observations')
    # SQG System settings
    parser.add_argument('--hrly', type=int, default=3, choices=[3, 12],
                        help='Time interval: 3hrly or 12hrly')
    parser.add_argument('--nx', type=int, default=64, choices=[64, 256],
                        help='Grid resolution: 64 or 256')

    # Evaluation settings
    parser.add_argument('--plot_every', type=int, default=20,
                        help='Plotting frequency (e.g. every N steps)')

    return parser.parse_args(args)


DATA_PATH_64 = get_env('ASSIM_DATA_PATH_64')
DATA_PATH_256 = get_env('ASSIM_DATA_PATH_256')
MODEL_PATH_DEFAULT = get_env('ASSIM_MODEL_PATH')
MODEL_PATH_256 = get_env('ASSIM_MODEL_PATH_256')

EXPERIMENTS = {
    'noisy': {
        'data_path': DATA_PATH_64,
        'nx': 64,
        'obs_fn': 'linear',
        'hrly': 3,
        'n_ens': 20,
        'obs_prob': 0.25,
        'obs_sigma': 5.0,
        'init_std': 1000,
        'fixed_obs': True,
        'hcovlocal_scale': 2500.0*1000,  # 2500.0*1000 for 3hrly, 1500*1000 for 12hrly
        'covinflate1': 0.5,  # 0.5 for 3hrly, 0.4 for 12hrly
        'start_time': 6,
    },
    'sparse': {
        'data_path': DATA_PATH_64,
        'nx': 64,
        'obs_fn': 'linear',
        'hrly': 3,
        'n_ens': 20,
        'obs_prob': 0.05,
        'obs_sigma': 1.0,
        'init_std': 1000,
        'fixed_obs': True,
        'hcovlocal_scale': 1500.0*1000,  # 1500*1000 for both
        'covinflate1': 0.5,  # 0.5 for 3hrly, 0.2 for 12hrly
        'start_time': 6,
    },
    'saturating': {
        'data_path': DATA_PATH_64,
        'nx': 64,
        'obs_fn': 'arctan',
        'hrly': 3,
        'n_ens': 20,
        'obs_prob': 0.25,
        'obs_sigma': 0.01,
        'init_std': 1000,
        'fixed_obs': True,
        'hcovlocal_scale': 4500.0*1000,  # 4500.0*1000 for 3hrly, 4000*1000 for 12hrly
        'covinflate1': 0.9,  # 0.9 for 3hrly, 0.8 for 12hrly
        'start_time': 6,
    },
    'multimodal': {
        'data_path': DATA_PATH_64,
        'nx': 64,
        'obs_fn': 'square_scaled',
        'hrly': 3,
        'n_ens': 20,
        'obs_prob': 0.25,
        'obs_sigma': 1.0,
        'init_std': 1000,
        'fixed_obs': True,
        'hcovlocal_scale': 2500.0*1000,  # 2500.0*1000 for 3hrly, 1500*1000 for 12hrly
        'covinflate1': 0.5,  # 0.5 for 3hrly, 0.4 for 12hrly
        'start_time': 6,
    },
    'noisy-12h': {
        'data_path': DATA_PATH_64,
        'nx': 64,
        'obs_fn': 'linear',
        'hrly': 3,
        'n_ens': 20,
        'obs_prob': 0.25,
        'obs_sigma': 5.0,
        'init_std': 1000,
        'fixed_obs': True,
        'hcovlocal_scale': 1500.0*1000,  # 2500.0*1000 for 3hrly, 1500*1000 for 12hrly
        'covinflate1': 0.4,  # 0.5 for 3hrly, 0.4 for 12hrly
        'start_time': 6,
        'assim_interval': 4,
    },
    'high-dim': {
        'model_path': MODEL_PATH_256,
        'data_path': DATA_PATH_256,
        'nx': 256,
        'obs_fn': 'avg',
        'hrly': 3,
        'n_ens': 20,
        'obs_prob': 0.05,
        'obs_sigma': 1.0,
        'lres': 64,
        'init_std': 1000,
        'fixed_obs': True,
        'batch_size': 4,
        'hcovlocal_scale': 1500.0*1000,
        'covinflate1': 0.5,
    },
    'non-stationary': {
        'data_path': DATA_PATH_64,
        'nx': 64,
        'obs_fn': 'linear',
        'hrly': 3,
        'n_ens': 20,
        'obs_prob': 1.0,
        'obs_sigma': 1.0,
        'radar_width': 4,
        'radar_dx': 4,
        'init_std': 1000,
        'fixed_obs': False,
        'radar': True,
        'start_time': 6,
    },
}


def assimilate(args, guidance_strength=None, eps=None):
    """
    Data assimilation function.

    Args:
        args: arguments for the experiment
        guidance: optional guidance function
        eps: optional epsilon function

    Returns:
        exp_name: name of the experiment (for logging purposes)
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    if args.device is None:
        args.device = device
    else:
        device = args.device

    print(f"Using device: {device}")

    # Initialize dataloader
    dataset = SQGDataset(
        args.data_path, nx=args.nx, h=args.hrly, standardize=False)

    # Get Static Features data_std, dimensions
    data_std = SQGConstants.data_std
    # We assume the same resolution for both dimensions
    ny, nx = args.nx, args.nx

    start_time = args.start_time  # We assimlate the initial condition as well
    window = args.window  # 1 if numerical forward model

    # Genereate initial states
    if args.init_state == 'None':
        x_forecast = None
    elif 'GT' in args.init_state:
        print(f"Initializing ensemble from GT with method '{args.init_state}'")
        print(f"nx: {nx}, ny: {ny}")
        print("Dataset shape:", dataset[start_time].shape)
        x_forecast = np.expand_dims(dataset[start_time], axis=0) + np.random.normal(
            # shape: [ens, 2, lat, lon]
            0, args.init_std, size=(args.n_ens, 2, ny, nx))
        print("Initial condition std:", x_forecast.std(axis=(0)).mean())
        x_forecast = x_forecast * SQGConstants.scalefact  # Scale to ML model units

    # Initialize observer
    if args.obs_fn == 'avg':
        observer = AvgObserver(
            obs_fun=None,
            obs_prob=args.obs_prob,
            obs_mask=None,
            obs_sigma=args.obs_sigma,
            stationary_obs=args.fixed_obs,
            random_seed=42,
            nx=nx,
            ny=ny,
            device=device,
            lres=args.lres,
        )
        obs_fn = observer.obs_fn  # Get the actual observation function
    elif args.radar:
        obs_fn = OBS_FNS[args.obs_fn]
        observer = SQGObserver(
            obs_fun=obs_fn,
            obs_prob=args.radar_width / args.nx,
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
        assert args.obs_fn in OBS_FNS, f"Observation function '{args.obs_fn}' not recognized. Available options: {list(OBS_FNS.keys())}"
        obs_fn = OBS_FNS[args.obs_fn]

        observer = SQGObserver(
            obs_fun=obs_fn,
            obs_prob=args.obs_prob,
            obs_mask=None,
            obs_sigma=args.obs_sigma,
            stationary_obs=args.fixed_obs,
            random_seed=42,
            nx=nx,
            ny=ny,
            device=device,
            radar=args.radar
        )

    # Prepare for saving results
    results_dir = 'assimilation/results'
    os.makedirs(results_dir, exist_ok=True)

    # Create the netCDF file in the results directory
    nc_filename = os.path.join(results_dir, f'{args.exp_name}.nc')
    nc = NetCDFDataset(nc_filename, mode='w', format='NETCDF4_CLASSIC')

    nc.createDimension('x', nx)
    nc.createDimension('y', ny)
    nc.createDimension('z', 2)
    nc.createDimension('t', None)
    nc.createDimension('ens', args.n_ens)
    ground_truth = nc.createVariable(
        'ground_truth', np.float32, ('t', 'z', 'y', 'x'), zlib=True)
    x_assim = nc.createVariable(
        'x_assim', np.float32, ('t', 'ens', 'z', 'y', 'x'), zlib=True)
    nc.scalefact = SQGConstants.scalefact

    # Initialize model
    if args.method == 'LETKF':
        args.batch_size = args.n_ens
        assimilation_model = LETKF(
            args=args, nobs=observer.nobs)
    elif args.method == 'DAISI':
        if args.guide_method == 'MMPS' and args.obs_fn == 'arctan':
            def GUIDANCE(t): return args.guidance_strength * \
                (1-t) if guidance_strength is None else guidance_strength(t)
        else:
            def GUIDANCE(t):
                return args.guidance_strength if guidance_strength is None else guidance_strength(t)

        def EPS(t): return args.eps * (1 - t) if eps is None else eps(t)

        scale = data_std * SQGConstants.scalefact

        assimilation_model = DAISI(
            args=args,
            obs_sigma=args.obs_sigma,
            device=device,
            members=args.batch_size if args.batch_size is not None else args.n_ens,
            beta=lambda t: t,
            alpha=lambda t: 1 - t,
            beta_dot=lambda t: 1,
            alpha_dot=lambda t: -1,
            eps=EPS,
            guide_method=args.guide_method,
            guidance_strength=GUIDANCE,
            steps=args.euler_steps,
            noise=args.noise,
            scale=scale,
        )
        # Assimilate first state, if GT we want to guide towards the GT as a observation instead of inverting
        if args.init_state == 'GT_guide':
            print(f"Assimilating initial condition with likelihood guidance.")
            # Override arguments for the first assimilation step (GT could have different observation operator)
            assimilation_model.obs_sigma = x_forecast.std(
                axis=0).mean()  # args.init_std * SQGConstants.scalefact
            assimilation_model.guidance_strength = lambda t: 1  # Linear observations
            assimilation_model.set_guide_method('MMPS')

            members = assimilation_model.members
            # Assimilate one by one (one member per initial state)
            # NOTE: This is only necessary if we have an ensemble as initial state, otherwise we could do it in batch
            assimilation_model.members = 1

            x_forecast = torch.as_tensor(x_forecast, device=device)
            for i, forecast in tqdm(enumerate(x_forecast), total=x_forecast.shape[0], desc="Assimilating initial condition"):
                assimilation_kwargs = {
                    # We use the initial state as observation
                    "x_forecast": None,
                    "obs": forecast.flatten(),
                    # We observe everything in the first step
                    "obs_mask": torch.ones((1, 2, nx, ny), device=device),
                    "obs_fn": lambda x: x,  # Linear obs function
                    "ntime": 0,
                }
                x_forecast[i] = assimilation_model.assimilate(
                    **assimilation_kwargs)
            x_forecast = x_forecast.cpu().numpy()

            # Set the correct inversion parameters
            assimilation_model.obs_sigma = args.obs_sigma
            assimilation_model.guidance_strength = GUIDANCE
            assimilation_model.members = members
            assimilation_model.set_guide_method(args.guide_method)

        elif args.init_state == 'GT_edit':
            print(f"Assimilating initial condition with SDEdit.")
            assimilation_kwargs = {
                "obs": None,
                # We observe everything in the first step
                "obs_mask": torch.ones((1, 2, nx, ny), device=device),
                "obs_fn": lambda x: x,  # Linear obs function
                "ntime": 0,
            }

            assimilation_model.set_guide_method(None)
            print(f"Computing std")
            s = x_forecast.std(axis=0).mean() / scale
            print(f"Std computed: {s}")
            assimilation_model.tmin = 1/(1+s)

            if args.batch_size is not None:
                # New code for batch processing
                xens_list = []
                # Process in batches
                for i in range(0, args.n_ens, args.batch_size):
                    # Get current batch (handle last batch that might be smaller)
                    batch_end = min(i + args.batch_size, args.n_ens)

                    # Convert batch to tensor
                    if x_forecast is not None:
                        x_forecast_batch = torch.tensor(
                            x_forecast[i:batch_end], dtype=torch.float32, device=device)
                    else:
                        x_forecast_batch = None
                    assimilation_model.noise = assimilation_model.beta(
                        assimilation_model.tmin) * x_forecast_batch
                    xens_batch = assimilation_model.assimilate(
                        x_forecast_batch, **assimilation_kwargs)
                    xens_list.append(xens_batch)

                # Combine all batches
                x_forecast = torch.cat(xens_list, dim=0)

            else:
                assimilation_model.noise = assimilation_model.beta(
                    assimilation_model.tmin) * torch.tensor(x_forecast, device=device)
                x_forecast = assimilation_model.assimilate(
                    x_forecast, **assimilation_kwargs)

            assimilation_model.set_guide_method(args.guide_method)
            assimilation_model.tmin = args.tmin
            assimilation_model.noise = args.noise
    else:
        raise NotImplementedError(
            f"Data assimilation method '{args.method}' not implemented.")

    if args.forward_model == 'numerical':
        forward_model = SQGModel(args, np.expand_dims(
            dataset[start_time], axis=0).repeat(args.n_ens, axis=0))
        conditioning = None
    else:
        forward_model = None
        start_time = window  # We skip the first window steps
        conditioning = np.expand_dims(dataset[start_time-window:start_time], axis=1).repeat(
            args.n_ens, axis=1).astype(np.float32, copy=False) * SQGConstants.scalefact

    # Data Assimilation loop
    torch.set_default_dtype(torch.float32)
    for ntime in tqdm(range(args.n_times)):
        gt = dataset[ntime+start_time]  # shape: [2, lat, lon]

        with torch.no_grad():
            # Get observations
            obs, obs_mask, obs_sigma = observer.observe(gt, t=ntime)

            # Assimilation
            if args.assim_interval == -1 or ntime % args.assim_interval != 0:
                # No assimilation, just propagate
                xens = torch.tensor(
                    x_forecast, dtype=torch.float32, device=device)
            else:
                assimilation_kwargs = {
                    "obs": obs.to(device),
                    "obs_mask": obs_mask,
                    "indxob": observer.indxob,
                    "obs_fn": obs_fn,
                    "ntime": ntime,
                    "init_states": conditioning,
                    "avg": True if args.obs_fn == 'avg' else False
                }
                xens = batched_assimilation(
                    assimilation_model, x_forecast, assimilation_kwargs, args, device)

            # Save assimilated ensemble and GT
            # NOTE: Important settings should be saved to wandb
            x_assim[ntime, :, :, :] = xens.cpu().numpy()
            ground_truth[ntime] = gt
            nc.sync()

            if window > 1:
                conditioning = np.concatenate([conditioning[1:], xens.cpu().numpy()[
                    None, ...]], axis=0).astype(np.float32, copy=False)
            else:
                conditioning = xens.unsqueeze(
                    0).cpu().numpy().astype(np.float32, copy=False)

            if forward_model is not None:
                x_forecast = forward_model.forward(conditioning)

    nc.close()
    return args.exp_name


def batched_assimilation(assimilation_model, x_forecast, assimilation_kwargs, args, device):
    """
    Run data assimilation on an ensemble forecast, optionally in batches to
    reduce memory usage.

    If ``batch_size`` is specified, the ensemble members are processed in
    smaller batches, moved to the target device, assimilated independently,
    and then concatenated into a single output tensor. This is useful when
    assimilating large ensembles that do not fit in device memory at once.
    If ``batch_size`` is ``None``, assimilation is performed on the full
    ensemble in a single call.

    Args:
        assimilation_model: Assimilation model object implementing an
            ``assimilate`` method.
        x_forecast (torch.Tensor or np.ndarray or None): Forecast ensemble
            of shape ``(n_ens, ...)`` containing prior ensemble states.
            If ``None``, the assimilation model is called without forecast
            input.
        assimilation_kwargs (dict): Additional keyword arguments passed
            directly to ``assimilation_model.assimilate``.
        args (ArgumentParser): Experiment arguments, used to access batch size and other settings.
        device (torch.device): Device on which assimilation is performed.

    Returns:
        torch.Tensor: Assimilated ensemble states of shape ``(n_ens, ...)``.

    Notes:
        When batch processing is enabled, intermediate results are moved
        back to CPU memory after each batch, and CUDA cache is cleared
        between batches to reduce GPU memory pressure.
    """
    if args.batch_size is not None:
        # New code for batch processing
        xens_list = []
        # Process in batches
        for i in range(0, args.n_ens, args.batch_size):
            # Get current batch (handle last batch that might be smaller)
            batch_end = min(i + args.batch_size, args.n_ens)

            # Convert batch to tensor
            if x_forecast is not None:
                x_forecast_batch = torch.tensor(
                    x_forecast[i:batch_end], dtype=torch.float32, device=device)
            else:
                x_forecast_batch = None

            xens_batch = assimilation_model.assimilate(
                x_forecast_batch, **assimilation_kwargs)
            xens_list.append(xens_batch.cpu())
            torch.cuda.empty_cache()

        # Combine all batches
        xens = torch.cat(xens_list, dim=0)

    else:
        xens = assimilation_model.assimilate(x_forecast, **assimilation_kwargs)
    return xens

def set_experiment_settings(args):
    """
    Set experiment settings based on a named experiment configuration.

    Args:
        args: Parsed command line arguments, which may include an 'experiment' name.

    Returns:
        args: Updated arguments with settings from the specified experiment configuration.
    """
    if args.experiment is not None:
        assert args.experiment in EXPERIMENTS, f"Experiment '{args.experiment}' not recognized. Available experiments: {list(EXPERIMENTS.keys())}"
        exp_config = EXPERIMENTS[args.experiment]
        for key, value in exp_config.items():
            setattr(args, key, value)
        print(
            f"Using experiment configuration for '{args.experiment}': {exp_config}")
    return args


if __name__ == "__main__":
    args = parse_args()
    args = set_experiment_settings(args)

    if args.data_path is None:
        args.data_path = DATA_PATH_64 if args.nx == 64 else DATA_PATH_256

    if args.method == 'DAISI' and args.model_path is None:
        if args.nx == 256 and MODEL_PATH_256:
            args.model_path = MODEL_PATH_256
        else:
            args.model_path = MODEL_PATH_DEFAULT

    if args.data_path is None:
        raise ValueError(
            "Missing data path. Set ASSIM_DATA_PATH_64/ASSIM_DATA_PATH_256 in .env "
            "or pass --data_path."
        )

    if args.method == 'DAISI' and args.model_path is None:
        raise ValueError(
            "Missing model path for DAISI. Set ASSIM_MODEL_PATH (or ASSIM_MODEL_PATH_256) in .env "
            "or pass --model_path."
        )

    # Add timestamp and random ID to experiment name
    timestamp = datetime.now().strftime("%m_%d_%H")  # month_day_hour format
    random_id = str(uuid.uuid4())[:4]  # Use first 4 characters of UUID
    args.exp_name += f'_{timestamp}_{random_id}'

    # Data Assimilation
    exp_name = assimilate(args)

    #  Calculate metrics and upload results to wandb
    upload_results(exp_name, args)
