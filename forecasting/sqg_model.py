import os
import torch
import numpy as np
from netCDF4 import Dataset
from joblib import Parallel, delayed

from data.SQG.sqgturb import SQG


class SQGModel:
    """
    A numerical implementation of the SQG model for forecasting.

    Args:
        args: arguments for the experiment
        init_states: initial states for the ensemble, shape (n_ens, 2, ny, nx). NOTE: Should be scaled by scalefact.

    Returns:
        An instance of the SQGModel class with a forward method for forecasting.
    """

    def __init__(self, args, init_states):
        self.args = args

        data_path = args.data_path + '.nc'

        # Constants
        threads = int(os.getenv('OMP_NUM_THREADS', '1'))
        diff_efold = None  # use diffusion from climo file
        nassim = 300  # assimilation times to run

        # fix random seed for reproducibility.
        rsics = np.random.RandomState()  # varying seed for initial conditions

        # get model info
        nc_data = Dataset(data_path, 'r')

        # initialize qg model instances for each ensemble member.
        x = nc_data.variables['x'][:]
        y = nc_data.variables['y'][:]
        x, y = np.meshgrid(x, y)
        nx = len(x)
        ny = len(y)
        dt = nc_data.dt
        if diff_efold == None:
            diff_efold = nc_data.diff_efold

        # parameter used to scale PV to temperature units.
        self.scalefact = nc_data.f*nc_data.theta0/nc_data.g  # 0.003061224412462883
        pvens = init_states / self.scalefact  # scale to model units

        models = []
        for ens_member in range(args.n_ens):
            models.append(
                SQG(pvens[ens_member],
                    nsq=nc_data.nsq, f=nc_data.f, dt=dt, U=nc_data.U, H=nc_data.H,
                    r=nc_data.r, tdiab=nc_data.tdiab, symmetric=nc_data.symmetric,
                    diff_order=nc_data.diff_order, diff_efold=diff_efold, threads=threads))

        # determine assimilation timesteps
        # NOTE: We need the same time steps as in the nature run
        obtimes = nc_data.variables['t'][:]
        assim_interval = obtimes[1]-obtimes[0]
        assim_timesteps = int(np.round(assim_interval/models[0].dt))

        # initialize model clock
        for ens_member in range(args.n_ens):
            models[ens_member].t = obtimes[0]
            models[ens_member].timesteps = assim_timesteps

        self.models = models

    def forward(self, xens):
        """
        Forecast one step ahead using prediction model, X_t -> X_t+1

        Args:
            xens: state to be forecasted, shape (ensemble_size, D_state, X, Y). NOTE: Should be scaled by scalefact.
        Returns:
            x_forecast: forecasted state, shape (ensemble_size, D_state, X, Y). NOTE: Scaled by scalefact.
        """
        # Since we now get it from x_assim, we have the time dimension as well
        # pvens = xens.cpu().numpy() / self.scalefact
        pvens = xens[0] / self.scalefact
        # run forecast ensemble to next analysis time
        pvens_updated = Parallel(n_jobs=-1)(delayed(advance_task)(
            self.models[ens_member], pvens[ens_member]) for ens_member in range(self.args.n_ens))
        for ens_member, updated_pven in enumerate(pvens_updated):
            pvens[ens_member] = updated_pven

        return pvens*self.scalefact


def advance_task(model, ens_member):
    return model.advance(ens_member)
