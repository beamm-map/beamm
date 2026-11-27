import warnings

import numpy as np
import torch

from . import fast
from .beamm import (
    DRAWS_PER_CHAIN,
    HIDDEN,
    N_CHAINS,
    NOISE_VAR,
    NORM_FIELD_SCALE,
    NORM_LENGTH,
    NUTS_BURN,
    NUTS_STEP_COLD,
    NUTS_STEP_REFRESH,
    NUTS_STEPS_PER_SAMPLE,
    REPLAY_CELL,
    REPLAY_SIZE,
    fanin_variance,
    fit_map,
    random_params,
    run_nuts,
)
from .buffer import ReplayBuffer
from .utils import Normalizer


class OnlineBEAMM:
    """
    Bayesian Expandable Ambient Magnetic Mapping (BEAMM) for continual mapping. A scalar potential BNN predicts the
    field as B = -grad(phi), so the map is curl-free by construction. At every update, N_CHAINS chains are fitted to
    the new data together with a stratified replay buffer of past samples. Each chain is started from its own Adam MAP
    estimate (warm-started from its previous MAP) and sampled with NUTS under a prior centred on that MAP with a
    fan-in scaled variance. The draws of all chains are the particles of the posterior and replace the previous ones.

    The mapper takes and returns physical units. Internally positions are divided by `length`, and the field is
    shifted by the mean of the first batch (`field_offset`) and divided by `field_scale`. The scalings are isotropic,
    which keeps the field curl-free in physical units.
    """

    def __init__(
        self,
        device: torch.device,
        noise_var: float = NOISE_VAR,
        length: float = NORM_LENGTH,
        field_scale: float = NORM_FIELD_SCALE,
        field_offset=None,
        seed: int = 0,
        logger=None,
    ) -> None:
        """
        :param device: torch device the mapper runs on
        :param noise_var: sensor noise variance in the units of the field squared (uT^2)
        :param length: positions are divided by this length (m)
        :param field_scale: the field is divided by this scale (uT)
        :param field_offset: 3 values subtracted from the field; None uses the mean of the first batch
        :param seed: seed of the replay buffer
        :param logger: optional logger with an `info` method
        """
        self.device = device
        self.logger = logger
        self.norm = Normalizer(length, field_scale, field_offset)
        self.noise_var = float(noise_var) / float(field_scale) ** 2
        self.buffer = ReplayBuffer(REPLAY_SIZE, REPLAY_CELL / float(length), seed)
        self.theta_map = None
        self.particles = None

    def _refit(self, X: torch.Tensor, Y: torch.Tensor, first: bool):
        """
        Refit all chains on the likelihood set (X, Y). The MAP is warm-started from the previous update, except at the
        first update where every chain starts from an independent random network.

        :param X: [N,3] normalized positions
        :param Y: [N,3] normalized field
        :param first: True at the first update (cold start)
        """
        if self.theta_map is None:
            self.theta_map = torch.cat([random_params(self.device) for _ in range(N_CHAINS)])
        self.theta_map = fit_map(self.theta_map, X, Y, N_CHAINS)

        mu = self.theta_map.reshape(N_CHAINS, -1)
        var = fanin_variance(self.noise_var).to(self.device).expand(N_CHAINS, -1)
        energy = fast.neg_log_post(self.noise_var, X, Y, mu, var, N_CHAINS, HIDDEN)
        draws = run_nuts(
            energy,
            self.theta_map,
            DRAWS_PER_CHAIN,
            NUTS_BURN,
            NUTS_STEP_COLD if first else NUTS_STEP_REFRESH,
            NUTS_STEPS_PER_SAMPLE,
        )
        if draws is None:
            warnings.warn("WARNING: NUTS produced too few valid draws, keeping the previous particles")
            if self.particles is None:
                noise = 0.01 * torch.randn(N_CHAINS, DRAWS_PER_CHAIN, mu.shape[1], device=self.device)
                self.particles = (mu[:, None] + noise).reshape(-1, mu.shape[1])
            return
        # [draws, chains * P] -> chain-major [chains * draws, P]
        self.particles = draws.reshape(len(draws), N_CHAINS, -1).transpose(0, 1).reshape(-1, mu.shape[1])

    def update_and_predict(
        self,
        xd_all: torch.Tensor,
        yd_all: torch.Tensor,
        xd_new: torch.Tensor,
        yd_new: torch.Tensor,
        xtd: torch.Tensor,
        noisy: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Update the particle set with new data and make predictions at new locations.

        The likelihood of an update is the new batch plus the replay buffer, so `xd_all` and `yd_all` are only used
        for a first call without new data, which then fits the mapper to all of the data at once (offline use).
        With no new data after the first update the particles are left as they are and only the prediction is made.

        **NOTE**: The method returns the mean and std of the magnetic field as numpy arrays,
        not torch tensors. This is to avoid issues with GPU memory management and to ensure
        compatibility with downstream code that may expect numpy arrays.

        :param xd_all: [N,3] tensor of all input positions (x,y,z) seen so far, in m
        :param yd_all: [N,3] tensor of all observed magnetic field vectors (Bx,By,Bz) seen so far, in uT
        :param xd_new: [M,3] tensor of new input positions (x,y,z) to update the model with
        :param yd_new: [M,3] tensor of new observed magnetic field vectors (Bx,By,Bz) to update the model with
        :param xtd: [K,3] tensor of target positions (x,y,z) where predictions are desired
        :param noisy: if True, the sensor noise variance is added to the predicted variance

        :return mean: [K,3] array of predicted mean magnetic field vectors at xtd
        :return std: [K,3] array of predicted standard deviation of the field at xtd (latent unless noisy is True)
        :return neff: float, number of particles, which are equally weighted
        """
        if len(xd_new) == 0 and self.particles is None:
            xd_new, yd_new = xd_all, yd_all

        if len(xd_new) > 0:
            first = self.particles is None
            self.norm.fit(yd_new)
            xn, yn = self.norm.x(xd_new), self.norm.y(yd_new)
            Xb, Yb = self.buffer.tensors()
            X, Y = (xn, yn) if Xb is None else (torch.cat([xn, Xb]), torch.cat([yn, Yb]))
            self._refit(X, Y, first)
            self.buffer.add(xn, yn)

        mean, std = self.predict(xtd, noisy)
        return mean, std, float(len(self.particles))

    def predict(self, xtd: torch.Tensor, noisy: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """
        Mean and standard deviation of the particles at xtd, in physical units.

        :param xtd: [K,3] tensor of target positions in m
        :param noisy: if True, the sensor noise variance is added to the variance of the field
        :return mean: [K,3] array of predicted mean field in uT
        :return std: [K,3] array of predicted standard deviation in uT
        """
        mean, var = fast.predict(self.particles, self.norm.x(xtd), len(self.particles), HIDDEN)
        if noisy:
            var = var + self.noise_var
        return self.norm.mean(mean).cpu().numpy(), self.norm.std(var.sqrt()).cpu().numpy()

    def curl_residual(self, xtd: torch.Tensor, n_points: int = 1000) -> float:
        """
        :param xtd: [K,3] tensor of positions in m
        :param n_points: number of random positions used for the median
        :return: median |curl B| / ||grad B||_F of the particle-mean field; zero up to float error for this model
        """
        return fast.curl_residual(self.particles, self.norm.x(xtd), len(self.particles), HIDDEN, n_points)
