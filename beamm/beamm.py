import io
import os
import tomllib
import warnings
from contextlib import redirect_stdout

import hamiltorch
import numpy as np
import torch
import torch.nn as nn

from . import fast
from .utils import Normalizer

local_config = "config.toml"

if os.path.exists(local_config):
    warnings.warn(f"WARNING: using local config.toml at {local_config}")
    config_path = local_config
else:
    warnings.warn(f"WARNING: {local_config} not found, using package config.toml")
    package_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(package_dir, "config.toml")

with open(config_path, "rb") as file:
    config = tomllib.load(file)

HIDDEN = config["params"]["hidden"]

NORM_LENGTH = config["params"]["norm_length"]
NORM_FIELD_SCALE = config["params"]["norm_field_scale"]
NOISE_VAR = config["params"]["noise_var"]

ADAM_LR = config["params"]["adam_lr"]
ADAM_STEPS = config["params"]["adam_steps"]
SIGMA_1D = config["params"]["sigma_1d"]

PRIOR_VAR_SCALE = config["params"]["prior_var_scale"]
PRIOR_VAR_FLOOR_FACTOR = config["params"]["prior_var_floor_factor"]

N_CHAINS = config["params"]["n_chains"]
DRAWS_PER_CHAIN = config["params"]["draws_per_chain"]
NUTS_BURN = config["params"]["nuts_burn"]
NUTS_STEP_COLD = config["params"]["nuts_step_cold"]
NUTS_STEP_REFRESH = config["params"]["nuts_step_refresh"]
NUTS_STEPS_PER_SAMPLE = config["params"]["nuts_steps_per_sample"]
NUTS_ACCEPT = config["params"]["nuts_accept"]

REPLAY_SIZE = config["params"]["replay_size"]
REPLAY_CELL = config["params"]["replay_cell"]

BATCH_DRAWS = config["params"]["batch_draws"]


class ScalarPotNet(nn.Module):
    """
    A simple MLP to represent the scalar potential phi(x,y,z) in 3D space. The magnetic field B is computed as the negative gradient of phi.
    """

    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.Softplus(),
            nn.Linear(hidden, hidden),
            nn.Softplus(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


def random_params(device: torch.device, hidden: int = HIDDEN) -> torch.Tensor:
    """
    :param device: device of the returned tensor
    :param hidden: width of the hidden layers
    :return: [P] flat parameters of a randomly initialized ScalarPotNet, in the order [W1, b1, W2, b2, W3, b3]
    """
    return torch.cat([p.detach().flatten() for p in ScalarPotNet(hidden).to(device).parameters()])


def fanin_variance(noise_var: float, hidden: int = HIDDEN) -> torch.Tensor:
    """
    Fan-in scaled prior variance: 0.5 / fan_in for every weight and bias of a layer (the initial variance of a
    Kalman BNN layer), times PRIOR_VAR_SCALE and floored at PRIOR_VAR_FLOOR_FACTOR * noise_var.

    :param noise_var: observation noise variance in normalized units
    :param hidden: width of the hidden layers
    :return: [P] prior variance in the order [W1, b1, W2, b2, W3, b3]
    """
    parts = []
    for fan_in, fan_out in [(3, hidden), (hidden, hidden), (hidden, 1)]:
        parts.append(torch.full((fan_in * fan_out + fan_out,), 0.5 / fan_in))
    return (torch.cat(parts) * PRIOR_VAR_SCALE).clamp_min(PRIOR_VAR_FLOOR_FACTOR * noise_var)


def fit_map(theta: torch.Tensor, X: torch.Tensor, Y: torch.Tensor, n_chains: int, steps: int = ADAM_STEPS):
    """
    Adam MAP fit of all chains at once, each chain starting from its own parameters. The fit is only used as the
    NUTS start point and the prior mean, so it is not run to convergence.

    :param theta: [C*P] flat start parameters of C chains
    :param X: [N,3] normalized positions
    :param Y: [N,3] normalized field
    :param n_chains: C, the number of chains
    :param steps: number of Adam steps
    :return: [C*P] flat MAP parameters
    """
    theta = theta.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=ADAM_LR)
    for _ in range(steps):
        opt.zero_grad()
        fast.map_loss(theta, X, Y, n_chains, HIDDEN, SIGMA_1D).backward()
        opt.step()
    return theta.detach()


def run_nuts(energy: callable, init: torch.Tensor, n_draws: int, burn: int, step_size: float, steps_per_sample: int):
    """
    No-U-Turn sampler of hamiltorch. hamiltorch returns the initial point followed by the states after the burn-in
    (which adapts the step size), so the initial point is dropped and exactly n_draws draws are kept.

    :param energy: function of the flat parameters that returns the negative log posterior
    :param init: flat start parameters
    :param n_draws: number of draws kept after the burn-in
    :param burn: number of burn-in (step-size adaptation) steps
    :param step_size: initial step size
    :param steps_per_sample: leapfrog steps per sample
    :return: [n_draws, dim] valid draws, or None when fewer than 5 draws are valid
    """
    with redirect_stdout(io.StringIO()):
        samples = hamiltorch.sample(
            log_prob_func=lambda p: -energy(p),
            params_init=init.clone().detach().requires_grad_(True),
            num_samples=n_draws + burn + 1,
            step_size=step_size,
            num_steps_per_sample=steps_per_sample,
            burn=burn,
            sampler=hamiltorch.Sampler.HMC_NUTS,
            desired_accept_rate=NUTS_ACCEPT,
            integrator=hamiltorch.Integrator.IMPLICIT,
        )
    draws = torch.stack(samples[1:]).detach()
    valid = ~torch.isnan(draws).any(dim=1)
    if valid.sum() < 5:
        return None
    return draws[valid]


class BEAMMMapper:
    """
    BEAMM: a single fit on all of the data, with no continual learning. One network is fitted by Adam to get
    a MAP estimate, which is the NUTS start point and the centre of a fan-in scaled Gaussian prior. A single NUTS chain
    then draws `n_draws` samples after the burn-in, and the draws are the particles of the posterior.

    Like `OnlineBEAMM`, which does continual learning, it takes and returns physical units and uses the same isotropic normalization.
    """

    def __init__(
        self,
        device: torch.device,
        noise_var: float = NOISE_VAR,
        length: float = NORM_LENGTH,
        field_scale: float = NORM_FIELD_SCALE,
        field_offset=None,
        n_draws: int = BATCH_DRAWS,
        burn: int = NUTS_BURN,
    ) -> None:
        """
        :param device: torch device the model runs on
        :param noise_var: sensor noise variance in the units of the field squared (uT^2)
        :param length: positions are divided by this length (m)
        :param field_scale: the field is divided by this scale (uT)
        :param field_offset: 3 values subtracted from the field; None uses the mean of the training field
        :param n_draws: number of NUTS draws kept after the burn-in
        :param burn: number of burn-in (step-size adaptation) steps
        """
        self.device = device
        self.norm = Normalizer(length, field_scale, field_offset)
        self.noise_var = float(noise_var) / float(field_scale) ** 2
        self.n_draws = n_draws
        self.burn = burn
        self.theta_map = None
        self.particles = None

    def fit(self, X: torch.Tensor, Y: torch.Tensor) -> "BEAMMMapper":
        """
        Fit the model to all of the training data. The network start is drawn from the torch random state, so call
        `torch.manual_seed` first to make a run repeatable.

        :param X: [N,3] training positions in m
        :param Y: [N,3] training field in uT
        :return: the fitted model
        """
        self.norm.fit(Y)
        xn, yn = self.norm.x(X), self.norm.y(Y)

        self.theta_map = fit_map(random_params(self.device), xn, yn, 1)
        mu = self.theta_map.reshape(1, -1)
        var = fanin_variance(self.noise_var).to(self.device).reshape(1, -1)
        energy = fast.neg_log_post(self.noise_var, xn, yn, mu, var, 1, HIDDEN)
        draws = run_nuts(energy, self.theta_map, self.n_draws, self.burn, NUTS_STEP_COLD, NUTS_STEPS_PER_SAMPLE)
        if draws is None:
            raise RuntimeError("NUTS produced too few valid draws")
        self.particles = draws
        return self

    def predict(self, Xt: torch.Tensor, noisy: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """
        Mean and standard deviation of the draws at Xt, in physical units.

        :param Xt: [K,3] tensor of target positions in m
        :param noisy: if True, the sensor noise variance is added to the variance of the field
        :return mean: [K,3] array of predicted mean field in uT
        :return std: [K,3] array of predicted standard deviation in uT
        """
        mean, var = fast.predict(self.particles, self.norm.x(Xt), len(self.particles), HIDDEN)
        if noisy:
            var = var + self.noise_var
        return self.norm.mean(mean).cpu().numpy(), self.norm.std(var.sqrt()).cpu().numpy()

    def curl_residual(self, Xt: torch.Tensor, n_points: int = 1000) -> float:
        """
        :param Xt: [K,3] tensor of positions in m
        :param n_points: number of random positions used for the median
        :return: median |curl B| / ||grad B||_F of the draw-mean field; zero up to float error for this model
        """
        return fast.curl_residual(self.particles, self.norm.x(Xt), len(self.particles), HIDDEN, n_points)
