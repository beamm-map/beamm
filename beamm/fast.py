import torch
import torch.nn.functional as F


def unpack(theta: torch.Tensor, n_chains: int, hidden: int) -> tuple[torch.Tensor, ...]:
    """
    Split the concatenated parameters of several ScalarPotNet chains into per-layer tensors. The parameters of each
    chain are in the ScalarPotNet flat order [W1, b1, W2, b2, W3, b3].

    :param theta: [C*P] flat (or [C,P]) tensor with the parameters of C chains
    :param n_chains: C, the number of chains
    :param hidden: width of the hidden layers
    :return: W1 [C,H,3], b1 [C,H], W2 [C,H,H], b2 [C,H], W3 [C,1,H], b3 [C,1]
    """
    t = theta.reshape(n_chains, -1)
    sizes = [hidden * 3, hidden, hidden * hidden, hidden, hidden, 1]
    W1, b1, W2, b2, W3, b3 = torch.split(t, sizes, dim=1)
    return (
        W1.reshape(n_chains, hidden, 3),
        b1,
        W2.reshape(n_chains, hidden, hidden),
        b2,
        W3.reshape(n_chains, 1, hidden),
        b3,
    )


def field(theta: torch.Tensor, X: torch.Tensor, n_chains: int, hidden: int) -> torch.Tensor:
    """
    Magnetic field B = -grad(phi) of every chain, computed in closed form instead of with a double backward pass.
    With a1 = W1 x + b1, h1 = softplus(a1), a2 = W2 h1 + b2, h2 = softplus(a2) and phi = W3 h2 + b3 the gradient is
    grad(phi) = W1^T (sigmoid(a1) * W2^T (sigmoid(a2) * W3^T)), since sigmoid is the derivative of softplus.

    :param theta: [C*P] flat tensor with the parameters of C chains
    :param X: [N,3] positions
    :param n_chains: C, the number of chains
    :param hidden: width of the hidden layers
    :return: [C,N,3] field of every chain at X
    """
    W1, b1, W2, b2, W3, _ = unpack(theta, n_chains, hidden)
    a1 = torch.einsum("chd,nd->cnh", W1, X) + b1[:, None, :]
    a2 = torch.einsum("cgh,cnh->cng", W2, F.softplus(a1)) + b2[:, None, :]
    g2 = torch.sigmoid(a2) * W3
    g1 = torch.einsum("cng,cgh->cnh", g2, W2) * torch.sigmoid(a1)
    return -torch.einsum("cnh,chd->cnd", g1, W1)


def map_loss(theta: torch.Tensor, X: torch.Tensor, Y: torch.Tensor, n_chains: int, hidden: int, sigma_1d: float):
    """
    Adam loss of the MAP initialization, summed over chains: mean((B - y)^2) / (2 * sigma_1d) per chain.

    :param theta: [C*P] flat tensor with the parameters of C chains
    :param X: [N,3] positions
    :param Y: [N,3] observed field
    :param n_chains: C, the number of chains
    :param hidden: width of the hidden layers
    :param sigma_1d: scale of the MAP loss
    :return: scalar loss
    """
    B = field(theta, X, n_chains, hidden)
    return (((B - Y[None]) ** 2).mean(dim=(1, 2)) / (2 * sigma_1d)).sum()


def neg_log_post(
    noise_var: float, X: torch.Tensor, Y: torch.Tensor, mu: torch.Tensor, var: torch.Tensor, n_chains: int, hidden: int
) -> callable:
    """
    Joint negative log posterior of C independent chains, so one NUTS run samples all of them:
    sum_c [ sum (B_c - y)^2 / (2 * noise_var) + 0.5 * sum (theta_c - mu_c)^2 / (var_c + 1e-6) ].
    The squared error of each sample is clamped at 1e4 and NaN proposals get an infinite energy, so they are rejected.

    :param noise_var: observation noise variance in normalized units
    :param X: [N,3] positions
    :param Y: [N,3] observed field
    :param mu: [C,P] prior mean of every chain
    :param var: [C,P] prior variance of every chain
    :param n_chains: C, the number of chains
    :param hidden: width of the hidden layers
    :return: function of the flat parameters theta [C*P] that returns the scalar energy
    """
    Xf, Yf = X.detach(), Y.detach()
    mu_f, inv_var = mu.detach().reshape(-1), 1.0 / (var.detach().reshape(-1) + 1e-6)

    def energy(theta):
        if torch.isnan(theta).any():
            # stays connected to theta with zero gradient so hamiltorch rejects the proposal instead of raising
            return (torch.nan_to_num(theta, 0.0) * 0.0).sum() + float("inf")
        B = field(theta, Xf, n_chains, hidden)
        data = ((B - Yf[None]) ** 2).clamp(max=1e4).sum() / (2 * noise_var)
        return data + 0.5 * (((theta - mu_f) ** 2) * inv_var).sum()

    return energy


def predict(theta: torch.Tensor, X: torch.Tensor, n_particles: int, hidden: int, chunk: int = 2048):
    """
    Mean and variance over particles of the field at X, evaluated in chunks of positions.

    :param theta: [K*P] flat tensor with the parameters of K particles
    :param X: [N,3] positions
    :param n_particles: K, the number of particles
    :param hidden: width of the hidden layers
    :param chunk: number of positions evaluated at once
    :return: mean [N,3] and variance [N,3] of the field over the particles
    """
    means, variances = [], []
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            f = field(theta, X[i : i + chunk], n_particles, hidden)
            m = f.mean(0)
            means.append(m)
            variances.append(((f - m) ** 2).mean(0))
    return torch.cat(means), torch.cat(variances)


def curl_residual(theta: torch.Tensor, X: torch.Tensor, n_particles: int, hidden: int, n_points: int = 1000) -> float:
    """
    Median of |curl B| / ||grad B||_F over points of the particle-mean field. It is zero up to float error for
    B = -grad(phi) when positions and field share one isotropic scaling, which is the case in normalized units.

    :param theta: [K*P] flat tensor with the parameters of K particles
    :param X: [N,3] positions
    :param n_particles: K, the number of particles
    :param hidden: width of the hidden layers
    :param n_points: number of points (random subset of X) used for the median
    :return: the median relative curl residual
    """
    idx = torch.randperm(len(X), device=X.device)[:n_points]
    x = X[idx].detach().clone().requires_grad_(True)
    B = field(theta.detach(), x, n_particles, hidden).mean(0)
    J = torch.stack([torch.autograd.grad(B[:, i].sum(), x, retain_graph=i < 2)[0] for i in range(3)], dim=1)
    curl = torch.stack([J[:, 2, 1] - J[:, 1, 2], J[:, 0, 2] - J[:, 2, 0], J[:, 1, 0] - J[:, 0, 1]], dim=1)
    rel = curl.norm(dim=1) / J.flatten(1).norm(dim=1).clamp_min(1e-30)
    return float(rel.median())
