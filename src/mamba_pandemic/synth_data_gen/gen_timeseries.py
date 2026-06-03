"""
Create an example time-series dataset to run Mamba SSSM over.

Build an example dataset using sine and cosine over an imagined state.

Authors: Aran Garrod <aran.garrod@stfc.ac.uk>
Date last modified: May 2026
"""
import torch
from torch.utils.data import Dataset
from pathlib import Path
from mamba_pandemic.synth_data_gen.trajectory_to_descriptor import trajectory_descriptors

def step(
    x: torch.Tensor,
    theta: torch.Tensor,
    t: int,
):
    """
    Compute next state from current state and constant parameters theta.

    Each count is simple sin/cos combination of current values and theta.
    Expects shape [4,] for x, shape [3,] for theta. Theta parameters are
    [amplitude-scaling, frequency-scaling, phase-scaling].

    Parameters
    ----------
    x : torch.Tensor
        Current channel values, shape [C,].
    theta : torch.Tensor
        Constant parameter vector, shape [s,].
    t : int
        Current timestep.
    
    Returns
    -------
    torch.Tensor
        Next channel values.
    """
    a, b, c, d = x[0], x[1], x[2], x[3]
    alpha, omega, phi = theta[0], theta[1], theta[2]

    t_f = torch.tensor(t, dtype=torch.float32)

    # each channel affected by sin of others, and cross-channel dependencies
    # require model to track all channels to predict correctly
    a_next = alpha * torch.sin(omega * t_f + phi) + 0.5 * torch.cos(b)
    b_next = alpha * torch.cos(omega * t_f + phi) + 0.5 * torch.sin(a)
    c_next = torch.sin(alpha * a + omega * b)
    d_next = torch.cos(alpha * c + phi * d)

    return torch.stack([a_next, b_next, c_next, d_next])

def simple_step(
    x: torch.Tensor,
    theta: torch.Tensor,
    t: int,
):
    """
    Compute next state from current state and constant parameters theta.

    Each count is a simpler sin/cos combination of current values and theta.
    Expects shape [4,] for x, shape [3,] for theta. The timesteps are a simple
    sine wave, a sine wave with a coefficient, cosine wave with a coefficient,
    and a sum of the coefficient sine and cosine waves. 

    Parameters
    ----------
    x : torch.Tensor
        Current channel values, shape [C,].
    theta : torch.Tensor
        Constant parameter vector, shape [s,].
    t : int
        Current timestep.
    
    Returns
    -------
    torch.Tensor
        Next channel values.
    """
    a, b, c, d = x[0], x[1], x[2], x[3]
    alpha, omega, phi = theta[0], theta[1], theta[2]

    t_f = torch.tensor(t, dtype=torch.float32)

    # each channel affected by sin of others, and cross-channel dependencies
    # require model to track all channels to predict correctly
    a_next = torch.sin(t_f)
    b_next = torch.sin(alpha * t_f)
    c_next = torch.cos(omega * t_f)
    d_next = b_next + c_next

    return torch.stack([a_next, b_next, c_next, d_next])

def sird_step(
    x: torch.Tensor,
    theta: torch.Tensor,
) -> torch.Tensor:
    """
    Compute next SIRD state from current proportions and parameters.

    Uses SIRD dyanmics:
        S_{t+1} = S_t - beta * S_t * I_t
        I_{t+1} = I_t + beta * S_t * I_t - gamma * I_t - mu * I_t
        R_{t+1} = R_t + gamma * I_t
        D_{t+1} = D_t + mu *I_t

    beta * S * I is transmission potential.

    Parameters
    ----------
    x : torch.Tensor
        Current SIRD proportions, shape [4,] as [S, I, R, D]. All values in [0,
        1] and sum to 1.
    theta : torch.Tensor
        Parameter vector, shape [3,] as [beta, gamma, mu].
            beta : transmission rate in [0.1, 0.9]
            gamma : recovery rate in [0.01, 0.2]
            mu : mortality rate in [0.001, 0.05]

    Returns
    -------
    torch.Tensor
        Next SIRD proportions, shape [4,] in [0, 1] and normalised.
    """
    S, I, R, D = x[0], x[1], x[2], x[3]
    beta, gamma, mu = theta[0], theta[1], theta[2]

    # force of infection
    force = beta * S * I

    S_next = S - force
    I_next = I + force - gamma * I - mu * I
    R_next = R + gamma * I
    D_next = D + mu * I

    x_next = torch.stack([S_next, I_next, R_next, D_next])

    # clamp to [0,1]
    x_next = x_next.clamp(0.0, 1.0)

    # renormalise to enforce sum to 1
    x_next = x_next / (x_next.sum() + 1e-8)

    return x_next

def generate_trajectory(
    theta: torch.Tensor,
    x0: torch.Tensor,
    T: int,
    mode: str = "sird",
) -> torch.Tensor:
    """
    Generate T steps from initial state x0 and conditioning parameter theta.

    Parameters
    ----------
    theta : /torch.Tensor
        Parameter vector, shape [s].
    x0 : torch.Tensor
        Initial channel values, shape [C,].
    T : int
        Number of timesteps.
    mode : str, optional
        One of "sird", "simple", "sincos". Defaults to "sird".

    Returns
    -------
    torch.Tensor
        Trajectory with x0 as the first row, shape [T, C].
    """
    if mode not in ["sird", "simple", "sincos"]:
        raise ValueError(
            f"Unknown mode '{mode}'. Choose from 'sird', 'simple', 'sincos'."
        )

    steps = [x0]
    x = x0.clone()

    for t in range(1, T):
        if mode == "sird":
            x = sird_step(x, theta)
        elif mode == "simple":
            x = simple_step(x, theta, t)
        elif mode == "sincos":
            x = step(x, theta, t)
        steps.append(x)

    return torch.stack(steps, dim=0)

class SyntheticDataset(Dataset):
    """
    Dataset of synthetic trajectories generated from randomly sampled theta.
    
    Parameters
    ----------
    n_trajectories : int
        Number of trajectories to generate.
    T : int
        Number of timesteps per trajectory.
    input_len : int, optional
        Number of input timesteps to produce as inputs to model. Defaults to 10.
    n_output_steps : int | None, optional
        Number of output timesteps (i.e. how many steps ahead should be
        returned). If None provided, return whole timeseries. Defaults to None.
    theta_low, theta_high : torch.Tensor, optional.
        Bounds in which to sample theta. Defaults to [[0.5, 0.1, 0.0], [2.0,
        1.0, 3.14]].
    x0 : torch.Tensor | None, optional
        Initial state, or zeros if None. Defaults to None.
    seed : int, optional
        Random seed. Defaults to 42.
    adjust_theta : bool, optional
    """

    _THETA_DEFAULTS = {
        "sird": (
            torch.tensor([[0.10, 0.010, 0.001]]),
            torch.tensor([[0.90, 0.200, 0.050]]),
        ),
        "simple": (
            torch.tensor([[0.5, 0.1, 0.0]]),
            torch.tensor([[2.0, 1.0, 3.14]]),
        ),
        "sincos": (
            torch.tensor([[0.5, 0.1, 0.0]]),
            torch.tensor([[2.0, 1.0, 3.14]]),
        ),
    }

    _X0_DEFAULTS = {
        "sird": torch.tensor([0.99, 0.01, 0.0, 0.0]),
        "simple": torch.zeros(4),
        "sincos": torch.zeros(4),
    }

    def __init__(
        self,
        n_trajectories: int,
        T: int,
        input_len: int = 10,
        n_output_steps: int = 1,
        mode: str = "sird",
        theta_low: torch.Tensor | None = None,
        theta_high: torch.Tensor | None = None,
        x0: torch.Tensor | None = None,
        seed: int = 42,
    ):
        super().__init__()

        if mode not in ["sird", "simple", "sincos"]:
            raise ValueError(
                f"Unknown mode '{mode}'. Choose from 'sird', 'simple', 'sincos'."
            )

        self.n_trajectories = n_trajectories
        self.T = T
        self.input_len = input_len
        self.n_output_steps = n_output_steps
        self.mode = mode

        self.index_map = []

        default_low, default_high = self._THETA_DEFAULTS[mode]
        if theta_low is None:
            theta_low  = default_low
        if theta_high is None:
            theta_high = default_high
        if x0 is None:
            x0 = self._X0_DEFAULTS[mode]

        if not isinstance(theta_low, torch.Tensor):
            theta_low = torch.tensor(theta_low, dtype=torch.float32).reshape(1, -1)
        if not isinstance(theta_high, torch.Tensor):
            theta_high = torch.tensor(theta_high, dtype=torch.float32).reshape(1, -1)

        if mode == "sird":
            if not abs(x0.sum().item() - 1.0) < 1e-4:
                raise ValueError(
                    f"SIRD x0 must sum to 1.0, got '{x0.sum().item():.4f}. "
                    "Pass proportions e.g. [0.99, 0.01, 0.0, 0.0]."
                )

        torch.manual_seed(seed)

        # sample theta uniformly across param spaces
        self.thetas = (
            torch.rand(n_trajectories, len(theta_low))
            * (theta_high - theta_low)
            + theta_low
        )

        # generate trajectories
        self.trajectories = torch.stack([
            generate_trajectory(self.thetas[idx], x0, T, mode=mode)
            for idx in range(self.n_trajectories)
        ])

        for idx, traj in enumerate(self.trajectories):
            T = traj.shape[0]
            max_start = T - (self.input_len + self.n_output_steps)
            for t0 in range(max_start + 1):
                self.index_map.append((idx, t0))

        if mode == "sird":
            self.traj_descriptors = torch.stack([trajectory_descriptors(x) for x in self.trajectories])


    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
        counts : torch.Tensor
            (T, C)
        future : (s,)
        """
        if self.n_output_steps is not None:
            traj_idx, t0 = self.index_map[idx]
            traj = self.trajectories[traj_idx]
            desc = self.traj_descriptors[traj_idx]

        if self.mode == "sird":
            if self.n_output_steps is None:
                return self.trajectories[idx], self.traj_descriptors[idx]
            else:
                past = traj[t0 : t0 + self.input_len]
                future_desc = desc[
                    t0 + self.input_len : t0 + self.input_len + self.n_output_steps
                ]
                return (
                    torch.tensor(past),
                    torch.tensor(future_desc),
                )
        elif self.mode in ["simple", "sincos"]:
            if self.n_output_steps is None:
                return self.trajectories[idx], self.thetas[idx]
            else:
                past = traj[t0 : t0 + self.input_len]
                future = traj[
                    t0 + self.input_len : t0 + self.input_len + self.n_output_steps
                ]
                return (
                    torch.tensor(past),
                    torch.tensor(future),
                )

class SinCosDataset(Dataset):
    """
    Dataset of synthetic trajectories generated from randomly sampled theta.
    
    Parameters
    ----------
    n_trajectories : int
        Number of trajectories to generate.
    T : int
        Number of timesteps per trajectory.
    theta_low, theta_high : torch.Tensor, Optional.
        Bounds in which to sample theta. Defaults to [[0.5, 0.1, 0.0], [2.0,
        1.0, 3.14]].
    x0 : torch.Tensor | None, Optional
        Initial state, or zeros if None.
    seed : int
        Random seed.
    """

    def __init__(
        self,
        n_trajectories: int,
        T: int,
        theta_low: torch.Tensor | None = None,
        theta_high: torch.Tensor | None = None,
        x0: torch.Tensor | None = None,
        seed: int = 42,
    ):
        super().__init__()

        self.n_trajectories = n_trajectories
        self.T = T

        if theta_low is None:
            theta_low  = torch.tensor([0.5, 0.1, 0.0]).reshape(1, -1)
        if theta_high is None:
            theta_high = torch.tensor([2.0, 1.0, 3.14]).reshape(1, -1)
        if not isinstance(theta_low, torch.Tensor):
            theta_low = torch.tensor(theta_low).reshape(1, -1)
        if not isinstance(theta_high, torch.Tensor):
            theta_high = torch.tensor(theta_high).reshape(1, -1)
        if x0 is None:
            self.x0 = torch.zeros(3)
        else:
            self.x0 = torch.tensor(x0)

        torch.manual_seed(seed)

        # sample theta uniformly across param spaces
        self.thetas = (
            torch.rand(n_trajectories, len(theta_low))
            * (theta_high - theta_low)
            + theta_low
        )

        # init trajectories
        self.trajectories = torch.stack([
            generate_trajectory(self.thetas[idx], x0, T, simple=True)
            for idx in range(self.n_trajectories)
        ])

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            counts : (T, C)
            theta  : (s,)
        """
        return self.trajectories[idx], self.thetas[idx]\

class SingleTrajectory(Dataset):
    """
    Dataset of synthetic trajectories generated from randomly sampled theta.
    
    Parameters
    ----------
    n_trajectories : int
        Number of trajectories to generate.
    T : int
        Number of timesteps per trajectory.
    theta_low, theta_high : float, Optional.
        Bounds in which to sample theta. Defaults to [0.1, 3.14].
    x0 : torch.Tensor | None, Optional
        Initial state, or zeros if None.
    seed : int
        Random seed.
    """

    def __init__(
        self,
        n_trajectories: int,
        T: int,
        theta_low: torch.Tensor | None = None,
        theta_high: torch.Tensor | None = None,
        x0: torch.Tensor | None = None,
        seed: int = 42,
    ):
        super().__init__()

        self.n_trajectories = n_trajectories
        self.T = T

        if theta_low is None:
            theta_low  = torch.tensor([0.1]).reshape(1, -1)
        if theta_high is None:
            theta_high = torch.tensor([3.14]).reshape(1, -1)
        if not isinstance(theta_low, torch.Tensor):
            theta_low = torch.tensor(theta_low).reshape(1, -1)
        if not isinstance(theta_high, torch.Tensor):
            theta_high = torch.tensor(theta_high).reshape(1, -1)
        if x0 is None:
            self.x0 = [0]
        self.T = T
        self.n_trajectories = n_trajectories

        torch.manual_seed(seed)

        # sample theta uniformly across param spaces
        self.thetas = (
            torch.rand(self.n_trajectories, len(theta_low))
            * (theta_high - theta_low)
            + theta_low
        )

        # init trajectories
        self.trajectories = torch.stack([
            torch.sin(torch.arange(self.T)) * theta
            for theta in self.thetas
        ]).reshape(self.n_trajectories, self.T, 1)

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            counts : (T, C)
            theta  : (s,)
        """
        return self.trajectories[idx], self.thetas[idx]

class TrajectoryTransform:
    """
    Apply log1p followed by standardisation to trajectory datasets.

    Parameters
    ----------
    mu, sigma : torch.Tensor
        Per-compartment mean and standard deviation of log counts.
    eps : float, optional
        Small constant to avoid division by zero.
    """
    def __init__(
        self,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        eps: float = 1e-6,
    ):
        self.mu = mu
        self.sigma = sigma
        self.eps = eps

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalise a count tensor.
        """
        return (torch.log1p(x) - self.mu) / (self.sigma + self.eps)

    def inverse(
        self,
        x_norm: torch.Tensor,
    ) -> torch.Tensor:
        """
        Denormalise back to original count scale.
        """
        return torch.expm1(x_norm * (self.sigma + self.eps) + self.mu)

    def save(
        self,
        path: Path,
    ) -> None:
        """
        Save transform statistics.
        """
        torch.save({"mu": self.mu, "sigma": self.sigma, "eps": self.eps}, path)

    @classmethod
    def load(cls, path: Path) -> "TrajectoryTransform":
        data = torch.load(path)
        return cls(mu=data["mu"], sigma=data["sigam"], eps=data["eps"])