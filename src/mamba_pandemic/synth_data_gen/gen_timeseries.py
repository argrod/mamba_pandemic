"""
Create an example time-series dataset to run Mamba SSSM over.

Build an example dataset using sine and cosine over an imagined state.

Authors: Aran Garrod <aran.garrod@stfc.ac.uk>
"""
import torch
from torch.utils.data import Dataset
from pathlib import Path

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

def generate_trajectory(
    theta: torch.Tensor,
    x0: torch.Tensor,
    T: int,
    simple: bool = False,
) -> torch.Tensor:
    """
    Generate T steps from initial state x0.

    Parameters
    ----------
    theta : /torch.Tensor
        Parameter vector, shape [s,].
    x0 : torch.Tensor
        Initial channel values, shape [C,].
    T : int
        Number of timesteps.

    Returns
    -------
    torch.Tensor
        Generated steps with x0 as the first row, shape [T, C].
    """
    steps = [x0]
    x = x0.clone()

    for t in range(1, T):
        if simple:
            x = simple_step(x, theta, t)
        else:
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
            x0 = torch.zeros(4)

        torch.manual_seed(seed)

        # sample theta uniformly across param spaces
        self.thetas = (
            torch.rand(n_trajectories, len(theta_low))
            * (theta_high - theta_low)
            + theta_low
        )

        # init trajectories
        self.trajectories = torch.stack([
            generate_trajectory(self.thetas[idx], x0, T)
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
        return self.trajectories[idx], self.thetas[idx]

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