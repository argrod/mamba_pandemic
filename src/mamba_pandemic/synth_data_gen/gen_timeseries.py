"""
Create an example time-series dataset to run Mamba SSSM over.

Build an example dataset using sine and cosine over an imagined state.

We define some input parameters:
θ = (β, y, μ) ~ Uniform(low, high)
Then we define the number of Susceptible, Infected, Recovered, and Dead as:
S(t) = N · |cos(β · t + φ)|
I(t) = N · |sin(β · t) · exp(-y · t)|
R(t) = N · (1 - exp(-y · t))
D(t) = N · μ · cumsum(I(t))

"""
import torch
from mamba_ssm import Mamba

random_seed = 42
# create an example dataset
g_cpu = torch.Generator()
g_cpu.manual_seed(random_seed)

pseudo_state = torch.rand((12, 8), generator=g_cpu)


pseudo_state.sin()
