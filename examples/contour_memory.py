"""Gaussian transfer with a finite-state reward for inside–outside–inside."""
import numpy as np

from scft_radial_morph import RadialGrid
from scft_radial_morph.backend import get_backend
from scft_radial_morph.contour import propagate
from scft_radial_morph.transfer import make_transfer


class OneGapTransfer:
    def __init__(self, neutral, inside, bonus):
        self.neutral = neutral
        self.inside = inside
        self.bonus = bonus

    def forward(self, weight):
        f = self.neutral.forward(weight)
        # Current site inside, outside directly after inside, or other outside.
        return np.stack((self.inside * (f[0] + self.bonus*f[1] + f[2]),
                         ~self.inside * f[0], ~self.inside * (f[1] + f[2])))

    def reverse(self, weight):
        w0 = self.inside * weight[0]
        w1 = ~self.inside * weight[1]
        w2 = ~self.inside * weight[2]
        return self.neutral.reverse(np.stack((w0+w1, self.bonus*w0+w2, w0+w2)))


def demonstrate():
    grid = RadialGrid(.45, 5, boundary="open")
    neutral = make_transfer(grid, .55, get_backend("numpy", "float64"))
    inside = grid.r_nm < 1.0
    bonus = 2.
    transfer = OneGapTransfer(neutral, inside, bonus)
    n = 5
    first = np.stack((inside, np.zeros_like(inside), ~inside))
    site_weight = np.exp(-.15*(grid.r_nm-1.1)**2)
    weights = np.broadcast_to(site_weight, (n, 3, grid.cells))
    history = propagate(np, weights, (transfer,)*(n-1), grid.volumes_nm3, (first, 1.))
    return np.exp(history.log_partition), grid, neutral, inside, bonus, site_weight


if __name__ == "__main__":
    from itertools import product

    Z, grid, neutral, inside, bonus, site = demonstrate()
    explicit = 0.
    for path in product(range(grid.cells), repeat=5):
        visits = inside[list(path)]
        gaps = sum(visits[i-2] and not visits[i-1] and visits[i] for i in range(2, len(path)))
        w = np.prod(site[list(path)]) * grid.volumes_nm3[path[-1]] * bonus**gaps
        for a, b in zip(path, path[1:]):
            w *= neutral.matrix[b, a]
        explicit += w
    np.testing.assert_allclose(Z, explicit, rtol=1e-13)
    print("One-gap partition", Z, "enumerated", explicit)
