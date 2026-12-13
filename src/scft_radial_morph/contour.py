"""Forward and adjoint contour histograms with local rescaling."""
from dataclasses import dataclass
from typing import Any, Protocol


class ContourTransfer(Protocol):
    def forward(self, values: Any) -> Any: ...
    def reverse(self, values: Any) -> Any: ...


@dataclass
class History:
    forward: Any
    backward: Any
    forward_log: Any
    backward_log: Any
    log_partition: Any
    site_profiles: Any


def propagate(xp, weights, transfers: tuple[ContourTransfer, ...], volume, ends,
              scale: bool = True, reciprocal: bool = False, compute_sites: bool = True) -> History:
    """Carry arbitrary leading state axes. The final axis is radial."""
    nsites = len(weights)
    left, right = ends

    def walk(start, indices, operators, reverse):
        rows = [start]
        scales = [xp.zeros((), dtype=weights.dtype)]
        if scale:
            norm = xp.maximum(xp.max(start), 1e-300)
            rows[0] = start / norm
            scales[0] = xp.log(norm)
        for index, transfer in zip(indices, operators, strict=True):
            apply = transfer.reverse if reverse and not reciprocal else transfer.forward
            row = weights[index] * apply(rows[-1])
            factor = scales[-1]
            if scale:
                norm = xp.maximum(xp.max(row), 1e-300)
                row = row / norm
                factor = factor + xp.log(norm)
            rows.append(row)
            scales.append(factor)
        return xp.stack(rows), xp.stack(scales)

    f, fl = walk(weights[0] * left, range(1, nsites), transfers, False)
    if reciprocal:
        b, bl = f[::-1], fl[::-1]
    else:
        b, bl = walk(weights[-1] * right, range(nsites - 2, -1, -1), transfers[::-1], True)
        b, bl = b[::-1], bl[::-1]
    partition = xp.sum(f[-1] * right * volume)
    log_z = xp.log(partition) + fl[-1]
    sites = None
    if compute_sites:
        broadcast = (nsites,) + (1,) * (weights.ndim - 1)
        reweight = xp.exp((fl + bl - log_z).reshape(broadcast))
        support = weights > 0
        sites = xp.where(support, f * b * reweight / xp.where(support, weights, 1), 0)
    return History(f, b, fl, bl, log_z, sites)
