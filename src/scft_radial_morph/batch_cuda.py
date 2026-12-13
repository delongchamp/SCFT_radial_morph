"""CUDA kernels for independent FP64 shell lanes."""
from functools import lru_cache

_ADVANCE = r"""
extern "C" __global__ void advance(
    const double* neutral, const double* contact, const double* diagonal,
    const double* reward, const double* score, const double* weight,
    const double* previous, const double* previous_log, double* next,
    double* next_log, double* weighted_contact, int cells, int contact_cells
) {
    __shared__ double reduction[128];
    const int lane = blockIdx.x;
    const int thread = threadIdx.x;
    const long base = (long)lane * cells;
    const long front = (long)lane * contact_cells;
    double local = 1e-300;
    for (int r = thread; r < cells; r += blockDim.x) {
        const long i = base + r;
        double value = neutral[i] + diagonal[i] * previous[i];
        if (r < contact_cells) value += contact[front + r] * reward[front + r];
        value *= weight[i];
        next[i] = value;
        local = fmax(local, value);
    }
    reduction[thread] = local;
    __syncthreads();
    for (int width = blockDim.x / 2; width > 0; width >>= 1) {
        if (thread < width) reduction[thread] = fmax(reduction[thread], reduction[thread + width]);
        __syncthreads();
    }
    const double scale = reduction[0];
    for (int r = thread; r < cells; r += blockDim.x) {
        const double value = next[base + r] / scale;
        next[base + r] = value;
        if (r < contact_cells) weighted_contact[front + r] = value * score[front + r];
    }
    if (thread == 0) next_log[lane] = previous_log[lane] + log(scale);
}
"""

_DENSITY = r"""
extern "C" __global__ void density(
    const double* history, const double* log_scale, const double* log_offset,
    const double* coefficient, const double* log_weight, const double* log_radius,
    double* density, int cases, int cells, int sites, double log_sites
) {
    const long offset = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long stride = (long)cases * cells;
    if (offset >= stride) return;
    const int lane = offset / cells;
    const int half = (sites + 1) / 2;
    double value = 0;
    for (int k = 0; k < half; ++k) {
        const int opposite = sites - 1 - k;
        const double match = history[k * stride + offset] * history[opposite * stride + offset];
        value += match * coefficient[(long)k * cases + lane] * (k == opposite ? 1 : 2);
    }
    double logsum = log(value) + log_offset[lane];
    // A pressure trial can put essentially all weight in a few shells.
    // Recompute tiny sums in log units before classifying a lane as failed.
    if (value < 1e-280) {
        double peak = -__longlong_as_double(0x7ff0000000000000LL);
        for (int k = 0; k < half; ++k) {
            const int opposite = sites - 1 - k;
            const double term = log(history[k * stride + offset])
                + log(history[opposite * stride + offset])
                + log_scale[(long)k * cases + lane] + log_scale[(long)opposite * cases + lane];
            peak = fmax(peak, term);
        }
        if (isfinite(peak)) {
            double sum = 0;
            for (int k = 0; k < half; ++k) {
                const int opposite = sites - 1 - k;
                const double term = log(history[k * stride + offset])
                    + log(history[opposite * stride + offset])
                    + log_scale[(long)k * cases + lane] + log_scale[(long)opposite * cases + lane];
                sum += exp(term - peak) * (k == opposite ? 1 : 2);
            }
            logsum = peak + log(sum);
        }
    }
    density[offset] = logsum - log_sites - log_weight[offset] - 2 * log_radius[offset];
}
"""

_PROJECT = r"""
extern "C" __global__ void project(
    const int* left, const int* right, const double* gaussian,
    const double* weighted_history, const double* reverse_history,
    const double* radius, const double* score, const double* strength,
    const double* first, const double* angular_x, const double* angular_w,
    double* moments, int pairs, int cells, int knots, int links, int angles,
    double sigma2, double pitch
) {
    const int warp = threadIdx.x / 32;
    const int thread = threadIdx.x % 32;
    const int pair = blockIdx.x * (blockDim.x / 32) + warp;
    const int lane = blockIdx.y;
    if (pair >= pairs) return;
    const int i = left[pair];
    const int j = right[pair];
    const long base = (long)lane * cells;
    const long a = (base + i) * links;
    const long b = (base + j) * links;
    double mass = 0;
    for (int k = thread; k < links; k += 32) {
        mass += weighted_history[a + k] * reverse_history[b + k];
    }
    for (int down = 16; down > 0; down >>= 1) {
        mass += __shfl_down_sync(0xffffffff, mass, down);
    }
    const double pair_mass = __shfl_sync(0xffffffff, mass, 0) * gaussian[pair]
        * (i == j ? 1 : 2) * (1 + strength[lane] * score[base + i] * score[base + j]);
    if (pair_mass == 0) return;
    const double ri = radius[base + i];
    const double rj = radius[base + j];
    const double sum = (ri + rj) * 0.5;
    const double diff = ri - rj;
    const double square_diff = (rj * rj - ri * ri) * (rj * rj - ri * ri);
    const long output = (long)lane * 2 * knots;
    for (int q = thread; q < angles; q += 32) {
        const double x = angular_x[q];
        const double mid2 = fmax(sum * sum - 0.5 * sigma2 * x, 0.0);
        const double at = (sqrt(mid2) - first[lane]) / pitch;
        const int lo = (int)floor(at);
        if (lo < -1 || lo >= knots) continue;
        const double frac = at - lo;
        const double denom = 4 * mid2 * (diff * diff + 2 * sigma2 * x);
        const double p2 = denom > 0 ? (3 * square_diff / denom - 1) * 0.5 : 0;
        const double mq = pair_mass * angular_w[q];
        if (lo >= 0) {
            const double part = mq * (1 - frac);
            atomicAdd(&moments[output + lo], part);
            atomicAdd(&moments[output + knots + lo], part * p2);
        }
        if (lo + 1 < knots) {
            const double part = mq * frac;
            atomicAdd(&moments[output + lo + 1], part);
            atomicAdd(&moments[output + knots + lo + 1], part * p2);
        }
    }
}
"""


def shell_kernels(xp):
    """Use the cached CuPy module for each CUDA device."""
    return _cached_kernels(xp)


@lru_cache(maxsize=1)
def _cached_kernels(xp):
    module = xp.RawModule(code=_ADVANCE + _DENSITY + _PROJECT,
                          options=("--std=c++11",))
    return tuple(module.get_function(name) for name in ("advance", "density", "project"))
