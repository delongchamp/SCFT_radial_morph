"""CUDA kernels for warp-local and cached FP64 midpoint deposition."""
from functools import lru_cache


_COMMON = r"""
constexpr unsigned FULL = 0xffffffffu;

__device__ double pair_amplitude(
    const int* left, const int* right, const double* gaussian, const double* fwd,
    const double* rev, const double* score, const double* strength,
    int pair, int lane, int cells, int links, int thread
) {
    const int i = left[pair], j = right[pair];
    const long base = (long)lane * cells;
    const long a = (base + i) * links, b = (base + j) * links;
    double mass = 0;
    for (int k = thread; k < links; k += 32) mass += fwd[a+k] * rev[b+k];
    for (int d = 16; d > 0; d >>= 1) mass += __shfl_down_sync(FULL, mass, d);
    return __shfl_sync(FULL, mass, 0) * gaussian[pair] * (i == j ? 1 : 2)
        * (1 + strength[lane] * score[base+i] * score[base+j]);
}

__device__ int endpoint(double mean, double first, double x, double sigma2, double pitch) {
    return (int)floor((sqrt(fmax(mean*mean - .5*sigma2*x, 0.0)) - first) / pitch);
}

__device__ int angular_node(
    double x, double mean, double first, double diff2, double square_diff,
    double sigma2, double pitch, double& fraction, double& p2
) {
    const double mid2 = fmax(mean*mean - .5*sigma2*x, 0.0);
    const double at = (sqrt(mid2) - first) / pitch;
    const int lo = (int)floor(at);
    fraction = at - lo;
    const double denom = 4 * mid2 * (diff2 + 2*sigma2*x);
    p2 = denom > 0 ? (3*square_diff/denom - 1)*.5 : 0;
    return lo;
}
"""


_MERGE = r"""
__device__ void deposit(double* out, int bin, int knots, double m, double g) {
    if (bin >= 0 && bin < knots) {
        atomicAdd(out+bin, m);
        atomicAdd(out+knots+bin, g);
    }
}

extern "C" __global__ void merge_midpoints(
    const int* left, const int* right, const double* gaussian,
    const double* fwd, const double* rev, const double* radius,
    const double* score, const double* strength, const double* first,
    const double* angular_x, const double* angular_w, double* output,
    int pairs, int cells, int knots, int links, int angles, double sigma2,
    double pitch, const int* lanes
) {
    const int thread = threadIdx.x % 32;
    const int pair = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = lanes[blockIdx.y];
    if (pair >= pairs) return;
    const double amp = pair_amplitude(left, right, gaussian, fwd, rev, score, strength,
                                      pair, lane, cells, links, thread);
    if (amp == 0) return;
    const long base = (long)lane * cells;
    const double ri = radius[base+left[pair]], rj = radius[base+right[pair]];
    const double mean = (ri+rj)*.5, diff = ri-rj, delta = rj*rj-ri*ri;
    double* moments = output + (long)lane*2*knots;
    for (int group = 0; group < angles; group += 32) {
        const int q = group + thread;
        double lower = 0, upper = 0, g0 = 0, g1 = 0;
        int bin = knots;
        if (q < angles) {
            double frac, p2;
            bin = angular_node(angular_x[q], mean, first[lane], diff*diff, delta*delta,
                               sigma2, pitch, frac, p2);
            const double m = amp * angular_w[q];
            lower = m*(1-frac);
            upper = m*frac;
            g0 = lower*p2;
            g1 = upper*p2;
        }
        // Sorted quadrature puts equal valid bins in contiguous lane segments.
#if __CUDA_ARCH__ >= 700
        const unsigned peers = __match_any_sync(FULL, bin);
        const int first_thread = __ffs(peers) - 1;
        const bool last_thread = thread == 31 - __clz(peers);
#else
        const int previous = __shfl_up_sync(FULL, bin, 1);
        const unsigned starts = __ballot_sync(FULL, thread == 0 || previous != bin);
        const int first_thread = 31 - __clz(starts & (FULL >> (31 - thread)));
        const bool last_thread = ((starts >> 1) | (1u << 31)) & (1u << thread);
#endif
        const int before = thread - first_thread;
        if (__any_sync(FULL, before != 0)) {
            for (int d = 1; d < 32; d <<= 1) {
                const double a = __shfl_up_sync(FULL, lower, d);
                const double b = __shfl_up_sync(FULL, upper, d);
                const double c = __shfl_up_sync(FULL, g0, d);
                const double e = __shfl_up_sync(FULL, g1, d);
                if (before >= d) { lower+=a; upper+=b; g0+=c; g1+=e; }
            }
        }
        if (!last_thread) continue;
        if (bin >= -1 && bin < knots) {
            deposit(moments, bin, knots, lower, g0);
            deposit(moments, bin+1, knots, upper, g1);
        }
    }
}
"""


_CSR = r"""
extern "C" __global__ void count_rows(
    const int* left, const int* right, const double* radii, const double* first,
    const double* x, int* starts, int* stops, int* rows, int pairs,
    int cells, int knots, int angles, double sigma2, double pitch
) {
    const int pair = blockIdx.x*blockDim.x + threadIdx.x;
    const int geom = blockIdx.y;
    if (pair >= pairs) return;
    const double* r = radii + (long)geom * cells;
    const double mean = (r[left[pair]] + r[right[pair]]) * .5;
    // Sorted angular nodes traverse a contiguous radial span. Include both
    // bins of linear interpolation and clip the span to the export window.
    const int begin = max(0, endpoint(mean, first[geom], x[angles-1], sigma2, pitch));
    const int end = min(knots, endpoint(mean, first[geom], x[0], sigma2, pitch) + 2);
    const long entry = (long)geom * pairs + pair;
    starts[entry] = begin;
    stops[entry] = end;
    for (int k = begin; k < end; ++k) atomicAdd(rows + geom * knots + k, 1);
}

extern "C" __global__ void fill_rows(
    const int* left, const int* right, const double* radii, const double* first,
    const double* x, const double* w, const int* starts, const int* stops,
    int* next, int* cols, double* w0, double* w2, int pairs, int cells,
    int knots, int angles, double sigma2, double pitch
) {
    extern __shared__ double buffers[];
    const int warp = threadIdx.x/32, thread = threadIdx.x%32;
    const int pair = blockIdx.x*(blockDim.x/32)+warp;
    const int geom = blockIdx.y;
    if (pair >= pairs) return;
    const long entry = (long)geom * pairs + pair;
    const int begin = starts[entry], end = stops[entry];
    if (begin >= end) return;
    const int span = end - begin;
    double* bin = buffers + 2 * warp * knots;
    double* orient = bin + knots;
    for (int i = thread; i < span; i += 32) {
        bin[i] = 0;
        orient[i] = 0;
    }
    __syncwarp();
    const double* r = radii+(long)geom*cells;
    const double ri=r[left[pair]], rj=r[right[pair]];
    const double mean=(ri+rj)*.5, diff=ri-rj, delta=rj*rj-ri*ri;
    for (int q=thread; q<angles; q+=32) {
        double frac,p2;
        const int low = angular_node(x[q], mean, first[geom], diff*diff, delta*delta,
                                     sigma2, pitch, frac, p2)-begin;
        if (low >= 0 && low < span) {
            const double m = w[q]*(1-frac);
            atomicAdd(bin+low,m);
            atomicAdd(orient+low,m*p2);
        }
        if (low+1 >= 0 && low+1 < span) {
            const double m = w[q]*frac;
            atomicAdd(bin+low+1,m);
            atomicAdd(orient+low+1,m*p2);
        }
    }
    __syncwarp();
    // Each sparse row has one coefficient per endpoint pair and channel.
    for (int i = thread; i < span; i += 32) {
        const int idx = atomicAdd(next + geom * knots + begin + i, 1);
        cols[idx] = pair;
        w0[idx] = bin[i];
        w2[idx] = orient[i];
    }
}

extern "C" __global__ void amplitudes(
    const int* left, const int* right, const double* gaussian,
    const double* fwd, const double* rev, const double* score, const double* strength,
    const int* lanes, double* output, int pairs, int cells, int links
) {
    const int thread = threadIdx.x%32;
    const int pair = blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    const int lane = lanes[blockIdx.y];
    if (pair >= pairs) return;
    const double val = pair_amplitude(left, right, gaussian, fwd, rev, score, strength,
                                      pair, lane, cells, links, thread);
    if (!thread) output[(long)blockIdx.y*pairs+pair]=val;
}

extern "C" __global__ void gather_rows(
    const int* starts, const int* cols, const double* w0, const double* w2,
    const double* amp, const int* lanes, const int* geometry, double* out, int pairs, int knots
) {
    const int thread = threadIdx.x % 32;
    const int knot = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = lanes[blockIdx.y];
    if (knot >= knots) return;
    const int row = geometry[blockIdx.y] * knots + knot;
    const double* c = amp + (long)blockIdx.y * pairs;
    double m = 0, g = 0;
    for (int i = starts[row] + thread; i < starts[row + 1]; i += 32) {
        const double a = c[cols[i]];
        m += a * w0[i];
        g += a * w2[i];
    }
    for (int d = 16; d > 0; d >>= 1) {
        m += __shfl_down_sync(FULL, m, d);
        g += __shfl_down_sync(FULL, g, d);
    }
    if (!thread) {
        const long base = (long)lane * 2 * knots + knot;
        out[base] = m;
        out[base + knots] = g;
    }
}
"""


@lru_cache(maxsize=2)
def midpoint_kernels(xp, *, cached):
    if cached:
        names = ("count_rows", "fill_rows", "amplitudes", "gather_rows")
        source = _CSR
    else:
        names = ("merge_midpoints",)
        source = _MERGE
    module = xp.RawModule(code=_COMMON+source, options=("--std=c++11",))
    return tuple(module.get_function(name) for name in names)
