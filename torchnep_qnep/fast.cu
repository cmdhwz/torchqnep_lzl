// FP32 kernels for fixed training structures. All pointers refer to contiguous
// tensors owned by PyTorch. The frame dimension is selected at replay time.
// NR/NA are the counts of radial/angular channels, KR/KA the basis widths.
// M is the number of real spherical harmonics. A is the frame atom stride.
#define KERNEL extern "C" __global__ void
using F = const float *;
using I = const int *;

// Vector loads reduce repeated gathers of the same center gradient.
// For very wide descriptors avoid keeping the entire row in registers.
template <int LEN, bool PACK = (LEN % 4 == 0 && LEN <= 256)> struct VectorGather {
    F src;
    __device__ VectorGather(F p) : src(p) {}
    __device__ __forceinline__ float operator[](int i) const { return src[i]; }
};
template <int LEN> struct VectorGather<LEN, true> {
    float values[LEN];
    __device__ __forceinline__ VectorGather(F p) {
#pragma unroll
        for (int i = 0; i < LEN; i += 4) {
            float4 x = reinterpret_cast<const float4 *>(p)[i / 4];
            values[i] = x.x;
            values[i + 1] = x.y;
            values[i + 2] = x.z;
            values[i + 3] = x.w;
        }
    }
    __device__ __forceinline__ float operator[](int i) const { return values[i]; }
};

// Pairs are sorted by frame and type pair. Geometry columns are the K
// basis values, K derivatives, displacement, inverse distance, then optionally
// the harmonics for wide expansions.
// g is [batch, 2*N, capacity], with values followed by derivatives.
KERNEL moment_ang(I ids, I starts, I pair, F geo, F c, float *g, int stride, int capacity) {
    constexpr int N = NA, K = KA;
    int b = blockIdx.y, f = ids[b], p = blockIdx.x * blockDim.x + threadIdx.x;
    int r = starts[f] + p;
    if (r >= starts[f + 1])
        return;
    int t = pair[r + 2 * stride];
    geo += r;
    c += t * N * K;
    g += b * capacity * 2 * N + p;
#pragma unroll
    for (int n = 0; n < N; ++n) {
        float v = 0, d = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            v += c[n * K + k] * geo[k * stride];
            d += c[n * K + k] * geo[(K + k) * stride];
        }
        g[n * capacity] = v;
        g[(N + n) * capacity] = d;
    }
}

__device__ __forceinline__ void gradients(float, float, float, float3 *);
#if M <= 32
__device__ __forceinline__ void values(float, float, float, float *);
#endif
// Long expansions retain a copy in pair order. Short expansions
// reconstruct the harmonics directly from the cached displacement.
// For pair i->j, u = dLoss/dF_i - dLoss/dF_j - r^T dLoss/dV_j.
// Contract u into the spatial derivative to get the adjoint of the
// descriptor weights. Propagate both g and g' adjoints to c in tiles_ang.
template <int N, int K, int L, bool BACK>
__device__ void forces(I ids, I starts, I pair, F geo, F g, F w, float *force, float *virial,
                       float *dw, float *dg, int stride, int capacity, bool compact) {
    int b = blockIdx.y, f = ids[b], p = blockIdx.x * blockDim.x + threadIdx.x;
    int r = starts[f] + p;
    if (r >= starts[f + 1])
        return;
    int i = b * A + pair[r], j = b * A + pair[r + stride];
    geo += r;
    w += i * N * L;
    g += b * capacity * 2 * N + p;
    float x = geo[(2 * K) * stride], y = geo[(2 * K + 1) * stride], z = geo[(2 * K + 2) * stride];
    float inv = geo[(2 * K + 3) * stride];
    float u = 0, v = 0, h = 0, dr = 0;
    float grad[N], gradp[N];
    __shared__ float panel[128][M + 1 + (M % 2)];
    float *out = panel[threadIdx.x];
    if (BACK) {

        dg += b * capacity * 2 * N + p;
        u = force[i * 3] - force[j * 3];
        v = force[i * 3 + 1] - force[j * 3 + 1];
        h = force[i * 3 + 2] - force[j * 3 + 2];
        if (virial) {
            F a = virial + 9 * (compact ? b : j);
            u -= x * a[0] + y * a[3] + z * a[6];
            v -= x * a[1] + y * a[4] + z * a[7];
            h -= x * a[2] + y * a[5] + z * a[8];
        }
        dr = (u * x + v * y + h * z) * inv;
        out[0] = dr;
        u = (u - dr * (x * inv)) * inv;
        v = (v - dr * (y * inv)) * inv;
        h = (h - dr * (z * inv)) * inv;
#pragma unroll
        for (int n = 0; n < N; ++n)
            grad[n] = gradp[n] = 0;
    }

#if M <= 32
    float harmonics[M];
    values(x * inv, y * inv, z * inv, harmonics);
#endif
    float3 gradY[M];
    gradients(x * inv, y * inv, z * inv, gradY);
#pragma unroll
    for (int l = 0; l < L; ++l) {
#if M <= 32
        float bl = harmonics[l];
#else
        float bl = geo[(2 * K + 4 + l) * stride];
#endif
        float dx = gradY[l].x, dy = gradY[l].y, dz = gradY[l].z;
        float dot = dx * u + dy * v + dz * h, val = 0, deriv = 0;
        if (BACK)
            out[l + 1] = dot;
#pragma unroll
        for (int n = 0; n < N; ++n) {
            float weight = w[l * N + n];
            if (BACK) {
                grad[n] += weight * dot;
                gradp[n] += weight * (dr * bl);
            } else {
                val += weight * g[n * capacity];
                deriv += weight * g[(N + n) * capacity];
            }
        }
        if (!BACK) {
            dr += deriv * bl;
            u += val * dx;
            v += val * dy;
            h += val * dz;
        }
    }
    if (BACK) {
#pragma unroll
        for (int n = 0; n < N; ++n) {
            dg[n * capacity] = grad[n];
            dg[(N + n) * capacity] = gradp[n];
        }
        int lane = threadIdx.x % 32;
        int valid = min(32, starts[f + 1] - starts[f] - p + lane);
        if (valid == 32) {
            __syncwarp();
#pragma unroll
            for (int j = 0; j < M + 1; ++j) {
                int k = j * 32 + lane;
                dw[(b * capacity + p - lane) * (M + 1) + k] =
                    panel[threadIdx.x - lane + k / (M + 1)][k % (M + 1)];
            }
        } else {
            for (int j = 0; j < M + 1; ++j)
                dw[(b * capacity + p) * (M + 1) + j] = out[j];
        }
    } else {
        float proj = dr - (u * x + v * y + h * z) * inv * inv;
        u = (u + proj * x) * inv;
        v = (v + proj * y) * inv;
        h = (h + proj * z) * inv;
        float vec[] = {u, v, h}, rij[] = {x, y, z};
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            atomicAdd(force + 3 * i + k, vec[k]);
            atomicAdd(force + 3 * j + k, -vec[k]);
            if (virial) {
#pragma unroll
                for (int m = 0; m < 3; ++m)
                    if (!compact || m == k || (m + 1) % 3 == k)
                        atomicAdd(virial + 9 * j + 3 * m + k, -rij[m] * vec[k]);
            }
        }
    }
}

KERNEL force_ang(I ids, I starts, I pair, F geo, F g, F w, float *force, float *virial, int stride,
                 int cap, int compact) {
    forces<NA, KA, M, false>(ids, starts, pair, geo, g, w, force, virial, nullptr, nullptr, stride,
                             cap, compact);
}
KERNEL adjoint_ang(I ids, I starts, I pair, F geo, F g, F w, float *force, float *virial, float *dw,
                   float *dg, int stride, int cap, int compact) {
    forces<NA, KA, M, true>(ids, starts, pair, geo, g, w, force, virial, dw, dg, stride, cap,
                            compact);
}

// For fixed geometry reciprocal electrostatics is quadratic in the charges.
// Columns of H are C, B_x/y/z and the six independent W components.
// E=q^T C q, F_i=q_i (B q)_i, V=q^T W q. C/W symmetric, B skew.
// A warp processes one row. The backward pass differentiates *all* four
// outputs including the response D=2 C q used by the local force network.
__device__ float reduce(float v) {
    for (int s = 16; s; s /= 2)
        v += __shfl_down_sync(0xffffffff, v, s);
    return v;
}

// Every pair of 32-atom tiles is processed only once. The leading
// index enumerates XOR diagonals. Exchange the reciprocal contribution
// between lanes instead of reading the reflected half of the matrix.
KERNEL electro(I ids, I nat, I offsets, F H, F q, float *values, int stride, int virial) {
    constexpr int W = 4; // 128 threads, four warps per tile
    int b = blockIdx.y, f = ids[b], n = nat[f];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int by = int((sqrtf(8.f * blockIdx.x + 1) - 1) * 0.5f);
    int bx = blockIdx.x - by * (by + 1) / 2;
    int i = by * 32 + lane, j = bx * 32 + lane;
    if (by * 32 >= n)
        return;
    const float4 *C = reinterpret_cast<const float4 *>(H);
    const float4 *V = reinterpret_cast<const float4 *>(H + stride * 4);
    const float2 *U = reinterpret_cast<const float2 *>(H + stride * 8);
    float qi = i < n ? q[b * A + i] : 0, qj = j < n ? q[b * A + j] : 0;
    float row[10] = {}, col[10] = {};
    int base = offsets[f] + blockIdx.x * 1024 + threadIdx.x;
#pragma unroll 4
    for (int k = 0; k < 32 / W; ++k) {
        int r = base + k * W * 32, mask = k * W + warp;
        float4 c = C[r], a = virial ? V[r] : make_float4(0, 0, 0, 0);
        float2 u = virial ? U[r] : make_float2(0, 0);
        float charge = __shfl_xor_sync(0xffffffff, qj, mask);
        float m[] = {c.x, c.y, c.z, c.w, a.x, a.y, a.z, a.w, u.x, u.y};
#pragma unroll
        for (int p = 0; p < 10; ++p) {
            row[p] += charge * m[p];
            col[p] += __shfl_xor_sync(0xffffffff, qi * m[p], mask);
        }
    }

    __shared__ float panel[W][20][32];
#pragma unroll
    for (int p = 0; p < 10; ++p) {
        panel[warp][p][lane] = row[p];
        panel[warp][10 + p][lane] = col[p];
    }
    __syncthreads();
#pragma unroll
    for (int d0 = warp; d0 < 20; d0 += W) {
        int p = d0 % 10;
        int idx = d0 < 10 ? i : j;
        float v = 0;
#pragma unroll
        for (int w = 0; w < W; w++)
            v += panel[w][d0][lane];
        if (idx < n && (d0 < 10 || bx != by))
            atomicAdd(values + (b * A + idx) * 10 + p, d0 >= 11 && d0 <= 13 ? -v : v);
    }
}
KERNEL electro_back(I ids, I nat, I offsets, F H, F q, float *dq, int stride, F h, F dp, F df,
                    F dv) {
    int b = blockIdx.y, f = ids[b], n = nat[f];
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (i >= n)
        return;
    float v = 0;
#pragma unroll 4
    for (int j = lane; j < n; j += 32) {
        int ti = i / 32, tj = j / 32, lo = min(ti, tj), hi = max(ti, tj);
        int row = offsets[f] + (hi * (hi + 1) / 2 + lo) * 1024 + ((i ^ j) & 31) * 32 +
                  (ti < tj ? j : i) % 32;
        int a = b * A + j;
        float4 c = reinterpret_cast<const float4 *>(H)[row];
        if (ti < tj) {
            c.y = -c.y;
            c.z = -c.z;
            c.w = -c.w;
        }
        v += c.x * dp[a];
        v -= c.y * (q[a] * df[a * 3]);
        v -= c.z * (q[a] * df[a * 3 + 1]);
        v -= c.w * (q[a] * df[a * 3 + 2]);
    }
    v = reduce(v);
    if (!lane) {
        int a = b * A + i;
#pragma unroll
        for (int k = 0; k < 3; ++k)
            v += h[a * 10 + k + 1] * df[a * 3 + k];
        if (dv) {
#pragma unroll
            for (int k = 0; k < 6; ++k)
                v += 2.f * h[a * 10 + k + 4] * dv[b * 6 + k];
        }
        dq[a] = v;
    }
}
KERNEL electro_energy(I ids, I nat, I offsets, F H, F q, float *out, int stride) {
    int b = blockIdx.y, f = ids[b], n = nat[f];
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (i >= A) return;
    float v = 0;
    if (i < n) for (int j = lane; j < n; j += 32) {
        int ti = i / 32, tj = j / 32, lo = min(ti, tj), hi = max(ti, tj);
        int row = offsets[f] + (hi * (hi + 1) / 2 + lo) * 1024 + ((i ^ j) & 31) * 32 +
                  (ti < tj ? j : i) % 32;
        v += reinterpret_cast<const float4 *>(H)[row].x * q[b * A + j];
    }
    v = reduce(v);
    if (!lane) out[b * A + i] = v;
}
// One block per center loads 32 neighbors at a time. X contains the
// radial factors and Y the harmonics. In the adjoint, use the two
// terms from differentiating their product along the force residual.
template <bool BACK>
__device__ void center_sum(I ids, I starts, I rows, I order, F harmonics, F g, F dir, float *s,
                           int cap, int stride) {
    constexpr int COL = (NA * M + SUM_THREADS - 1) / SUM_THREADS;
    int b = blockIdx.y, f = ids[b], a = blockIdx.x;
    int first = rows[f * (A + 1) + a], last = rows[f * (A + 1) + a + 1], lane = threadIdx.x % 32,
        warp = threadIdx.x / 32;
    int base = starts[f];
    g += b * cap * 2 * NA;
    __shared__ float X[32][NA], DX[32][NA], Y[32][M + 1 - M % 2], DY[32][M + 1 - M % 2];
    float sum[COL] = {};
    for (int t = first; t < last; t += 32) {
        int count = min(32, last - t);
        int p = lane < count ? order[base + t + lane] : 0;
#pragma unroll
        for (int n = warp; n < NA; n += SUM_THREADS / 32) {
            X[lane][n] = g[n * cap + p];
            if (BACK)
                DX[lane][n] = g[(n + NA) * cap + p];
        }
#if M <= 32
        if (!warp && lane < count) {
            F xyz = harmonics + base + p;
            float inv = xyz[3 * stride], h[M];
            values(xyz[0] * inv, xyz[stride] * inv, xyz[2 * stride] * inv, h);
#pragma unroll
            for (int j = 0; j < M; j++) {
                if (BACK) {
                    F tangent = dir + (b * cap + p) * (M + 1);
                    Y[lane][j] = tangent[j + 1];
                    DY[lane][j] = h[j] * tangent[0];
                } else
                    Y[lane][j] = h[j];
            }
        }
#else
        if (!BACK) {
            for (int i = threadIdx.x; i < count * M; i += SUM_THREADS)
                Y[i / M][i % M] = harmonics[(base + t) * M + i];
        } else {
#pragma unroll
            for (int i = warp; i < 32; i += SUM_THREADS / 32) {
                if (i >= count)
                    break;
                int id = __shfl_sync(0xffffffff, p, i);
                F tangent = dir + (b * cap + id) * (M + 1);
#pragma unroll
                for (int j = lane; j < M; j += 32) {
                    Y[i][j] = tangent[j + 1];
                    DY[i][j] = harmonics[(base + t + i) * M + j] * tangent[0];
                }
            }
        }
#endif
        __syncthreads();
#pragma unroll 6
        for (int i = 0; i < count; ++i) {
#pragma unroll
            for (int k = 0; k < COL; ++k) {
                int j = threadIdx.x + k * SUM_THREADS, n = j % NA, l = j / NA;
                if (l < M) {
                    sum[k] += X[i][n] * Y[i][l];
                    if (BACK)
                        sum[k] += DX[i][n] * DY[i][l];
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < COL; ++k) {
        int j = threadIdx.x + k * SUM_THREADS;
        if (j < M * NA)
            s[(b * A + a) * M * NA + j] = sum[k];
    }
}
KERNEL sum_ang(I ids, I starts, I rows, I order, F harmonics, F g, F dir, float *s, int cap,
               int stride) {
    if (dir)
        center_sum<true>(ids, starts, rows, order, harmonics, g, dir, s, cap, stride);
    else
        center_sum<false>(ids, starts, rows, order, harmonics, g, dir, s, cap, stride);
}

// Pairs are sorted by (frame, type pair). Each block contracts one
// tile in shared memory, producing one partial gradient per coefficient.
KERNEL tiles_ang(I ids, I starts, I pair, F geo, I tiles, F ds, F dg, float *dc, int stride,
                 int capacity) {
    constexpr int block = TILE_THREADS, N = NA, K = KA, L = M;
    constexpr int parts = 128 / block;
    int b = blockIdx.y, f = ids[b], lane = threadIdx.x;
    int at = 2 * ((f * gridDim.x + blockIdx.x) / parts);
    int delta = (blockIdx.x % parts) * block;
    int first = tiles[at] + delta, count = min(block, tiles[at + 1] - delta);
    if (count <= 0)
        return;
    int p = first + lane, r = starts[f] + p;
    int type = pair[starts[f] + first + 2 * stride];
    __shared__ float X[2 * K][block + 1], Y[2 * N][block + 1];
    if (lane < count) {
        int i = b * A + pair[r];
        dg += b * capacity * 2 * N + p;
#pragma unroll
        for (int k = 0; k < 2 * K; ++k)
            X[k][lane] = geo[k * stride + r];
#if M <= 32
        float harmonics[M];
        float inv = geo[(2 * K + 3) * stride + r];
        values(geo[2 * K * stride + r] * inv, geo[(2 * K + 1) * stride + r] * inv,
               geo[(2 * K + 2) * stride + r] * inv, harmonics);
#endif
        VectorGather<N * L> x(ds + i * L * N);
        float v[N];
#pragma unroll
        for (int n = 0; n < N; ++n)
            v[n] = dg[n * capacity];
#pragma unroll
        for (int l = 0; l < L; ++l) {
#if M <= 32
            float y = harmonics[l];
#else
            float y = geo[(2 * K + 4 + l) * stride + r];
#endif
#pragma unroll
            for (int n = 0; n < N; ++n)
                v[n] += y * x[l * N + n];
        }
#pragma unroll
        for (int n = 0; n < N; ++n) {
            Y[n][lane] = v[n];
            Y[n + N][lane] = dg[(N + n) * capacity];
        }
    }
    __syncthreads();
    for (int nk = lane; nk < N * K; nk += block) {
        int n = nk / K, k = nk % K;
        float sum = 0;
#pragma unroll 8
        for (int t = 0; t < count; ++t)
            sum += X[k][t] * Y[n][t] + X[K + k][t] * Y[N + n][t];
        atomicAdd(dc + type * N * K + nk, sum);
    }
}

// A warp owns a single atom. Neurons (or descriptor components) are
// distributed across the lanes. Only qNEP has a second output head.
#define LANES ((NH + 31) / 32)
#define COLS ((DIM + 31) / 32)

template <bool BACK, bool FRAME = false>
__device__ void hidden(I ids, I map, F x, F w, F b, F heads, F scaler, float *h, float *e, float *q,
                       F dh, float *px, float *pd) {
    int a = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (a >= A)
        return;
    int i = blockIdx.y * A + a;
    int t = map[ids[blockIdx.y] * A + a];
    if (t < 0) {
        if (!BACK && lane == 0)
            e[i] = q[i] = 0;
        if (BACK)
            for (int d = lane; d < DIM; d += 32)
                px[i * DIM + d] = 0;
        return;
    }
    h += i * NH;
    b += t * NH;
    heads += NHEADS * t * NH;
    w += t * DIM * NH;
    if (!BACK) {
        float z[LANES] = {};
#pragma unroll 4
        for (int d = 0; d < DIM; ++d) {
            float v = x[i * DIM + d] * scaler[d];
#pragma unroll
            for (int n = 0; n < LANES; ++n) {
                int j = lane + n * 32;
                if (j < NH)
                    z[n] += v * w[d * NH + j];
            }
        }
        float E = 0, Q = 0;
#pragma unroll
        for (int n = 0; n < LANES; ++n) {
            int j = lane + n * 32;
            if (j < NH) {
                float y = tanhf(z[n] - b[j]);
                h[j] = y;
                E += heads[j] * y;
                if (NHEADS == 2)
                    Q += heads[j + NH] * y;
            }
        }
        E = reduce(E);
        Q = reduce(Q);
        if (!lane) {
            e[i] = E;
            q[i] = Q;
        }
    } else {
        __shared__ float tmp[4][NH];
        float *s = tmp[threadIdx.x / 32];
        for (int j = lane; j < NH; j += 32) {
            float y = h[j];
            float r = dh[i * NH + j] + e[FRAME ? blockIdx.y : i] * heads[j];
            if (NHEADS == 2)
                r += q[i] * heads[j + NH];
            r *= 1.f - y * y;
            s[j] = r;
            pd[i * NH + j] = r;
        }
        __syncwarp();
#pragma unroll
        for (int k = 0; k < COLS; ++k) {
            int d = lane + k * 32;
            if (d >= DIM)
                continue;
            float v = 0;
#pragma unroll 16
            for (int j = 0; j < NH; ++j)
                v += w[j * DIM + d] * s[j];
            px[i * DIM + d] = v * scaler[d];
        }
    }
}

KERNEL ann(I ids, I map, F x, F w, F b, F heads, F scaler, float *h, float *e, float *q) {
    hidden<false>(ids, map, x, w, b, heads, scaler, h, e, q, nullptr, nullptr, nullptr);
}
KERNEL ann_back(I ids, I map, F x, F w, F b, F heads, F scaler, float *h, float *e, float *q, F dh,
                float *dx, float *pd) {
    hidden<true>(ids, map, x, w, b, heads, scaler, h, e, q, dh, dx, pd);
}

// Packed NEP has one energy derivative per frame, shared by all its atoms.
KERNEL ann_back_frame(I ids, I map, F x, F w, F b, F heads, F scaler, float *h, float *e, float *q,
                      F dh, float *dx, float *pd) {
    hidden<true, true>(ids, map, x, w, b, heads, scaler, h, e, q, dh, dx, pd);
}

// fp = scaler * W ((1-h^2) * (w_E + potential_gradient * w_Q)).
// Its adjoint must differentiate the potential gradient too.
template <bool BACK>
__device__ void response(I ids, I map, F h, F pot, F w, F heads, F scaler, float *fp, float *dh,
                         float *dp, float *dheads, float *pd) {
    int a = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (a >= A)
        return;
    int i = blockIdx.y * A + a;
    int t = map[ids[blockIdx.y] * A + a];
    if (t < 0) {
        if (BACK) {
            if (!lane)
                dp[i] = 0;
        } else
            for (int d = lane; d < DIM; d += 32)
                fp[i * DIM + d] = 0;
        return;
    }
    h += i * NH;
    heads += t * NHEADS * NH;
    w += t * DIM * NH;
    float p = NHEADS == 2 ? pot[i] : 0.f;
    if (!BACK) {
        __shared__ float tmp[4][NH];
        float *s = tmp[threadIdx.x / 32];
        for (int j = lane; j < NH; j += 32)
            s[j] = (1.f - h[j] * h[j]) * (heads[j] + (NHEADS == 2 ? p * heads[NH + j] : 0.f));
        __syncwarp();
#pragma unroll
        for (int k = 0; k < COLS; ++k) {
            int d = lane + k * 32;
            if (d >= DIM)
                continue;
            float v = 0;
#pragma unroll 16
            for (int j = 0; j < NH; ++j)
                v += s[j] * w[j * DIM + d];
            fp[i * DIM + d] = v * scaler[d];
        }
    } else {
        float z[LANES] = {};
#pragma unroll 4
        for (int d = 0; d < DIM; ++d) {
            float v = fp[i * DIM + d] * scaler[d];
#pragma unroll
            for (int n = 0; n < LANES; ++n) {
                int j = lane + 32 * n;
                if (j < NH)
                    z[n] += v * w[d * NH + j];
            }
        }

        float grad = 0;
#pragma unroll
        for (int n = 0; n < LANES; ++n) {
            int j = lane + 32 * n;
            if (j >= NH)
                continue;
            float y = h[j], v = heads[j] + (NHEADS == 2 ? p * heads[NH + j] : 0.f),
                  dy = 1.f - y * y;
            float g = z[n] * dy;
            if (NHEADS == 2)
                grad += g * heads[NH + j];
            dh[i * NH + j] = -2.f * y * z[n] * v;
            pd[i * NH + j] = v * dy;
            dheads[i * NH + j] = g;
        }
        grad = reduce(grad);
        if (!lane)
            dp[i] = grad;
    }
}
KERNEL response_fwd(I ids, I map, F h, F pot, F w, F heads, F scaler, float *fp) {
    response<false>(ids, map, h, pot, w, heads, scaler, fp, nullptr, nullptr, nullptr, nullptr);
}
KERNEL response_back(I ids, I map, F h, F pot, F w, F heads, F scaler, float *fp, float *dh,
                     float *dp, float *dheads, float *pd) {
    response<true>(ids, map, h, pot, w, heads, scaler, fp, dh, dp, dheads, pd);
}
// Group the radial basis by (centre, neighbour species). With B_i,t,k
// the sum of f_k over these neighbours, r_i = sum_t C_type(i),t B_i,t.
// The adjoint of the force has the same contraction, with a directional
// derivative of the basis in place of B. The two dC terms are outer products.
#define RK (NT * KR)
KERNEL radial(I ids, I loc, F c, F basis, float *r, int batch_order, int pitch) {
    int a = (blockIdx.x * blockDim.x + threadIdx.x) / 16, lane = threadIdx.x % 16;
    if (a >= A || lane >= NR)
        return;
    int b = blockIdx.y, f = ids[b], t = loc[f * A + a];
    float v = 0;
    if (t >= 0) {
        F x = basis + ((batch_order ? b : f) * A + a) * RK;
        F w = c + (t * NR + lane) * RK;
#pragma unroll 16
        for (int k = 0; k < RK; ++k)
            v += w[k] * x[k];
    }
    r[(b * A + a) * pitch + lane] = v;
}

KERNEL radial_weights(I ids, I loc, F c, F w, float *wc, int pitch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= A * RK)
        return;
    int a = i / RK, k = i % RK, b = blockIdx.y, t = loc[ids[b] * A + a];
    if (t < 0)
        return;
    float v = 0;
#pragma unroll
    for (int n = 0; n < NR; ++n)
        v += c[(t * NR + n) * RK + k] * w[(b * A + a) * pitch + n];
    wc[b * A * RK + i] = v;
}

// pair stores local i, local j, and neighbour type. The geometry columns
// are x,y,z and f'_k / distance. No learned value is in the geometry cache.
// Aggregate the radial virial in the block. The training loss needs
// only its sum per structure and the radial term is symmetric.
KERNEL radial_pairs(I ids, I starts, I pair, F geo, int stride, F wc, float *force, float *virial,
                    float *direction, int cap, int per_edge) {
    int b = blockIdx.y, f = ids[b], l = blockIdx.x * blockDim.x + threadIdx.x;
    int p = starts[f] + l;
    float x = 0, y = 0, z = 0, dr = 0;
    if (p < starts[f + 1]) {
        int i = b * A + pair[p], j = b * A + pair[p + stride],
            off = i * RK + pair[p + 2 * stride] * KR;
        geo += p;
        x = geo[0];
        y = geo[stride];
        z = geo[stride * 2];
        if (direction) {
            float u = force[3 * i] - force[3 * j], v = force[3 * i + 1] - force[3 * j + 1],
                  h = force[3 * i + 2] - force[3 * j + 2];
            if (virial) {
                F m = virial + 9 * b;
                u -= x * m[0] + y * m[3] + z * m[6];
                v -= x * m[1] + y * m[4] + z * m[7];
                h -= x * m[2] + y * m[5] + z * m[8];
            }
            direction[b * cap + l] = u * x + v * y + h * z;
        } else {
#pragma unroll
            for (int k = 0; k < KR; ++k)
                dr += wc[off + k] * geo[(3 + k) * stride];
            if (per_edge) {
                reinterpret_cast<float4 *>(force)[b * cap + l] =
                    make_float4(x * dr, y * dr, z * dr, 0.f);
            } else {
                float r[] = {x, y, z};
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    float v = dr * r[k];
                    atomicAdd(force + 3 * i + k, v);
                    atomicAdd(force + 3 * j + k, -v);
                }
            }
        }
    }
    if (!direction && virial) {
        float r[] = {x, y, z};
        __shared__ float panel[9][4];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
#pragma unroll
            for (int m = 0; m <= k; ++m) {
                float val = reduce(-r[m] * (dr * r[k]));
                if (threadIdx.x % 32 == 0)
                    panel[3 * m + k][threadIdx.x / 32] = val;
            }
        }
        __syncthreads();
        int t = threadIdx.x;
        if (t < 9) {
            int m = t / 3, k = t % 3;
            float *s = panel[3 * min(m, k) + max(m, k)];
            atomicAdd(virial + 9 * b + t, (s[0] + s[1]) + (s[2] + s[3]));
        }
    }
}

KERNEL radial_direction(I ids, I starts, I rows, F deriv, F direction, float *db, int cap) {
    int g = (blockIdx.x * blockDim.x + threadIdx.x) / 16, k = threadIdx.x % 16;
    if (g >= A * NT || k >= KR)
        return;
    int b = blockIdx.y, f = ids[b], row = f * (A * NT + 1) + g;
    int lo = rows[row], hi = rows[row + 1];
    float sum = 0;
#pragma unroll 10
    for (int p = lo; p < hi; ++p)
        sum += deriv[(starts[f] + p) * KR + k] * direction[b * cap + p];
    db[b * A * RK + g * KR + k] = sum;
}

// One block per input/output species pair and structure. Cache small
// panels in shared memory to reuse each factor across the outer product.
KERNEL radial_dc(I ids, I members, I offsets, F x, F y, float *dc, int batch_order, int pitch) {
    int b = blockIdx.y, f = ids[b], t = blockIdx.x / NT, u = blockIdx.x % NT, lane = threadIdx.x;
    int first = offsets[f * (NT + 1) + t], last = offsets[f * (NT + 1) + t + 1];
    if (first == last)
        return;
    __shared__ float X[64][KR + 1], Y[64][NR + 1];
    float sum[(NR * KR + 127) / 128] = {};
    for (int start = first; start < last; start += 64) {
        int count = min(64, last - start);
        for (int r = lane; r < count * 16; r += 128) {
            int m = r / 16, k = r % 16, a = members[f * A + start + m];
            if (k < KR)
                X[m][k] = x[((batch_order ? b : f) * A + a) * RK + u * KR + k];
            if (k < NR)
                Y[m][k] = y[(b * A + a) * pitch + k];
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < (NR * KR + 127) / 128; ++p) {
            int r = p * 128 + lane;
            if (r >= NR * KR)
                continue;
#pragma unroll 8
            for (int j = 0; j < count; ++j)
                sum[p] += X[j][r % KR] * Y[j][r / KR];
        }
        __syncthreads();
    }
#pragma unroll
    for (int p = 0; p < (NR * KR + 127) / 128; ++p) {
        int r = p * 128 + lane;
        if (r < NR * KR)
            atomicAdd(dc + (t * NR + r / KR) * RK + u * KR + r % KR, sum[p]);
    }
}
// Per-species matrix products X^T Y. Each block contracts one 32-by-32
// parameter tile across the atoms of one species in one frame. Shared
// memory panels also avoid padding tiny species up to the largest species.
KERNEL net_outer(I ids, I members, I offsets, F x, F y, F scale, float *dw) {
    constexpr int nc = (NH + 31) / 32, nr = (DIM + 31) / 32;
    int b = blockIdx.y, f = ids[b], t = blockIdx.x / (nr * nc);
    int h0 = blockIdx.x % nc * 32, d0 = (blockIdx.x / nc) % nr * 32;
    int start = offsets[f * (NT + 1) + t], last = offsets[f * (NT + 1) + t + 1];
    if (start == last)
        return;
    __shared__ float X[16][32], Y[16][32];
    int lane = threadIdx.x, row = lane / 16, col = lane % 16;
    float sum[4][2] = {};
    for (int first = start; first < last; first += 16) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int m = p * 4 + lane / 32, k = lane % 32, a = first + m;
            int i = a < last ? b * A + members[f * A + a] : 0;
            X[m][k] = a < last && d0 + k < DIM ? x[i * DIM + d0 + k] * scale[d0 + k] : 0;
            Y[m][k] = a < last && h0 + k < NH ? y[i * NH + h0 + k] : 0;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 16; ++j) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    sum[r][c] += X[j][row + 8 * r] * Y[j][col + 16 * c];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int d = d0 + row + r * 8;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            int h = h0 + col + c * 16;
            if (d < DIM && h < NH)
                atomicAdd(dw + (t * DIM + d) * NH + h, sum[r][c]);
        }
    }
}

KERNEL net_reduce(I ids, I members, I offsets, F h, F pd, F de, F dq, float *db, float *dw) {
    int b = blockIdx.y, f = ids[b], t = blockIdx.x / ((NH + 31) / 32),
        k = blockIdx.x % ((NH + 31) / 32) * 32 + threadIdx.x % 32;
    int start = offsets[f * (NT + 1) + t], last = offsets[f * (NT + 1) + t + 1];
    if (start == last || k >= NH)
        return;
    float b0 = 0, e = 0, q = 0;
    for (int m = start + threadIdx.x / 32; m < last; m += 4) {
        int i = b * A + members[f * A + m];
        float v = h[i * NH + k];
        if (db)
            b0 -= pd[i * NH + k];
        e += (de ? de[i] : 1.f) * v;
        if (NHEADS == 2)
            q += dq[i] * v;
    }
    if (db)
        atomicAdd(db + t * NH + k, b0);
    atomicAdd(dw + NHEADS * t * NH + k, e);
    if (NHEADS == 2)
        atomicAdd(dw + (2 * t + 1) * NH + k, q);
}
// Per-structure sufficient statistics for both the batch objective and
// the epoch report. V uses the same six components as the streaming path.
__device__ float block_sum(float x, float *scratch) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x = reduce(x);
    if (!lane)
        scratch[warp] = x;
    __syncthreads();
    return reduce(lane < 4 ? scratch[lane] : 0.f);
}
KERNEL errors(I ids, I nat, I types, F active, F tw, F fw, F energy, F forces, F virial, F charge,
              F e, F f, F v, F q, F raw, float *stats, int training) {
    int b = blockIdx.y, r = ids[b], n = nat[r], lane = threadIdx.x;
    float sf = 0, mag = 0;
    for (int i = lane; i < n; i += 128) {
        float w = tw ? tw[types[r * A + i]] : 1.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            float err = (f[(b * A + i) * 3 + k] - forces[(r * A + i) * 3 + k]) * w;
            sf += err * err;
        }
        mag += fabsf(raw[b * A + i]);
    }
    __shared__ float panel[8];
    sf = block_sum(sf, panel);
    mag = block_sum(mag, panel + 4);
    if (!lane) {
        float a = active[b], w = a * fw[r], de = e[b] / n - energy[r] / n,
              dq = (q[b] - charge[r]) / n;
        float sv = 0;
        if (v) {
            const int vi[] = {0, 4, 8, 1, 5, 6};
#pragma unroll
            for (int j = 0; j < 6; ++j) {
                float dv = (v[b * 9 + vi[j]] - virial[r * 9 + vi[j]]) / n;
                sv += dv * dv;
            }
        }
        float values[] = {w * de * de,
                          w * sf / 3.f,
                          w * sv / 6.f,
                          a * dq * dq,
                          a,
                          n * a,
                          a,
                          a,
                          a * mag,
                          w * de,
                          w};
#pragma unroll
        for (int k = 0; k < 11; ++k)
            stats[b * 11 + k] = values[k];
    }
}
KERNEL errors_grad(I ids, I nat, I types, F active, F tw, F fw, F energy, F forces, F virial,
                   F charge, F e, F f, F v, F q, F grad, float *de, float *df, float *dv, float *dq,
                   int training) {
    int b = blockIdx.y, r = ids[b], n = nat[r], lane = threadIdx.x;
    float a = active[b], w = a * fw[r];
    for (int i = lane; i < A; i += 128) {
        float t = tw && i < n ? tw[types[r * A + i]] : 1.f;
        float factor = (2.f / 3.f) * w * grad[1] * t * t;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            int p = (b * A + i) * 3 + k;
            df[p] = factor * (f[p] - forces[(r * A + i) * 3 + k]);
        }
    }
    if (!lane) {
        de[b] = 2.f * w * grad[0] * (e[b] / n - energy[r] / n) / n;
        dq[b] = 2.f * a * grad[3] * (q[b] - charge[r]) / n / n;
    }
    if (v && lane < 9) {
        float factor = w * grad[2] / 3.f;
        dv[b * 9 + lane] = (lane == 2 || lane == 3 || lane == 7)
                               ? 0.f
                               : factor * (v[b * 9 + lane] - virial[r * 9 + lane]) / n / n;
    }
}

KERNEL edge_sum(I ids, I rs, I rr, I rm, F rf, int rc, I as, I ar, I am, F af, int ac, float *out) {
    int b = blockIdx.y, f = ids[b], a = (blockIdx.x * blockDim.x + threadIdx.x) / 32,
        lane = threadIdx.x % 32;
    if (a >= A)
        return;
    int row = f * (A + 1) + a;
    float x = 0, y = 0, z = 0;
    for (int k = rr[row] + lane; k < rr[row + 1]; k += 32) {
        int p = rm[2 * rs[f] + k];
        float4 v = reinterpret_cast<const float4 *>(rf)[b * rc + (p < 0 ? ~p : p)];
        x += p < 0 ? -v.x : v.x;
        y += p < 0 ? -v.y : v.y;
        z += p < 0 ? -v.z : v.z;
    }
    for (int k = ar[row] + lane; k < ar[row + 1]; k += 32) {
        int p = am[2 * as[f] + k];
        float4 v = reinterpret_cast<const float4 *>(af)[b * ac + (p < 0 ? ~p : p)];
        x += p < 0 ? -v.x : v.x;
        y += p < 0 ? -v.y : v.y;
        z += p < 0 ? -v.z : v.z;
    }
    x = reduce(x);
    y = reduce(y);
    z = reduce(z);
    if (!lane) {
        out[(b * A + a) * 3] = x;
        out[(b * A + a) * 3 + 1] = y;
        out[(b * A + a) * 3 + 2] = z;
    }
}
