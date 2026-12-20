// Per-structure reductions in the packed training path. Each reduction
// uses a separate shared slot, so a faster warp never clobbers a reader.
__device__ float total(float x, float *s) {
    float a = block_sum(x, s);
    return __shfl_sync(0xffffffff, a, 0);
}

// Store the local energy and raw charge before projecting to sum(q) = Q.
// Projected charge is used by electrostatics; raw charge enters the loss.
KERNEL charge_shift(I ids, I nat, I types, F e, F raw, F ref, F zbl, F bias, F target, float *q,
                    float *frame) {
    int b = blockIdx.y, f = ids[b], n = nat[f], lane = threadIdx.x;
    float sum = 0, mag = 0, local = 0;
    for (int i = lane; i < n; i += 128) {
        int j = f * A + i, a = b * A + i;
        float v = raw[a];
        sum += v;
        mag += fabsf(v);
        local += (e[a] - *bias) + zbl[j] + ref[types[j]];
    }
    __shared__ float panel[12];
    sum = total(sum, panel);
    mag = block_sum(mag, panel + 4);
    local = block_sum(local, panel + 8);
    if (!lane) {
        frame[3 * b] = local;
        frame[3 * b + 1] = sum;
        frame[3 * b + 2] = mag;
    }
    float shift = (target[f] - sum) / n;
    for (int i = lane; i < A; i += 128)
        q[b * A + i] = i < n ? raw[b * A + i] + shift : 0;
}

// With P=I-11^T/n, the response of the local network to a charge
// perturbation is 2 P C q. Use the same projection during validation.
KERNEL charge_response(I ids, I nat, F h, F q, F coeff, float *d, float *frame) {
    int b = blockIdx.y, n = nat[ids[b]], lane = threadIdx.x;
    float pot = 0, ee = 0;
    for (int i = lane; i < n; i += 128) {
        int a = b * A + i;
        float v = h[a * 10] - coeff[4] * q[a];
        d[a] = v * 2;
        pot += v * 2;
        ee += q[a] * v;
    }
    __shared__ float panel[8];
    float mean = total(pot, panel) / n;
    ee = block_sum(ee, panel + 4);
    if (!lane)
        frame[3 * b] += ee;
    for (int i = lane; i < n; i += 128)
        d[b * A + i] -= mean;
}

// Differentiate the four losses while reading the predictions for reporting.
// force is overwritten by its adjoint. Slots 0,4,8,1,5,6 correspond to
// xx,yy,zz,xy,yz,zx. Preserve the trainer's distinct validation weights.
KERNEL frame_loss(I ids, I nat, I types, F active, F tw, F fw, F energy, F forces, F virial,
                  F charge, F e, F ref, F zbl, F bias, F frame, F q, F h, float *force, F vr, F va,
                  F zforce, F zvirial, F coeff, float *rows, float *de, float *dq, float *dv,
                  float *dv6, float *bias_grad) {
    constexpr int width = LOSS_THREADS, warps = width / 32;
    int b = blockIdx.y, f = ids[b], n = nat[f], lane = threadIdx.x;
    float a = active[b], w = a * fw[f], ne = 0, nf = 0;
    if (de) {
        for (int j = 0; j < gridDim.y; ++j) {
            ne += active[j];
            nf += active[j] * nat[ids[j]];
        }
    }
    const int vi[] = {0, 4, 8, 1, 5, 6};
    float local = 0, sf = 0, v[6] = {};
    for (int i = lane; i < n; i += width) {
        int r = b * A + i;
        if (NHEADS == 1) {
            int j = f * A + i;
            local += (e[r] - *bias) + zbl[j] + ref[types[j]];
        }
        float t = tw ? tw[types[f * A + i]] : 1;
        float factor = de ? (2.f / 3.f) * w * (coeff[1] / nf) * t * t : 0;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            float pred = force[3 * r + k] + (NHEADS == 2 ? q[r] * h[10 * r + 1 + k] : 0.f);
            if (zforce)
                pred += zforce[(f * A + i) * 3 + k];
            float delta = pred - forces[(f * A + i) * 3 + k];
            sf += (delta * t) * (delta * t);
            if (de)
                force[3 * r + k] = factor * delta;
        }
        if (va) {
#pragma unroll
            for (int j = 0; j < 6; ++j)
                v[j] += va[9 * r + vi[j]] + (NHEADS == 2 ? q[r] * h[10 * r + 4 + j] : 0.f);
        }
    }
    // Reduce energy, force and virial with one block barrier.
    __shared__ float panel[8][warps];
    int l = lane % 32, warp_id = lane / 32;
    if (NHEADS == 1) {
        local = reduce(local);
        if (!l)
            panel[7][warp_id] = local;
    }
    sf = reduce(sf);
    if (!l)
        panel[0][warp_id] = sf;
    if (va) {
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            float sum = reduce(v[j]);
            if (!l)
                panel[j + 1][warp_id] = sum;
        }
    }
    __syncthreads();
    if (lane >= 32)
        return;
    float sv = 0;
    if (va && lane < 6) {
        int k = vi[lane];
        float *p = panel[1 + lane];
        float val = 0;
#pragma unroll
        for (int j = 0; j < warps; j++)
            val += p[j];
        if (zvirial)
            val += zvirial[f * 9 + k];
        float diff = (vr[b * 9 + k] + val - virial[f * 9 + k]) / n;
        sv = diff * diff;
        if (dv)
            dv6[6 * b + lane] = dv[b * 9 + k] = w * (coeff[2] / ne) / 18.f * diff / n;
    }
    if (dv && (lane == 2 || lane == 3 || lane == 7))
        dv[b * 9 + lane] = 0;
    sv = reduce(sv);
    if (NHEADS == 1)
        local = reduce(lane < warps ? panel[7][lane] : 0.f);
    if (!lane) {
        float pred = NHEADS == 1 ? local : frame[3 * b];
        float err = pred / n - energy[f] / n;
        float delta = NHEADS == 1 ? 0.f : (frame[3 * b + 1] - charge[f]) / n;
        if (de) {
            float ded = 2.f * w * (coeff[0] / ne) * err / n;
            de[b] = ded;
            dq[b] = 2.f * a * (coeff[3] / ne) * delta / n;
            atomicAdd(bias_grad, -n * ded);
        }
        sf = 0;
#pragma unroll
        for (int j = 0; j < warps; j++)
            sf += panel[0][j];
        float values[] = {w * err * err,
                          (de ? w : a) * sf / 3.f,
                          w * sv / (de ? 36.f : 6.f),
                          a * delta * delta,
                          a,
                          n * a,
                          a,
                          a,
                          NHEADS == 1 ? 0.f : a * frame[3 * b + 2],
                          w * err,
                          w};
#pragma unroll
        for (int k = 0; k < 11; k++)
            rows[b * 11 + k] = values[k];
    }
}

// Backpropagate through the two mean subtractions. Before the electrostatic
// adjoint, dp holds dL/dd. Afterwards dq includes C dp and all explicit
// derivatives from forces and virials. Include the diagonal self correction
// and the explicit derivative of q^T C q before projecting back to raw q.
KERNEL potential_grad(I ids, I nat, F de, F q, float *dp, float *ge) {
    int b = blockIdx.y, n = nat[ids[b]], lane = threadIdx.x;
    float sum = 0;
    for (int i = lane; i < n; i += 128)
        sum += dp[b * A + i];
    __shared__ float panel[4];
    float mean = total(sum, panel) / n;
    for (int i = lane; i < n; i += 128) {
        int r = b * A + i;
        dp[r] = 2 * (dp[r] - mean) + de[b] * q[r];
        ge[r] = de[b];
    }
}
KERNEL raw_grad(I ids, I nat, F de, F delta, F dp, F q, F h, F coeff, float *dq) {
    int b = blockIdx.y, n = nat[ids[b]], lane = threadIdx.x;
    float sum = 0;
    for (int i = lane; i < n; i += 128) {
        int r = b * A + i;
        float val = dq[r] - coeff[4] * dp[r] + de[b] * (h[10 * r] - coeff[4] * q[r]);
        dq[r] = val;
        sum += val;
    }
    __shared__ float panel[4];
    float mean = total(sum, panel) / n;
    for (int i = lane; i < n; i += 128)
        dq[b * A + i] += delta[b] - mean;
}

// The training contribution to each weight is a sum of two outer
// products. Contract the two terms together in tiles of up to 16 atoms,
// independent of the population of the most common species in a frame.
// Each block computes either 16 x 32 fitting weights or 8 x 32 radial ones.
#define NX ((NH + 31) / 32)
#define NY ((DIM + 15) / 16)
#define RX ((RK + 31) / 32)
#define RY ((NR + 7) / 8)
#define NGRP ((A / 16) + NT)
KERNEL weight_grads(I ids, I members, I tiles, F x, F dz, F dfp, F dy, F scale, F basis, F db, F dx,
                    F fp, float *gw, float *gc, F h, F ge, F gq, F adj, F d, float *gb, float *gh) {
    int b = blockIdx.y, f = ids[b], lane = threadIdx.x;
    int slot = blockIdx.x / (NX * NY + RX * RY);
    int tile = blockIdx.x % (NX * NY + RX * RY);
    int off = 3 * (f * NGRP + slot);
    int start = tiles[off], cnt = tiles[off + 1], t = tiles[off + 2];
    if (!cnt)
        return;
    __shared__ float X[2][16][16], Y[2][16][32];
    int row = lane / 32, col = lane % 32;
    if (tile < NX * NY) {
        int d0 = 16 * (tile / NX), h0 = 32 * (tile % NX);
        float bias = 0, e = 0, q = 0;
        int k = h0 + col;
#pragma unroll
        for (int p = 0; p < 4; p++) {
            int m = row + 4 * p;
            bool valid = m < cnt;
            int a = valid ? b * A + members[f * A + start + m] : 0;
            if (col < 16) {
                int d = d0 + col;
                bool ok = valid && d < DIM;
                X[0][m][col] = ok ? x[a * DIM + d] * scale[d] : 0;
                X[1][m][col] = ok ? dfp[a * DIM + d] * scale[d] : 0;
            }
            int j = a * NH + h0 + col;
            bool ok = valid && h0 + col < NH;
            Y[0][m][col] = ok ? dz[j] : 0;
            Y[1][m][col] = ok ? dy[j] : 0;
            // Each neuron appears exactly once in the first descriptor tile.
            if (!d0 && ok) {
                float v = h[j], r = adj[j];
                bias -= dz[j];
                e += ge[NHEADS == 1 ? b : a] * v + r;
                if (NHEADS == 2)
                    q += gq[a] * v + d[a] * r;
            }
        }
        if (!d0 && k < NH) {
            atomicAdd(gb + t * NH + k, bias);
            atomicAdd(gh + NHEADS * t * NH + k, e);
            if (NHEADS == 2)
                atomicAdd(gh + (2 * t + 1) * NH + k, q);
        }
        __syncthreads();
        float s[4] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int k = row + 4 * r;
                s[r] += X[0][j][k] * Y[0][j][col];
                s[r] += X[1][j][k] * Y[1][j][col];
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int d = d0 + row + 4 * r, h = h0 + col;
            if (d < DIM && h < NH)
                atomicAdd(gw + (t * DIM + d) * NH + h, s[r]);
        }
    } else {
        tile -= NX * NY;
        int n0 = 8 * (tile / RX), k0 = 32 * (tile % RX);
#pragma unroll
        for (int p = 0; p < 4; p++) {
            int m = row + 4 * p;
            bool valid = m < cnt;
            int a = valid ? members[f * A + start + m] : 0;
            if (col < 8) {
                int n = n0 + col;
                bool ok = valid && n < NR;
                int id = (b * A + a) * DIM + n;
                X[0][m][col] = ok ? dx[id] : 0;
                X[1][m][col] = ok ? fp[id] : 0;
            }
            int k = k0 + col;
            bool ok = valid && k < RK;
            Y[0][m][col] = ok ? basis[(f * A + a) * RK + k] : 0;
            Y[1][m][col] = ok ? db[(b * A + a) * RK + k] : 0;
        }
        __syncthreads();
        float s[2] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int k = row + 4 * r;
                s[r] += X[0][j][k] * Y[0][j][col];
                s[r] += X[1][j][k] * Y[1][j][col];
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int n = n0 + row + 4 * r, k = k0 + col;
            if (n < NR && k < RK)
                atomicAdd(gc + ((t * NT + k / KR) * NR + n) * KR + k % KR, s[r]);
        }
    }
}

// Pass fitting parameter pointers by value. CUDA graphs capture the
// addresses, while each replay reads the current (possibly restarted)
// weights. Keep the two layouts used by the forward and transpose paths.
struct NetworkWeights {
    F w[NT], b[NT], heads[NT];
};
KERNEL pack_weights(NetworkWeights nets, F c, float *w, float *wt, float *b, float *heads,
                    float *cr, float *grad, int ng, float *scratch, int ns, int *plan, int *ids,
                    int batch) {
    int t = blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
    // A single warp advances the device cursor. All descriptor kernels
    // are launched after pack_weights and see the newly selected IDs.
    if (plan && !t && i < 32) {
        int begin = __shfl_sync(0xffffffff, !i ? plan[0] : 0, 0);
        if (begin) {
            for (int j = i; j < batch; j += 32)
                ids[j] = plan[begin + j];
            if (!i)
                plan[0] = begin + batch < plan[1] ? begin + batch : 0;
        }
    }
    int offset = t * (gridDim.x * 128) + i, stride = gridDim.x * 128 * NT;
    for (int j = offset; j < ng; j += stride)
        grad[j] = 0.f;
    for (int j = offset; j < ns; j += stride)
        scratch[j] = 0.f;
    if (i < DIM * NH) {
        float v = nets.w[t][i];
        w[t * DIM * NH + i] = v;
        wt[t * DIM * NH + (i % NH) * DIM + i / NH] = v;
    }
    if (i < NH)
        b[t * NH + i] = nets.b[t][i];
    if (i < NHEADS * NH)
        heads[t * NHEADS * NH + i] = nets.heads[t][i];
    if (i < NR * RK) {
        int n = i / RK, k = i % RK;
        cr[t * NR * RK + i] = c[((t * NT + k / KR) * NR + n) * KR + k % KR];
    }
}

// Reduce the entire gradient including b1 (which is updated separately).
// The partial norm has one entry per 512 weights; recomputing its final
// reduction per block avoids a separate scale and overflow kernel.
KERNEL norm_parts(F grad, F carry, float *parts, int count) {
    int i = blockIdx.x * 512 + threadIdx.x;
    float sum = i == 0 ? (*carry) * (*carry) : 0;
#pragma unroll
    for (int k = 0; k < 4; k++, i += 128)
        if (i < count)
            sum += grad[i] * grad[i];
    __shared__ float panel[4];
    sum = block_sum(sum, panel);
    if (!threadIdx.x)
        parts[blockIdx.x] = sum;
}
KERNEL clip_step(float *grad, float *carry, F parts, int count, float limit, float *skip,
                 float *bad, F rows, int batch, float *stats) {
    int lane = threadIdx.x;
    float sum = 0;
    for (int j = lane; j < (count + 511) / 512; j += 128)
        sum += parts[j];
    __shared__ float panel[4];
    float norm = sqrtf(total(sum, panel));
    float scale = limit > 0 ? limit / (norm + 1e-6f) : 1.f;
    if (scale > 1)
        scale = 1;
    int i = blockIdx.x * 128 + lane;
    if (i < count)
        grad[i] *= scale;
    if (!i) {
        *carry *= scale;
        *skip = isfinite(norm) ? 0.f : 1.f;
        *bad += *skip;
    }
    if (i < 11) {
        float v = 0;
        for (int j = 0; j < batch; ++j)
            v += rows[11 * j + i];
        stats[i] += v;
    }
}
#if NT <= 32
// Match the optimizer's state layout and per-tensor update counters.
constexpr int params = 3 * NT + 2;
struct Adam {
    float *weights[params], *m[params], *v[params], *steps[params];
};
__device__ __forceinline__ void locate(int index, int &slot, int &k) {
    constexpr int w = NT * DIM * NH, b = w + NT * NH, h = b + NT * NHEADS * NH,
                  r = h + NT * NT * NR * KR;
    if (index < w) {
        slot = index / (DIM * NH);
        k = index % (DIM * NH);
    } else if (index < b) {
        slot = NT + (index - w) / NH;
        k = (index - w) % NH;
    } else if (index < h) {
        slot = 2 * NT + (index - b) / (NHEADS * NH);
        k = (index - b) % (NHEADS * NH);
    } else if (index < r) {
        slot = 3 * NT;
        k = index - h;
    } else {
        slot = 3 * NT + 1;
        k = index - r;
    }
}
KERNEL adam_parts(F grad, F carry, float *parts, int count, Adam state) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i < params)
        parts[gridDim.x + i] = *state.steps[i] + 1.f;
    float sum = i == 0 ? (*carry) * (*carry) : 0;
    int row = blockIdx.x * 512 + threadIdx.x;
#pragma unroll
    for (int k = 0; k < 4; k++, row += 128)
        if (row < count)
            sum += grad[row] * grad[row];
    __shared__ float panel[4];
    sum = block_sum(sum, panel);
    if (!threadIdx.x)
        parts[blockIdx.x] = sum;
}
KERNEL adam_step(float *grad, float *carry, F parts, int count, float limit, float *bad, F rows,
                 int batch, float *stats, Adam state, F lr, float wd, float beta1, float beta2,
                 float eps) {
    int lane = threadIdx.x, nParts = (count + 511) / 512;
    float sum = 0;
    if (nParts <= 32) {
        int l = threadIdx.x % 32;
        sum = l < nParts ? parts[l] : 0.f;
        sum = __shfl_sync(0xffffffff, reduce(sum), 0);
    } else {
        for (int j = lane; j < nParts; j += 128)
            sum += parts[j];
        __shared__ float panel[4];
        sum = total(sum, panel);
    }
    float norm = sqrtf(sum);
    bool ok = isfinite(norm);
    float scale = limit > 0 ? limit / (norm + 1e-6f) : 1.f;
    if (scale > 1)
        scale = 1;
    int i = blockIdx.x * 128 + lane;
    if (!i) {
        *carry *= scale;
        if (!ok)
            *bad += 1;
    }
    if (i < 11) {
        float v = 0;
        for (int j = 0; j < batch; ++j)
            v += rows[11 * j + i];
        stats[i] += v;
    }
    if (i < params && ok)
        *state.steps[i] = parts[nParts + i];
    if (i >= count)
        return;
    int p, k;
    locate(i, p, k);
    float x = state.weights[p][k];
    float m0 = state.m[p][k], v0 = state.v[p][k];
    float g = grad[i] * scale;
    grad[i] = g;
    if (!ok)
        return;
    float step = parts[nParts + p];
    float corr = 1.f - powf(beta1, step), den = sqrtf(1.f - powf(beta2, step));
    float l = *lr;
    float m = fmaf(beta1, m0, fmaf(-beta1, g, g));
    float v = fmaf(beta2, v0, fmaf(-beta2, g * g, g * g));

    x -= l * wd * x;
    state.m[p][k] = m;
    state.v[p][k] = v;
    state.weights[p][k] = x - (l / corr) * m / (sqrtf(v) / den + eps);
}
#endif
#if NHEADS == 1 && NH <= 32 && DIM <= 96
// A single warp handles both matrix-vector products for the atom.
// For NEP the response does not depend on other atoms.
template <bool BACK>
__device__ void fitting(I ids, I map, F w, F wt, F bias, F heads, F scaler, F x, float *h, float *e,
                        float *out, float *dz, float *dheads, float *dy) {
    int a = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (a >= A)
        return;
    int b = blockIdx.y, i = b * A + a, t = map[ids[b] * A + a];
    if (t < 0) {
        for (int d = lane; d < DIM; d += 32)
            out[i * DIM + d] = 0.f;
        return;
    }
    __shared__ float panel[FIT_THREADS / 32][DIM > NH ? DIM : NH];
    float *s = panel[threadIdx.x / 32];
    w += t * DIM * NH;
    wt += t * DIM * NH;
#pragma unroll
    for (int d = lane; d < DIM; d += 32)
        s[d] = x[i * DIM + d] * scaler[d];
    __syncwarp();
    float z = 0;
    if (lane < NH) {
#pragma unroll 42
        for (int d = 0; d < DIM; d++)
            z += s[d] * w[d * NH + lane];
    }
    __syncwarp();
    float energy = 0;
    if (lane < NH) {
        int j = i * NH + lane;
        float head = heads[t * NH + lane];
        float v = BACK ? h[j] : tanhf(z - bias[t * NH + lane]);
        float slope = 1.f - v * v;
        if (BACK) {
            dy[j] = head * slope;
            dheads[j] = z * slope;
            float r = (-2.f * v * z * head + e[b] * head) * slope;
            dz[j] = r;
            s[lane] = r;
        } else {
            h[j] = v;
            s[lane] = slope * head;
            energy = v * head;
        }
    }
    if (!BACK) {
        energy = reduce(energy);
        if (!lane)
            e[i] = energy;
    }
    __syncwarp();
#pragma unroll
    for (int d = lane; d < DIM; d += 32) {
        float v = 0;
#pragma unroll 30
        for (int j = 0; j < NH; j++)
            v += wt[j * DIM + d] * s[j];
        out[i * DIM + d] = v * scaler[d];
    }
}
KERNEL fitting_fwd(I ids, I map, F w, F wt, F b, F heads, F scaler, F x, float *h, float *e,
                   float *y) {
    fitting<false>(ids, map, w, wt, b, heads, scaler, x, h, e, y, nullptr, nullptr, nullptr);
}
KERNEL fitting_back(I ids, I map, F w, F wt, F heads, F scaler, F x, float *h, float *e, float *y,
                    float *dz, float *dheads, float *dy) {
    fitting<true>(ids, map, w, wt, nullptr, heads, scaler, x, h, e, y, dz, dheads, dy);
}
#endif

#if M <= 32 && NA <= 8
// Each warp owns one center. Store both Jacobian factors in shared
// memory instead of sending a per-pair harmonic tangent to global memory.
template <bool BACK>
__device__ void center_warp(I ids, I starts, I rows, I order, I pair, F geo, F g, F w, float *force,
                            float *virial, float *ds, float *dg, int stride, int cap) {
    constexpr int W = CENTER_THREADS / 32, N = NA;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int b = blockIdx.y, f = ids[b], a = blockIdx.x * W + warp;
    if (a >= A)
        return;
    int first = rows[f * (A + 1) + a], last = rows[f * (A + 1) + a + 1];
    int i = b * A + a;
    int base = starts[f];
    __shared__ float X[W][32][N + (1 - N % 2)], DX[W][32][N + (1 - N % 2)];
    __shared__ float H[W][32][M + (1 - M % 2)], DH[W][32][M + (1 - M % 2)];
    __shared__ float C[W][M * N];
    float sum[N] = {};
#pragma unroll
    for (int k = lane; k < M * N; k += 32)
        C[warp][k] = w[i * M * N + k];
    __syncwarp();
    float v6[6] = {};
    for (int t = first; t < last; t += 32) {
        int count = min(32, last - t);
        if (lane < count) {
            int p = order[base + t + lane], r = base + p;
            F src = geo + r;
            float x = src[0], y = src[stride], z = src[2 * stride], inv = src[3 * stride];
            float u = 0, v = 0, h = 0, dr = 0;
            float u1[N] = {}, u2[N] = {};
            F gp = g + b * cap * 2 * N + p;
            if (BACK) {
                int j = b * A + pair[r];
                u = force[3 * i] - force[3 * j];
                v = force[3 * i + 1] - force[3 * j + 1];
                h = force[3 * i + 2] - force[3 * j + 2];
                if (virial) {
                    F m = virial + 9 * b;
                    u -= x * m[0] + y * m[3] + z * m[6];
                    v -= x * m[1] + y * m[4] + z * m[7];
                    h -= x * m[2] + y * m[5] + z * m[8];
                }
                dr = (u * x + v * y + h * z) * inv;
                u = (u - dr * (x * inv)) * inv;
                v = (v - dr * (y * inv)) * inv;
                h = (h - dr * (z * inv)) * inv;
            }
#pragma unroll
            for (int n = 0; n < N; n++) {
                if (BACK) {
                    X[warp][lane][n] = gp[n * cap];
                    DX[warp][lane][n] = gp[(N + n) * cap];
                } else {
                    u1[n] = gp[n * cap];
                    u2[n] = gp[(N + n) * cap];
                }
            }
            float3 d[M];
            float harmonics[M];
            values(x * inv, y * inv, z * inv, harmonics);
            gradients(x * inv, y * inv, z * inv, d);
#pragma unroll
            for (int l = 0; l < M; l++) {
                float bl = harmonics[l];
                float dot = d[l].x * u + d[l].y * v + d[l].z * h;
                if (BACK) {
                    H[warp][lane][l] = dot;
                    DH[warp][lane][l] = dr * bl;
                }
                float val = 0, deriv = 0;
#pragma unroll
                for (int n = 0; n < N; n++) {
                    float weight = C[warp][l * N + n];
                    if (BACK) {
                        u1[n] += weight * dot;
                        u2[n] += weight * (dr * bl);
                    } else {
                        val += weight * u1[n];
                        deriv += weight * u2[n];
                    }
                }
                if (!BACK) {
                    dr += deriv * bl;
                    u += val * d[l].x;
                    v += val * d[l].y;
                    h += val * d[l].z;
                }
            }
            if (BACK) {
                float *out = dg + b * cap * 2 * N + p;
#pragma unroll
                for (int n = 0; n < N; n++) {
                    out[n * cap] = u1[n];
                    out[(N + n) * cap] = u2[n];
                }
            } else {
                float proj = dr - (u * x + v * y + h * z) * inv * inv;
                u = (u + proj * x) * inv;
                v = (v + proj * y) * inv;
                h = (h + proj * z) * inv;
                reinterpret_cast<float4 *>(force)[b * cap + p] = make_float4(u, v, h, 0.f);
                if (virial) {
                    v6[0] -= x * u;
                    v6[1] -= y * v;
                    v6[2] -= z * h;
                    v6[3] -= x * v;
                    v6[4] -= y * h;
                    v6[5] -= z * u;
                }
            }
        }
        if (BACK) {
            __syncwarp();
            if (lane < M) {
#pragma unroll 3
                for (int k = 0; k < count; k++) {
                    float v = H[warp][k][lane], q = DH[warp][k][lane];
#pragma unroll
                    for (int n = 0; n < N; n++) {
                        sum[n] += X[warp][k][n] * v;
                        sum[n] += DX[warp][k][n] * q;
                    }
                }
            }
            __syncwarp();
        }
    }
    if (BACK) {
        if (lane < M) {
#pragma unroll
            for (int n = 0; n < N; n++)
                ds[(i * M + lane) * N + n] = sum[n];
        }
    } else if (virial) {
#pragma unroll
        for (int k = 0; k < 6; k++) {
            float v = reduce(v6[k]);
            if (!lane)
                virial[9 * i + 3 * (k % 3) + (k % 3 + (k >= 3)) % 3] = v;
        }
    }
}
KERNEL center_force(I ids, I starts, I rows, I order, I pair, F geo, F g, F w, float *force,
                    float *virial, int stride, int cap) {
    center_warp<false>(ids, starts, rows, order, pair, geo, g, w, force, virial, nullptr, nullptr,
                       stride, cap);
}
KERNEL center_back(I ids, I starts, I rows, I order, I pair, F geo, F g, F w, float *force,
                   float *virial, float *ds, float *dg, int stride, int cap) {
    center_warp<true>(ids, starts, rows, order, pair, geo, g, w, force, virial, ds, dg, stride,
                      cap);
}

#endif
