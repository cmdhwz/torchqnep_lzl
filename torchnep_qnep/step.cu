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
                  F charge, F e, F ref, F zbl, F bias, F frame, F q, F h, float *force,
                  F vr, F va, F coeff, float *rows,
                  float *de, float *dq, float *dv, float *dv6, float *bias_grad) {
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
    for (int i = lane; i < n; i += 128) {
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
    __shared__ float panel[8][4];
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
        float val = p[0] + p[1] + p[2] + p[3];
        float diff = (vr[b * 9 + k] + val - virial[f * 9 + k]) / n;
        sv = diff * diff;
        if (dv)
            dv6[6 * b + lane] = dv[b * 9 + k] = w * (coeff[2] / ne) / 18.f * diff / n;
    }
    if (dv && (lane == 2 || lane == 3 || lane == 7))
        dv[b * 9 + lane] = 0;
    sv = reduce(sv);
    if (NHEADS == 1)
        local = reduce(lane < 4 ? panel[7][lane] : 0.f);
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
        sf = panel[0][0] + panel[0][1] + panel[0][2] + panel[0][3];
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
                    F fp, float *gw, float *gc) {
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

KERNEL head_grads(I ids, I members, I tiles, F h, F dz, F ge, F gq, F adj, F d, float *gb,
                  float *gh) {
    int b = blockIdx.y, f = ids[b], slot = blockIdx.x / NX,
        k = blockIdx.x % NX * 32 + threadIdx.x % 32;
    int off = 3 * (f * NGRP + slot);
    int start = tiles[off], cnt = tiles[off + 1], t = tiles[off + 2];
    if (!cnt || k >= NH)
        return;
    float bias = 0, e = 0, q = 0;
#pragma unroll
    for (int p = 0; p < 4; p++) {
        int m = p * 4 + threadIdx.x / 32;
        if (m < cnt) {
            int i = b * A + members[f * A + start + m], j = i * NH + k;
            float v = h[j], r = adj[j];
            bias -= dz[j];
            e += ge[NHEADS == 1 ? b : i] * v + r;
            if (NHEADS == 2)
                q += gq[i] * v + d[i] * r;
        }
    }
    atomicAdd(gb + t * NH + k, bias);
    atomicAdd(gh + NHEADS * t * NH + k, e);
    if (NHEADS == 2)
        atomicAdd(gh + (2 * t + 1) * NH + k, q);
}

// Pass fitting parameter pointers by value. CUDA graphs capture the
// addresses, while each replay reads the current (possibly restarted)
// weights. Keep the two layouts used by the forward and transpose paths.
struct NetworkWeights {
    F w[NT], b[NT], heads[NT];
};
KERNEL pack_weights(NetworkWeights nets, F c, float *w, float *wt, float *b, float *heads,
                    float *cr) {
    int t = blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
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
    for (int j = lane; j < nParts; j += 128)
        sum += parts[j];
    __shared__ float panel[4];
    float norm = sqrtf(total(sum, panel));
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
    float g = grad[i] * scale;
    grad[i] = g;
    if (!ok)
        return;
    int p, k;
    locate(i, p, k);
    float step = parts[nParts + p];
    float corr = 1.f - powf(beta1, step), den = sqrtf(1.f - powf(beta2, step));
    float l = *lr;
    float m = fmaf(beta1, state.m[p][k], fmaf(-beta1, g, g));
    float v = fmaf(beta2, state.v[p][k], fmaf(-beta2, g * g, g * g));
    float x = state.weights[p][k];
    x -= l * wd * x;
    state.m[p][k] = m;
    state.v[p][k] = v;
    state.weights[p][k] = x - (l / corr) * m / (sqrtf(v) / den + eps);
}
#endif
