#pragma once
#include "cascade.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

using byte_t = unsigned char;
__device__ float sum32(float a)
{
  for (int d = 16; d; d /= 2)
    a += __shfl_down(a, d, 32);
  return a;
}
__global__ void embed(const byte_t *w, const int *ids, float *x)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const byte_t *b = w + (size_t(ids[blockIdx.y]) * (hidden / 32) + i / 32) * 34;
  x[blockIdx.y * hidden + i] = __half2float(*(const __half *)b) * int(((const signed char *)b)[2 + i % 32]);
}
__global__ void rms(const float *x, const float *w, float *y, int n, int ng = 1)
{
  int j = threadIdx.x;
  x += blockIdx.x * n;
  y += blockIdx.x * n;
  w += blockIdx.x % ng * n;
  __shared__ float s[256];
  float a = 0;
  for (int i = j; i < n; i += 256)
    a += x[i] * x[i];
  s[j] = a;
  __syncthreads();
  for (int d = 128; d; d /= 2)
  {
    if (j < d)
      s[j] += s[j + d];
    __syncthreads();
  }
  float f = rsqrtf(s[0] / n + 1e-5f);
  for (int i = j; i < n; i += 256)
    y[i] = (x[i] * f) * w[i];
}
// Lower index wins on ties, as in the scalar traversal. Exhausted lanes (id < 0) always lose.
__device__ void best32(float &value, int &id)
{
  for (int delta = 16; delta; delta /= 2)
  {
    float other = __shfl_down(value, delta, 32);
    int index = __shfl_down(id, delta, 32);
    if (index >= 0 && (id < 0 || other > value || (other == value && index < id)))
      value = other, id = index;
  }
}

// A wave uses four candidate scores per lane. Apply the correction only
// when choosing experts, then normalize the original sigmoid weights.
__global__ void select_routes(const float *p, const float *bias, int *ids, float *coeff)
{
  int t = blockIdx.x, lane = threadIdx.x;
  p += t * experts;
  ids += t * active;
  coeff += t * active;
  float original[4], corrected[4];
  for (int j = 0; j < 4; ++j)
  {
    int i = j * 32 + lane;
    original[j] = 1 / (1 + expf(-p[i]));
    corrected[j] = original[j] + bias[i];
  }
  unsigned picked_mask = 0;
  float total = 0;
  for (int k = 0; k < active; ++k)
  {
    int winner = -1;
    float score = -INFINITY;
    for (int j = 0; j < 4; ++j)
    {
      if (picked_mask & (1u << j))
        continue;
      const int cand = j * 32 + lane;
      const float s = corrected[j];
      if (winner < 0 || s > score || (s == score && cand < winner))
        score = s, winner = cand;
    }
    best32(score, winner);
    winner = __shfl(winner, 0, 32);
    float value = __shfl(original[winner / 32], winner % 32, 32);
    if (lane == winner % 32)
    {
      picked_mask |= (1u << (winner / 32));
      corrected[winner / 32] = -INFINITY;
    }
    if (!lane)
    {
      ids[k] = winner;
      total += coeff[k] = value;
    }
  }
  if (!lane)
    for (int k = 0; k < active; ++k)
      coeff[k] *= 2.5f / (total + 1e-20f);
}

__device__ float silu(float x) { return x / (1 + expf(-x)); }
__global__ void conv(const float *in, float *hist, const float *w, const float *bias, float *out, int count)
{
  int i = blockIdx.x * 128 + threadIdx.x;
  float a = hist[i], b = hist[channels + i], c = hist[2 * channels + i];
  w += i * taps;
  for (int t = 0; t < count; t++)
  {
    float d = in[t * projection + inner + i];
    out[t * channels + i] = silu(bias[i] + a * w[0] + b * w[1] + c * w[2] + d * w[3]);
    a = b;
    b = c;
    c = d;
  }
  hist[i] = a;
  hist[channels + i] = b;
  hist[2 * channels + i] = c;
}
// A wave owns kChannels neighbours, which share the head's step and the group's B and C: those are read once for them.
// Their states stay in registers across the chunk. Four measured fastest at 1, 8, 512 and 2,048 rows.
constexpr int kChannels = 4, kStateRegs = state / 32;
__global__ void scan(const float *in, const float *u, float *s, const float *A, const float *D,
                     const float *bias, float *out, int count)
{
  const int i = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * kChannels, j = threadIdx.x % 32, h = i / (inner / heads);
  s += i * state + j;
  float z[kChannels][kStateRegs];
#pragma unroll
  for (int c = 0; c < kChannels; ++c)
#pragma unroll
    for (int k = 0; k < kStateRegs; ++k)
      z[c][k] = s[c * state + k * 32];
  const float shift = bias[h], rate = A[h], skip = D[h];
  for (int t = 0; t < count; ++t, in += projection, u += channels)
  {
    const float d = in[inner + channels + h] + shift, dt = d > 20 ? d : log1pf(expf(d)), decay = expf(dt * rate);
    const float *from = u + inner + (i / (inner / groups)) * state + j;
    float B[kStateRegs], C[kStateRegs];
#pragma unroll
    for (int k = 0; k < kStateRegs; ++k)
      B[k] = from[k * 32], C[k] = from[groups * state + k * 32];
#pragma unroll
    for (int c = 0; c < kChannels; ++c)
    {
      const float v = u[i + c], step = dt * v;
      float a = 0;
#pragma unroll
      for (int k = 0; k < kStateRegs; ++k)
      {
        z[c][k] = decay * z[c][k] + step * B[k];
        a += z[c][k] * C[k];
      }
      a = sum32(a);
      if (!j)
        out[t * inner + i + c] = (a + skip * v) * silu(in[i + c]);
    }
  }
#pragma unroll
  for (int c = 0; c < kChannels; ++c)
#pragma unroll
    for (int k = 0; k < kStateRegs; ++k)
      s[c * state + k * 32] = z[c][k];
}
