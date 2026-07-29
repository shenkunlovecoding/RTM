#include <assert.h>

#ifdef _FP32_
    using bf = float;
    #define to_float(u) (u)
    #define to_bf(u) (u)
#else
    #include <cuda_bf16.h>
    using bf = __nv_bfloat16;
    #define to_float(u) (__bfloat162float(u))
    #define to_bf(u) (__float2bfloat16_rn(u))
#endif

using i64 = long long int;
typedef bf * __restrict__ F_;
constexpr float W_SCALE = -0.6065306597f; // -exp(-0.5)

//###################################################################################################### 

__host__ __device__ __forceinline__ int checkpoint_count(int timesteps)
{
    return (timesteps + _CHUNK_LEN_ - 1) / _CHUNK_LEN_;
}

template<int N> __launch_bounds__(N,2)
__global__ void forward_kernel(int T,int H,F_ r_,F_ w_,F_ k_,F_ v_,F_ a_,F_ b_,bf* __restrict__ y_,float* s__,float* __restrict__ sa_)
{
    const int bb=blockIdx.y, hh=blockIdx.x, i=threadIdx.x;
    float* __restrict__ s_ = s__ + i64(bb*H+hh) * i64(checkpoint_count(T)*N*N);
    float state[N];
#pragma unroll
    for (int j=0; j<N; ++j) {
        state[j] = 0.0f;
    }
    __shared__ float r[N];
    __shared__ float w[N];
    __shared__ float k[N];
    __shared__ float a[N];
    __shared__ float b[N];

    for (int t = 0; t < T; ++t)
    {
        const int idx = ((bb*T+t)*H+hh)*N+i;

        __syncthreads();
        r[i] = to_float(r_[idx]);
        w[i] = __expf(W_SCALE / (1.0f + __expf(-to_float(w_[idx]))));
        k[i] = to_float(k_[idx]);
        a[i] = to_float(a_[idx]);
        b[i] = to_float(b_[idx]);
        __syncthreads();

        float sa = 0.0f;
#pragma unroll
        for (int j=0; j<N; ++j) {
            sa += state[j] * a[j];
        }
        sa_[idx] = sa;

        float vi = to_float(v_[idx]);
        float y=0.0f;
#pragma unroll
        for (int j=0; j<N; ++j) {
            float s = state[j];
            s = s * w[j] + (sa * b[j] + k[j] * vi);
            y += s * r[j];
            state[j] = s;
        }

        y_[idx] = to_bf(y);

        if ((t+1)%_CHUNK_LEN_ == 0 || t == T-1) {
            int base = (t/_CHUNK_LEN_)*N*N + i;
#pragma unroll
            for (int j=0; j<N; ++j) {
                s_[base+j*N] = state[j];
            }
        }
    }
}
void cuda_forward(int B,int T,int H,bf*r,bf*w,bf*k,bf*v,bf*a,bf*b,bf*y,float*s,float*sa)
{
    forward_kernel<_N_><<<dim3(H,B),dim3(_N_)>>>(T,H,r,w,k,v,a,b,y,s,sa);
}

template<int N> __launch_bounds__(N,2)
__global__ void forward_replay_kernel(int T,int H,F_ r_,F_ w_,F_ k_,F_ v_,F_ a_,F_ b_,bf* __restrict__ y_,float* s__)
{
    const int bb=blockIdx.y, hh=blockIdx.x, i=threadIdx.x;
    float* __restrict__ s_ = s__ + i64(bb*H+hh) * i64(checkpoint_count(T)*N*N);
    float state[N];
#pragma unroll
    for (int j=0; j<N; ++j) state[j] = 0.0f;
    __shared__ float r[N], w[N], k[N], a[N], b[N];

    for (int t=0; t<T; ++t) {
        const int idx = ((bb*T+t)*H+hh)*N+i;
        __syncthreads();
        r[i] = to_float(r_[idx]);
        w[i] = __expf(W_SCALE / (1.0f + __expf(-to_float(w_[idx]))));
        k[i] = to_float(k_[idx]);
        a[i] = to_float(a_[idx]);
        b[i] = to_float(b_[idx]);
        __syncthreads();

        float sa = 0.0f;
#pragma unroll
        for (int j=0; j<N; ++j) sa += state[j] * a[j];
        const float vi = to_float(v_[idx]);
        float y = 0.0f;
#pragma unroll
        for (int j=0; j<N; ++j) {
            const float next = state[j] * w[j] + (sa * b[j] + k[j] * vi);
            state[j] = next;
            y += next * r[j];
        }
        y_[idx] = to_bf(y);

        if ((t+1)%_CHUNK_LEN_ == 0 || t == T-1) {
            const int base = (t/_CHUNK_LEN_)*N*N + i;
#pragma unroll
            for (int j=0; j<N; ++j) s_[base+j*N] = state[j];
        }
    }
}

void cuda_forward_replay(int B,int T,int H,bf*r,bf*w,bf*k,bf*v,bf*a,bf*b,bf*y,float*s)
{
    forward_replay_kernel<_N_><<<dim3(H,B),dim3(_N_)>>>(T,H,r,w,k,v,a,b,y,s);
}

template<int N> __launch_bounds__(N,2)
__global__ void forward_nograd_kernel(int T,int H,F_ r_,F_ w_,F_ k_,F_ v_,F_ a_,F_ b_,bf* __restrict__ y_)
{
    const int bb=blockIdx.y, hh=blockIdx.x, i=threadIdx.x;
    float state[N];
#pragma unroll
    for (int j=0; j<N; ++j) state[j] = 0.0f;
    __shared__ float r[N], w[N], k[N], a[N], b[N];

    for (int t = 0; t < T; ++t) {
        const int idx = ((bb*T+t)*H+hh)*N+i;
        __syncthreads();
        r[i] = to_float(r_[idx]);
        w[i] = __expf(W_SCALE / (1.0f + __expf(-to_float(w_[idx]))));
        k[i] = to_float(k_[idx]);
        a[i] = to_float(a_[idx]);
        b[i] = to_float(b_[idx]);
        __syncthreads();

        float sa = 0.0f;
#pragma unroll
        for (int j=0; j<N; ++j) sa += state[j] * a[j];
        float vi = to_float(v_[idx]);
        float y = 0.0f;
#pragma unroll
        for (int j=0; j<N; ++j) {
            float s = state[j] * w[j] + (sa * b[j] + k[j] * vi);
            y += s * r[j];
            state[j] = s;
        }
        y_[idx] = to_bf(y);
    }
}

void cuda_forward_nograd(int B,int T,int H,bf*r,bf*w,bf*k,bf*v,bf*a,bf*b,bf*y)
{
    forward_nograd_kernel<_N_><<<dim3(H,B),dim3(_N_)>>>(T,H,r,w,k,v,a,b,y);
}

template<int N> __launch_bounds__(N,2)
__global__ void forward_nograd_state_kernel(
    int T,int H,F_ r_,F_ w_,F_ k_,F_ v_,F_ a_,F_ b_,
    const float* __restrict__ initial_state_,
    bf* __restrict__ y_,
    float* __restrict__ final_state_)
{
    const int bb=blockIdx.y, hh=blockIdx.x, i=threadIdx.x;
    const i64 state_base = i64(bb*H+hh) * i64(N*N);
    float state[N];
#pragma unroll
    for (int j=0; j<N; ++j) {
        state[j] = initial_state_[state_base + i*N + j];
    }
    __shared__ float r[N], w[N], k[N], a[N], b[N];
    for (int t=0; t<T; ++t) {
        const int idx = ((bb*T+t)*H+hh)*N+i;
        __syncthreads();
        r[i] = to_float(r_[idx]);
        w[i] = __expf(W_SCALE / (1.0f + __expf(-to_float(w_[idx]))));
        k[i] = to_float(k_[idx]);
        a[i] = to_float(a_[idx]);
        b[i] = to_float(b_[idx]);
        __syncthreads();
        float sa = 0.0f;
#pragma unroll
        for (int j=0; j<N; ++j) sa += state[j] * a[j];
        const float vi = to_float(v_[idx]);
        float y = 0.0f;
#pragma unroll
        for (int j=0; j<N; ++j) {
            const float next = state[j] * w[j] + (sa * b[j] + k[j] * vi);
            state[j] = next;
            y += next * r[j];
        }
        y_[idx] = to_bf(y);
    }
#pragma unroll
    for (int j=0; j<N; ++j) {
        final_state_[state_base + i*N + j] = state[j];
    }
}

void cuda_forward_nograd_state(
    int B,int T,int H,bf*r,bf*w,bf*k,bf*v,bf*a,bf*b,
    float*initial_state,bf*y,float*final_state)
{
    forward_nograd_state_kernel<_N_><<<dim3(H,B),dim3(_N_)>>>(
        T,H,r,w,k,v,a,b,initial_state,y,final_state);
}

// N=64 high-thread variant: two threads cooperate on one output row, each
// carrying every other state element. This cuts the per-thread state register
// footprint while preserving the original recurrence and checkpoint layout.
template<int N> __launch_bounds__(2*N,2)
__global__ void forward_high_kernel(int T,int H,F_ r_,F_ w_,F_ k_,F_ v_,F_ a_,F_ b_,bf* __restrict__ y_,float* s__,float* __restrict__ sa_)
{
    const int row=threadIdx.x>>1, part=threadIdx.x&1, P=N/2;
    float state[P];
#pragma unroll
    for (int q=0; q<P; ++q) state[q] = 0.0f;
    float* __restrict__ s_ = s__ + i64(blockIdx.y*H+blockIdx.x) * i64(checkpoint_count(T)*N*N);
    __shared__ float r[N], w[N], k[N], a[N], b[N];

    for (int t=0; t<T; ++t) {
        const int idx = ((blockIdx.y*T+t)*H+blockIdx.x)*N+row;
        __syncthreads();
        if (part == 0) {
            r[row] = to_float(r_[idx]);
            w[row] = __expf(W_SCALE / (1.0f + __expf(-to_float(w_[idx]))));
            k[row] = to_float(k_[idx]);
            a[row] = to_float(a_[idx]);
            b[row] = to_float(b_[idx]);
        }
        __syncthreads();

        float sa_part = 0.0f;
#pragma unroll
        for (int q=0; q<P; ++q) {
            const int j = part + (q<<1);
            sa_part += state[q] * a[j];
        }
        const float sa = sa_part + __shfl_xor_sync(0xffffffffu, sa_part, 1);
        if (part == 0) sa_[idx] = sa;

        const float vi = to_float(v_[idx]);
        float y_part = 0.0f;
#pragma unroll
        for (int q=0; q<P; ++q) {
            const int j = part + (q<<1);
            const float next = state[q] * w[j] + (sa * b[j] + k[j] * vi);
            state[q] = next;
            y_part += next * r[j];
        }
        const float y = y_part + __shfl_xor_sync(0xffffffffu, y_part, 1);
        if (part == 0) y_[idx] = to_bf(y);

        if ((t+1)%_CHUNK_LEN_ == 0 || t == T-1) {
            const int base = (t/_CHUNK_LEN_)*N*N;
#pragma unroll
            for (int q=0; q<P; ++q) {
                const int j = part + (q<<1);
                s_[base + j*N + row] = state[q];
            }
        }
    }
}

template<int N> __launch_bounds__(2*N,2)
__global__ void forward_nograd_high_kernel(int T,int H,F_ r_,F_ w_,F_ k_,F_ v_,F_ a_,F_ b_,bf* __restrict__ y_)
{
    const int row=threadIdx.x>>1, part=threadIdx.x&1, P=N/2;
    float state[P];
#pragma unroll
    for (int q=0; q<P; ++q) state[q] = 0.0f;
    __shared__ float r[N], w[N], k[N], a[N], b[N];

    for (int t=0; t<T; ++t) {
        const int idx = ((blockIdx.y*T+t)*H+blockIdx.x)*N+row;
        __syncthreads();
        if (part == 0) {
            r[row] = to_float(r_[idx]);
            w[row] = __expf(W_SCALE / (1.0f + __expf(-to_float(w_[idx]))));
            k[row] = to_float(k_[idx]);
            a[row] = to_float(a_[idx]);
            b[row] = to_float(b_[idx]);
        }
        __syncthreads();
        float sa_part = 0.0f;
#pragma unroll
        for (int q=0; q<P; ++q) {
            const int j = part + (q<<1);
            sa_part += state[q] * a[j];
        }
        const float sa = sa_part + __shfl_xor_sync(0xffffffffu, sa_part, 1);
        const float vi = to_float(v_[idx]);
        float y_part = 0.0f;
#pragma unroll
        for (int q=0; q<P; ++q) {
            const int j = part + (q<<1);
            const float next = state[q] * w[j] + (sa * b[j] + k[j] * vi);
            state[q] = next;
            y_part += next * r[j];
        }
        const float y = y_part + __shfl_xor_sync(0xffffffffu, y_part, 1);
        if (part == 0) y_[idx] = to_bf(y);
    }
}

void cuda_forward_high(int B,int T,int H,bf*r,bf*w,bf*k,bf*v,bf*a,bf*b,bf*y,float*s,float*sa)
{
    forward_high_kernel<_N_><<<dim3(H,B),dim3(2*_N_)>>>(T,H,r,w,k,v,a,b,y,s,sa);
}

void cuda_forward_nograd_high(int B,int T,int H,bf*r,bf*w,bf*k,bf*v,bf*a,bf*b,bf*y)
{
    forward_nograd_high_kernel<_N_><<<dim3(H,B),dim3(2*_N_)>>>(T,H,r,w,k,v,a,b,y);
}

template<int N> __launch_bounds__(2*N,2)
__global__ void forward_nograd_state_high_kernel(
    int T,int H,F_ r_,F_ w_,F_ k_,F_ v_,F_ a_,F_ b_,
    const float* __restrict__ initial_state_,
    bf* __restrict__ y_,
    float* __restrict__ final_state_)
{
    const int row=threadIdx.x>>1, part=threadIdx.x&1, P=N/2;
    const i64 state_base = i64(blockIdx.y*H+blockIdx.x) * i64(N*N);
    float state[P];
#pragma unroll
    for (int q=0; q<P; ++q) {
        const int j = part + (q<<1);
        state[q] = initial_state_[state_base + row*N + j];
    }
    __shared__ float r[N], w[N], k[N], a[N], b[N];
    for (int t=0; t<T; ++t) {
        const int idx = ((blockIdx.y*T+t)*H+blockIdx.x)*N+row;
        __syncthreads();
        if (part == 0) {
            r[row] = to_float(r_[idx]);
            w[row] = __expf(W_SCALE / (1.0f + __expf(-to_float(w_[idx]))));
            k[row] = to_float(k_[idx]);
            a[row] = to_float(a_[idx]);
            b[row] = to_float(b_[idx]);
        }
        __syncthreads();
        float sa_part = 0.0f;
#pragma unroll
        for (int q=0; q<P; ++q) {
            const int j = part + (q<<1);
            sa_part += state[q] * a[j];
        }
        const float sa = sa_part + __shfl_xor_sync(0xffffffffu, sa_part, 1);
        const float vi = to_float(v_[idx]);
        float y_part = 0.0f;
#pragma unroll
        for (int q=0; q<P; ++q) {
            const int j = part + (q<<1);
            const float next = state[q] * w[j] + (sa * b[j] + k[j] * vi);
            state[q] = next;
            y_part += next * r[j];
        }
        const float y = y_part + __shfl_xor_sync(0xffffffffu, y_part, 1);
        if (part == 0) y_[idx] = to_bf(y);
    }
#pragma unroll
    for (int q=0; q<P; ++q) {
        const int j = part + (q<<1);
        final_state_[state_base + row*N + j] = state[q];
    }
}

void cuda_forward_nograd_state_high(
    int B,int T,int H,bf*r,bf*w,bf*k,bf*v,bf*a,bf*b,
    float*initial_state,bf*y,float*final_state)
{
    forward_nograd_state_high_kernel<_N_><<<dim3(H,B),dim3(2*_N_)>>>(
        T,H,r,w,k,v,a,b,initial_state,y,final_state);
}

//###################################################################################################### 

template<int N>
__global__ void backward_kernel(int T, int H, F_ r_, F_ w_, F_ k_, F_ v_, F_ a_, F_ b_, F_ dy_, float * __restrict__ s__, float * __restrict__ sa_, bf* dr_, bf* dw_, bf* dk_, bf* dv_, bf* da_, bf* db_)
{
    int bb = blockIdx.y, hh = blockIdx.x, i = threadIdx.x;
    float* __restrict__ s_ = s__ + i64(bb*H+hh) * i64(checkpoint_count(T)*N*N);

    float stateT[N] = {0}, dstate[N] = {0}, dstateT[N] = {0};
    __shared__ float r[N], w[N], k[N], v[N], a[N], b[N], dy[N], sa[N], dSb_shared[N];
    float ri, wi, ki, ai, bi, dyi;

    for (int t = T-1; t >= 0; t--)
    {
        int idx = bb*T*H*N + t*H*N + hh * N + i;

        __syncthreads();
        r[i] = ri = to_float(r_[idx]);
        float w_sig = 1.0f / (1.0f + __expf(-to_float(w_[idx])));
        w[i] = wi = __expf(W_SCALE * w_sig);
        k[i] = ki = to_float(k_[idx]);
        v[i] = to_float(v_[idx]);
        a[i] = ai = to_float(a_[idx]);
        b[i] = bi = to_float(b_[idx]);
        dy[i] = dyi = to_float(dy_[idx]);
        sa[i] = sa_[idx];
        __syncthreads();

        if ((t+1)%_CHUNK_LEN_ == 0 || t == T-1) {
            int base = (t/_CHUNK_LEN_)*N*N + i*N;
            const float4* s4 = (const float4*)(s_ + base);
#pragma unroll
            for (int j4 = 0; j4 < N/4; j4++) {
                float4 q = s4[j4];
                const int j = j4<<2;
                stateT[j+0] = q.x;
                stateT[j+1] = q.y;
                stateT[j+2] = q.z;
                stateT[j+3] = q.w;
            }
        }

        float dr = 0;
#pragma unroll
        for (int j = 0; j < N; j++) {
            dr += stateT[j] * dy[j];
        }
        dr_[idx] = to_bf(dr);

        float iwi = 1.0f / wi;
#pragma unroll
        for (int j = 0; j < N; j++) {
            stateT[j] = (stateT[j] - ki * v[j] - bi * sa[j]) * iwi;
            dstate[j] += dyi * r[j];
            dstateT[j] += ri * dy[j];
        }

        float dw = 0, dk = 0, dv = 0, db = 0, dSb = 0;
#pragma unroll
        for (int j = 0; j < N; j++) {
            dw += dstateT[j] * stateT[j];
            dk += dstateT[j] * v[j];
            dv += dstate[j] * k[j];
            dSb += dstate[j] * b[j];
            db += dstateT[j] * sa[j];
        }
        dw_[idx] = to_bf(W_SCALE * dw * wi * w_sig * (1.0f - w_sig));

        dk_[idx] = to_bf(dk);
        dv_[idx] = to_bf(dv);
        db_[idx] = to_bf(db);

        __syncthreads();
        dSb_shared[i] = dSb;
        __syncthreads();

        float da = 0;
#pragma unroll
        for (int j = 0; j < N; j++) {
            da += stateT[j]*dSb_shared[j];
        }
        da_[idx] = to_bf(da);

#pragma unroll
        for (int j = 0; j < N; j++) {
            dstate[j] = dstate[j] * w[j] + dSb * a[j];
            dstateT[j] = dstateT[j] * wi + ai * dSb_shared[j];
        }
    }
}

constexpr int MICRO_CHUNK_LEN = 16;
constexpr int MICRO_CHECKPOINTS = (_CHUNK_LEN_ + MICRO_CHUNK_LEN - 1) / MICRO_CHUNK_LEN;

template<int N>
__global__ void backward_replay_kernel(
    int T,
    int H,
    F_ r_,
    F_ w_,
    F_ k_,
    F_ v_,
    F_ a_,
    F_ b_,
    F_ dy_,
    float* __restrict__ s__,
    float* __restrict__ anchors__,
    float* __restrict__ sa_work__,
    bf* dr_,
    bf* dw_,
    bf* dk_,
    bf* dv_,
    bf* da_,
    bf* db_)
{
    const int bb=blockIdx.y, hh=blockIdx.x, i=threadIdx.x;
    const int block=bb*H+hh;
    float* __restrict__ s_ = s__ + i64(block) * i64(checkpoint_count(T)*N*N);
    float* __restrict__ anchors = anchors__ + i64(block) * i64(MICRO_CHECKPOINTS*N*N);
    float* __restrict__ sa_work = sa_work__ + i64(block) * i64(_CHUNK_LEN_*N);

    float stateT[N] = {0}, dstate[N] = {0}, dstateT[N] = {0};
    __shared__ float r[N], w[N], k[N], v[N], a[N], b[N], dy[N], sa[N], dSb_shared[N];

    for (int chunk=checkpoint_count(T)-1; chunk>=0; --chunk) {
        const int start=chunk*_CHUNK_LEN_;
        const int end=min(start+_CHUNK_LEN_, T);
        const int length=end-start;

        if (chunk == 0) {
#pragma unroll
            for (int j=0; j<N; ++j) stateT[j] = 0.0f;
        } else {
            const int base=(chunk-1)*N*N+i;
#pragma unroll
            for (int j=0; j<N; ++j) stateT[j] = s_[base+j*N];
        }

        // Replay this large chunk once from its preceding persistent
        // checkpoint. Store only FP32 micro-chunk end states plus chunk-local
        // sa; neither workspace survives this backward call.
        for (int local=0; local<length; ++local) {
            const int t=start+local;
            const int idx=((bb*T+t)*H+hh)*N+i;
            __syncthreads();
            w[i] = __expf(W_SCALE / (1.0f + __expf(-to_float(w_[idx]))));
            k[i] = to_float(k_[idx]);
            v[i] = to_float(v_[idx]);
            a[i] = to_float(a_[idx]);
            b[i] = to_float(b_[idx]);
            __syncthreads();

            float sai=0.0f;
#pragma unroll
            for (int j=0; j<N; ++j) sai += stateT[j] * a[j];
            sa_work[local*N+i] = sai;
            const float vi=v[i];
#pragma unroll
            for (int j=0; j<N; ++j) {
                stateT[j] = stateT[j] * w[j] + (sai * b[j] + k[j] * vi);
            }

            if ((local+1)%MICRO_CHUNK_LEN == 0 || local == length-1) {
                const int anchor=(local/MICRO_CHUNK_LEN)*N*N+i;
#pragma unroll
                for (int j=0; j<N; ++j) anchors[anchor+j*N] = stateT[j];
            }
        }
        __syncthreads();

        for (int local=length-1; local>=0; --local) {
            const int t=start+local;
            const int idx=((bb*T+t)*H+hh)*N+i;
            __syncthreads();
            r[i] = to_float(r_[idx]);
            const float w_sig=1.0f/(1.0f+__expf(-to_float(w_[idx])));
            w[i] = __expf(W_SCALE*w_sig);
            k[i] = to_float(k_[idx]);
            v[i] = to_float(v_[idx]);
            a[i] = to_float(a_[idx]);
            b[i] = to_float(b_[idx]);
            dy[i] = to_float(dy_[idx]);
            sa[i] = sa_work[local*N+i];
            __syncthreads();

            if ((local+1)%MICRO_CHUNK_LEN == 0 || local == length-1) {
                const int anchor=(local/MICRO_CHUNK_LEN)*N*N+i*N;
                const float4* anchor4=(const float4*)(anchors+anchor);
#pragma unroll
                for (int j4=0; j4<N/4; ++j4) {
                    const float4 q=anchor4[j4];
                    const int j=j4<<2;
                    stateT[j+0]=q.x;
                    stateT[j+1]=q.y;
                    stateT[j+2]=q.z;
                    stateT[j+3]=q.w;
                }
            }

            float dr=0.0f;
#pragma unroll
            for (int j=0; j<N; ++j) dr += stateT[j]*dy[j];
            dr_[idx]=to_bf(dr);

            const float ri=r[i], wi=w[i], ki=k[i], ai=a[i], bi=b[i], dyi=dy[i];
            const float iwi=1.0f/wi;
#pragma unroll
            for (int j=0; j<N; ++j) {
                stateT[j]=(stateT[j]-ki*v[j]-bi*sa[j])*iwi;
                dstate[j]+=dyi*r[j];
                dstateT[j]+=ri*dy[j];
            }

            float dw=0.0f, dk=0.0f, dv=0.0f, db=0.0f, dSb=0.0f;
#pragma unroll
            for (int j=0; j<N; ++j) {
                dw += dstateT[j]*stateT[j];
                dk += dstateT[j]*v[j];
                dv += dstate[j]*k[j];
                dSb += dstate[j]*b[j];
                db += dstateT[j]*sa[j];
            }
            dw_[idx]=to_bf(W_SCALE*dw*wi*w_sig*(1.0f-w_sig));
            dk_[idx]=to_bf(dk);
            dv_[idx]=to_bf(dv);
            db_[idx]=to_bf(db);

            __syncthreads();
            dSb_shared[i]=dSb;
            __syncthreads();

            float da=0.0f;
#pragma unroll
            for (int j=0; j<N; ++j) da += stateT[j]*dSb_shared[j];
            da_[idx]=to_bf(da);

#pragma unroll
            for (int j=0; j<N; ++j) {
                dstate[j]=dstate[j]*w[j]+dSb*a[j];
                dstateT[j]=dstateT[j]*wi+ai*dSb_shared[j];
            }
        }
    }
}

void cuda_backward_replay(
    int B,int T,int H,
    bf*r,bf*w,bf*k,bf*v,bf*a,bf*b,bf*dy,
    float*s,float*anchors,float*sa_work,
    bf*dr,bf*dw,bf*dk,bf*dv,bf*da,bf*db)
{
    backward_replay_kernel<_N_><<<dim3(H,B),dim3(_N_)>>>(
        T,H,r,w,k,v,a,b,dy,s,anchors,sa_work,dr,dw,dk,dv,da,db);
}

__device__ __forceinline__ float pair_sum(float value)
{
    return value + __shfl_xor_sync(0xffffffffu, value, 1);
}

template<int N> __launch_bounds__(2*N,2)
__global__ void backward_high_kernel(int T, int H, F_ r_, F_ w_, F_ k_, F_ v_, F_ a_, F_ b_, F_ dy_, float * __restrict__ s__, float * __restrict__ sa_, bf* dr_, bf* dw_, bf* dk_, bf* dv_, bf* da_, bf* db_)
{
    const int row=threadIdx.x>>1, part=threadIdx.x&1, P=N/2;
    float stateT[P] = {0}, dstate[P] = {0}, dstateT[P] = {0};
    float* __restrict__ s_ = s__ + i64(blockIdx.y*H+blockIdx.x) * i64(checkpoint_count(T)*N*N);
    __shared__ float r[N], w[N], k[N], v[N], a[N], b[N], dy[N], sa[N], dSb_shared[N];

    for (int t=T-1; t>=0; --t) {
        const int idx = ((blockIdx.y*T+t)*H+blockIdx.x)*N+row;
        __syncthreads();
        if (part == 0) {
            r[row] = to_float(r_[idx]);
            const float w_sig = 1.0f / (1.0f + __expf(-to_float(w_[idx])));
            w[row] = __expf(W_SCALE * w_sig);
            k[row] = to_float(k_[idx]);
            v[row] = to_float(v_[idx]);
            a[row] = to_float(a_[idx]);
            b[row] = to_float(b_[idx]);
            dy[row] = to_float(dy_[idx]);
            sa[row] = sa_[idx];
        }
        __syncthreads();

        if ((t+1)%_CHUNK_LEN_ == 0 || t == T-1) {
            const int base = (t/_CHUNK_LEN_)*N*N;
#pragma unroll
            for (int q=0; q<P; ++q) {
                const int j = part + (q<<1);
                // Match the baseline backward layout: forward stores the
                // checkpoint column-major, while the reverse pass reads its
                // transposed state row-major.
                stateT[q] = s_[base + row*N + j];
            }
        }

        float dr_part = 0.0f;
#pragma unroll
        for (int q=0; q<P; ++q) {
            const int j = part + (q<<1);
            dr_part += stateT[q] * dy[j];
        }
        const float dr = pair_sum(dr_part);
        if (part == 0) dr_[idx] = to_bf(dr);

        const float ri = r[row], wi = w[row], ki = k[row], vi = v[row], ai = a[row], bi = b[row], dyi = dy[row];
        const float iwi = 1.0f / wi;
#pragma unroll
        for (int q=0; q<P; ++q) {
            const int j = part + (q<<1);
            stateT[q] = (stateT[q] - ki * v[j] - bi * sa[j]) * iwi;
            dstate[q] += dyi * r[j];
            dstateT[q] += ri * dy[j];
        }

        float dw_part=0.0f, dk_part=0.0f, dv_part=0.0f, db_part=0.0f, dSb_part=0.0f;
#pragma unroll
        for (int q=0; q<P; ++q) {
            const int j = part + (q<<1);
            dw_part += dstateT[q] * stateT[q];
            dk_part += dstateT[q] * v[j];
            dv_part += dstate[q] * k[j];
            dSb_part += dstate[q] * b[j];
            db_part += dstateT[q] * sa[j];
        }
        const float dw = pair_sum(dw_part);
        const float dk = pair_sum(dk_part);
        const float dv = pair_sum(dv_part);
        const float dSb = pair_sum(dSb_part);
        const float db = pair_sum(db_part);
        if (part == 0) {
            const float w_sig = 1.0f / (1.0f + __expf(-to_float(w_[idx])));
            dw_[idx] = to_bf(W_SCALE * dw * wi * w_sig * (1.0f - w_sig));
            dk_[idx] = to_bf(dk);
            dv_[idx] = to_bf(dv);
            db_[idx] = to_bf(db);
            dSb_shared[row] = dSb;
        }
        __syncthreads();

        float da_part=0.0f;
#pragma unroll
        for (int q=0; q<P; ++q) {
            const int j = part + (q<<1);
            da_part += stateT[q] * dSb_shared[j];
        }
        const float da = pair_sum(da_part);
        if (part == 0) da_[idx] = to_bf(da);

#pragma unroll
        for (int q=0; q<P; ++q) {
            const int j = part + (q<<1);
            dstate[q] = dstate[q] * w[j] + dSb * a[j];
            dstateT[q] = dstateT[q] * wi + ai * dSb_shared[j];
        }
    }
}

void cuda_backward_high(int B, int T, int H, bf*r, bf*w, bf*k, bf*v, bf*a, bf*b, bf*dy, float*s, float*sa, bf*dr, bf*dw, bf*dk, bf*dv, bf*da, bf*db)
{
    backward_high_kernel<_N_><<<dim3(H,B), dim3(2*_N_)>>>(T,H,r,w,k,v,a,b,dy,s,sa,dr,dw,dk,dv,da,db);
}

void cuda_backward(int B, int T, int H, bf*r, bf*w, bf*k, bf*v, bf*a, bf*b, bf*dy, float*s, float*sa, bf*dr, bf*dw, bf*dk, bf*dv, bf*da, bf*db)
{
    backward_kernel<_N_><<<dim3(H,B), dim3(_N_)>>>(T,H,r,w,k,v,a,b,dy,s,sa,dr,dw,dk,dv,da,db);
}
