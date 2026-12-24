#pragma once
// ARM hosts only (on the include path there): the few SSE intrinsics the runtime's own sources use, on NEON
#include <arm_neon.h>

typedef float32x4_t __m128;

inline __m128 _mm_setzero_ps() { return vdupq_n_f32(0.0f); }
inline __m128 _mm_loadu_ps(const float* p) { return vld1q_f32(p); }
inline void _mm_storeu_ps(float* p, __m128 a) { vst1q_f32(p, a); }
inline __m128 _mm_add_ps(__m128 a, __m128 b) { return vaddq_f32(a, b); }
inline __m128 _mm_mul_ps(__m128 a, __m128 b) { return vmulq_f32(a, b); }
