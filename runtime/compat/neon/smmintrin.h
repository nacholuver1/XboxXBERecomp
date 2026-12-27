#pragma once
// ARM hosts only, see xmmintrin.h beside this
#include "xmmintrin.h"

typedef int64x2_t __m128i;

inline __m128i _mm_setzero_si128() { return vdupq_n_s64(0); }
inline __m128i _mm_loadu_si128(const __m128i* p) {
    return vreinterpretq_s64_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(p)));
}
inline __m128i _mm_or_si128(__m128i a, __m128i b) { return vorrq_s64(a, b); }
inline __m128i _mm_xor_si128(__m128i a, __m128i b) { return veorq_s64(a, b); }
inline int _mm_testz_si128(__m128i a, __m128i b) {
    return vmaxvq_u32(vreinterpretq_u32_s64(vandq_s64(a, b))) == 0;
}
