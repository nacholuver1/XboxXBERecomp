#include "kernel/crypto.h"

#include <algorithm>
#include <cstring>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#define CRYPTO_X64 1
#include <immintrin.h>
#ifdef _WIN32
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace crypto {

namespace {

struct Sha {
    uint32_t h[5];
    uint64_t bytes;
    uint8_t buf[64];
};
static_assert(sizeof(Sha) <= 116, "must fit the console's SHA context");

uint32_t Rol(uint32_t v, int n) { return (v << n) | (v >> (32 - n)); }

void Block(Sha& s, const uint8_t* p) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++) w[i] = uint32_t(p[i * 4]) << 24 | uint32_t(p[i * 4 + 1]) << 16 | uint32_t(p[i * 4 + 2]) << 8 | p[i * 4 + 3];
    for (int i = 16; i < 80; i++) w[i] = Rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = s.h[0], b = s.h[1], c = s.h[2], d = s.h[3], e = s.h[4];
    for (int i = 0; i < 80; i++) {
        uint32_t f, k;
        if (i < 20) f = (b & c) | (~b & d), k = 0x5A827999;
        else if (i < 40) f = b ^ c ^ d, k = 0x6ED9EBA1;
        else if (i < 60) f = (b & c) | (b & d) | (c & d), k = 0x8F1BBCDC;
        else f = b ^ c ^ d, k = 0xCA62C1D6;
        uint32_t t = Rol(a, 5) + f + e + k + w[i];
        e = d;
        d = c;
        c = Rol(b, 30);
        b = a;
        a = t;
    }
    s.h[0] += a;
    s.h[1] += b;
    s.h[2] += c;
    s.h[3] += d;
    s.h[4] += e;
}

#ifdef CRYPTO_X64
#if defined(__clang__) || defined(__GNUC__)
#define SHA_CODE __attribute__((target("sha,ssse3,sse4.1")))
#else
#define SHA_CODE
#endif

bool HasShaInstructions() {
#ifdef _WIN32
    int top[4], one[4], seven[4];
    __cpuid(top, 0);
    if (top[0] < 7) return false;
    __cpuid(one, 1);
    __cpuidex(seven, 7, 0);
    const uint32_t ecx = uint32_t(one[2]), ebx = uint32_t(seven[1]);
#else
    uint32_t a, b, ecx, d, ebx, c;
    if (!__get_cpuid(1, &a, &b, &ecx, &d) || !__get_cpuid_count(7, 0, &a, &ebx, &c, &d)) return false;
#endif
    return (ebx >> 29 & 1) && (ecx >> 9 & 1) && (ecx >> 19 & 1);  // SHA, SSSE3, SSE4.1
}

// the same rounds with the processor's SHA instructions, four at a time
SHA_CODE void BlocksX64(uint32_t h[5], const uint8_t* p, size_t blocks) {
    const __m128i reverse = _mm_set_epi64x(0x0001020304050607, 0x08090A0B0C0D0E0F);
    __m128i abcd = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h)), 0x1B);
    __m128i e = _mm_set_epi32(int(h[4]), 0, 0, 0);
    for (; blocks; blocks--, p += 64) {
        const __m128i abcd_before = abcd, e_before = e;
        __m128i w[4], last = e;  // the last 16 words, and a to d of the group before
        for (int g = 0; g < 20; g++) {
            __m128i& m = w[g % 4];
            if (g < 4)
                m = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + g * 16)), reverse);
            else
                m = _mm_sha1msg2_epu32(_mm_xor_si128(_mm_sha1msg1_epu32(m, w[(g + 1) % 4]), w[(g + 2) % 4]), w[(g + 3) % 4]);
            const __m128i in = g ? _mm_sha1nexte_epu32(last, m) : _mm_add_epi32(last, m);
            last = abcd;
            abcd = g < 5    ? _mm_sha1rnds4_epu32(abcd, in, 0)
                   : g < 10 ? _mm_sha1rnds4_epu32(abcd, in, 1)
                   : g < 15 ? _mm_sha1rnds4_epu32(abcd, in, 2)
                            : _mm_sha1rnds4_epu32(abcd, in, 3);
        }
        e = _mm_sha1nexte_epu32(last, e_before);
        abcd = _mm_add_epi32(abcd, abcd_before);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(h), _mm_shuffle_epi32(abcd, 0x1B));
    h[4] = uint32_t(_mm_extract_epi32(e, 3));
}
#endif

void Blocks(Sha& s, const uint8_t* p, size_t blocks) {
#ifdef CRYPTO_X64
    static const bool fast = HasShaInstructions();
    if (fast) return BlocksX64(s.h, p, blocks);
#endif
    for (; blocks; blocks--, p += 64) Block(s, p);
}

}  // namespace

void ShaInit(void* ctx) {
    Sha s{};
    s.h[0] = 0x67452301;
    s.h[1] = 0xEFCDAB89;
    s.h[2] = 0x98BADCFE;
    s.h[3] = 0x10325476;
    s.h[4] = 0xC3D2E1F0;
    std::memcpy(ctx, &s, sizeof(s));
}

void ShaUpdate(void* ctx, const uint8_t* data, size_t len) {
    Sha s;
    std::memcpy(&s, ctx, sizeof(s));
    const size_t held = s.bytes % 64;
    s.bytes += len;
    if (held) {
        size_t n = std::min(len, 64 - held);
        std::memcpy(s.buf + held, data, n);
        data += n;
        len -= n;
        if (held + n == 64) Blocks(s, s.buf, 1);
    }
    Blocks(s, data, len / 64);
    if (len % 64) std::memcpy(s.buf, data + len / 64 * 64, len % 64);
    std::memcpy(ctx, &s, sizeof(s));
}

void ShaFinal(void* ctx, uint8_t digest[20]) {
    Sha s;
    std::memcpy(&s, ctx, sizeof(s));
    uint64_t bits = s.bytes * 8;
    uint8_t pad = 0x80;
    ShaUpdate(&s, &pad, 1);
    uint8_t zero = 0;
    while (s.bytes % 64 != 56) ShaUpdate(&s, &zero, 1);
    uint8_t len[8];
    for (int i = 0; i < 8; i++) len[i] = uint8_t(bits >> (56 - i * 8));
    ShaUpdate(&s, len, 8);
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 4; j++) digest[i * 4 + j] = uint8_t(s.h[i] >> (24 - j * 8));
    std::memcpy(ctx, &s, sizeof(s));
}

void Hmac(const uint8_t* key, size_t key_len, const uint8_t* a, size_t a_len, const uint8_t* b, size_t b_len,
          uint8_t digest[20]) {
    uint8_t k[64] = {};
    Sha s;
    if (key_len > 64) {
        ShaInit(&s);
        ShaUpdate(&s, key, key_len);
        ShaFinal(&s, k);
    } else {
        std::memcpy(k, key, key_len);
    }
    uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; i++) {
        ipad[i] = k[i] ^ 0x36;
        opad[i] = k[i] ^ 0x5C;
    }
    uint8_t inner[20];
    ShaInit(&s);
    ShaUpdate(&s, ipad, 64);
    if (a) ShaUpdate(&s, a, a_len);
    if (b) ShaUpdate(&s, b, b_len);
    ShaFinal(&s, inner);
    ShaInit(&s);
    ShaUpdate(&s, opad, 64);
    ShaUpdate(&s, inner, 20);
    ShaFinal(&s, digest);
}

void Rc4Key(void* ks, const uint8_t* key, size_t len) {
    auto* s = static_cast<uint8_t*>(ks);
    for (int i = 0; i < 256; i++) s[i] = uint8_t(i);
    uint8_t j = 0;
    for (int i = 0; i < 256; i++) {
        j = uint8_t(j + s[i] + key[i % len]);
        std::swap(s[i], s[j]);
    }
    s[256] = 0;  // the i and j indices live after the table
    s[257] = 0;
}

void Rc4Crypt(void* ks, uint8_t* data, size_t len) {
    auto* s = static_cast<uint8_t*>(ks);
    uint8_t i = s[256], j = s[257];
    for (size_t n = 0; n < len; n++) {
        i++;
        j = uint8_t(j + s[i]);
        std::swap(s[i], s[j]);
        data[n] ^= s[uint8_t(s[i] + s[j])];
    }
    s[256] = i;
    s[257] = j;
}

}  // namespace crypto
