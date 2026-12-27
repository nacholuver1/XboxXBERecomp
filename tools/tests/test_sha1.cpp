// Known answers for runtime/kernel/crypto.cpp's SHA-1 and HMAC, for both ways it has: with the processor's SHA instructions
// and without. No game needed; exit 0 when all are right.
//   clang++ -std=c++20 -O2 -Iruntime tools/tests/test_sha1.cpp -o test_sha1
#include "../../runtime/kernel/crypto.cpp"  // for the two ways inside it

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

std::string Hex(const uint8_t digest[20]) {
    std::string s;
    char two[3];
    for (int i = 0; i < 20; i++) std::snprintf(two, sizeof two, "%02x", digest[i]), s += two;
    return s;
}

void Check(const std::string& what, const std::string& got, const std::string& want) {
    if (got == want) return;
    g_failed++;
    std::printf("FAIL %s: %s, not %s\n", what.c_str(), got.c_str(), want.c_str());
}

// in pieces of this many bytes, 0 for all at once
std::string Sha1(const std::vector<uint8_t>& data, size_t piece) {
    alignas(8) uint8_t ctx[116];  // the console's size
    uint8_t digest[20];
    crypto::ShaInit(ctx);
    for (size_t at = 0; at < data.size();) {
        const size_t n = piece ? std::min(piece, data.size() - at) : data.size();
        crypto::ShaUpdate(ctx, data.data() + at, n);
        at += n;
    }
    crypto::ShaFinal(ctx, digest);
    return Hex(digest);
}

std::vector<uint8_t> Text(const std::string& s) { return {s.begin(), s.end()}; }

std::string Hmac(const std::vector<uint8_t>& key, const std::string& a, const std::string& b) {
    uint8_t digest[20];
    crypto::Hmac(key.data(), key.size(), reinterpret_cast<const uint8_t*>(a.data()), a.size(),
                 reinterpret_cast<const uint8_t*>(b.data()), b.size(), digest);
    return Hex(digest);
}

}  // namespace

int main() {
    // FIPS 180: the examples; RFC 3174: the last
    const struct {
        std::string text, sha1;
    } known[] = {{"", "da39a3ee5e6b4b0d3255bfef95601890afd80709"},
                 {"abc", "a9993e364706816aba3e25717850c26c9cd0d89d"},
                 {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", "84983e441c3bd26ebaae4aa1f95129e5e54670f1"},
                 {std::string(1000000, 'a'), "34aa973cd4c4daa4f61eeb2bdbad27316534016f"}};
    for (const auto& k : known)
        for (size_t piece : {0, 1, 63, 64, 65, 200}) Check(std::to_string(k.text.size()) + " bytes in pieces of " + std::to_string(piece), Sha1(Text(k.text), piece), k.sha1);

    // RFC 2202: cases 1, 2 (in two parts) and 6 (a key longer than a block)
    Check("HMAC 1", Hmac(std::vector<uint8_t>(20, 0x0B), "Hi There", ""), "b617318655057264e28bc0b6fb378c8ef146be00");
    Check("HMAC 2", Hmac(Text("Jefe"), "what do ya want ", "for nothing?"), "effcdf6ae5eb2fa2d27416d5f184df9c259a7c79");
    Check("HMAC 6", Hmac(std::vector<uint8_t>(80, 0xAA), "Test Using Larger Than Block-Size Key - Hash Key First", ""),
          "aa4ae5e15272d00e95705637ce8a3b55ed402112");

#ifdef CRYPTO_X64
    // the instructions against the plain code, 1 to 40 blocks from any address
    if (crypto::HasShaInstructions()) {
        std::vector<uint8_t> data(40 * 64 + 16);
        uint32_t seed = 1;
        for (uint8_t& b : data) b = uint8_t((seed = seed * 1664525 + 1013904223) >> 24);
        for (size_t blocks = 1; blocks <= 40; blocks++)
            for (size_t from = 0; from < 16; from++) {
                crypto::Sha plain{}, fast{};
                crypto::ShaInit(&plain);
                crypto::ShaInit(&fast);
                for (size_t i = 0; i < blocks; i++) crypto::Block(plain, data.data() + from + i * 64);
                crypto::BlocksX64(fast.h, data.data() + from, blocks);
                if (std::memcmp(plain.h, fast.h, sizeof plain.h)) g_failed++, std::printf("FAIL %zu blocks from %zu\n", blocks, from);
            }
        std::printf("with the processor's SHA instructions, and those against the plain code\n");
    } else {
        std::printf("this processor has no SHA instructions: only the plain code was tested\n");
    }
#endif
    if (g_failed) std::printf("%d wrong\n", g_failed);
    else std::printf("all right\n");
    return g_failed != 0;
}
