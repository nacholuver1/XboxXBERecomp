// The Windows only parts of the GPU layer the Vulkan renderer links against.
//  - spirv (M2): DXC's libdxcompiler.so through the bridge (dxc_bridge.cpp, which keeps DXC's own Windows types apart
//    from this runtime's shims). If the library is not found every shader fails with the reason logged once, the
//    renderer still starts, clears and presents, and draws that need a shader are dropped.
//  - texturedumper: texture packs and dumps are Windows only (WIC); no pack, no dumping. Screenshots get a small PNG
//    writer (stored deflate blocks, no library).
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>

#include "core/log.h"
#include "dxc_bridge.h"
#include "gpu/spirv.h"
#include "gpu/texturedumper.h"

namespace gpu {

Microsoft::WRL::ComPtr<ID3DBlob> CompileSpirv(const std::string& src, const std::string& entry,
                                              const std::string& profile, std::string& errors) {
    static std::once_flag told;
    std::string info;
    bool have = dxcbridge::Init(info);
    std::call_once(told, [&] {
        if (have) LOGR("spirv: DXC %s", info.c_str());
        else LOGE("spirv: %s: shaders do not compile, draws are dropped", info.c_str());
    });
    std::vector<uint8_t> spirv;
    if (!dxcbridge::CompileSpirv(src, entry, profile, kSpirvTextureBinding, kSpirvSamplerBinding, spirv, errors)) return nullptr;
    Microsoft::WRL::ComPtr<ID3DBlob> blob;
    blob.Attach(ID3DBlob::Create(spirv.data(), spirv.size()));  // born with its one reference
    return blob;
}

namespace texturedumper {

bool Update() { return false; }
void AddFolder(const std::filesystem::path&) {}
uint32_t Generation() { return 1; }
bool Replacing() { return false; }
uint64_t Key(const TextureDesc&, const FormatInfo&, const uint8_t*, const uint32_t*) { return 0; }
void Dump(uint64_t, const TextureDesc&, const uint8_t*, const uint32_t*) {}
Lookup Take(uint64_t, Image&) { return Lookup::None; }
uint64_t KeyOf(const TextureDesc&, const uint8_t*, const uint32_t*) { return 0; }
std::string NameOf(uint64_t, const TextureDesc&) { return {}; }
bool DecodeBgra(const TextureDesc&, const uint8_t*, std::vector<uint8_t>&) { return false; }
bool ReadBgra(const std::filesystem::path&, std::vector<uint8_t>&, uint32_t&, uint32_t&) { return false; }
bool WriteBgra(const std::filesystem::path&, const std::vector<uint8_t>&, uint32_t, uint32_t) { return false; }
bool ScaleBgra(const std::vector<uint8_t>&, uint32_t, uint32_t, std::vector<uint8_t>&, uint32_t, uint32_t) { return false; }
namespace {

uint32_t Crc32(uint32_t crc, const uint8_t* p, size_t n) {
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    crc = ~crc;
    for (size_t i = 0; i < n; i++) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

void Be32(std::vector<uint8_t>& v, uint32_t x) {
    for (int s = 24; s >= 0; s -= 8) v.push_back(uint8_t(x >> s));
}

// one PNG chunk: length, type, data, CRC of type and data
void Chunk(std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& data) {
    Be32(out, uint32_t(data.size()));
    size_t from = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    Be32(out, Crc32(0, out.data() + from, out.size() - from));
}

// 8 bit RGB, no filter, the zlib stream made of stored (uncompressed) deflate blocks: big files, no library
std::vector<uint8_t> EncodePng(const std::vector<uint8_t>& bgra, uint32_t w, uint32_t h) {
    std::vector<uint8_t> raw;
    raw.reserve(size_t(h) * (size_t(w) * 3 + 1));
    for (uint32_t y = 0; y < h; y++) {
        raw.push_back(0);
        const uint8_t* row = bgra.data() + size_t(y) * w * 4;
        for (uint32_t x = 0; x < w; x++) {
            raw.push_back(row[x * 4 + 2]);
            raw.push_back(row[x * 4 + 1]);
            raw.push_back(row[x * 4 + 0]);
        }
    }
    std::vector<uint8_t> z = {0x78, 0x01};
    uint32_t a = 1, b = 0;
    for (uint8_t c : raw) {
        a = (a + c) % 65521;
        b = (b + a) % 65521;
    }
    for (size_t at = 0; at < raw.size() || at == 0;) {
        size_t n = std::min<size_t>(65535, raw.size() - at);
        bool last = at + n >= raw.size();
        z.push_back(last ? 1 : 0);
        z.push_back(uint8_t(n)), z.push_back(uint8_t(n >> 8));
        z.push_back(uint8_t(~n)), z.push_back(uint8_t(~n >> 8));
        z.insert(z.end(), raw.begin() + at, raw.begin() + at + n);
        at += n;
        if (last) break;
    }
    Be32(z, (b << 16) | a);
    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::vector<uint8_t> ihdr;
    Be32(ihdr, w);
    Be32(ihdr, h);
    ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});
    Chunk(png, "IHDR", ihdr);
    Chunk(png, "IDAT", z);
    Chunk(png, "IEND", {});
    return png;
}

}  // namespace

namespace {
std::atomic<int> g_pending_writes{0};
std::atomic<bool> g_closing{false};
}

// shutdown (kernel::Shutdown, Linux only): wait up to 10 s for the screenshot writers still running
void DrainPngWrites() {
    g_closing = true;  // later requests are dropped (WritePngAsync), so the count can only fall
    for (int i = 0; i < 1000 && g_pending_writes.load() > 0; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
}

void WritePngAsync(std::filesystem::path path, std::vector<uint8_t> bgra, uint32_t w, uint32_t h, void (*done)(bool)) {
    g_pending_writes++;
    if (g_closing) {  // after the count went up, so the drain either sees this write or this call sees the flag
        g_pending_writes--;
        LOGE("screenshot: %s dropped, the program is closing", path.c_str());
        return;
    }
    std::thread([path = std::move(path), px = std::move(bgra), w, h, done] {
        std::vector<uint8_t> png = EncodePng(px, w, h);
        bool ok = false;
        if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
            ok = std::fwrite(png.data(), 1, png.size(), f) == png.size();
            ok = std::fclose(f) == 0 && ok;
        }
        if (ok) LOGR("screenshot: %s", path.c_str());
        else LOGE("screenshot: %s not written", path.c_str());
        if (done) done(ok);
        g_pending_writes--;
    }).detach();
}

}  // namespace texturedumper
}  // namespace gpu
