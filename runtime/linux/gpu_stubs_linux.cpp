// Linux milestone M1: the Windows only parts of the GPU layer the Vulkan renderer links against.
//  - spirv: DXC's Linux build comes in M2; until then every shader fails to compile with a clear log line, the
//    renderer starts, clears and presents, and draws that need a shader are dropped.
//  - texturedumper: texture packs and dumps are Windows only (WIC); no pack, no dumping.
#include <atomic>

#include "core/log.h"
#include "gpu/spirv.h"
#include "gpu/texturedumper.h"

namespace gpu {

Microsoft::WRL::ComPtr<ID3DBlob> CompileSpirv(const std::string&, const std::string&, const std::string&,
                                              std::string& errors) {
    static std::atomic<bool> told{false};
    if (!told.exchange(true)) LOGE("spirv: no DXC on Linux yet (milestone M2): shaders do not compile, draws are dropped");
    errors = "no DXC on this platform";
    return nullptr;
}

namespace texturedumper {

bool Update() { return false; }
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
void WritePngAsync(std::filesystem::path, std::vector<uint8_t>, uint32_t, uint32_t, void (*done)(bool)) {
    if (done) done(false);
}

}  // namespace texturedumper
}  // namespace gpu
