// Android: HLSL to SPIR-V through glslang, behind the same interface as the DXC bridge (dxc_bridge.h), as there is no
// ready Android build of DXC. glslang is built with SPIRV-Tools, which legalises the HLSL output.
#include "dxc_bridge.h"

#include <SPIRV/GlslangToSpv.h>
#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>

#include <cstring>

namespace dxcbridge {

namespace {
// once per process, and safe from the build threads; never finalised (the threads may still run at exit)
bool Ready() {
    static const bool ready = glslang::InitializeProcess();
    return ready;
}
}  // namespace

bool Init(std::string& info) {
    info = std::string("glslang ") + glslang::GetGlslVersionString();
    return Ready();
}

bool CompileSpirv(const std::string& src, const std::string& entry, const std::string& profile, uint32_t texture_binding,
                  uint32_t sampler_binding, std::vector<uint8_t>& out, std::string& errors) {
    if (!Ready()) {
        errors = "glslang did not start";
        return false;
    }
    const EShLanguage stage = profile.rfind("vs", 0) == 0   ? EShLangVertex
                              : profile.rfind("gs", 0) == 0 ? EShLangGeometry
                                                            : EShLangFragment;
    const auto messages = EShMessages(EShMsgSpvRules | EShMsgVulkanRules | EShMsgReadHlsl | EShMsgHlslOffsets);
    glslang::TShader shader(stage);
    const char* text = src.c_str();
    shader.setStrings(&text, 1);
    shader.setSourceEntryPoint(entry.c_str());
    shader.setEntryPoint("main");  // every module's entry point is main, whatever the HLSL calls it
    shader.setEnvInput(glslang::EShSourceHlsl, stage, glslang::EShClientVulkan, 100);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_1);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_3);
    // register space 0 only, as the DXC arguments say
    shader.setShiftBindingForSet(glslang::EResTexture, texture_binding, 0);
    shader.setShiftBindingForSet(glslang::EResSampler, sampler_binding, 0);
    shader.setDxPositionW(true);  // SV_Position.w in pixel shaders as Direct3D gives it
    if (!shader.parse(GetDefaultResources(), 100, false, messages)) {
        errors = shader.getInfoLog();
        return false;
    }
    glslang::TProgram program;
    program.addShader(&shader);
    if (!program.link(messages) || !program.mapIO()) {
        errors = program.getInfoLog();
        return false;
    }
    // a missing entry point is only a warning to glslang
    if (std::strstr(program.getInfoLog(), "Entry point not found")) {
        errors = "no entry point " + entry + ": " + program.getInfoLog();
        return false;
    }
    std::vector<uint32_t> words;
    glslang::SpvOptions options;
    options.disableOptimizer = false;  // legalisation: HLSL passes textures to functions, SPIR-V for Vulkan cannot
    glslang::GlslangToSpv(*program.getIntermediate(stage), words, &options);
    if (words.empty()) {
        errors = "no SPIR-V out";
        return false;
    }
    out.resize(words.size() * sizeof(uint32_t));
    std::memcpy(out.data(), words.data(), out.size());
    return true;
}

}  // namespace dxcbridge
