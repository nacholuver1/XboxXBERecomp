// Linux milestone M2: HLSL to SPIR-V through DXC's libdxcompiler.so (see dxc_bridge.h). The arguments are those of the
// Windows wrapper, gpu/spirv.cpp.
#include "dxc_bridge.h"

#include <dlfcn.h>

#include <cstdlib>
#include <iterator>
#include <mutex>

#include <dxc/dxcapi.h>

#ifdef __APPLE__
#define XBE_DXC_LIB "libdxcompiler.dylib"
#else
#define XBE_DXC_LIB "libdxcompiler.so"
#endif

namespace dxcbridge {

namespace {

struct Loaded {
    DxcCreateInstanceProc create = nullptr;
    std::string info;
};

const Loaded& Load() {
    static const Loaded loaded = [] {
        Loaded l;
        std::vector<std::string> tries;
        if (const char* dir = std::getenv("XBE_DXC_DIR"); dir && *dir) tries.push_back(std::string(dir) + "/" XBE_DXC_LIB);
#ifdef XBE_DXC_DEFAULT_DIR
        tries.push_back(std::string(XBE_DXC_DEFAULT_DIR) + "/" XBE_DXC_LIB);
#endif
        tries.push_back(XBE_DXC_LIB);
        std::string failures;
        for (const std::string& path : tries) {
            void* lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!lib) {
                const char* e = dlerror();
                failures += path + ": " + (e ? e : "failed") + "; ";
                continue;
            }
            if (void* sym = dlsym(lib, "DxcCreateInstance")) {
                l.create = reinterpret_cast<DxcCreateInstanceProc>(sym);
                l.info = path;
                return l;
            }
            failures += path + ": no DxcCreateInstance; ";
            dlclose(lib);
        }
        l.info = XBE_DXC_LIB " not found (" + failures + "set XBE_DXC_DIR to the folder holding it)";
        return l;
    }();
    return loaded;
}

}  // namespace

bool Init(std::string& info) {
    const Loaded& l = Load();
    info = l.info;
    return l.create != nullptr;
}

bool CompileSpirv(const std::string& src, const std::string& entry, const std::string& profile, uint32_t texture_binding,
                  uint32_t sampler_binding, std::vector<uint8_t>& out, std::string& errors) {
    const Loaded& l = Load();
    // a compiler is not to be shared between threads: one per build thread
    thread_local CComPtr<IDxcCompiler3> compiler;
    if (!compiler && (!l.create || FAILED(l.create(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler))))) {
        errors = l.create ? "DxcCreateInstance failed" : l.info;
        return false;
    }
    auto wide = [](const std::string& s) { return std::wstring(s.begin(), s.end()); };
    std::wstring target = wide(profile);
    std::wstring main = wide(entry);
    std::wstring textures = std::to_wstring(texture_binding);
    std::wstring samplers = std::to_wstring(sampler_binding);
    // HLSL 2018 reads vectors in && and ?: as the Direct3D compiler does; SV_Position.w in pixel shaders as 1 / w;
    // every module's entry point is main, whatever the HLSL calls it
    LPCWSTR args[] = {L"-spirv", L"-T", target.c_str(), L"-E", main.c_str(), L"-HV", L"2018",
                      L"-fspv-target-env=vulkan1.1", L"-fspv-entrypoint-name=main", L"-fvk-use-dx-position-w",
                      L"-fvk-b-shift", L"0", L"0", L"-fvk-t-shift", textures.c_str(), L"0",
                      L"-fvk-s-shift", samplers.c_str(), L"0"};
    DxcBuffer buf{src.data(), src.size(), DXC_CP_UTF8};
    CComPtr<IDxcResult> result;
    HRESULT status = E_FAIL;
    HRESULT hr = compiler->Compile(&buf, args, UINT32(std::size(args)), nullptr, IID_PPV_ARGS(&result));
    if (SUCCEEDED(hr) && result) result->GetStatus(&status);
    if (FAILED(status)) {
        CComPtr<IDxcBlobUtf8> err;
        if (result) result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&err), nullptr);
        errors = err && err->GetStringLength() ? err->GetStringPointer() : "no compiler output";
        return false;
    }
    CComPtr<IDxcBlob> spirv;
    result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&spirv), nullptr);
    if (!spirv || spirv->GetBufferSize() == 0) {
        errors = "no SPIR-V out";
        return false;
    }
    const uint8_t* p = static_cast<const uint8_t*>(spirv->GetBufferPointer());
    out.assign(p, p + spirv->GetBufferSize());
    return true;
}

}  // namespace dxcbridge