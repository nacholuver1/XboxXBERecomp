// Linux milestone M2: the DXC bridge. Compiled WITHOUT the runtime's Windows shims (it includes DXC's own WinAdapter.h,
// which defines its own HRESULT, BOOL and DWORD) and talks to the rest of the runtime in plain C++ types only.
// DXC's Linux build (libdxcompiler.so) is opened at run time: XBE_DXC_DIR (a folder), else the folder the build baked in
// (XBE_DXC_DEFAULT_DIR from cmake), else the system's search path.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace dxcbridge {

// opens the library once; true when DxcCreateInstance is there. `info` says where it came from, or why it failed
bool Init(std::string& info);

// HLSL to SPIR-V with the arguments the Windows wrapper (gpu/spirv.cpp) passes; false with DXC's own error text
bool CompileSpirv(const std::string& src, const std::string& entry, const std::string& profile, uint32_t texture_binding,
                  uint32_t sampler_binding, std::vector<uint8_t>& out, std::string& errors);

}  // namespace dxcbridge