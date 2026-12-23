#pragma once
// Linux only: what backend_common.h declares of DXGI (the Windows HDR display lookup). There is no DXGI here: the
// types exist so the declarations compile, the lookup itself is Windows only (gpu/backend_common.cpp).
#include "dxgiformat.h"
#include "windows.h"

typedef void* HMONITOR;
struct IDXGIFactory4 {
    unsigned long AddRef() { return 1; }
    unsigned long Release() { return 1; }
};
struct DXGI_OUTPUT_DESC1 {
    HMONITOR Monitor;
    unsigned ColorSpace;
    float MaxLuminance;
};
