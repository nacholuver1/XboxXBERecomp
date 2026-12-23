#pragma once
// Linux only: the Direct3D names the shared GPU sources (backend_common, shader_builds, spirv, vulkan) still use for
// shader blobs and primitive topologies. Shaped after falk/crimson-skies-hrr-nx (MIT) sdk/harness/compat/.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "dxgiformat.h"

enum D3D_PRIMITIVE_TOPOLOGY : unsigned {
    D3D_PRIMITIVE_TOPOLOGY_UNDEFINED = 0,
    D3D_PRIMITIVE_TOPOLOGY_POINTLIST = 1,
    D3D_PRIMITIVE_TOPOLOGY_LINELIST = 2,
    D3D_PRIMITIVE_TOPOLOGY_LINESTRIP = 3,
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST = 4,
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP = 5,
};

// a reference counted byte buffer: what the Windows shader compilers hand back
struct ID3DBlob {
    unsigned long AddRef() { return ++refs_; }
    unsigned long Release() {
        unsigned long n = --refs_;
        if (!n) delete this;
        return n;
    }
    void* GetBufferPointer() { return data_.data(); }
    size_t GetBufferSize() const { return data_.size(); }
    // a new blob holding a copy of the bytes, one reference
    static ID3DBlob* Create(const void* bytes, size_t size) {
        auto* b = new ID3DBlob;
        b->data_.resize(size);
        if (size) std::memcpy(b->data_.data(), bytes, size);
        return b;
    }

private:
    ID3DBlob() = default;
    ~ID3DBlob() = default;
    std::atomic<unsigned long> refs_{1};
    std::vector<uint8_t> data_;
};
