#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "gpu/leiasr.h"

#include <windows.h>
#include <d3d12.h>
#include <shlobj.h>

#include <cstring>
#include <exception>
#include <filesystem>
#include <typeindex>
#include <vector>

#include "core/log.h"

// The part of the runtime's C++ interface used here, declared from its ABI (runtime 1.34 and later): the order of the
// virtual functions and of the virtual bases is what makes these calls land, so neither may change.
namespace SR {

class SRContext;  // only ever held by pointer

class IDestroyable {
public:
    virtual void destroy() = 0;
};

class IQueryInterface {
protected:
    virtual void* queryInterface(std::type_index type) = 0;
};

class IWeaverBase1 : virtual IQueryInterface {
public:
    virtual void setWindowHandle(HWND handle) = 0;
    virtual void weave() = 0;
    virtual void enableLateLatching(bool enable) = 0;
    virtual bool isLateLatchingEnabled() const = 0;
    virtual void setShaderSRGBConversion(bool read, bool write) = 0;
    virtual void setLatencyInFrames(uint64_t frames) = 0;
    virtual void setLatency(uint64_t microseconds) = 0;
    virtual uint64_t getLatency() const = 0;
    virtual void getPredictedEyePositions(float left[3], float right[3]) = 0;

protected:
    virtual ~IWeaverBase1() = default;
};

class IDX12Weaver1 : public virtual IDestroyable, public virtual IQueryInterface, public virtual IWeaverBase1 {
public:
    virtual void setInputViewTexture(ID3D12Resource* texture, int width, int height, DXGI_FORMAT format) = 0;
    virtual void setOutputFormat(DXGI_FORMAT format) = 0;
    virtual void setCommandList(ID3D12GraphicsCommandList* list) = 0;
    virtual void setViewport(D3D12_VIEWPORT viewport) = 0;
    virtual void setScissorRect(D3D12_RECT rect) = 0;

protected:
    virtual ~IDX12Weaver1() = default;
};

struct Rect {
    int64_t left, top, right, bottom;
};

class IDisplay : public virtual IQueryInterface {
public:
    virtual bool isValid() const = 0;
    virtual uint64_t identifier() const = 0;
    virtual int getResolutionHeight() const = 0;
    virtual int getResolutionWidth() const = 0;
    virtual int getPhysicalResolutionHeight() const = 0;
    virtual int getPhysicalResolutionWidth() const = 0;
    virtual float getPhysicalSizeHeight() const = 0;
    virtual float getPhysicalSizeWidth() const = 0;
    virtual float getDotPitch() const = 0;
    virtual Rect getLocation() = 0;

protected:
    virtual ~IDisplay() = default;
};

class IDisplayManager : public virtual IQueryInterface {
public:
    virtual IDisplay* getPrimaryActiveSRDisplay() = 0;

protected:
    virtual ~IDisplayManager() = default;
};

}  // namespace SR

namespace leiasr {

namespace {

constexpr int kNonBlockingClient = 5;  // SRContext::NetworkMode: throws when the service does not run
constexpr const wchar_t* kWeaverDll = L"SimulatedRealityDirectX.dll";

using CreateContext = SR::SRContext* (*)(int mode);
using DeleteContext = void (*)(SR::SRContext*);
using InitializeContext = void (*)(SR::SRContext*);  // a member function: this is its one argument
using CreateDx12Weaver = int (*)(SR::SRContext*, ID3D12Device*, HWND, SR::IDX12Weaver1**);
using GetDisplayManager = SR::IDisplayManager* (*)(SR::SRContext&);

struct Runtime {
    CreateContext create = nullptr;
    DeleteContext destroy = nullptr;
    InitializeContext initialize = nullptr;
    CreateDx12Weaver weaver = nullptr;
    GetDisplayManager displays = nullptr;
};

#pragma comment(lib, "shell32.lib")

// the runtime's folder: where the display makers install it, in Program Files, before the one its installer put on
// PATH (a folder anyone may add to)
std::vector<std::filesystem::path> Candidates() {
    std::vector<std::filesystem::path> dirs;
    wchar_t* files = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_ProgramFiles, 0, nullptr, &files))) {
        // LeiaSR's own folder first: its service runs from there, and a display maker's copy beside it may be older
        for (const wchar_t* sub : {L"LeiaSR\\Platform\\bin", L"Acer\\SpatialLabs\\Platform\\bin",
                                   L"Simulated Reality\\Platform\\bin", L"Samsung\\Simulated Reality\\Platform\\bin"})
            dirs.push_back(std::filesystem::path(files) / sub);
    }
    CoTaskMemFree(files);
    wchar_t found[MAX_PATH];
    std::vector<wchar_t> path(GetEnvironmentVariableW(L"PATH", nullptr, 0) + 1);
    GetEnvironmentVariableW(L"PATH", path.data(), DWORD(path.size()));
    DWORD n = SearchPathW(path.data(), kWeaverDll, nullptr, MAX_PATH, found, nullptr);
    if (n && n < MAX_PATH) dirs.push_back(std::filesystem::path(found).parent_path());
    return dirs;
}

// a loaded DLL's file version, "1.34.10.48657", "?" without one
std::string FileVersion(HMODULE m) {
    constexpr size_t kFixedInfo = 40;  // VS_VERSIONINFO: three words and L"VS_VERSION_INFO" come first, then aligned
    HRSRC r = FindResourceW(m, MAKEINTRESOURCEW(VS_VERSION_INFO), RT_VERSION);
    HGLOBAL g = r && SizeofResource(m, r) >= kFixedInfo + sizeof(VS_FIXEDFILEINFO) ? LoadResource(m, r) : nullptr;
    const auto* bytes = g ? static_cast<const uint8_t*>(LockResource(g)) : nullptr;
    VS_FIXEDFILEINFO v{};
    if (bytes) std::memcpy(&v, bytes + kFixedInfo, sizeof(v));
    if (v.dwSignature != VS_FFI_SIGNATURE) return "?";
    return std::to_string(HIWORD(v.dwFileVersionMS)) + "." + std::to_string(LOWORD(v.dwFileVersionMS)) + "." +
           std::to_string(HIWORD(v.dwFileVersionLS)) + "." + std::to_string(LOWORD(v.dwFileVersionLS));
}

// loaded once and kept: the runtime's threads may outlive a context
const Runtime* Load(std::string& error) {
    static Runtime rt;
    if (rt.weaver) return &rt;
    for (const std::filesystem::path& dir : Candidates()) {
        std::error_code ec;
        if (!std::filesystem::exists(dir / kWeaverDll, ec)) continue;
        // its own folder first for the DLLs it needs
        HMODULE dx = LoadLibraryExW((dir / kWeaverDll).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!dx) {
            LOGW("leiasr: %ls did not load, error %lu", (dir / kWeaverDll).c_str(), GetLastError());
            continue;
        }
        HMODULE core = GetModuleHandleW(L"SimulatedRealityCore.dll");
        HMODULE displays = GetModuleHandleW(L"SimulatedRealityDisplays.dll");
        auto get = [](HMODULE m, const char* name) {
            return m ? reinterpret_cast<void*>(GetProcAddress(m, name)) : nullptr;
        };
        Runtime r;
        r.create = reinterpret_cast<CreateContext>(get(core, "?create@SRContext@SR@@SAPEAV12@W4NetworkMode@12@@Z"));
        r.destroy = reinterpret_cast<DeleteContext>(get(core, "?deleteSRContext@SRContext@SR@@SAXPEAV12@@Z"));
        r.initialize = reinterpret_cast<InitializeContext>(get(core, "?initialize@SRContext@SR@@QEAAXXZ"));
        r.weaver = reinterpret_cast<CreateDx12Weaver>(
            get(dx, "?CreateDX12Weaver@SR@@YA?AW4WeaverErrorCode@@PEAVSRContext@1@PEAUID3D12Device@@PEAUHWND__@@"
                    "PEAPEAVIDX12Weaver1@1@@Z"));
        r.displays = reinterpret_cast<GetDisplayManager>(get(displays, "GetDisplayManagerInstance"));
        if (!r.create || !r.destroy || !r.initialize || !r.weaver) {
            LOGW("leiasr: the runtime in %ls is older than 1.34", dir.c_str());
            error = "LeiaSR: the installed runtime is too old, update the display's software";
            continue;
        }
        LOGR("leiasr: runtime %s in %ls", FileVersion(core).c_str(), dir.c_str());
        rt = r;
        return &rt;
    }
    if (error.empty()) error = "LeiaSR: no runtime found, install the 3D display's software";
    return nullptr;
}

class Dx12Weaver final : public Weaver {
public:
    Dx12Weaver(const Runtime& rt, HWND hwnd) : rt_(rt), hwnd_(hwnd) {}
    ~Dx12Weaver() override {
        // the weaver uses the context: it goes first
        try {
            if (weaver_) weaver_->destroy();
        } catch (...) {
            LOGW("leiasr: the weaver failed to close");
        }
        try {
            if (context_) rt_.destroy(context_);
        } catch (...) {
            LOGW("leiasr: the context failed to close");
        }
    }

    bool Init(ID3D12Device* device, std::string& error) {
        try {
            context_ = rt_.create(kNonBlockingClient);
        } catch (...) {
            context_ = nullptr;
        }
        if (!context_) {
            error = "LeiaSR: the Simulated Reality service is not running";
            return false;
        }
        try {
            if (rt_.displays) {
                SR::IDisplayManager* manager = rt_.displays(*context_);
                display_ = manager ? manager->getPrimaryActiveSRDisplay() : nullptr;
                if (display_ && !display_->isValid()) {
                    error = "LeiaSR: no 3D display is connected";
                    return false;
                }
            }
            if (display_) {
                SR::Rect r = display_->getLocation();
                LOGR("leiasr: 3D display at %lld,%lld to %lld,%lld", (long long)r.left, (long long)r.top,
                     (long long)r.right, (long long)r.bottom);
            }
            int code = rt_.weaver(context_, device, hwnd_, &weaver_);
            if (code || !weaver_) {
                LOGE("leiasr: no weaver, error %d", code);
                error = "LeiaSR: the runtime could not start its weaver";
                return false;
            }
            weaver_->setOutputFormat(DXGI_FORMAT_B8G8R8A8_UNORM);
            // the eye positions brought up to date for frames already on their way, where the runtime can: 1.34.10 leaves
            // it off for Direct3D 12
            Guard([&] { weaver_->enableLateLatching(true); });
            CheckLateLatching();
            rt_.initialize(context_);  // after the weaver: it starts the eye tracking the weaver asked for
        } catch (const std::exception& e) {
            LOGE("leiasr: %s", e.what());
            error = "LeiaSR: the runtime failed to start";
            return false;
        } catch (...) {
            error = "LeiaSR: the runtime failed to start";
            return false;
        }
        return true;
    }

    bool SetInput(ID3D12Resource* texture, uint32_t view_w, uint32_t view_h) override {
        return Guard([&] {
            weaver_->setInputViewTexture(texture, int(view_w), int(view_h), DXGI_FORMAT_B8G8R8A8_UNORM);
        });
    }

    // in linear light, as Leia's samples do, the weaver's crosstalk correction takes away the other eye's light in the
    // amount it leaks, and bright edges ghost less
    void SetLinear(bool on) override {
        if (linear_ == int(on)) return;
        // noted only once the runtime took it, so a failed call is tried again at the next weave
        if (Guard([&] { weaver_->setShaderSRGBConversion(on, on); })) {
            linear_ = on;
            LOGR("leiasr: woven %s", on ? "in linear light" : "as gamma encoded values");
        }
    }

    bool Weave(ID3D12GraphicsCommandList* list, uint32_t w, uint32_t h) override {
        return Guard([&] {
            D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
            D3D12_RECT scissor{0, 0, LONG(w), LONG(h)};
            // the weaver reads the list's viewport through these, the list itself needs them too
            list->RSSetViewports(1, &vp);
            list->RSSetScissorRects(1, &scissor);
            weaver_->setCommandList(list);
            weaver_->setViewport(vp);
            weaver_->setScissorRect(scissor);
            weaver_->weave();
            if (++weaves_ % kLatchCheckEvery == 0) CheckLateLatching();
        });
    }

    bool OnDisplay() const override {
        if (!display_) return true;
        try {
            SR::Rect r = display_->getLocation();
            if (r.right <= r.left || r.bottom <= r.top) return true;
            RECT at{LONG(r.left), LONG(r.top), LONG(r.right), LONG(r.bottom)};
            return MonitorFromRect(&at, MONITOR_DEFAULTTONEAREST) == MonitorFromWindow(hwnd_, MONITOR_DEFAULTTONEAREST);
        } catch (...) {
            return true;
        }
    }

private:
    // the runtime decides: it may not have late latching for Direct3D 12, and says it turns it off when it counts too
    // many frames in flight
    void CheckLateLatching() {
        Guard([&] {
            bool on = weaver_->isLateLatchingEnabled();
            if (latching_ == int(on)) return;
            latching_ = on;
            LOGR("leiasr: late latching %s", on ? "on" : "off");
        });
    }

    template <typename F>
    bool Guard(F&& f) {
        try {
            f();
            return true;
        } catch (const std::exception& e) {
            LOGE("leiasr: %s", e.what());
        } catch (...) {
            LOGE("leiasr: the runtime threw");
        }
        return false;
    }

    const Runtime& rt_;
    HWND hwnd_;
    SR::SRContext* context_ = nullptr;
    SR::IDisplay* display_ = nullptr;  // the context's
    SR::IDX12Weaver1* weaver_ = nullptr;
    static constexpr uint64_t kLatchCheckEvery = 60;  // weaves
    uint64_t weaves_ = 0;
    int latching_ = -1;  // as last logged, -1 not yet
    int linear_ = -1;    // as last set, -1 not yet
};

}  // namespace

std::unique_ptr<Weaver> Create(ID3D12Device* device, void* hwnd, std::string& error) {
    const Runtime* rt = Load(error);
    if (!rt) return nullptr;
    auto w = std::make_unique<Dx12Weaver>(*rt, static_cast<HWND>(hwnd));
    if (!w->Init(device, error)) return nullptr;
    return w;
}

}  // namespace leiasr
