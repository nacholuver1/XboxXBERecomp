#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "gpu/xr.h"

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#define XR_USE_GRAPHICS_API_D3D12
#define XR_USE_PLATFORM_WIN32
#include "third_party/openxr/openxr.h"
#include "third_party/openxr/openxr_platform.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "app/app.h"
#include "core/log.h"

using Microsoft::WRL::ComPtr;

namespace xr {
namespace {

constexpr int kSets = 4;  // newest, newest finished, being read by the headset thread, and one free to write
constexpr DXGI_FORMAT kMailboxFormat = DXGI_FORMAT_B8G8R8A8_UNORM;
constexpr DXGI_FORMAT kSwapFormats[] = {DXGI_FORMAT_B8G8R8A8_UNORM_SRGB};  // the pictures are display-encoded

// the loader's functions, taken from xrGetInstanceProcAddr
struct Api {
    PFN_xrGetInstanceProcAddr getProc = nullptr;
    PFN_xrCreateInstance CreateInstance = nullptr;
    PFN_xrDestroyInstance DestroyInstance = nullptr;
    PFN_xrGetInstanceProperties GetInstanceProperties = nullptr;
    PFN_xrGetSystem GetSystem = nullptr;
    PFN_xrCreateSession CreateSession = nullptr;
    PFN_xrDestroySession DestroySession = nullptr;
    PFN_xrBeginSession BeginSession = nullptr;
    PFN_xrEndSession EndSession = nullptr;
    PFN_xrRequestExitSession RequestExitSession = nullptr;
    PFN_xrPollEvent PollEvent = nullptr;
    PFN_xrCreateReferenceSpace CreateReferenceSpace = nullptr;
    PFN_xrDestroySpace DestroySpace = nullptr;
    PFN_xrLocateSpace LocateSpace = nullptr;
    PFN_xrEnumerateSwapchainFormats EnumerateSwapchainFormats = nullptr;
    PFN_xrCreateSwapchain CreateSwapchain = nullptr;
    PFN_xrDestroySwapchain DestroySwapchain = nullptr;
    PFN_xrEnumerateSwapchainImages EnumerateSwapchainImages = nullptr;
    PFN_xrAcquireSwapchainImage AcquireSwapchainImage = nullptr;
    PFN_xrWaitSwapchainImage WaitSwapchainImage = nullptr;
    PFN_xrReleaseSwapchainImage ReleaseSwapchainImage = nullptr;
    PFN_xrWaitFrame WaitFrame = nullptr;
    PFN_xrBeginFrame BeginFrame = nullptr;
    PFN_xrEndFrame EndFrame = nullptr;
    PFN_xrGetD3D12GraphicsRequirementsKHR GetD3D12Requirements = nullptr;
};

template <class T>
bool Fetch(const Api& a, XrInstance inst, const char* name, T& fn) {
    PFN_xrVoidFunction f = nullptr;
    if (XR_FAILED(a.getProc(inst, name, &f)) || !f) return false;
    fn = reinterpret_cast<T>(f);
    return true;
}

struct Quat {
    float x, y, z, w;
};

class Impl;
std::mutex g_mu;  // guards g_active and g_exiting; held while StopForExit closes the session
Impl* g_active = nullptr;
bool g_exiting = false;

class Impl final : public Output {
public:
    ~Impl() override {
        {
            std::lock_guard lock(g_mu);  // waits for a StopForExit that is using this object
            if (g_active == this) g_active = nullptr;
        }
        Shutdown();
    }

    bool Start(ID3D12Device* device, std::string& error);

    bool Acquire(Slot& slot) override {
        if (!Alive()) return false;
        std::lock_guard lock(mu_);
        // keep the newest picture and the newest finished one: the headset thread may need either
        int keep = -1;
        for (int i = 0; i < kSets; i++)
            if (sets_[i].seq && !sets_[i].writing && Finished(sets_[i]) && (keep < 0 || sets_[i].seq > sets_[keep].seq)) keep = i;
        int pick = -1;
        for (int i = 0; i < kSets; i++) {  // the oldest set that nothing needs
            if (i == latest_ || i == reading_ || i == keep || sets_[i].writing) continue;
            if (pick < 0 || sets_[i].seq < sets_[pick].seq) pick = i;
        }
        if (pick >= 0) {
            int i = pick;
            sets_[i].writing = true;
            slot.set = i;
            slot.eye[0] = sets_[i].eye[0].Get();
            slot.eye[1] = sets_[i].eye[1].Get();
            slot.wait_fence = xr_fence_.Get();
            slot.wait_value = sets_[i].last_read;
            return true;
        }
        return false;
    }

    void Commit(const Slot& slot, ID3D12Fence* game_fence, uint64_t value) override {
        if (slot.set < 0) return;
        std::lock_guard lock(mu_);
        sets_[slot.set].game_fence = game_fence;
        sets_[slot.set].game_value = value;
        sets_[slot.set].seq = ++published_;
        sets_[slot.set].writing = false;
        latest_ = slot.set;
    }

    // the game is about to relaunch: end the session with a bound on the wait, then the process exits whatever happens
    void CloseBounded() {
        quit_ = true;
        for (int i = 0; i < 300 && !loop_done_; i++) Sleep(10);
        if (!loop_done_) {
            LOGW("xr: the headset thread did not stop in time");
            return;
        }
        Shutdown();
    }

    bool Alive() const override { return running_.load() && !failed_.load(); }
    void Recenter() override { recenter_ = true; }
    const std::string& RuntimeName() const override { return runtime_; }

private:
    struct Set {
        ComPtr<ID3D12Resource> eye[2];
        ID3D12Fence* game_fence = nullptr;
        uint64_t game_value = 0;
        uint64_t last_read = 0;  // xr_fence_ value after the headset thread's last read
        uint64_t seq = 0;        // publication number, 0 = never written
        bool writing = false;    // handed to the game thread, not committed yet
    };
    static bool Finished(const Set& s) {
        if (!s.game_fence) return true;
        uint64_t done = s.game_fence->GetCompletedValue();
        return done != ~0ull && done >= s.game_value;
    }
    struct Eye {
        XrSwapchain chain = XR_NULL_HANDLE;
        std::vector<XrSwapchainImageD3D12KHR> images;
    };

    void Shutdown();
    bool MakeSwapchains(std::string& error);
    void Loop();
    void HandleEvents();
    bool Frame();
    void PlaceScreen(XrTime time);
    bool WaitXrFence(uint64_t value);
    bool WaitImage(XrSwapchain chain);

    HMODULE dll_ = nullptr;
    Api api_;
    XrInstance instance_ = XR_NULL_HANDLE;
    XrSystemId system_ = XR_NULL_SYSTEM_ID;
    XrSession session_ = XR_NULL_HANDLE;
    XrSpace local_ = XR_NULL_HANDLE, view_ = XR_NULL_HANDLE;
    bool session_running_ = false;
    Eye eyes_[2];
    DXGI_FORMAT swap_format_ = DXGI_FORMAT_UNKNOWN;
    std::string runtime_;

    ComPtr<ID3D12Device> dev_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12CommandAllocator> alloc_;
    ComPtr<ID3D12GraphicsCommandList> list_;
    ComPtr<ID3D12Fence> xr_fence_;
    uint64_t xr_value_ = 0;
    HANDLE xr_event_ = nullptr;

    std::mutex mu_;
    Set sets_[kSets];
    int latest_ = -1, reading_ = -1;
    uint64_t published_ = 0, submitted_ = 0, frames_ = 0, not_ready_ = 0, displayed_seq_ = 0;
    bool have_picture_ = false;  // both swapchains hold a released picture the compositor can show again

    XrPosef pose_{{0, 0, 0, 1}, {0, 0, -2.5f}};
    bool placed_ = false;
    std::atomic<bool> recenter_{true};

    std::thread thread_;
    std::atomic<bool> quit_{false}, running_{false}, failed_{false}, loop_done_{false};
    std::mutex shutdown_mu_;
    bool down_ = false;
};

std::string Str(const char* s) { return s ? s : ""; }

bool Impl::Start(ID3D12Device* device, std::string& error) {
    dev_ = device;
    std::wstring path = (app::ExeDir() / "openxr_loader.dll").wstring();
    dll_ = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!dll_) dll_ = LoadLibraryW(L"openxr_loader.dll");
    if (!dll_) {
        error = "VR: openxr_loader.dll was not found next to the game";
        return false;
    }
    api_.getProc = reinterpret_cast<PFN_xrGetInstanceProcAddr>(GetProcAddress(dll_, "xrGetInstanceProcAddr"));
    if (!api_.getProc || !Fetch(api_, XR_NULL_HANDLE, "xrCreateInstance", api_.CreateInstance)) {
        error = "VR: openxr_loader.dll is not a usable OpenXR loader";
        return false;
    }

    const char* ext[] = {XR_KHR_D3D12_ENABLE_EXTENSION_NAME};
    XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
    std::strncpy(ci.applicationInfo.applicationName, "Crimson Skies", XR_MAX_APPLICATION_NAME_SIZE - 1);
    ci.applicationInfo.applicationVersion = 1;
    std::strncpy(ci.applicationInfo.engineName, "XboxXBERecomp", XR_MAX_ENGINE_NAME_SIZE - 1);
    ci.applicationInfo.apiVersion = XR_API_VERSION_1_0;
    ci.enabledExtensionCount = 1;
    ci.enabledExtensionNames = ext;
    XrResult r = api_.CreateInstance(&ci, &instance_);
    if (XR_FAILED(r)) {
        error = "VR: no OpenXR runtime is active (in the Meta Horizon Link app: Settings, General, set it as the OpenXR runtime; "
                "or start SteamVR)";
        LOGW("xr: xrCreateInstance failed, %d", int(r));
        return false;
    }
#define GET(n)                                                                                              \
    if (!Fetch(api_, instance_, "xr" #n, api_.n)) {                                                         \
        error = "VR: the OpenXR runtime lacks xr" #n;                                                       \
        return false;                                                                                       \
    }
    GET(DestroyInstance) GET(GetInstanceProperties) GET(GetSystem) GET(CreateSession) GET(DestroySession)
    GET(BeginSession) GET(EndSession) GET(RequestExitSession) GET(PollEvent) GET(CreateReferenceSpace) GET(DestroySpace) GET(LocateSpace)
    GET(EnumerateSwapchainFormats) GET(CreateSwapchain) GET(DestroySwapchain) GET(EnumerateSwapchainImages)
    GET(AcquireSwapchainImage) GET(WaitSwapchainImage) GET(ReleaseSwapchainImage) GET(WaitFrame) GET(BeginFrame) GET(EndFrame)
#undef GET
    if (!Fetch(api_, instance_, "xrGetD3D12GraphicsRequirementsKHR", api_.GetD3D12Requirements)) {
        error = "VR: the OpenXR runtime does not support Direct3D 12";
        return false;
    }
    XrInstanceProperties props{XR_TYPE_INSTANCE_PROPERTIES};
    if (XR_SUCCEEDED(api_.GetInstanceProperties(instance_, &props))) runtime_ = Str(props.runtimeName);
    LOGR("xr: runtime %s", runtime_.c_str());

    XrSystemGetInfo sgi{XR_TYPE_SYSTEM_GET_INFO};
    sgi.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    r = api_.GetSystem(instance_, &sgi, &system_);
    if (XR_FAILED(r)) {
        error = "VR: no headset found (is it on and linked to the PC?)";
        LOGW("xr: xrGetSystem failed, %d", int(r));
        return false;
    }
    XrGraphicsRequirementsD3D12KHR req{XR_TYPE_GRAPHICS_REQUIREMENTS_D3D12_KHR};
    if (XR_FAILED(api_.GetD3D12Requirements(instance_, system_, &req))) {
        error = "VR: the headset's Direct3D 12 requirements could not be read";
        return false;
    }
    D3D12_FEATURE_DATA_FEATURE_LEVELS fl{};
    fl.NumFeatureLevels = 1;
    fl.pFeatureLevelsRequested = &req.minFeatureLevel;
    if (FAILED(dev_->CheckFeatureSupport(D3D12_FEATURE_FEATURE_LEVELS, &fl, sizeof fl)) ||
        fl.MaxSupportedFeatureLevel < req.minFeatureLevel) {
        error = "VR: the graphics card is too old for the headset's runtime";
        return false;
    }
    LUID luid = dev_->GetAdapterLuid();
    if (luid.LowPart != req.adapterLuid.LowPart || luid.HighPart != req.adapterLuid.HighPart) {
        error = "VR: the headset is on another graphics card than the game's";
        return false;
    }

    D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
    if (FAILED(dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_))) ||
        FAILED(dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc_))) ||
        FAILED(dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc_.Get(), nullptr, IID_PPV_ARGS(&list_))) ||
        FAILED(dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&xr_fence_)))) {
        error = "VR: Direct3D 12 objects for the headset could not be made";
        return false;
    }
    list_->Close();
    xr_event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);

    XrGraphicsBindingD3D12KHR gb{XR_TYPE_GRAPHICS_BINDING_D3D12_KHR};
    gb.device = dev_.Get();
    gb.queue = queue_.Get();
    XrSessionCreateInfo sci{XR_TYPE_SESSION_CREATE_INFO};
    sci.next = &gb;
    sci.systemId = system_;
    r = api_.CreateSession(instance_, &sci, &session_);
    if (XR_FAILED(r)) {
        error = "VR: the headset session could not be started";
        LOGW("xr: xrCreateSession failed, %d", int(r));
        return false;
    }
    XrReferenceSpaceCreateInfo rs{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
    rs.poseInReferenceSpace = {{0, 0, 0, 1}, {0, 0, 0}};
    rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
    if (XR_FAILED(api_.CreateReferenceSpace(session_, &rs, &local_))) {
        error = "VR: the headset's room space could not be made";
        return false;
    }
    rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_VIEW;
    if (XR_FAILED(api_.CreateReferenceSpace(session_, &rs, &view_))) {
        error = "VR: the headset's view space could not be made";
        return false;
    }
    if (!MakeSwapchains(error)) return false;

    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td{};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = kEyeWidth;
    td.Height = kEyeHeight;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = kMailboxFormat;
    td.SampleDesc.Count = 1;
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
    for (Set& s : sets_)
        for (auto& e : s.eye)
            if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                     IID_PPV_ARGS(&e)))) {
                error = "VR: the pictures for the headset could not be allocated";
                return false;
            }

    running_ = true;
    thread_ = std::thread([this] { Loop(); });
    return true;
}

bool Impl::MakeSwapchains(std::string& error) {
    uint32_t n = 0;
    api_.EnumerateSwapchainFormats(session_, 0, &n, nullptr);
    std::vector<int64_t> formats(n);
    if (XR_FAILED(api_.EnumerateSwapchainFormats(session_, n, &n, formats.data()))) {
        error = "VR: the headset's picture formats could not be read";
        return false;
    }
    for (DXGI_FORMAT want : kSwapFormats) {
        for (int64_t f : formats)
            if (f == int64_t(want)) swap_format_ = want;
        if (swap_format_ != DXGI_FORMAT_UNKNOWN) break;
    }
    if (swap_format_ == DXGI_FORMAT_UNKNOWN) {
        error = "VR: the headset does not take sRGB BGRA pictures (not supported yet)";
        LOGW("xr: no sRGB BGRA8 swapchain format among %u offered", n);
        return false;
    }
    for (Eye& e : eyes_) {
        XrSwapchainCreateInfo sc{XR_TYPE_SWAPCHAIN_CREATE_INFO};
        sc.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT |
                        XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT;
        sc.format = int64_t(swap_format_);
        sc.sampleCount = 1;
        sc.width = kEyeWidth;
        sc.height = kEyeHeight;
        sc.faceCount = 1;
        sc.arraySize = 1;
        sc.mipCount = 1;
        if (XR_FAILED(api_.CreateSwapchain(session_, &sc, &e.chain))) {
            error = "VR: the headset's picture buffers could not be made";
            return false;
        }
        uint32_t count = 0;
        if (XR_FAILED(api_.EnumerateSwapchainImages(e.chain, 0, &count, nullptr)) || count == 0) {
            error = "VR: the headset's picture buffers could not be counted";
            return false;
        }
        e.images.assign(count, XrSwapchainImageD3D12KHR{XR_TYPE_SWAPCHAIN_IMAGE_D3D12_KHR});
        if (XR_FAILED(api_.EnumerateSwapchainImages(
                e.chain, count, &count, reinterpret_cast<XrSwapchainImageBaseHeader*>(e.images.data())))) {
            error = "VR: the headset's picture buffers could not be read";
            return false;
        }
    }
    return true;
}

void Impl::HandleEvents() {
    for (;;) {
        XrEventDataBuffer ev{XR_TYPE_EVENT_DATA_BUFFER};
        XrResult pr = api_.PollEvent(instance_, &ev);
        if (pr == XR_EVENT_UNAVAILABLE) break;
        if (XR_FAILED(pr)) {
            failed_ = true;
            break;
        }
        if (ev.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
            auto* s = reinterpret_cast<XrEventDataSessionStateChanged*>(&ev);
            LOGR("xr: session state %d", int(s->state));
            if (s->state == XR_SESSION_STATE_READY && !session_running_) {
                XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
                bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                if (XR_SUCCEEDED(api_.BeginSession(session_, &bi))) session_running_ = true;
                else failed_ = true;
            } else if (s->state == XR_SESSION_STATE_STOPPING && session_running_) {
                api_.EndSession(session_);
                session_running_ = false;
            } else if (s->state == XR_SESSION_STATE_EXITING || s->state == XR_SESSION_STATE_LOSS_PENDING) {
                failed_ = true;
            }
        } else if (ev.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) {
            failed_ = true;
        }
    }
}

// the screen goes in front of where the head looks now, upright and facing the player
void Impl::PlaceScreen(XrTime time) {
    XrSpaceLocation loc{XR_TYPE_SPACE_LOCATION};
    if (XR_FAILED(api_.LocateSpace(view_, local_, time, &loc))) return;
    constexpr XrSpaceLocationFlags kNeed = XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
    if ((loc.locationFlags & kNeed) != kNeed) return;
    const XrQuaternionf q = loc.pose.orientation;
    // where the head looks, on the floor plane
    float fx = -2.0f * (q.x * q.z + q.w * q.y), fz = -(1.0f - 2.0f * (q.x * q.x + q.y * q.y));
    float len = std::sqrt(fx * fx + fz * fz);
    if (len < 1e-3f) return;  // looking straight up or down: keep the last place
    fx /= len;
    fz /= len;
    float dist = float(std::max(app::Get().xr_distance, 50u)) / 100.0f;
    float yaw = std::atan2(-fx, -fz);  // the screen's normal points back at the player
    pose_.orientation = {0, std::sin(yaw / 2), 0, std::cos(yaw / 2)};
    pose_.position = {loc.pose.position.x + fx * dist, loc.pose.position.y, loc.pose.position.z + fz * dist};
    placed_ = true;
}

// true only when the headset queue has really finished value (a timeout or a removed device is not completion)
bool Impl::WaitXrFence(uint64_t value) {
    for (int tries = 0; tries < 5; tries++) {
        uint64_t done = xr_fence_->GetCompletedValue();
        if (done == ~0ull) return false;  // device removed
        if (done >= value) return true;
        if (!xr_event_ || FAILED(xr_fence_->SetEventOnCompletion(value, xr_event_))) return false;
        WaitForSingleObject(xr_event_, 1000);
    }
    uint64_t done = xr_fence_->GetCompletedValue();
    return done != ~0ull && done >= value;
}

// a swapchain image's wait, in slices so that a shutdown is not stuck behind a runtime that never answers
bool Impl::WaitImage(XrSwapchain chain) {
    for (int i = 0; i < 100; i++) {
        XrSwapchainImageWaitInfo wait{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
        wait.timeout = 100 * 1000 * 1000;  // ns
        XrResult r = api_.WaitSwapchainImage(chain, &wait);
        if (r == XR_SUCCESS) return true;
        if (r != XR_TIMEOUT_EXPIRED || quit_) return false;
    }
    return false;
}

// one headset frame: the newest pair (again, when the game has made no new one) into the swapchains, as two quads
bool Impl::Frame() {
    XrFrameState fs{XR_TYPE_FRAME_STATE};
    XrFrameWaitInfo wi{XR_TYPE_FRAME_WAIT_INFO};
    if (XR_FAILED(api_.WaitFrame(session_, &wi, &fs))) return false;
    XrFrameBeginInfo bi{XR_TYPE_FRAME_BEGIN_INFO};
    if (XR_FAILED(api_.BeginFrame(session_, &bi))) return false;

    if (recenter_.exchange(false)) placed_ = false;
    if (!placed_) PlaceScreen(fs.predictedDisplayTime);

    XrCompositionLayerQuad quads[2];
    const XrCompositionLayerBaseHeader* layers[2];
    uint32_t layer_count = 0;

    // the newest picture the game has finished (never wait on the GPU for an unfinished one: late frames darken the
    // headset); with none newer than the one shown, the released swapchain pictures are shown again
    int set = -1;
    ID3D12Fence* gf = nullptr;
    uint64_t gv = 0, selected_seq = 0;
    {
        std::lock_guard lock(mu_);
        for (int i = 0; i < kSets; i++) {
            const Set& c = sets_[i];
            if (c.writing || c.seq <= displayed_seq_ || !Finished(c)) continue;
            if (set < 0 || c.seq > sets_[set].seq) set = i;
        }
        if (set >= 0) {
            reading_ = set;
            gf = sets_[set].game_fence;
            gv = sets_[set].game_value;
            selected_seq = sets_[set].seq;
        }
    }
    // the allocator is reused: never reset it while the last copy may still run
    uint64_t xr_done = xr_fence_->GetCompletedValue();
    if (xr_done == ~0ull) failed_ = true;  // device removed
    bool xr_idle = xr_done != ~0ull && xr_done >= xr_value_;
    if (set >= 0 && (!xr_idle || !fs.shouldRender || !placed_ || failed_)) {
        std::lock_guard lock(mu_);
        reading_ = -1;
        set = -1;
    }
    if (set < 0) not_ready_++;
    if (set >= 0) {
        bool ok = SUCCEEDED(alloc_->Reset()) && SUCCEEDED(list_->Reset(alloc_.Get(), nullptr));
        uint32_t idx[2] = {};
        for (int i = 0; i < 2 && ok; i++) {
            ok = XR_SUCCEEDED(api_.AcquireSwapchainImage(eyes_[i].chain, nullptr, &idx[i])) && WaitImage(eyes_[i].chain);
            if (!ok) break;
            ID3D12Resource* img = eyes_[i].images[idx[i]].texture;
            D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
            b.Transition.pResource = img;
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
            list_->ResourceBarrier(1, &b);
            D3D12_TEXTURE_COPY_LOCATION dl{img, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
            D3D12_TEXTURE_COPY_LOCATION sl{sets_[set].eye[i].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
            list_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
            std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            list_->ResourceBarrier(1, &b);
        }
        ok = ok && SUCCEEDED(list_->Close());
        if (ok && gf) ok = SUCCEEDED(queue_->Wait(gf, gv));  // the game's copy into this set has run
        if (ok) {
            ID3D12CommandList* l[] = {list_.Get()};
            queue_->ExecuteCommandLists(1, l);
            ok = SUCCEEDED(queue_->Signal(xr_fence_.Get(), xr_value_ + 1));
            if (ok) xr_value_++;
        }
        {
            std::lock_guard lock(mu_);
            if (ok) sets_[set].last_read = xr_value_;  // the game waits for it: only once it is really queued
            reading_ = -1;
        }
        bool released = ok;
        for (int i = 0; i < 2 && ok; i++) released = XR_SUCCEEDED(api_.ReleaseSwapchainImage(eyes_[i].chain, nullptr)) && released;
        if (ok && released) {
            displayed_seq_ = selected_seq;
            have_picture_ = true;
            submitted_++;
        } else {
            failed_ = true;
        }
    }
    if (have_picture_ && fs.shouldRender && placed_) {
        float w = float(std::max(app::Get().xr_screen_width, 50u)) / 100.0f;
        float h = w * float(kEyeHeight) / float(kEyeWidth);
        for (int i = 0; i < 2; i++) {
            XrCompositionLayerQuad& q = quads[i];
            q = {XR_TYPE_COMPOSITION_LAYER_QUAD};
            q.space = local_;
            q.eyeVisibility = i ? XR_EYE_VISIBILITY_RIGHT : XR_EYE_VISIBILITY_LEFT;
            q.subImage.swapchain = eyes_[i].chain;
            q.subImage.imageRect = {{0, 0}, {int32_t(kEyeWidth), int32_t(kEyeHeight)}};
            q.pose = pose_;
            q.size = {w, h};
            layers[layer_count++] = reinterpret_cast<XrCompositionLayerBaseHeader*>(&q);
        }
    }
    XrFrameEndInfo ei{XR_TYPE_FRAME_END_INFO};
    ei.displayTime = fs.predictedDisplayTime;
    ei.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
    ei.layerCount = layer_count;
    ei.layers = layers;
    if (XR_FAILED(api_.EndFrame(session_, &ei))) return false;
    frames_++;
    return true;
}

void Impl::Loop() {
    auto last_log = std::chrono::steady_clock::now();
    auto exit_asked = std::chrono::steady_clock::time_point{};
    while (!failed_) {
        HandleEvents();
        if (quit_) {  // leave the session the way the runtime expects: exit requested, STOPPING, ended
            if (!session_running_) break;
            auto now = std::chrono::steady_clock::now();
            if (exit_asked == std::chrono::steady_clock::time_point{}) {
                api_.RequestExitSession(session_);
                exit_asked = now;
            } else if (now - exit_asked > std::chrono::milliseconds(1500)) {
                break;
            }
        }
        if (!session_running_) {
            Sleep(10);
            continue;
        }
        if (!Frame()) {
            failed_ = true;
            break;
        }
        auto now = std::chrono::steady_clock::now();
        if (now - last_log > std::chrono::seconds(5)) {
            last_log = now;
            uint64_t pub;
            {
                std::lock_guard lock(mu_);
                pub = published_;
            }
            LOGR("xr: headset frames %llu, pictures published %llu, shown new %llu, frames with no new picture %llu",
                 (unsigned long long)frames_, (unsigned long long)pub, (unsigned long long)submitted_,
                 (unsigned long long)not_ready_);
        }
    }
    running_ = false;
    LOGR("xr: headset loop ended (%s)", failed_ ? "failed" : "stopped");
    loop_done_ = true;
}

void Impl::Shutdown() {
    std::lock_guard sl(shutdown_mu_);  // a second caller waits for the first to finish
    if (down_) return;
    down_ = true;
    quit_ = true;
    if (thread_.joinable()) thread_.join();
    // the headset thread is gone: what its queue ran is done once its fence is. Without that proof the swapchains,
    // session and textures stay (a leak is better than a queued copy into destroyed buffers)
    bool idle = !xr_fence_ || xr_value_ == 0 || WaitXrFence(xr_value_);
    if (!idle) {
        LOGW("xr: the headset's last copy did not finish, its buffers are kept");
        return;
    }
    if (api_.DestroyInstance && api_.DestroySession && api_.DestroySpace && api_.DestroySwapchain) {
        for (Eye& e : eyes_)
            if (e.chain) api_.DestroySwapchain(e.chain);
        if (view_) api_.DestroySpace(view_);
        if (local_) api_.DestroySpace(local_);
        if (session_) api_.DestroySession(session_);
        if (instance_) api_.DestroyInstance(instance_);
    }
    if (xr_event_) CloseHandle(xr_event_);
    // the loader stays loaded: the runtime's own threads may outlive the instance
}

}  // namespace

std::unique_ptr<Output> Create(ID3D12Device* device, std::string& error) {
    {
        std::lock_guard lock(g_mu);
        if (g_exiting) {
            error = "VR: the game is restarting";
            return nullptr;
        }
    }
    auto out = std::make_unique<Impl>();  // started outside the lock: a failed one is destroyed (and takes the lock) here
    if (!out->Start(device, error)) return nullptr;
    std::lock_guard lock(g_mu);
    if (g_exiting) {
        error = "VR: the game is restarting";
        return nullptr;
    }
    g_active = out.get();
    return out;
}

void StopForExit() {
    std::lock_guard lock(g_mu);
    g_exiting = true;  // no session is opened after this
    if (g_active) {
        LOGR("xr: headset closed for a relaunch");
        g_active->CloseBounded();
    }
}

}  // namespace xr
