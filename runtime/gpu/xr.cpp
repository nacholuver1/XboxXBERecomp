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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "app/app.h"
#include "core/log.h"
#include "gpu/stereo.h"

using Microsoft::WRL::ComPtr;

namespace xr {

namespace {
// the rate the runtime predicts, less its halved ones: while it runs an app at half rate it may predict the doubled period
std::atomic<uint32_t> g_display_hz{0};
}  // namespace

uint32_t DisplayHz() { return g_display_hz; }

uint32_t EyeHeight() {
    static const uint32_t h = std::clamp(app::Get().xr_eye_height, 720u, 2160u) / 2 * 2;
    return h;
}
uint32_t EyeWidth() {
    static const uint32_t w = EyeHeight() * 16 / 9 / 2 * 2;
    return w;
}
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
    PFN_xrLocateViews LocateViews = nullptr;
    PFN_xrGetViewConfigurationProperties GetViewConfigurationProperties = nullptr;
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

// what a world picture was drawn for: each eye's pose in the room, and the picture's extent
struct WorldSample {
    uint64_t seq = 0;  // frame index + 1, 0 = none
    bool world = false;
    float q[2][4] = {};
    float p[2][3] = {};
    float tan_x = 1, tan_y = 1;
    XrFovf fov[2] = {};  // what the runtime says each eye sees: the pictures are made for it
    float move = 0;  // the renderer's off-axis shear, clip units per eye, as it was when the camera was built (0 in a test)
    int64_t target = 0;   // the display time the head was predicted for (diagnostics: how far the pose lead was off)
    double made_ms = 0;   // steady clock, milliseconds, when the head was sampled (diagnostics: how old the picture's pose is)
};

class Impl;
std::mutex g_mu;  // guards g_active and g_exiting; held while StopForExit closes the session
Impl* g_active = nullptr;
bool g_exiting = false;
int g_busy = 0;  // sessions being created or destroyed right now

struct Busy {  // a lifecycle operation that StopForExit must not overtake
    Busy() { std::lock_guard lock(g_mu); g_busy++; }
    ~Busy() { std::lock_guard lock(g_mu); g_busy--; }
};

class Impl final : public Output {
public:
    ~Impl() override {
        // a cleanup that StopForExit gave up on still uses this object, and the process exits right after it: stay
        if (abandoned_) Sleep(INFINITE);
        Busy busy;  // StopForExit waits until this session is gone
        {
            std::lock_guard lock(g_mu);  // waits for a StopForExit that is using this object
            if (g_active == this) g_active = nullptr;
        }
        if (abandoned_) Sleep(INFINITE);  // set by a StopForExit that held g_mu while this waited for it
        Shutdown();
    }

    bool Start(ID3D12Device* device, std::string& error);

    bool Acquire(Slot& slot) override {
        if (!Alive()) return false;
        std::lock_guard lock(mu_);
        if (kept_) return false;  // the resources were given up (see Shutdown)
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

    void Commit(const Slot& slot, ID3D12Fence* game_fence, uint64_t value, uint64_t frame) override {
        if (slot.set < 0) return;
        std::lock_guard lock(mu_);
        const WorldSample& w = ring_[frame % kRing];
        sets_[slot.set].layer = w.seq == frame + 1 ? w : WorldSample{};
        sets_[slot.set].game_fence = game_fence;
        sets_[slot.set].game_value = value;
        sets_[slot.set].seq = ++published_;
        sets_[slot.set].writing = false;
        latest_ = slot.set;
    }

    // the game is about to relaunch: end the session within a bound (the process exits right after, whatever happens)
    void CloseBounded() {
        quit_ = true;
        for (int i = 0; i < 300 && !loop_done_; i++) Sleep(10);
        if (!loop_done_) {
            LOGW("xr: the headset thread did not stop in time");
            return;
        }
        std::atomic<bool>* done = new std::atomic<bool>(false);  // outlives this call if the cleanup hangs
        std::thread cleanup([this, done] {
            Shutdown();
            *done = true;
        });
        for (int i = 0; i < 300 && !*done; i++) Sleep(10);
        if (*done) {
            cleanup.detach();  // not joined (teardown could block past the limit); done is left allocated for it
            LOGR("xr: headset closed for a relaunch%s", kept_ ? " (its buffers were kept)" : "");
        } else {
            LOGW("xr: the headset's cleanup did not finish in time");
            abandoned_ = true;  // the destructor must not run under the detached thread
            cleanup.detach();
        }
    }

    // a game-side failure while a set was handed out: the set is given back, the output is finished
    void Abort(const Slot& slot) override {
        std::lock_guard lock(mu_);
        if (slot.set >= 0) sets_[slot.set].writing = false;
        failed_ = true;
    }

    bool Alive() const override { return running_.load() && !failed_.load(); }
    void Recenter() override {
        recenter_ = true;
        head_recenter_ = true;
    }
    bool SampleHead(float r[3][3], float* tan_x, float* tan_y) {
        held_flag_ = false;
        bool ok = SampleHeadInner(r, tan_x, tan_y);
        (ok ? (held_flag_ ? head_held_ : head_ok_) : head_fail_).fetch_add(1, std::memory_order_relaxed);
        return ok;
    }
    bool SampleHeadInner(float r[3][3], float* tan_x, float* tan_y);
    void FramePresented(uint64_t n) {
        std::lock_guard lock(mu_);
        WorldSample w = pending_.fresh ? pending_.s : WorldSample{};
        if (pending_.fresh) NoteSpread();
        pending_.n = 0;
        w.seq = n + 1;
        ring_[n % kRing] = w;
        pending_.fresh = false;
    }
    const std::string& RuntimeName() const override { return runtime_; }

private:
    struct Set {
        ComPtr<ID3D12Resource> eye[2];
        ID3D12Fence* game_fence = nullptr;
        uint64_t game_value = 0;
        uint64_t last_read = 0;  // xr_fence_ value after the headset thread's last read
        uint64_t seq = 0;        // publication number, 0 = never written
        bool writing = false;    // handed to the game thread, not committed yet
        WorldSample layer;       // what it was drawn for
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
    bool GridFrame(const XrFrameState& fs, int mode);
    bool MakeGrid();
    bool MakeGridOne(int variant);
    void PlaceScreen(XrTime time);
    bool WaitXrFence(uint64_t value);
    bool WaitImage(XrSwapchain chain);

    HMODULE dll_ = nullptr;
    Api api_;
    XrInstance instance_ = XR_NULL_HANDLE;
    XrSystemId system_ = XR_NULL_SYSTEM_ID;
    XrSession session_ = XR_NULL_HANDLE;
    XrSpace local_ = XR_NULL_HANDLE, view_ = XR_NULL_HANDLE;
    std::atomic<bool> session_running_{false};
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
    // head-look diagnostics (log only). Game thread: samples that worked / held the last pose (tracking blink) / failed (the
    // picture is then drawn without the head). Headset thread: for each world picture shown, the pose's age and how far its
    // predicted display time was from the frame's own
    std::atomic<uint64_t> head_ok_{0}, head_held_{0}, head_fail_{0};
    bool held_flag_ = false;  // game thread only
    // a head reading belongs to the session it was taken in: the generation moves on when a session starts or stops
    std::atomic<uint32_t> session_gen_{0};
    uint32_t head_gen_ = 0;  // game thread: the generation of the cached reading
    uint64_t diag_n_ = 0, diag_flat_ = 0;
    double diag_age_sum_ = 0, diag_age_max_ = 0, diag_lead_sum_ = 0, diag_lead_abs_max_ = 0;
    bool have_picture_ = false;  // both swapchains hold a released picture the compositor can show again

    // head look: the newest sample of the game thread, per present, and the yaw the player recentred at
    static constexpr uint64_t kRing = 16;
    static constexpr uint32_t kSpread = 128;
    struct {
        WorldSample s;
        bool fresh = false;
        bool held = false;  // this frame's reading is the held one (tracking blink)
        // diagnostics: this frame's head samples (the latest kSpread of them), to compare with the one the headset is told
        uint32_t n = 0;
        float q[kSpread][4] = {};
        int64_t t[kSpread] = {};
    } pending_;
    // diagnostics, under mu_, over the 5 s log window. spread: the largest angle between any head sample of a picture and
    // the submitted (last) one. speed: the head's turn between two submitted samples. "fast" = above 50 degrees a second
    struct {
        uint64_t frames = 0, samples = 0, fast = 0;
        uint32_t times_max = 0, samples_max = 0;
        double spread_max = 0, fast_spread_sum = 0, fast_spread_max = 0, speed_max = 0;
    } spread_;
    float prev_q_[4] = {};
    int64_t prev_t_ = 0;
    double speed_ = 0;
    static double Degrees(const float* a, const float* b) {  // of the turn from a to b: atan2 keeps small angles
        const double ax = a[0], ay = a[1], az = a[2], aw = a[3], bx = b[0], by = b[1], bz = b[2], bw = b[3];
        const double w = aw * bw + ax * bx + ay * by + az * bz;  // conj(a) * b
        const double x = aw * bx - ax * bw - ay * bz + az * by;
        const double y = aw * by + ax * bz - ay * bw - az * bx;
        const double z = aw * bz - ax * by + ay * bx - az * bw;
        return 2 * std::atan2(std::sqrt(x * x + y * y + z * z), std::fabs(w)) * 57.29577951;
    }
    void NoteSpread() {  // mu_ held
        const uint32_t n = std::min(pending_.n, kSpread);
        if (!n) return;  // only held samples: nothing new to compare
        double spread = 0;
        uint32_t times = 0;
        for (uint32_t i = 0; i < n; i++) {
            spread = std::max(spread, Degrees(pending_.q[i], pending_.s.q[0]));
            bool seen = false;
            for (uint32_t j = 0; j < i; j++) seen |= pending_.t[j] == pending_.t[i];
            times += !seen;
        }
        // speed over the predicted display times, which is what the poses are of (pictures with the same one keep the last)
        const int64_t dt = pending_.s.target - prev_t_;  // nanoseconds
        if (dt != 0) {
            speed_ = prev_t_ && dt > 0 && dt < 200000000 ? Degrees(prev_q_, pending_.s.q[0]) * 1e9 / double(dt) : 0.0;
            prev_t_ = pending_.s.target;
        }
        std::memcpy(prev_q_, pending_.s.q[0], sizeof(prev_q_));  // always the latest submitted pose
        const double speed = speed_;
        spread_.frames++;
        spread_.samples += pending_.n;
        spread_.samples_max = std::max(spread_.samples_max, pending_.n);
        spread_.times_max = std::max(spread_.times_max, times);
        spread_.spread_max = std::max(spread_.spread_max, spread);
        spread_.speed_max = std::max(spread_.speed_max, speed);
        if (speed > 50) {
            spread_.fast++;
            spread_.fast_spread_sum += spread;
            spread_.fast_spread_max = std::max(spread_.fast_spread_max, spread);
        }
    }
    WorldSample ring_[kRing];
    WorldSample shown_;  // of the picture the headset shows now
    std::atomic<int64_t> next_time_{0};  // the next display time the headset thread saw, for the pose the game reads
    std::atomic<bool> head_recenter_{true};
    float ref_yaw_ = 0;
    float last_r_[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    bool have_head_ = false;
    WorldSample last_ws_;
    XrFovf grid_fov_[2] = {};
    bool grid_native_ok_ = false;
    ComPtr<ID3D12Resource> grid_[6];  // 0-3 centred crosses, 4 and 5 the left and right eye's straight ahead  // test pictures (mode 3 red cross, mode 4 green cross): a grid
    bool focused_once_ = false;

    XrPosef pose_{{0, 0, 0, 1}, {0, 0, -2.5f}};
    bool placed_ = false;
    std::atomic<bool> recenter_{true};

    std::thread thread_;
    std::atomic<bool> quit_{false}, running_{false}, failed_{false}, loop_done_{false};
    std::mutex shutdown_mu_;
    bool down_ = false;
    std::atomic<bool> abandoned_{false};  // a detached cleanup thread still uses this object
    bool kept_ = false;       // under mu_: the mailbox was leaked on purpose, nothing is handed out any more
    bool untracked_ = false;  // a copy was queued without a fence behind it: nothing may be destroyed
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
    GET(BeginSession) GET(EndSession) GET(RequestExitSession) GET(PollEvent) GET(CreateReferenceSpace) GET(DestroySpace) GET(LocateSpace) GET(LocateViews) GET(GetViewConfigurationProperties)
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
    if (const char* t = std::getenv("CS_XR_ZOOM")) {  // the world size test, from the start
        stereo::g_xr_zoom = float(std::atof(t));
        LOGR("xr: world size test %.2f from CS_XR_ZOOM", stereo::g_xr_zoom.load());
    }
    if (const char* t = std::getenv("CS_XR_TEST")) {  // a test of the world layer without keys (see stereo.h g_xr_shift)
        stereo::g_xr_shift = std::atoi(t) == 34 ? 3 : std::atoi(t);
        LOGR("xr: eye test mode %d from CS_XR_TEST", stereo::g_xr_shift.load());
    }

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
    xr_event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (FAILED(list_->Close()) || !xr_event_) {
        error = "VR: Direct3D 12 objects for the headset could not be made";
        return false;
    }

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
    td.Width = EyeWidth();
    td.Height = EyeHeight();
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

    if (std::getenv("CS_XR_TEST") && !MakeGrid()) LOGW("xr: the test grid could not be made");  // test pictures only on request: they cost ~90 MiB
    if (failed_) {  // an unproven grid upload: no headset thread is started
        error = "VR: the graphics card did not confirm the test pictures";
        return false;
    }
    running_ = true;
    thread_ = std::thread([this] { Loop(); });
    return true;
}

bool Impl::MakeSwapchains(std::string& error) {
    uint32_t n = 0;
    if (XR_FAILED(api_.EnumerateSwapchainFormats(session_, 0, &n, nullptr)) || n == 0) {
        error = "VR: the headset's picture formats could not be read";
        return false;
    }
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
        sc.width = EyeWidth();
        sc.height = EyeHeight();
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
            if (s->state == XR_SESSION_STATE_FOCUSED && !focused_once_) {  // straight ahead is where the player looks when it starts
                focused_once_ = true;
                head_recenter_ = true;
            }
            if (s->state == XR_SESSION_STATE_READY || s->state == XR_SESSION_STATE_STOPPING) {
                std::lock_guard lock(mu_);  // the latched head reading belongs to the session it was taken in
                pending_.fresh = false;
                pending_.n = 0;
                next_time_ = 0;  // no reading until the headset thread has seen a frame of this session
                session_gen_++;
            }
            if (s->state == XR_SESSION_STATE_READY && !session_running_) {
                XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
                bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                if (XR_SUCCEEDED(api_.BeginSession(session_, &bi))) session_running_ = true;
                else failed_ = true;
            } else if (s->state == XR_SESSION_STATE_STOPPING && session_running_) {
                if (XR_FAILED(api_.EndSession(session_))) failed_ = true;
                else session_running_ = false;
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

// the head's rotation for the game's camera (game thread). The eyes' poses are what the layer is told the picture was
// drawn for; the camera uses the first eye's orientation (the two are the same on a Quest)
bool Impl::SampleHeadInner(float r[3][3], float* out_tan_x, float* out_tan_y) {
    const uint32_t gen = session_gen_;  // before the time: a change from here on rejects this reading
    int64_t t = next_time_;
    if (!session_running_ || !t || failed_) return false;
    // one head reading per picture: the game builds its camera several times a frame while the headset moves on, and the
    // layer can only be told one pose. Every build until the present gets the first reading, so picture and pose agree
    // (NoteFramePresented clears it)
    {
        std::lock_guard lock(mu_);
        if (head_gen_ != gen) {
            head_gen_ = gen;
            have_head_ = false;
        }
        if (pending_.fresh) {
            // the renderer takes the eyes' shear only while it is recent: every camera build keeps it so
            stereo::g_xr_native_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            held_flag_ = pending_.held;
            std::memcpy(r, last_r_, sizeof(last_r_));
            *out_tan_x = pending_.s.tan_x;
            *out_tan_y = pending_.s.tan_y;
            return true;
        }
    }
    XrViewLocateInfo li{XR_TYPE_VIEW_LOCATE_INFO};
    li.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
    li.displayTime = t;
    li.space = local_;
    XrViewState vs{XR_TYPE_VIEW_STATE};
    XrView views[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
    uint32_t n = 0;
    constexpr XrViewStateFlags kNeed = XR_VIEW_STATE_POSITION_VALID_BIT | XR_VIEW_STATE_ORIENTATION_VALID_BIT;
    if (XR_FAILED(api_.LocateViews(session_, &li, &vs, 2, &n, views)) || n != 2 || (vs.viewStateFlags & kNeed) != kNeed) {
        if (!have_head_) return false;
        std::lock_guard lock(mu_);
        if (session_gen_ != gen) return false;  // the session changed since the reading began
        held_flag_ = true;
        std::memcpy(r, last_r_, sizeof(last_r_));  // tracking blinked: hold the last turn and the pose it was drawn for
        stereo::g_xr_native_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        pending_.s = last_ws_;
        pending_.fresh = true;
        pending_.held = true;
        *out_tan_x = last_ws_.tan_x;
        *out_tan_y = last_ws_.tan_y;
        return true;
    }
    const double sampled_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const XrQuaternionf q = views[0].pose.orientation;
    float x = q.x, y = q.y, z = q.z, w = q.w;
    float len = std::sqrt(x * x + y * y + z * z + w * w);
    if (len < 1e-3f) return false;
    x /= len, y /= len, z /= len, w /= len;
    // head to room, column vectors, right handed (x right, y up, -z forward)
    float rh[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
                      {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
                      {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}};
    // where the head faces on the floor plane, for the recentre; looking straight up or down keeps the old reference
    float fx = -rh[0][2], fz = -rh[2][2];
    if (head_recenter_.load() && fx * fx + fz * fz > 0.04f) {
        head_recenter_ = false;
        ref_yaw_ = std::atan2(-fx, -fz);
        LOGR("xr: head recentred (yaw %.0f degrees)", ref_yaw_ * 57.29578f);
    }
    float c = std::cos(-ref_yaw_), s = std::sin(-ref_yaw_);
    const float ry[3][3] = {{c, 0, s}, {0, 1, 0}, {-s, 0, c}};  // the turn back by the reference yaw
    float rel[3][3] = {};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++) rel[i][j] += ry[i][k] * rh[k][j];
    // into the game's left handed view axes (z forward): the same turn with z flipped
    const float flip[3] = {1, 1, -1};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) r[i][j] = rel[i][j] * flip[i] * flip[j];
    {
        static bool said = false;
        if (!said) {
            said = true;
            const XrQuaternionf a = views[0].pose.orientation, b = views[1].pose.orientation;
            float d = std::fabs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
            LOGR("xr: eye orientations differ by %.2f degrees, eyes %.1f mm apart",
                 2 * std::acos(std::min(d, 1.0f)) * 57.29578f,
                 1000 * std::sqrt(std::pow(views[1].pose.position.x - views[0].pose.position.x, 2) +
                                  std::pow(views[1].pose.position.y - views[0].pose.position.y, 2) +
                                  std::pow(views[1].pose.position.z - views[0].pose.position.z, 2)));
        }
    }
    std::lock_guard lock(mu_);
    if (session_gen_ != gen) {  // the session changed since the reading began
        head_recenter_ = true;  // whatever yaw this reading set belongs to the old one
        return false;
    }
    WorldSample& ws = pending_.s;
    ws.world = true;
    for (int i = 0; i < 2; i++) {
        // both pictures are drawn from the first eye's orientation: that is what the layer says (the headset turns the
        // picture to each display's real orientation itself)
        ws.q[i][0] = views[0].pose.orientation.x;
        ws.q[i][1] = views[0].pose.orientation.y;
        ws.q[i][2] = views[0].pose.orientation.z;
        ws.q[i][3] = views[0].pose.orientation.w;
        ws.p[i][0] = views[i].pose.position.x;
        ws.p[i][1] = views[i].pose.position.y;
        ws.p[i][2] = views[i].pose.position.z;
    }
    // the pictures are made for each eye's own field of view: one width and height for both (the camera is one), each eye's
    // picture shifted by the renderer so that its frustum is that eye's
    float half_w = 0, half_h = 0, shear[2];
    for (int i = 0; i < 2; i++) {
        const XrFovf& f = views[i].fov;
        half_w += (std::tan(f.angleRight) - std::tan(f.angleLeft)) / 4;
        half_h += (std::tan(f.angleUp) - std::tan(f.angleDown)) / 4;
        ws.fov[i] = f;
    }
    if (!(half_w > 0.1f) || !(half_h > 0.1f)) return false;
    const float zoom = stereo::g_xr_zoom.load();  // the picture is drawn wider about the point straight ahead
    const float trim = stereo::g_xr_trim.load();
    for (int i = 0; i < 2; i++) {
        const XrFovf& f = views[i].fov;
        shear[i] = -(std::tan(f.angleRight) + std::tan(f.angleLeft)) / (2 * half_w * zoom) * zoom + (i ? -trim : trim);
        stereo::g_xr_native[i] = shear[i];
    }
    *out_tan_x = ws.tan_x = half_w * zoom;
    *out_tan_y = ws.tan_y = half_h * zoom;
    // the shear this picture is drawn with; the test modes of F5: 0 not compensated, -1 the other way, 2 the same picture in both eyes
    int shift = stereo::g_xr_shift.load();
    ws.move = float(app::Get().Separation()) / 1000.0f * float(shift == 2 ? 0 : shift);
    ws.target = t;
    ws.made_ms = sampled_ms;  // taken right after LocateViews, before the lock and the maths
    std::memcpy(pending_.q[pending_.n % kSpread], ws.q[0], sizeof(ws.q[0]));
    pending_.t[pending_.n % kSpread] = t;
    pending_.n++;
    pending_.fresh = true;
    pending_.held = false;
    std::memcpy(last_r_, r, sizeof(last_r_));
    have_head_ = true;
    stereo::g_xr_native_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    last_ws_ = ws;
    return true;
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

// a test picture for the world layer without the game: lines every 120 pixels, a red centre cross, a yellow border
bool Impl::MakeGrid() {
    for (int v = 0; v < 4; v++) {
        if (!MakeGridOne(v)) return false;
    }
    return true;
}

bool Impl::MakeGridOne(int variant) {
    const uint32_t w = EyeWidth(), h = EyeHeight();
    D3D12_HEAP_PROPERTIES dp{D3D12_HEAP_TYPE_DEFAULT}, up{D3D12_HEAP_TYPE_UPLOAD};
    D3D12_RESOURCE_DESC td{};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = w;
    td.Height = h;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = kMailboxFormat;
    td.SampleDesc.Count = 1;
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
    if (FAILED(dev_->CreateCommittedResource(&dp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                             IID_PPV_ARGS(&grid_[variant]))))
        return false;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT rows = 0;
    UINT64 row_bytes = 0, total = 0;
    dev_->GetCopyableFootprints(&td, 0, 1, 0, &fp, &rows, &row_bytes, &total);
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = total;
    bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> upload;
    uint8_t* map = nullptr;
    if (FAILED(dev_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                             IID_PPV_ARGS(&upload))) ||
        FAILED(upload->Map(0, nullptr, reinterpret_cast<void**>(&map))))
        return false;
    for (uint32_t y = 0; y < h; y++) {
        uint8_t* row = map + fp.Footprint.RowPitch * y;
        for (uint32_t x = 0; x < w; x++) {
            uint8_t b = 24, g = 24, r = 24;  // dark
            // the picture's straight ahead for a headset eye of 52 degrees out, 45 in, 48 up, 50 down (variants 4 and 5, mode 7)
            int cx = int(w / 2), cy = int(h / 2);
            if (variant >= 4) {  // the picture's straight ahead for that eye's own native frustum, from the located fov
                const XrFovf& f = grid_fov_[variant - 4];
                float L = std::tan(f.angleLeft), R = std::tan(f.angleRight), U = std::tan(f.angleUp), D = std::tan(f.angleDown);
                cx = int(w * (-L / (R - L)));
                cy = int(h * (U / (U - D)));
                // lines every 10 degrees of angle (not of pixels), so both eyes draw the same directions
                float ah = std::atan(L + (R - L) * (x + 0.5f) / w) * 57.29578f, av = std::atan(U + (D - U) * (y + 0.5f) / h) * 57.29578f;
                auto line = [](float a) { float m = std::fabs(std::fmod(a + 1000.0f, 10.0f)); return m < 0.25f || m > 9.75f; };
                if (line(ah) || line(av)) b = g = r = 200;
            }
            int dx = int(x) - cx, dy = int(y) - cy;
            if (variant < 4 && (x % 120 < 3 || y % 120 < 3)) b = g = r = 200;  // grid
            if ((std::abs(dx) < 4 && std::abs(dy) < 160) || (std::abs(dy) < 4 && std::abs(dx) < 160)) {
                // red, green, blue, cyan
                b = (variant >= 2) ? 255 : 0;
                g = (variant == 1 || variant == 3) ? 255 : 0;
                r = (variant == 0 || variant >= 4) ? 255 : 0;
            }
            if (variant < 4 && (x < 8 || y < 8 || x >= w - 8 || y >= h - 8)) { b = 0; g = r = 255; }  // border
            row[x * 4 + 0] = b;
            row[x * 4 + 1] = g;
            row[x * 4 + 2] = r;
            row[x * 4 + 3] = 255;
        }
    }
    upload->Unmap(0, nullptr);
    if (FAILED(alloc_->Reset()) || FAILED(list_->Reset(alloc_.Get(), nullptr))) return false;
    D3D12_TEXTURE_COPY_LOCATION dl{grid_[variant].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION sl{upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    sl.PlacedFootprint = fp;
    list_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
    if (FAILED(list_->Close())) return false;
    ID3D12CommandList* l[] = {list_.Get()};
    queue_->ExecuteCommandLists(1, l);
    if (FAILED(queue_->Signal(xr_fence_.Get(), xr_value_ + 1))) {
        untracked_ = true;  // queued, with no way to know when it is done
        failed_ = true;     // the allocator may not be reused
        upload.Detach();    // nor the buffer freed
        return false;
    }
    xr_value_++;
    if (WaitXrFence(xr_value_)) return true;  // the upload buffer may go once the copy has run
    untracked_ = true;
    failed_ = true;
    upload.Detach();
    return false;
}

// the test of the world layer: the grid in both eyes through the projection layer. Mode 3 is what the runtime asked for
// (each eye's own pose and field of view); mode 4 is what the game's world picture says (the first eye's orientation for both,
// a symmetric 100 degree wide field of view)
bool Impl::GridFrame(const XrFrameState& fs, int mode) {
    static const bool alternate = [] {
        const char* t = std::getenv("CS_XR_TEST");
        return t && std::atoi(t) == 34;
    }();
    if (alternate) {  // 10 seconds each: 3 red cross, 4 green, 5 blue, 6 cyan
        static const auto start = std::chrono::steady_clock::now();
        int slot = int(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 10);
        { static const int order[] = {4, 7, 4, 7}; mode = order[slot % 4]; }
        static int last = -1;
        if (mode != last) {
            last = mode;
            static const char* const what[] = {"the runtime's own pose and fov per eye, red cross",
                                               "orientation of eye 0, symmetric fov, green cross",
                                               "as green, and both eyes at the midpoint, blue cross",
                                               "orientation of eye 0, the left eye's fov for both eyes, cyan cross",
                                               "the runtime's own pose and fov, and a picture made for each eye's own fov, magenta cross"};
            LOGR("xr: grid test, mode %d (%s)", mode, what[mode - 3]);
        }
    }
    XrCompositionLayerProjection proj{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
    XrCompositionLayerProjectionView pv[2];
    const XrCompositionLayerBaseHeader* layers[1];
    uint32_t count = 0;
    XrViewLocateInfo li{XR_TYPE_VIEW_LOCATE_INFO};
    li.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
    li.displayTime = fs.predictedDisplayTime;
    li.space = local_;
    XrViewState vs{XR_TYPE_VIEW_STATE};
    XrView views[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
    uint32_t n = 0;
    bool ok = fs.shouldRender && grid_[0] && grid_[3] && XR_SUCCEEDED(api_.LocateViews(session_, &li, &vs, 2, &n, views)) && n == 2;
    static bool said = false;
    if (ok && !said) {
        said = true;
        XrViewConfigurationProperties vp{XR_TYPE_VIEW_CONFIGURATION_PROPERTIES};
        if (XR_SUCCEEDED(api_.GetViewConfigurationProperties(instance_, system_, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, &vp)))
            LOGR("xr: view configuration: fovMutable %d", int(vp.fovMutable));
        for (int i = 0; i < 2; i++) grid_fov_[i] = views[i].fov;
        grid_native_ok_ = MakeGridOne(4) && MakeGridOne(5);
        if (failed_) ok = false;  // an unproven upload: the allocator must not be reset
        for (int i = 0; i < 2; i++)
            LOGR("xr: eye %d fov left %.1f right %.1f up %.1f down %.1f degrees", i, views[i].fov.angleLeft * 57.29578f,
                 views[i].fov.angleRight * 57.29578f, views[i].fov.angleUp * 57.29578f, views[i].fov.angleDown * 57.29578f);
    }
    if (ok && mode == 7 && !grid_native_ok_) ok = false;
    if (ok) {
        ok = WaitXrFence(xr_value_) && SUCCEEDED(alloc_->Reset()) && SUCCEEDED(list_->Reset(alloc_.Get(), nullptr));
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
            D3D12_TEXTURE_COPY_LOCATION sl{grid_[mode == 7 ? 4 + i : std::clamp(mode - 3, 0, 3)].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
            list_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
            std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            list_->ResourceBarrier(1, &b);
        }
        ok = ok && SUCCEEDED(list_->Close());
        if (ok) {
            ID3D12CommandList* l[] = {list_.Get()};
            queue_->ExecuteCommandLists(1, l);
            ok = SUCCEEDED(queue_->Signal(xr_fence_.Get(), xr_value_ + 1));
            if (ok) xr_value_++;
            else untracked_ = true;  // queued, with no way to know when it is done
        }
        for (int i = 0; i < 2 && ok; i++) ok = XR_SUCCEEDED(api_.ReleaseSwapchainImage(eyes_[i].chain, nullptr));
        if (!ok) failed_ = true;
    }
    if (ok) {
        const float tx = std::tan(50.0f * 3.14159265f / 180), ty = tx * 9.0f / 16.0f;
        for (int i = 0; i < 2; i++) {
            pv[i] = {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW};
            pv[i].pose = views[i].pose;
            pv[i].fov = views[i].fov;
            if (mode >= 4 && mode <= 6) pv[i].pose.orientation = views[0].pose.orientation;
            if (mode == 5) {
                pv[i].pose.position = {(views[0].pose.position.x + views[1].pose.position.x) / 2,
                                       (views[0].pose.position.y + views[1].pose.position.y) / 2,
                                       (views[0].pose.position.z + views[1].pose.position.z) / 2};
            }
            if (mode == 6) pv[i].fov = views[0].fov;
            if (mode == 4 || mode == 5) {
                pv[i].fov.angleLeft = -std::atan(tx);
                pv[i].fov.angleRight = std::atan(tx);
                pv[i].fov.angleUp = std::atan(ty);
                pv[i].fov.angleDown = -std::atan(ty);
            }
            pv[i].subImage.swapchain = eyes_[i].chain;
            pv[i].subImage.imageRect = {{0, 0}, {int32_t(EyeWidth()), int32_t(EyeHeight())}};
        }
        proj.space = local_;
        proj.viewCount = 2;
        proj.views = pv;
        layers[count++] = reinterpret_cast<XrCompositionLayerBaseHeader*>(&proj);
    }
    XrFrameEndInfo ei{XR_TYPE_FRAME_END_INFO};
    ei.displayTime = fs.predictedDisplayTime;
    ei.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
    ei.layerCount = count;
    ei.layers = layers;
    if (XR_FAILED(api_.EndFrame(session_, &ei))) return false;
    frames_++;
    return true;
}

// one headset frame: the newest pair (again, when the game has made no new one) into the swapchains, as two quads
bool Impl::Frame() {
    XrFrameState fs{XR_TYPE_FRAME_STATE};
    XrFrameWaitInfo wi{XR_TYPE_FRAME_WAIT_INFO};
    if (XR_FAILED(api_.WaitFrame(session_, &wi, &fs))) return false;
    next_time_ = fs.predictedDisplayTime + fs.predictedDisplayPeriod;
    if (fs.predictedDisplayPeriod > 0) {  // XrDuration: nanoseconds
        uint32_t hz = uint32_t((1000000000 + fs.predictedDisplayPeriod / 2) / fs.predictedDisplayPeriod);
        if (hz >= 60 && hz <= 144 && hz != g_display_hz && hz * 100 > g_display_hz * 55) {
            g_display_hz = hz;
            LOGR("xr: headset at %u Hz, the game is paced to it", hz);
        }
    }
    XrFrameBeginInfo bi{XR_TYPE_FRAME_BEGIN_INFO};
    if (XR_FAILED(api_.BeginFrame(session_, &bi))) return false;

    if (int tm = stereo::g_xr_shift.load(); tm >= 3 && tm <= 7) return GridFrame(fs, tm);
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
    WorldSample cand;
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
            cand = sets_[set].layer;
        }
    }
    // the allocator is reused: never reset it while the last copy may still run
    uint64_t xr_done = xr_fence_->GetCompletedValue();
    if (xr_done == ~0ull) failed_ = true;  // device removed
    bool xr_idle = xr_done != ~0ull && xr_done >= xr_value_;
    if (set >= 0 && (!xr_idle || !fs.shouldRender || (!placed_ && !cand.world) || failed_)) {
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
            else untracked_ = true;  // queued, with no way to know when it is done
        }
        {
            std::lock_guard lock(mu_);
            if (ok) sets_[set].last_read = xr_value_;  // the game waits for it: only once it is really queued
            if (!untracked_) reading_ = -1;            // an untracked read keeps its set to the end
        }
        bool released = ok;
        for (int i = 0; i < 2 && ok; i++) released = XR_SUCCEEDED(api_.ReleaseSwapchainImage(eyes_[i].chain, nullptr)) && released;
        if (ok && released) {
            displayed_seq_ = selected_seq;
            shown_ = cand;  // the layer describes the picture that is now in the swapchain
            have_picture_ = true;
            submitted_++;
        } else {
            failed_ = true;
        }
    }
    XrCompositionLayerProjection proj{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
    XrCompositionLayerProjectionView pv[2];
    if (!failed_ && have_picture_ && fs.shouldRender && shown_.world) {
        // a world picture: drawn for the head's pose, which the headset corrects to the pose at display time. Each eye's
        // picture is shifted by the renderer's off-axis shear: the point at infinity lands at x' = x + move in clip units
        const float m = shown_.move;
        if (shown_.made_ms > 0) {  // log only: how old this picture's head pose is, and how far its predicted time was off
            double now_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
            double age = now_ms - shown_.made_ms;
            double lead = double(fs.predictedDisplayTime - shown_.target) / 1e6;  // + = drawn for an earlier time than shown
            diag_n_++;
            diag_age_sum_ += age;
            diag_age_max_ = std::max(diag_age_max_, age);
            diag_lead_sum_ += lead;
            diag_lead_abs_max_ = std::max(diag_lead_abs_max_, std::fabs(lead));
        }
        for (int i = 0; i < 2; i++) {
            (void)m;
            pv[i] = {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW};
            pv[i].pose.orientation = {shown_.q[i][0], shown_.q[i][1], shown_.q[i][2], shown_.q[i][3]};
            pv[i].pose.position = {shown_.p[i][0], shown_.p[i][1], shown_.p[i][2]};
            pv[i].fov = shown_.fov[i];
            pv[i].subImage.swapchain = eyes_[i].chain;
            pv[i].subImage.imageRect = {{0, 0}, {int32_t(EyeWidth()), int32_t(EyeHeight())}};
        }
        proj.space = local_;
        proj.viewCount = 2;
        proj.views = pv;
        layers[layer_count++] = reinterpret_cast<XrCompositionLayerBaseHeader*>(&proj);
    } else if (!failed_ && have_picture_ && fs.shouldRender && placed_) {
        diag_flat_++;
        float w = float(std::max(app::Get().xr_screen_width, 50u)) / 100.0f;
        float h = w * float(EyeHeight()) / float(EyeWidth());
        for (int i = 0; i < 2; i++) {
            XrCompositionLayerQuad& q = quads[i];
            q = {XR_TYPE_COMPOSITION_LAYER_QUAD};
            q.space = local_;
            q.eyeVisibility = i ? XR_EYE_VISIBILITY_RIGHT : XR_EYE_VISIBILITY_LEFT;
            q.subImage.swapchain = eyes_[i].chain;
            q.subImage.imageRect = {{0, 0}, {int32_t(EyeWidth()), int32_t(EyeHeight())}};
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
        if (failed_) break;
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
            if (head_ok_ || head_held_ || head_fail_ || diag_n_) {  // head look only; cumulative counts, 5 s window for the ages
                LOGR("xr: head poses ok %llu, held %llu, failed %llu; world pictures shown %llu, flat %llu, pose age ms avg %.1f max %.1f, "
                     "display-time lead ms avg %.1f max |%.1f|",
                     (unsigned long long)head_ok_.load(), (unsigned long long)head_held_.load(), (unsigned long long)head_fail_.load(),
                     (unsigned long long)diag_n_, (unsigned long long)diag_flat_, diag_n_ ? diag_age_sum_ / double(diag_n_) : 0.0,
                     diag_age_max_, diag_n_ ? diag_lead_sum_ / double(diag_n_) : 0.0, diag_lead_abs_max_);
                diag_age_sum_ = diag_age_max_ = diag_lead_sum_ = diag_lead_abs_max_ = 0;
                diag_n_ = 0;  // averages cover the last 5 s; flat and the pose counts stay cumulative
                decltype(spread_) sp;
                {
                    std::lock_guard lock(mu_);
                    sp = spread_;
                    spread_ = {};
                }
                LOGR("xr: head samples per picture avg %.1f max %u, display times max %u, spread deg max %.2f; turning over 50 deg/s: "
                     "pictures %llu, spread deg avg %.2f max %.2f (fastest %.0f deg/s, pictures %llu)",
                     sp.frames ? double(sp.samples) / double(sp.frames) : 0.0, sp.samples_max, sp.times_max, sp.spread_max,
                     (unsigned long long)sp.fast, sp.fast ? sp.fast_spread_sum / double(sp.fast) : 0.0, sp.fast_spread_max,
                     sp.speed_max, (unsigned long long)sp.frames);
            }
        }
    }
    running_ = false;
    g_display_hz = 0;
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
    bool idle = !untracked_ && (!xr_fence_ || xr_value_ == 0 || WaitXrFence(xr_value_));
    if (!idle) {
        LOGW("xr: the headset's last copy cannot be proven done, its buffers are kept");
        std::lock_guard lock(mu_);
        kept_ = true;
        for (Set& st : sets_)
            for (auto& e : st.eye) e.Detach();  // a reference that is never released: the textures live on
        for (auto& g : grid_) g.Detach();
        alloc_.Detach();
        list_.Detach();
        queue_.Detach();
        xr_fence_.Detach();
        return;
    }
    for (Eye& e : eyes_)
        if (e.chain && api_.DestroySwapchain) api_.DestroySwapchain(e.chain);
    if (view_ && api_.DestroySpace) api_.DestroySpace(view_);
    if (local_ && api_.DestroySpace) api_.DestroySpace(local_);
    if (session_ && api_.DestroySession) api_.DestroySession(session_);
    if (instance_ && api_.DestroyInstance) api_.DestroyInstance(instance_);
    if (xr_event_) CloseHandle(xr_event_);
    // the loader stays loaded: the runtime's own threads may outlive the instance
}

}  // namespace

std::unique_ptr<Output> Create(ID3D12Device* device, std::string& error) {
    Busy busy;  // StopForExit waits for a session that is being made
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

bool SampleHead(float r[3][3], float* tan_x, float* tan_y) {
    std::lock_guard lock(g_mu);
    return g_active && g_active->Alive() && g_active->SampleHead(r, tan_x, tan_y);
}

void NoteFramePresented(uint64_t n) {
    std::lock_guard lock(g_mu);
    if (g_active) g_active->FramePresented(n);
}

void StopForExit() {
    {
        std::lock_guard lock(g_mu);
        g_exiting = true;  // no session is opened after this
    }
    std::unique_lock lock(g_mu);
    for (int i = 0; i < 300 && g_busy; i++) {  // one that is being made or destroyed finishes first
        lock.unlock();
        Sleep(10);
        lock.lock();
    }
    if (g_busy) LOGW("xr: a headset session was still being made or closed after 3 s");
    if (g_active) g_active->CloseBounded();  // still locked: no destructor can start in between
}

}  // namespace xr
