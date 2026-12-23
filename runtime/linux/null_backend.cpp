// Linux milestone M0: a renderer that draws nothing. It counts what the title hands it and drops the draws, so the
// guest runs its frame loop without a GPU, a window or a Vulkan loader. Shaped after falk/crimson-skies-hrr-nx (MIT)
// sdk/harness/null_backend.cpp, which counts frames the same way.
#include <atomic>
#include <chrono>
#include <thread>

#include "app/app.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/xr.h"
#include "linux/window_linux.h"

namespace gpu {

namespace {

// every 5 s: how far the title got, so a headless run shows the frame loop is alive
class NullBackend : public Backend {
public:
    bool Init(uint32_t width, uint32_t height) override {
        LOGR("renderer: null backend (headless), title back buffer %ux%u", width, height);
        started_ = std::chrono::steady_clock::now();
        return true;
    }
    void Clear(const State&, uint32_t, const uint8_t*, uint32_t, uint32_t, float, uint32_t) override { clears_++; }
    void Draw(const State&, uint32_t, uint32_t, uint32_t count, const uint8_t*) override {
        draws_++;
        vertices_ += count;
    }
    void Copy(const Surface&, const Surface&, uint32_t, uint32_t, uint32_t, float, float) override { copies_++; }
    void Present(const Surface&) override {
        presents_++;
        Report();
    }
    void Sync(uint32_t, uint32_t) override {}
    void SyncLate(uint32_t) override {}
    void Flush() override {}
    void SetGamma(const uint8_t*) override {}

private:
    void Report() {
        auto now = std::chrono::steady_clock::now();
        if (now - last_report_ < std::chrono::seconds(5)) return;
        last_report_ = now;
        double s = std::chrono::duration<double>(now - started_).count();
        LOGR("renderer: frame %llu, %llu draws, %llu clears, %llu copies, %llu vertices (%.1f s)",
             (unsigned long long)presents_.load(), (unsigned long long)draws_.load(), (unsigned long long)clears_.load(),
             (unsigned long long)copies_.load(), (unsigned long long)vertices_.load(), s);
    }

    std::atomic<uint64_t> draws_{0}, clears_{0}, copies_{0}, presents_{0}, vertices_{0};
    std::chrono::steady_clock::time_point started_ = std::chrono::steady_clock::now(), last_report_ = started_;
};

}  // namespace

// Linux has the Vulkan renderer and the null one: the settings' renderer is always Vulkan (a lost device restarts that),
// and --renderer null|vulkan (linuxwin::g_use_vulkan) picks what draws
app::Renderer Renderer(app::Renderer) { return app::Renderer::Vulkan; }
std::unique_ptr<Backend> CreateRenderer(app::Renderer) {
    if (linuxwin::g_use_vulkan) return CreateVulkanBackend();
    return std::make_unique<NullBackend>();
}
std::unique_ptr<Backend> CreateBackend() { return std::make_unique<NullBackend>(); }
bool D3D12Supported() { return false; }

}  // namespace gpu

// the OpenXR output is Windows only: the game thread finds no headset
namespace xr {
uint32_t EyeHeight() { return 1800; }
uint32_t EyeWidth() { return EyeHeight() * 16 / 9; }
uint32_t DisplayHz() { return 0; }
bool SampleHead(float[3][3], float*, float*) { return false; }
void NoteFramePresented(uint64_t) {}
void StopForExit() {}
}  // namespace xr

// the movie library's open and close are Windows only (Media Foundation): the original movies play untouched
#include "gpu/movies.h"
namespace gpu::movies {
void Opened(uint32_t, const char*) {}
void Closed(uint32_t) {}
}  // namespace gpu::movies
