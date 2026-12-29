// Linux milestone M0: the host side without a window, settings file or Windows shell. Settings are their defaults,
// the game comes from the command line, the run folder is the working folder. Shaped after falk/crimson-skies-hrr-nx
// (MIT) sdk/harness/app_headless.cpp.
#include <cstring>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>

#include <toml++/toml.hpp>

#include "app/app.h"
#include "core/log.h"
#include "kernel/kernel.h"
#include "linux/audio_linux.h"
#include "linux/paths_linux.h"
#include "linux/window_linux.h"

namespace dispatch {
bool Load(const std::filesystem::path& dll);
}

namespace app {

Settings& Get() {
    static Settings s;
    return s;
}
// of settings.toml, Linux honours render_percent, original_aspect, game_fps and the game's on/off options so far
void Load() {
    const std::filesystem::path file = linuxpaths::ConfigDir() / "settings.toml";
    std::error_code ec;
    if (!std::filesystem::exists(file, ec)) return;
    try {
        const toml::table t = toml::parse_file(file.string());
        if (auto v = t["render_percent"].value<int64_t>())
            Get().render_percent = uint32_t(std::clamp<int64_t>(*v, 20, 300));
        Get().original_aspect = t["original_aspect"].value_or(Get().original_aspect);
        for (const Option& o : kGame.options) {
            if (o.flag) *o.flag = t[o.key].value_or(*o.flag);
            else if (!std::strcmp(o.key, "game_fps")) *o.value = t[o.key].value_or(*o.value);
        }
    } catch (const toml::parse_error& e) {
        LOGE("settings: %s not read: %s", file.string().c_str(), std::string(e.description()).c_str());
    }
}
void Save() {}
void ResetToDefaults(const std::vector<std::string>&) {}
void LogSettings() {}
void ApplyDisplay() {}
Mode Desktop() { return {1280, 720}; }
Mode Output() { return Desktop(); }
Mode CachedOutput() { return Desktop(); }
std::vector<Monitor> Monitors() { return {{"headless", 1, Desktop(), true}}; }
void* FindMonitor(const std::string&) { return nullptr; }
#ifdef __ANDROID__
float RenderScale(uint32_t guest_height) {
    // Drawn at the screen's height times render_percent (the game's 480 lines stretched over a phone are soft). The
    // last size seen stays: a window without one must not drop every render target.
    static std::atomic<uint32_t> screen{0};
    uint32_t w = 0, h = 0;
    linuxwin::ClientSize(w, h);
    if (w && h) screen = std::min(w, h);  // the short side: the game is played sideways
    // at most 200% on a phone: more is GPU memory for nothing visible
    const uint32_t percent = std::min(Get().render_percent, 200u);
    if (guest_height && screen) return std::max(screen * (percent / 100.0f) / guest_height, 0.1f);
    return 1.0f;
}
#else
// the height the picture has in the window (fitted at FrameAspect, as it is presented) times render_percent. A new size
// counts once it has held still for half a second: a window being dragged must not remake every render target each frame
float RenderScale(uint32_t guest_height) {
    using clock = std::chrono::steady_clock;
    static std::mutex lock;
    static float seen = 0, used = 0;  // picture heights
    static clock::time_point since;
    uint32_t w = 0, h = 0;
    linuxwin::ClientSize(w, h);
    std::lock_guard<std::mutex> guard(lock);
    if (w && h) {  // a window without a size keeps the last one
        const float picture = std::min(float(h), float(w) / FrameAspect());
        const auto now = clock::now();
        if (picture != seen) {
            seen = picture;
            since = now;
        }
        if (used == 0 || now - since >= std::chrono::milliseconds(500)) used = seen;
    }
    if (!guest_height || used == 0) return 1.0f;
    return std::max(used * (Get().render_percent / 100.0f) / guest_height, 0.1f);
}
#endif
// original_aspect: the console is told of a 4:3 TV and the picture is presented 4:3, as on Windows
bool Widescreen() { return !Get().original_aspect; }
float PresentAspect() { return Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f; }
float FrameAspect() { return PresentAspect(); }
const char* StereoModeName(uint32_t) { return "off"; }
Renderer DefaultRenderer() { return Renderer::Vulkan; }

std::filesystem::path ExeDir() {
    static const std::filesystem::path dir = [] {
        auto self = linuxpaths::SelfExe();
        return self.empty() ? std::filesystem::current_path() : self.parent_path();
    }();
    return dir;
}
int Instance() {
    static const int n = [] {
        const char* e = std::getenv("INSTANCE");
        return e ? std::atoi(e) : 0;
    }();
    return n;
}
void* Window() { return linuxwin::Handle(); }

bool OpenSplash() { return false; }
void SplashFirstFrame() {}
void CloseSplash() {}
void OpenGameWindow(bool) {}
bool StartHandover() { return false; }
bool HandingOver() { return false; }
bool PreviousInstanceGone() { return true; }
void FinishHandover() {}

static std::mutex g_note_lock;
static std::string g_note;
void PostNote(const std::string& text, bool) {
    std::lock_guard<std::mutex> lock(g_note_lock);
    g_note = text;
    LOGR("note: %s", text.c_str());
}
std::string TakeNote() {
    std::lock_guard<std::mutex> lock(g_note_lock);
    return std::exchange(g_note, std::string());
}

std::recursive_mutex& UiLock() {
    static std::recursive_mutex m;
    return m;
}

// XBE_PACE=1 presents at 60 Hz, for menus whose idle timers count frames; else as fast as the game runs
void Pace() {
    static const bool pace = [] {
        const char* e = std::getenv("XBE_PACE");
        return e && *e == '1';
    }();
    if (!pace) return;
    using clock = std::chrono::steady_clock;
    static clock::time_point next = clock::now();
    next = std::max(next + std::chrono::microseconds(16667), clock::now() - std::chrono::milliseconds(50));
    std::this_thread::sleep_until(next);
}
void WaitForFocus() {}

// the recompiled code is linked in: its tables are all there is to load
bool PrepareGameCode(const GameFiles&) { return dispatch::Load({}); }

void LogSystem() {
#ifdef __APPLE__
    const char* system = "macOS";
#else
    const char* system = "Linux";
#endif
#if defined(__aarch64__)
    const char* cpu = "arm64";
#else
    const char* cpu = "x86-64";
#endif
    LOGR("System: %s %s, %u cores, %s renderer, %s audio", system, cpu, std::thread::hardware_concurrency(),
         linuxwin::g_use_vulkan ? "Vulkan" : "null (headless)", linuxaudio::Name());
}

}  // namespace app
