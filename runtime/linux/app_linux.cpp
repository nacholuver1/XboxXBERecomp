// Linux milestone M0: the host side without a window, settings file or Windows shell. Settings are their defaults,
// the game comes from the command line, the run folder is the working folder. Shaped after falk/crimson-skies-hrr-nx
// (MIT) sdk/harness/app_headless.cpp.
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>

#include "app/app.h"
#include "core/log.h"
#include "kernel/kernel.h"
#include "linux/audio_linux.h"
#include "linux/window_linux.h"

namespace dispatch {
bool Load(const std::filesystem::path& dll);
}

namespace app {

Settings& Get() {
    static Settings s;
    return s;
}
void Load() {}
void Save() {}
void ResetToDefaults(const std::vector<std::string>&) {}
void LogSettings() {}
void ApplyDisplay() {}
Mode Desktop() { return {1280, 720}; }
Mode Output() { return Desktop(); }
Mode CachedOutput() { return Desktop(); }
std::vector<Monitor> Monitors() { return {{"headless", 1, Desktop(), true}}; }
void* FindMonitor(const std::string&) { return nullptr; }
// the game drawn at the window's own height in pixels; XBE_RENDER_HEIGHT=n fixes the height instead. A new height counts
// once it has held for a moment: each change drops every render target, too much for every step of a window drag.
// Render thread only
float RenderScale(uint32_t guest_height) {
    static const uint32_t fixed = [] {
        const char* e = std::getenv("XBE_RENDER_HEIGHT");
        return e ? uint32_t(std::max(std::atoi(e), 0)) : 0u;
    }();
    uint32_t w = 0, h = fixed;
    if (!h) {
        using clock = std::chrono::steady_clock;
        static uint32_t used = 0, seen = 0;
        static clock::time_point since;
        linuxwin::ClientSize(w, h);
        if (h != seen) {
            seen = h;
            since = clock::now();
        }
        if (!used || clock::now() - since > std::chrono::milliseconds(250)) used = seen;
        h = used;
    }
    return guest_height && h ? std::max(float(h) / float(guest_height), 1.0f) : 1.0f;
}
bool Widescreen() { return true; }
float PresentAspect() { return 16.0f / 9.0f; }
float FrameAspect() { return 16.0f / 9.0f; }
const char* StereoModeName(uint32_t) { return "off"; }
Renderer DefaultRenderer() { return Renderer::Vulkan; }

std::filesystem::path ExeDir() {
    static const std::filesystem::path dir = [] {
        std::error_code ec;
        auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
        return ec ? std::filesystem::current_path() : self.parent_path();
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
    LOGR("System: Linux x86-64, %u cores, %s renderer, %s audio", std::thread::hardware_concurrency(),
         linuxwin::g_use_vulkan ? "Vulkan" : "null (headless)", linuxaudio::Name());
}

}  // namespace app
