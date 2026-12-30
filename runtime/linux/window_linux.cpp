// Linux milestone M1: the SDL3 window for the Vulkan renderer (see window_linux.h).
#include "linux/window_linux.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include "app/game_info.h"
#include "compat/windows.h"
#include "core/log.h"
#include "linux/paths_linux.h"

namespace input {
void PublishKeyboard();  // input_linux.cpp
}

namespace linuxwin {

namespace {
SDL_Window* g_window = nullptr;
std::atomic<uint64_t> g_size{0};  // width << 32 | height, read as one
#ifdef __ANDROID__
std::atomic<uint32_t> g_foreground{0};
#endif

void StoreSize() {
    int w = 0, h = 0;
    if (g_window && SDL_GetWindowSizeInPixels(g_window, &w, &h)) {
        g_size = uint64_t(uint32_t(w)) << 32 | uint32_t(h);
    }
}
}  // namespace

#ifdef __APPLE__
std::string VulkanLibrary() {
    if (const char* e = SDL_getenv("XBE_VULKAN_LIB"); e && *e) return e;
    std::error_code ec;
    std::filesystem::path own = linuxpaths::SelfExe().parent_path() / "libMoltenVK.dylib";
    return std::filesystem::exists(own, ec) ? own.string() : "libMoltenVK.dylib";
}
#endif

bool Open(uint32_t width, uint32_t height, const char* title) {
    // SDL_VIDEO_DRIVER chooses between Wayland and X11; without it SDL tries Wayland first
#ifdef __APPLE__
    SDL_SetHint(SDL_HINT_VULKAN_LIBRARY, VulkanLibrary().c_str());
#endif
#ifdef __ANDROID__
    // the poll sentinel wakes SDL_WaitEventTimeout itself, which then spins a full core for the whole timeout
    // (SDL issue 16713, in the 3.4.16 we build with)
    SDL_SetHint(SDL_HINT_POLL_SENTINEL, "0");
#endif
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        LOGE("window: SDL_Init failed: %s", SDL_GetError());
        return false;
    }
#ifdef __ANDROID__
    // the whole screen, sideways: a resizable window would follow the phone into portrait and keep the system bars
    SDL_SetHint(SDL_HINT_ORIENTATIONS, "LandscapeLeft LandscapeRight");
    g_window = SDL_CreateWindow(title, int(width), int(height), SDL_WINDOW_VULKAN | SDL_WINDOW_FULLSCREEN);
#else
    // every pixel of a scaled display (Retina, Wayland), not a smaller picture the desktop enlarges
    g_window = SDL_CreateWindow(title, int(width), int(height),
                                SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
#endif
    if (!g_window) {
        LOGE("window: SDL_CreateWindow failed: %s", SDL_GetError());
        SDL_Quit();
        return false;
    }
    StoreSize();
    LOGR("window: SDL %d.%d.%d, video driver %s, %ux%u pixels", SDL_MAJOR_VERSION, SDL_MINOR_VERSION, SDL_MICRO_VERSION,
         SDL_GetCurrentVideoDriver() ? SDL_GetCurrentVideoDriver() : "?", uint32_t(g_size >> 32), uint32_t(g_size));
    return true;
}

void Close() {
    if (g_window) SDL_DestroyWindow(g_window);
    g_window = nullptr;
    SDL_Quit();
}

void* Handle() { return g_window; }

void Pump(uint32_t timeout_ms) {
    SDL_Event e;
    bool got = SDL_WaitEventTimeout(&e, int32_t(timeout_ms));
    while (got) {
        switch (e.type) {
            case SDL_EVENT_QUIT:
            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                LOGR("window: close requested");
                g_quit = true;
                break;
            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
            case SDL_EVENT_WINDOW_RESIZED:
                StoreSize();
                break;
#ifdef __ANDROID__
            case SDL_EVENT_DID_ENTER_FOREGROUND:
                g_foreground++;
                break;
#endif
#ifndef __ANDROID__  // the app's cheats menu keeps the switches there: a key would not reach it
            case SDL_EVENT_KEY_DOWN:  // the function keys, as the window message GameInfo::message takes on Windows
                if (app::kGame.message && !e.key.repeat && e.key.scancode >= SDL_SCANCODE_F1 &&
                    e.key.scancode <= SDL_SCANCODE_F12) {
                    intptr_t result = 0;
                    app::kGame.message(g_window, WM_KEYDOWN, VK_F1 + (e.key.scancode - SDL_SCANCODE_F1), 0, &result);
                }
                break;
#endif
            default: break;
        }
        got = SDL_PollEvent(&e);
    }
    input::PublishKeyboard();
}

#ifdef __ANDROID__
bool HasNativeWindow() {
    // SDL clears it when Android destroys the surface and sets it again with the new one
    return g_window && SDL_GetPointerProperty(SDL_GetWindowProperties(g_window), SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER,
                                              nullptr);
}

uint32_t ForegroundCount() { return g_foreground; }
#endif

void ClientSize(uint32_t& width, uint32_t& height) {
    const uint64_t size = g_size;
    width = uint32_t(size >> 32);
    height = uint32_t(size);
}

std::vector<const char*> InstanceExtensions() {
    Uint32 n = 0;
    const char* const* names = SDL_Vulkan_GetInstanceExtensions(&n);
    if (!names) {
        LOGE("window: SDL_Vulkan_GetInstanceExtensions failed: %s", SDL_GetError());
        return {};
    }
    return std::vector<const char*>(names, names + n);
}

bool CreateSurface(void* instance, uint64_t& surface) {
    VkSurfaceKHR s = nullptr;
#ifdef __APPLE__
    // the surface's Metal view belongs to AppKit, which only the main thread (in Pump) may touch
    struct Ask {
        VkInstance instance;
        VkSurfaceKHR surface = nullptr;
        std::string error;
    } ask{reinterpret_cast<VkInstance>(instance), nullptr, {}};
    auto make = [](void* p) {
        Ask& a = *static_cast<Ask*>(p);
        if (!SDL_Vulkan_CreateSurface(g_window, a.instance, nullptr, &a.surface)) a.error = SDL_GetError();
    };
    const bool made = g_window && SDL_RunOnMainThread(make, &ask, true) && ask.surface;
    s = ask.surface;
    if (!ask.error.empty()) SDL_SetError("%s", ask.error.c_str());
    if (!made) {
#else
    if (!g_window || !SDL_Vulkan_CreateSurface(g_window, reinterpret_cast<VkInstance>(instance), nullptr, &s)) {
#endif
        LOGE("window: SDL_Vulkan_CreateSurface failed: %s", SDL_GetError());
        return false;
    }
    surface = reinterpret_cast<uint64_t>(s);
    return true;
}

}  // namespace linuxwin
