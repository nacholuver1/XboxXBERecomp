// Linux milestone M1: the output window (SDL3) the Vulkan renderer presents to. Created and pumped on the main thread;
// the render thread only asks for its size and makes the surface.
#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace linuxwin {

// --renderer vulkan: the Vulkan renderer draws to the window, else the null renderer counts the draws and drops them
inline std::atomic<bool> g_use_vulkan{false};
// the window was closed, or a quit was asked for
inline std::atomic<bool> g_quit{false};

#ifdef __APPLE__
// the Vulkan library SDL and the renderer both load: XBE_VULKAN_LIB, else MoltenVK beside the executable
std::string VulkanLibrary();
#endif

// main thread: SDL's video system and a Vulkan capable window; false with the reason logged
bool Open(uint32_t width, uint32_t height, const char* title);
void Close();
void* Handle();  // the SDL_Window, null before Open
// main thread: handles events for up to timeout_ms (quit on close, resize bookkeeping)
void Pump(uint32_t timeout_ms);
// any thread: the window's size in pixels as of the last event
void ClientSize(uint32_t& width, uint32_t& height);
// any thread: the instance extensions a surface needs (VK_KHR_surface and the platform's); empty on failure
std::vector<const char*> InstanceExtensions();
// any thread: a surface of the window on the instance (a VkInstance), as a VkSurfaceKHR handle
bool CreateSurface(void* instance, uint64_t& surface);
#ifdef __ANDROID__
// any thread: whether the phone's window exists to draw on (it goes while the app is off the screen), and how often the
// app has come back to the screen since it started
bool HasNativeWindow();
uint32_t ForegroundCount();
#endif

}  // namespace linuxwin
