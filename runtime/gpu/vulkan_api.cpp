#include "gpu/vulkan_api.h"

#include <cstring>

#ifndef _WIN32
#include <dlfcn.h>

#include "linux/window_linux.h"
#endif

namespace gpu {

#define VK_DEFINE_FUNCTION(name) PFN_##name name = nullptr;
PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
VK_GLOBAL_FUNCTIONS(VK_DEFINE_FUNCTION)
VK_INSTANCE_FUNCTIONS(VK_DEFINE_FUNCTION)
VK_DEVICE_FUNCTIONS(VK_DEFINE_FUNCTION)
#undef VK_DEFINE_FUNCTION

bool LoadVulkan() {
    // kept to the exit: a renderer swapped in later loads it again
#ifdef _WIN32
    static HMODULE dll = LoadLibraryW(L"vulkan-1.dll");
    if (!dll) return false;
    auto proc = reinterpret_cast<void*>(GetProcAddress(dll, "vkGetInstanceProcAddr"));
#else
    static void* dll = [] {
#ifdef __APPLE__
        return dlopen(linuxwin::VulkanLibrary().c_str(), RTLD_NOW | RTLD_LOCAL);
#else
        void* h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        return h ? h : dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
#endif
    }();
    if (!dll) return false;
    auto proc = dlsym(dll, "vkGetInstanceProcAddr");
#endif
    vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(proc);
    if (!vkGetInstanceProcAddr) return false;
#define VK_LOAD_GLOBAL(name) name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(nullptr, #name));
    VK_GLOBAL_FUNCTIONS(VK_LOAD_GLOBAL)
#undef VK_LOAD_GLOBAL
    return vkCreateInstance && vkEnumerateInstanceExtensionProperties && vkEnumerateInstanceVersion;
}

void LoadInstanceFunctions(VkInstance instance) {
#define VK_LOAD_INSTANCE(name) name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(instance, #name));
    VK_INSTANCE_FUNCTIONS(VK_LOAD_INSTANCE)
#undef VK_LOAD_INSTANCE
}

// the name a Vulkan 1.1 device knows a newer function by
static const char* CompatName(const char* name) {
    static constexpr const char* kNames[][2] = {
        {"vkQueueSubmit2", "vkQueueSubmit2KHR"},
        {"vkCmdPipelineBarrier2", "vkCmdPipelineBarrier2KHR"},
        {"vkWaitSemaphores", "vkWaitSemaphoresKHR"},
        {"vkGetSemaphoreCounterValue", "vkGetSemaphoreCounterValueKHR"},
        {"vkCmdSetPrimitiveTopology", "vkCmdSetPrimitiveTopologyEXT"},
        {"vkCmdBindVertexBuffers2", "vkCmdBindVertexBuffers2EXT"}};
    for (auto& n : kNames)
        if (!std::strcmp(name, n[0])) return n[1];
    return name;
}

const char* LoadDeviceFunctions(VkDevice device, bool compat) {
    const char* missing = nullptr;
#define VK_LOAD_DEVICE(name)                                                      \
    name = reinterpret_cast<PFN_##name>(                                          \
        vkGetDeviceProcAddr(device, compat ? CompatName(#name) : #name));          \
    if (!name && !missing && !(compat && std::strstr(#name, "Rendering"))) missing = #name;
    VK_DEVICE_FUNCTIONS(VK_LOAD_DEVICE)
#undef VK_LOAD_DEVICE
    return missing;
}

}  // namespace gpu
