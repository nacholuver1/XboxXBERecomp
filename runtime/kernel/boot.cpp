#ifdef __ANDROID__
#include <SDL3/SDL_system.h>
#include <jni.h>
#include <chrono>
#include <thread>
#endif
#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>
#ifdef __APPLE__
#include <crt_externs.h>
#else
#include <linux/close_range.h>
#include <sys/syscall.h>
#endif

#include <cerrno>
#include <filesystem>
#endif
#include <algorithm>
#include <cstring>
#include <cwchar>
#include <cstdlib>
#include <fstream>

#include "app/app.h"
#include "core/input.h"
#include "gpu/xr.h"
#include "kernel/kernel.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include "xbe/xbe.h"
#ifdef __APPLE__
#include "linux/paths_linux.h"
#endif
#ifndef _WIN32
namespace gpu::texturedumper {
void DrainPngWrites();  // linux/gpu_stubs_linux.cpp
}
#endif

namespace dispatch {
void Init();
uint32_t EntryPoint();
uint32_t KernelThunkAddress(uint32_t ordinal);
}  // namespace dispatch

namespace xnet {
void CloseSockets();  // xdk/xnet.cpp
}

namespace kernel {

uint8_t* g_base = nullptr;
std::string g_launch_file;

namespace {
uint32_t g_saved_data = 0;
bool g_mark = false, g_kept_marked = false;
std::string g_picture, g_kept_picture;  // the last picture the title showed, raw path string with its terminator
constexpr uint32_t kPersistMagic = 0x50535044;  // "DPSP"
constexpr uint32_t kMaxHostSide = 16384;
HostPicture g_host, g_kept_host;
std::vector<uint8_t> g_kept_pixels;  // the kept display as the guest has it
uint32_t g_kept_size = 0;            // its surface's Size: width, height, pitch

std::string PersistFile() { return g_launch_file.substr(0, g_launch_file.find_last_of("/\\") + 1) + "display.bin"; }

void LoadHostDisplay(std::ifstream& f, const uint8_t* guest, uint32_t bytes, uint32_t size) {
    uint32_t side[2] = {};
    if (!f.read(reinterpret_cast<char*>(side), sizeof side)) return;
    if (!side[0] || !side[1] || side[0] > kMaxHostSide || side[1] > kMaxHostSide) return;
    HostPicture p{side[0], side[1], std::vector<uint8_t>(size_t(side[0]) * side[1] * 4)};
    if (!f.read(reinterpret_cast<char*>(p.px.data()), std::streamsize(p.px.size()))) return;
    g_kept_host = std::move(p);
    g_kept_pixels.assign(guest, guest + bytes);
    g_kept_size = size;
}

// surface header (Common, Data, Lock, Format, Size) then the pixels at +0x40, as the XDK lays out its persisted copy
void LoadPersistedDisplay() {
    std::ifstream f(PersistFile(), std::ios::binary);
    uint32_t head[7] = {};
    if (!f.read(reinterpret_cast<char*>(head), sizeof head) || head[0] != kPersistMagic || !head[4] || head[4] > 0x800000 ||
        head[6] > 1040)
        return;
    uint32_t block = mem::AllocContiguous(0x40 + head[4], 0, 0xFFFFFFFF, 0x1000);
    if (!block || !f.read(static_cast<char*>(HostPtr(block + 0x40)), head[4])) return;
    g_kept_picture.resize(head[6]);
    if (!f.read(g_kept_picture.data(), head[6])) g_kept_picture.clear();
    LoadHostDisplay(f, static_cast<const uint8_t*>(HostPtr(block + 0x40)), head[4], head[3]);
    W32(block, (head[1] & 0xFFFF0000) | 1);
    W32(block + 4, mem::PhysicalFromVirtual(block + 0x40));
    W32(block + 8, 0);
    W32(block + 0xC, head[2]);
    W32(block + 0x10, head[3]);
    g_saved_data = block;
    g_kept_marked = head[5] != 0;
    LOGI("boot: display kept from the previous run, %u bytes%s", head[4], g_kept_marked ? ", marked" : "");
}
}  // namespace

void SavePersistedDisplay(uint32_t common, uint32_t format, uint32_t size, const void* pixels, uint32_t bytes) {
    if (FILE* f = std::fopen(PersistFile().c_str(), "wb")) {
        uint32_t head[7] = {kPersistMagic, common, format, size, bytes, g_mark, uint32_t(g_picture.size())};
        std::fwrite(head, sizeof head, 1, f);
        std::fwrite(pixels, 1, bytes, f);
        std::fwrite(g_picture.data(), 1, g_picture.size(), f);
        uint32_t side[2] = {g_host.w, g_host.h};
        std::fwrite(side, sizeof side, 1, f);
        std::fwrite(g_host.px.data(), 1, g_host.px.size(), f);
        std::fclose(f);
    }
}

void SetHostDisplay(HostPicture picture) { g_host = std::move(picture); }

const HostPicture* KeptHostDisplay(const void* pixels, uint32_t pitch, uint32_t w, uint32_t h) {
    uint32_t kept_w = (g_kept_size & 0xFFF) + 1;
    uint32_t kept_h = (g_kept_size >> 12 & 0xFFF) + 1;
    uint32_t kept_pitch = ((g_kept_size >> 24) + 1) * 64;
    if (g_kept_host.px.empty() || w != kept_w || h != kept_h || w * 4 > kept_pitch) return nullptr;
    if (size_t(kept_pitch) * h > g_kept_pixels.size()) return nullptr;
    for (uint32_t y = 0; y < h; y++) {
        const uint8_t* a = static_cast<const uint8_t*>(pixels) + size_t(y) * pitch;
        const uint8_t* b = &g_kept_pixels[size_t(y) * kept_pitch];
        for (uint32_t x = 0; x < w; x++) {
            if (!std::memcmp(a + x * 4, b + x * 4, 3)) continue;
            g_kept_host = {};  // the title shows pixels of its own by now
            return nullptr;
        }
    }
    return &g_kept_host;
}

void MarkPersistedDisplay() { g_mark = true; }
bool KeptDisplayMarked() { return g_kept_marked; }
void SetShownPicture(std::string path) { g_picture = std::move(path); }
const std::string& KeptPicture() { return g_kept_picture; }

uint32_t SavedDataAddress() { return g_saved_data; }
void SetSavedDataAddress(uint32_t surface) { g_saved_data = surface; }
const xbe::Image* g_image = nullptr;
static xbe::Image g_xbe;

bool Boot(std::vector<uint8_t> xbe, const std::string& xbe_name, const std::string& game_dir, const std::string& data_dir) {
    if (!mem::Init()) return false;
    g_base = mem::Base();

    std::string err;
    if (!g_xbe.Parse(std::move(xbe), err)) {
        LOGE("boot: %s: %s", xbe_name.c_str(), err.c_str());
        return false;
    }
    g_image = &g_xbe;
    const xbe::Image& img = g_xbe;
    if (img.entry != dispatch::EntryPoint()) {
        LOGE("boot: %s entry %08X does not match the recompiled entry %08X, wrong executable", xbe_name.c_str(), img.entry,
             dispatch::EntryPoint());
        return false;
    }
    LOGI("boot: title %08X, entry %08X, %zu sections", img.title_id, img.entry, img.sections.size());
    for (auto& l : img.libraries) LOGI("boot: library %-8s %u.%u.%u", l.name.c_str(), l.major, l.minor, l.build);

    mem::ReserveImage(img.base, img.image_size);
    std::memcpy(g_base + img.base, img.file.data(), std::min<size_t>(img.header_size, img.file.size()));
    // XBE header 0x120 points at the section headers, 56 bytes each, +0x18 is the reference count that marks one loaded
    uint32_t sec_hdr = img.U32(0x120);
    for (size_t i = 0; i < img.sections.size(); i++) {
        auto& s = img.sections[i];
        if (!(s.flags & xbe::kPreload)) continue;
        std::memcpy(g_base + s.va, img.file.data() + s.raw, std::min(s.rsize, s.vsize));
        W32(sec_hdr + uint32_t(i) * 56 + 0x18, 1);
    }
    if (app::kGame.loaded) app::kGame.loaded();

    InitKernelData();
    InitSignatureKeys();
    dispatch::Init();

    uint32_t missing = 0;
    for (uint32_t slot = img.kernel_thunk;; slot += 4) {
        uint32_t v = R32(slot);
        if (!v) break;
        uint32_t ord = v & 0x7FFFFFFF;  // high bit flags an import by ordinal
        uint32_t data = DataAddress(ord);
        W32(slot, data ? data : dispatch::KernelThunkAddress(ord));
        if (!HasExport(ord)) {
            LOGW("boot: kernel import %u (%s) has no implementation", ord, ExportName(ord));
            missing++;
        }
    }
    LOGI("boot: kernel imports resolved, %u missing", missing);

    MountDefaults(game_dir, data_dir);
    MigrateSaveSignatures(data_dir);

    // a quick reboot into this title left its launch data page behind
    g_launch_file = data_dir + "/launch.bin";
    std::ifstream lf(g_launch_file, std::ios::binary);
    if (lf) {
        uint32_t page = mem::AllocContiguous(0x1000, 0, 0xFFFFFFFF, 0x1000);
        lf.read(static_cast<char*>(HostPtr(page)), 0x1000);
        lf.close();
        std::remove(g_launch_file.c_str());
        W32(g_launch_data_page_va, page);
        LOGI("boot: launch data from the previous run, type %u", R32(page));
        LoadPersistedDisplay();
    }
    std::remove(PersistFile().c_str());

    uint32_t tls = 0;
    if (img.tls_addr) tls = ((img.tls.data_end - img.tls.data_start + img.tls.zero_fill + 15) & ~15u) + 4;
    ThreadRef t = CreateThread(std::max<uint32_t>(img.stack_commit, 0x10000), tls, 0, img.entry, 0, false);
    return StartThread(t);
}

const char* ImageExe(std::string xbe_path) {
    for (char& c : xbe_path) c = char(std::tolower(uint8_t(c)));
    // Xbox paths ignore case; a row keeps the xbe's own name, which the code DLL and config lookups compare exactly
    for (auto& [xbe, exe] : app::kGame.images) {
        std::string name = xbe;
        for (char& c : name) c = char(std::tolower(uint8_t(c)));
        size_t n = name.size();
        if (xbe_path.size() >= n && xbe_path.compare(xbe_path.size() - n, n, name) == 0 &&
            (xbe_path.size() == n || xbe_path[xbe_path.size() - n - 1] == '\\' || xbe_path[xbe_path.size() - n - 1] == ';'))
            return exe;
    }
    return nullptr;
}

#ifndef _WIN32
// no handover on Linux: the old window closes and the new one opens
std::wstring HandoverEvent(unsigned long process) { return L"Handover-" + std::to_wstring(process); }

#ifdef __ANDROID__
namespace {

// the activity's restartGame(): a helper activity in its own process ends this one and starts the game again
bool RestartActivity() {
    bool asked = false;
    // a thread of its own: Java must not run on a guest thread's stack
    std::thread([&asked] {
        JNIEnv* env = static_cast<JNIEnv*>(SDL_GetAndroidJNIEnv());
        jobject activity = static_cast<jobject>(SDL_GetAndroidActivity());
        if (!env || !activity) return;
        jclass cls = env->GetObjectClass(activity);
        jmethodID restart = env->GetMethodID(cls, "restartGame", "()V");
        if (restart) env->CallVoidMethod(activity, restart);
        asked = restart && !env->ExceptionCheck();
        if (env->ExceptionCheck()) {
            env->ExceptionDescribe();
            env->ExceptionClear();
        }
        env->DeleteLocalRef(cls);
        env->DeleteLocalRef(activity);
    }).join();
    return asked;
}

}  // namespace

// one image on Android, so the restart is always into this app; HalReturnToFirmware has left launch.bin for it
void Relaunch(const char* exe) {
    ::gpu::texturedumper::DrainPngWrites();
    LOGR("relaunch: restarting into %s", exe);
    logx::Flush();
    if (RestartActivity()) {
        std::this_thread::sleep_for(std::chrono::seconds(10));  // the helper ends this process
        LOGE("relaunch: the restart did not end this process");
    } else {
        LOGE("relaunch: the restart could not be asked for");
    }
    logx::Flush();
    std::_Exit(0);
}
#else
// the process replaces itself, so whoever waits for it (a terminal, RecompLauncher) keeps waiting for the same one;
// the environment, with the folders the first-start driver chose, goes along. Linux builds only the one image, so exe
// is this program, whatever its file is called by now
void Relaunch(const char* exe) {
    ::gpu::texturedumper::DrainPngWrites();
    // our own command line again
#ifdef __APPLE__
    std::vector<std::string> args(*_NSGetArgv(), *_NSGetArgv() + *_NSGetArgc());
#else
    std::ifstream cmdline("/proc/self/cmdline", std::ios::binary);  // its arguments ended by zero bytes
    std::vector<std::string> args;
    for (std::string a; std::getline(cmdline, a, '\0');) args.push_back(a);
#endif
    if (args.empty()) {
        LOGE("relaunch: the command line could not be read");
        logx::Flush();
        std::_Exit(1);
    }
    // right after the program: at the end, an option left without its value would take the marker for it
    if (args.size() < 2 || args[1] != "--relaunched") args.insert(args.begin() + 1, "--relaunched");
    // the game's on/off options as they are now: a key may have changed one since the start
    for (const app::Option& o : app::kGame.options) {
        if (!o.flag) continue;
        const std::string name = std::string("--") + o.key;
        std::erase_if(args, [&](const std::string& a) { return a == name || a.starts_with(name + "="); });
        args.insert(args.begin() + 2, name + (*o.flag ? "=1" : "=0"));
    }
    std::vector<char*> argv;
    for (std::string& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    LOGR("relaunch: restarting into %s", exe);
    logx::Flush();
    std::fflush(stdout);
    // the window, the GPU, sound, sockets and the game's files must not pile up in the new image: all close at exec
#ifdef __APPLE__
    for (int fd = 3; fd < std::min(getdtablesize(), 10240); fd++) fcntl(fd, F_SETFD, FD_CLOEXEC);
#else
    // UNSHARE: this thread gets its own descriptor table first, so what other threads open meanwhile is not carried.
    // Needs Linux 5.11, older than any system this build runs on (glibc 2.35); without it the restart still happens
    if (syscall(SYS_close_range, 3u, ~0u, CLOSE_RANGE_UNSHARE | CLOSE_RANGE_CLOEXEC) != 0)
        LOGE("relaunch: close_range failed (%s): open files are carried into the restart", std::strerror(errno));
#endif
    sigset_t none;
    sigemptyset(&none);
    pthread_sigmask(SIG_SETMASK, &none, nullptr);  // the mask outlives exec; this thread's may block the quit signals
#ifdef __APPLE__
    execv(linuxpaths::SelfExe().c_str(), argv.data());
#else
    execv("/proc/self/exe", argv.data());
#endif
    LOGE("relaunch: cannot restart: %s", std::strerror(errno));
    logx::Flush();
    std::_Exit(1);
}
#endif
#else
std::wstring HandoverEvent(unsigned long process) {
    return L"Local\\" + std::wstring(app::kGame.name) + L"Handover-" + std::to_wstring(process);
}

namespace {

constexpr wchar_t kWindowArgument[] = L" --window ";

// the arguments without one an earlier launch gave, " --name value"
std::wstring WithoutArgument(std::wstring args, const wchar_t* name) {
    size_t at = args.find(name);
    if (at == std::wstring::npos) return args;
    size_t end = args.find(L' ', at + std::wcslen(name));
    return args.erase(at, end == std::wstring::npos ? std::wstring::npos : end - at);
}

// the window's place, so the next instance opens on the same monitor (app/main.cpp)
std::wstring WindowArgument() {
    HWND hwnd = static_cast<HWND>(app::Window());
    RECT r;
    if (!hwnd || IsIconic(hwnd) || !GetWindowRect(hwnd, &r)) return L"";
    std::wstring rect = std::to_wstring(r.left) + L"," + std::to_wstring(r.top) + L"," + std::to_wstring(r.right) +
                        L"," + std::to_wstring(r.bottom);
    return kWindowArgument + rect;
}

}  // namespace

void Relaunch(const char* exe) {
    logx::Flush();
    wchar_t self[MAX_PATH];
    GetModuleFileNameW(nullptr, self, MAX_PATH);
    std::wstring path = self;
    path = path.substr(0, path.find_last_of(L'\\') + 1) + std::wstring(exe, exe + std::strlen(exe)) + L".exe";
    // the command line keeps its arguments (--instance) behind the new executable
    std::wstring line = GetCommandLineW();
    size_t args = line[0] == L'"' ? line.find(L'"', 1) + 1 : line.find(L' ');
    std::wstring rest = args == std::wstring::npos ? L"" : WithoutArgument(line.substr(args), kWindowArgument);
    line = L"\"" + path + L"\"" + rest + WindowArgument();
    if (line.find(L"--relaunched") == std::wstring::npos) line += L" --relaunched";  // no boot splash again
    // this process lives on through the handover: the new one binds the same ports
    xnet::CloseSockets();
    // the new process finds the controllers again some time after it starts: until then it shows these ports in use
    wchar_t pads[16];
    swprintf(pads, 16, L"%X", unsigned(input::ConnectedPorts()));
    SetEnvironmentVariableW(input::kRelaunchPads, pads);
    wchar_t me[16];
    swprintf(me, 16, L"%lu", GetCurrentProcessId());
    SetEnvironmentVariableW(kRelaunchParent, me);
    STARTUPINFOW si{sizeof(si)};
    PROCESS_INFORMATION pi{};
    if (CreateProcessW(path.c_str(), line.data(), nullptr, nullptr, FALSE, CREATE_SUSPENDED, nullptr, nullptr, &si, &pi)) {
        // this window stays up until the new instance shows its first frames (HandoverEvent), so no gap shows
        HANDLE ready = CreateEventW(nullptr, TRUE, FALSE, HandoverEvent(pi.dwProcessId).c_str());
        AllowSetForegroundWindow(pi.dwProcessId);
        g_relaunching = true;
        ResumeThread(pi.hThread);
        HANDLE wait[] = {ready, pi.hProcess};
        ULONGLONG t0 = GetTickCount64();
        DWORD waited = ready ? WaitForMultipleObjects(2, wait, FALSE, 15000) : WAIT_FAILED;
        LOGR("relaunch: waited %llu ms for the new instance (%s)", (unsigned long long)(GetTickCount64() - t0),
             waited == WAIT_OBJECT_0 ? "first frames shown" : waited == WAIT_OBJECT_0 + 1 ? "it exited" : "timed out");
        logx::Flush();
        if (ready) ::CloseHandle(ready);
        ::CloseHandle(pi.hThread);
        ::CloseHandle(pi.hProcess);
    } else {
        LOGE("relaunch: cannot start %s.exe (%lu)", exe, GetLastError());
    }
    xr::StopForExit();  // a live headset session makes the process's exit slow, and the new instance waits for it
    std::_Exit(0);
}
#endif

void Shutdown(int code) {
#ifndef _WIN32
    ::gpu::texturedumper::DrainPngWrites();  // a screenshot being written is finished before the process ends
#endif
    LOGR("Exit (%d)", code);
    logx::Flush();
    std::_Exit(code);
}

}  // namespace kernel
