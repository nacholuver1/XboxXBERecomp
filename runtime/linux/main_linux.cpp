// Linux: the entry point. <exe> <game path> [--seconds N] [--renderer null|vulkan] [--audio null|sdl] [--render-percent N]
// [--<option>[=0|1]]: finds the game (a disc image or a folder), boots the guest and keeps the main thread for the
// window's events (Vulkan) or just the clock (null).
// A SIGINT, SIGTERM or a closed window ends the run through the same clean exit as --seconds.
#include <vector>
#include <string>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>

#include "app/app.h"
#include "app/game_info.h"
#include "core/input.h"
#include "core/log.h"
#include "image_symbols.h"
#include "kernel/kernel.h"
#include "linux/audio_linux.h"
#include "linux/crash_linux.h"
#include "linux/paths_linux.h"
#include "linux/window_linux.h"

namespace {
std::atomic<bool> g_signal{false};
static_assert(std::atomic<bool>::is_always_lock_free, "signal flag must be lock-free");
void OnSignal(int) { g_signal.store(true); }

// "<key>", "<key>=1" or "<key>=0" sets an on/off switch
bool SetFlag(const char* text, const char* key, bool& flag) {
    const size_t n = std::strlen(key);
    if (std::strncmp(text, key, n)) return false;
    const char* rest = text + n;
    if (!*rest || !std::strcmp(rest, "=1")) flag = true;
    else if (!std::strcmp(rest, "=0")) flag = false;
    else return false;
    return true;
}

// the game's on/off options (GameInfo::options), original_aspect, and game_fps=<number>
bool SetKey(const char* text) {
    if (SetFlag(text, "original_aspect", app::Get().original_aspect)) return true;
    for (const app::Option& o : app::kGame.options) {
        if (o.flag) {
            if (SetFlag(text, o.key, *o.flag)) return true;
        } else if (!std::strcmp(o.key, "game_fps") && !std::strncmp(text, "game_fps=", 9)) {
            uint32_t v = 0;
            const char* end = text + std::strlen(text);
            const auto [stop, error] = std::from_chars(text + 9, end, v);
            if (error != std::errc() || stop != end) return false;
            *o.value = v;
            return true;
        }
    }
    return false;
}

// the same as --<key>... on the command line
bool SetOption(const char* arg) { return !std::strncmp(arg, "--", 2) && SetKey(arg + 2); }

int UnknownOption(const char* arg) {
    std::fprintf(stderr, "unknown option or missing value: %s\noptions: --seconds N, --renderer null|vulkan, "
                         "--audio null|sdl, --render-percent N, --original_aspect[=0|1], --game_fps=N", arg);
    for (const app::Option& o : app::kGame.options)
        if (o.flag) std::fprintf(stderr, ", --%s[=0|1]", o.key);
    std::fprintf(stderr, "\n");
    return 2;
}
}  // namespace

#ifdef __ANDROID__
// the app's activity loads this as libmain.so and calls SDL_main, which SDL_main.h renames main to
#include <SDL3/SDL_main.h>
#include <SDL3/SDL_system.h>
#endif

int main(int argc, char** argv) {
#ifdef __ANDROID__
    // an app has no HOME and no exe folder of its own: everything goes to the app's files folder, which adb can read
    if (const char* files = SDL_GetAndroidExternalStoragePath()) {
        const std::string data_dir = std::string(files) + "/data";
        std::error_code made;
        std::filesystem::create_directories(data_dir, made);  // DataDir() takes only a folder that exists
        setenv("CS_DATA_DIR", data_dir.c_str(), 0);
        setenv("CS_CONFIG_DIR", data_dir.c_str(), 0);
    }
    setenv("XBE_LOG", "1", 0);
    // controllers through Android's own input, also on USB: the app sees their keys (Select opens the cheats menu)
    setenv("SDL_JOYSTICK_HIDAPI", "0", 0);
#endif
    int seconds = 0;
    int render_percent = 0;  // 0: as settings.toml says
    bool relaunched = false;  // kernel::Relaunch started this image again: the session and its log carry on
    const char* renderer = std::getenv("XBE_RENDERER");
    if (!renderer) renderer = "vulkan";  // --renderer null: a headless run
    const char* audio_out = nullptr;
    std::vector<std::string> options;  // --option key=value: what --key=value takes, over the settings file
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--seconds") && i + 1 < argc && std::isdigit(uint8_t(argv[i + 1][0])))
            seconds = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--renderer") && i + 1 < argc) renderer = argv[++i];
        else if (!std::strcmp(argv[i], "--audio") && i + 1 < argc) audio_out = argv[++i];
        else if (!std::strcmp(argv[i], "--render-percent")) {
            const char* v = i + 1 < argc ? argv[++i] : "";
            const char* end = v + std::strlen(v);
            const auto [stop, error] = std::from_chars(v, end, render_percent);
            if (error != std::errc() || stop != end) {
                std::fprintf(stderr, "--render-percent takes a number from 20 to 300, not '%s'\n", v);
                return 2;
            }
            render_percent = std::clamp(render_percent, 20, 300);
        }
        else if (!std::strcmp(argv[i], "--relaunched")) relaunched = true;
#ifdef __ANDROID__
        else if (!std::strcmp(argv[i], "--option") && i + 1 < argc) options.push_back(argv[++i]);
#endif
        else if (argv[i][0] != '-') app::Get().game_path = argv[i];
        else if (!SetOption(argv[i])) return UnknownOption(argv[i]);
    }
    if (std::strcmp(renderer, "null") && std::strcmp(renderer, "vulkan")) {
        std::fprintf(stderr, "--renderer takes null or vulkan, not '%s'\n", renderer);
        return 2;
    }
    if (audio_out && std::strcmp(audio_out, "null") && std::strcmp(audio_out, "sdl")) {
        std::fprintf(stderr, "--audio takes null or sdl, not '%s'\n", audio_out);
        return 2;
    }
    linuxwin::g_use_vulkan = !std::strcmp(renderer, "vulkan");
    // the sound follows the renderer unless --audio says: a window plays sound, a headless run drops it
    const bool sdl_audio = audio_out ? !std::strcmp(audio_out, "sdl") : linuxwin::g_use_vulkan.load();
    linuxaudio::g_output = sdl_audio ? linuxaudio::Output::Sdl : linuxaudio::Output::Null;
#ifdef __APPLE__
    // the shader compiler beside the executable, unless XBE_DXC_DIR names another
    const std::filesystem::path own = linuxpaths::SelfExe().parent_path();
    std::error_code own_ec;
    if (std::filesystem::exists(own / "libdxcompiler.dylib", own_ec)) setenv("XBE_DXC_DIR", own.c_str(), 0);
#endif
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, OnSignal);
    std::signal(SIGTERM, OnSignal);
    std::string log = app::kGame.log;
    if (app::Instance() > 1) log += "-" + std::to_string(app::Instance());
    // settings, logs and saves: the XDG folders, or beside the exe (portable.txt) or RECOMPLAUNCHER_DATA (linux/paths_linux.h)
    const std::filesystem::path data = linuxpaths::DataDir();
    const std::string log_dir = (data / "logs").string();
    logx::Init(log_dir, log, relaunched);
    linuxcrash::Install(log_dir.c_str());
    if (std::string n = linuxpaths::FallbackNote(); !n.empty()) LOGR("note: %s", n.c_str());
    LOGR("folders: data %s, settings %s%s", data.string().c_str(), linuxpaths::ConfigDir().string().c_str(),
         linuxpaths::Overridden() ? " (portable or launcher folder)" : "");
#ifdef __ANDROID__
    const std::string app_game = app::Get().game_path;
    app::Load();
    // the app says where the disc is at each start (a held descriptor): a saved game_path must not replace it
    if (!app_game.empty()) app::Get().game_path = app_game;
#else
    app::Load();
#endif
    for (const std::string& option : options) SetKey(option.c_str());
    // the command line wins
    if (render_percent) app::Get().render_percent = uint32_t(render_percent);
    for (int i = 1; i < argc; i++) SetOption(argv[i]);
    if (app::kGame.init) app::kGame.init();
    app::LogSystem();

    // the window comes before the guest boots: the renderer makes its surface when the title creates its device
    if (linuxwin::g_use_vulkan && !linuxwin::Open(1280, 720, "Crimson Skies")) {
        LOGE("The window could not be opened (--renderer null runs without one)");
        logx::Flush();
        return 1;
    }
    app::GameFiles game;
    if (!app::FindGame(game)) return 1;
    if (app::kGame.program) app::kGame.program(game.xbe);
    if (!app::PrepareGameCode(game)) return 1;
    input::Init();
    if (sdl_audio) linuxaudio::InitSdl();  // on this (the main) thread, before the guest asks for a sound device
    if (app::kGame.window) app::kGame.window(nullptr);
    std::string hdd = app::Instance() > 1 ? "hdd" + std::to_string(app::Instance()) : "hdd";
    if (!kernel::Boot(std::move(game.xbe), IMAGE_XBE, game.dir.string(), (data / hdd).string())) {
        LOGE("The game failed to start");
        logx::Flush();
        return 1;
    }
    // the guest threads run it; this thread handles the window's events until the time is up or a quit comes
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (!g_signal.load() && !linuxwin::g_quit) {
        if (seconds > 0 && std::chrono::steady_clock::now() >= end) break;
        if (linuxwin::g_use_vulkan) linuxwin::Pump(50);
        else std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (g_signal.load() || linuxwin::g_quit) LOGR("quit requested (%s)", g_signal.load() ? "signal" : "window");
    else LOGR("headless run of %d s over", seconds);
    logx::Flush();
    kernel::Shutdown(0);
#ifdef __ANDROID__
    std::_Exit(0);  // the process would otherwise live on, and a second start would find the old state
#endif
    return 0;
}
