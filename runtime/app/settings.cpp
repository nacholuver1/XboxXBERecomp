// the settings file beside the exe
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>

#include <toml++/toml.hpp>

#include "app/app.h"
#include "audio/audio.h"
#include "core/log.h"
#include "gpu/stereo.h"
#include "gpu/xr.h"

static_assert(stereo::kLeiaSR == 5 && stereo::kOpenXR == 6, "Settings in app.h names these modes by their numbers");
#include "gpu/backend.h"

namespace app {

namespace {

const char* kModes[] = {"fullscreen", "borderless", "windowed"};
// by Renderer
const char* kRenderers[] = {"d3d11", "d3d12", "vulkan"};

// settings files before the renderer key had direct3d = 11 or 12
Renderer ParseRenderer(const toml::table& t, Renderer fallback) {
    std::string name = t["renderer"].value_or(std::string());
    for (uint32_t i = 0; i < std::size(kRenderers); i++) {
        if (name == kRenderers[i]) return Renderer(i);
    }
    if (auto old = t["direct3d"].value<int64_t>()) return *old == 11 ? Renderer::D3D11 : Renderer::D3D12;
    return fallback;
}

const char* kStereoModes[stereo::kModes] = {"off", "sbs", "sbs_full", "ou", "ou_full", "leiasr", "openxr"};

std::filesystem::path File() { return ExeDir() / kGame.settings; }

}  // namespace

const char* StereoModeName(uint32_t mode) { return kStereoModes[mode < stereo::kModes ? mode : 0]; }
// Direct3D 12 where it runs, as in our releases. Upstream picks Vulkan on Wine and Proton; here Vulkan is opt-in (the
// renderer setting) until it matches Direct3D 12, because stereoscopic 3D and the headset output are Direct3D 12 only
Renderer DefaultRenderer() {
    return gpu::D3D12Supported() ? Renderer::D3D12 : Renderer::D3D11;
}

Settings& Get() {
    static Settings s;
    return s;
}

namespace {
// the defaults, as they were before the settings file first loaded
struct Defaults {
    bool taken = false;
    Settings settings;
    std::vector<uint32_t> options;  // kGame.options in order, a flag as 0 or 1
} g_defaults;
}  // namespace

void Load() {
    Settings& s = Get();
    if (!g_defaults.taken) {
        g_defaults.taken = true;
        g_defaults.settings = s;
        for (const Option& o : kGame.options) g_defaults.options.push_back(o.flag ? uint32_t(*o.flag) : *o.value);
    }
    toml::table t;
    try {
        t = toml::parse_file(File().string());
    } catch (...) {
        return;
    }
    s.monitor = t["monitor"].value_or(s.monitor);
    std::string mode = t["display_mode"].value_or(std::string(kModes[uint32_t(s.display_mode)]));
    for (uint32_t i = 0; i < 3; i++)
        if (mode == kModes[i]) s.display_mode = DisplayMode(i);
    s.width = t["width"].value_or(s.width);
    s.height = t["height"].value_or(s.height);
    s.render_percent = t["render_percent"].value_or(s.render_percent);
    s.fps_cap = t["fps_cap"].value_or(s.fps_cap);
    s.colour_blind = std::min(t["colour_blind"].value_or(s.colour_blind), 3u);
    s.vsync = t["vsync"].value_or(s.vsync);
    s.hdr_output = t["hdr_output"].value_or(s.hdr_output);
    s.msaa = std::min(t["msaa"].value_or(s.msaa), 8u);
    s.aniso = t["anisotropic_filtering"].value_or(s.aniso);
    s.fxaa = t["fxaa"].value_or(s.fxaa);
    s.fsr = t["fsr"].value_or(s.fsr);
    s.sharpening = std::min(t["sharpening"].value_or(s.sharpening), 100u);
    std::string stereo_mode = t["stereo_mode"].value_or(std::string(StereoModeName(s.stereo_mode)));
    for (uint32_t i = 0; i < stereo::kModes; i++)
        if (stereo_mode == kStereoModes[i]) s.stereo_mode = i;
    s.stereo_separation = std::min(t["stereo_separation"].value_or(s.stereo_separation), 100u);
    s.xr_separation = std::min(t["xr_separation"].value_or(s.xr_separation), 100u);
    s.stereo_convergence = std::clamp(t["stereo_convergence"].value_or(s.stereo_convergence), 1u, 1000u);
    s.stereo_auto_convergence = t["stereo_auto_convergence"].value_or(s.stereo_auto_convergence);
    s.stereo_hud_depth = std::min(t["stereo_hud_depth"].value_or(s.stereo_hud_depth), 100u);
    s.stereo_crosshair_depth = std::clamp(t["stereo_crosshair_depth"].value_or(s.stereo_crosshair_depth), -1, 100);
    s.stereo_swap_eyes = t["stereo_swap_eyes"].value_or(s.stereo_swap_eyes);
    s.leiasr_linear_weave = t["leiasr_linear_weave"].value_or(s.leiasr_linear_weave);
    s.xr_screen_width = std::clamp(t["xr_screen_width"].value_or(s.xr_screen_width), 100u, 1000u);
    s.xr_head_look = t["xr_head_look"].value_or(s.xr_head_look);
    s.xr_level_horizon = t["xr_level_horizon"].value_or(s.xr_level_horizon);
    s.xr_hud_scale = std::clamp(t["xr_hud_scale"].value_or(s.xr_hud_scale), 30u, 100u);
    s.xr_hud_lock = t["xr_hud_lock"].value_or(s.xr_hud_lock);
    s.xr_camera_back = std::clamp(t["xr_camera_back"].value_or(s.xr_camera_back), 0u, 100u);
    s.xr_boost_effect = t["xr_boost_effect"].value_or(s.xr_boost_effect);
    s.xr_eye_height = std::clamp(t["xr_eye_height"].value_or(s.xr_eye_height), 720u, 2160u);
    s.xr_fov = std::clamp(t["xr_fov"].value_or(s.xr_fov), 60u, 140u);
    s.xr_distance = std::clamp(t["xr_distance"].value_or(s.xr_distance), 100u, 1000u);
    s.original_aspect = t["original_aspect"].value_or(s.original_aspect);
    s.fit_hud = t["fit_hud"].value_or(s.fit_hud);
    s.upscale_videos = t["upscale_videos"].value_or(s.upscale_videos);
    s.ai_movies = t["ai_movies"].value_or(s.ai_movies);
    s.renderer = ParseRenderer(t, s.renderer);
    s.custom_textures = t["custom_textures"].value_or(s.custom_textures);
    s.ai_textures = t["ai_textures"].value_or(s.ai_textures);
    s.sharp_text = t["sharp_text"].value_or(s.sharp_text);
    s.dump_textures = t["dump_textures"].value_or(s.dump_textures);
    s.texture_dump_format = std::min(t["texture_dump_format"].value_or(s.texture_dump_format), 1u);
    s.async_shaders = t["async_shaders"].value_or(s.async_shaders);
    s.join_ip = t["join_ip"].value_or(s.join_ip);
    s.game_path = t["game_path"].value_or(s.game_path);
    s.accepted_release = t["accepted_release"].value_or(s.accepted_release);
    s.pause_on_focus_loss = t["pause_on_focus_loss"].value_or(s.pause_on_focus_loss);
    s.audio_output = std::min(t["audio_output"].value_or(s.audio_output), audio::kOutputMono);
    s.language = std::clamp(t["language"].value_or(s.language), 1u, 8u);
    for (const Option& o : kGame.options) {
        if (o.flag) *o.flag = t[o.key].value_or(*o.flag);
        else *o.value = t[o.key].value_or(*o.value);
    }
    if (kGame.load) kGame.load(&t);
    audio::SetOutputMode(s.audio_output);
}

void ResetToDefaults(const std::vector<std::string>& keep) {
    if (!g_defaults.taken) return;
    Settings& s = Get();
    Settings d = g_defaults.settings;
    d.game_path = s.game_path;
    d.accepted_release = s.accepted_release;
    s = d;
    for (size_t i = 0; i < kGame.options.size() && i < g_defaults.options.size(); i++) {
        const Option& o = kGame.options[i];
        if (std::find(keep.begin(), keep.end(), o.key) != keep.end()) continue;
        if (o.flag) *o.flag = g_defaults.options[i] != 0;
        else *o.value = g_defaults.options[i];
    }
    audio::SetOutputMode(s.audio_output);
}

namespace {

toml::table Table() {
    const Settings& s = Get();
    toml::table t{{"monitor", s.monitor},
                  {"display_mode", kModes[uint32_t(s.display_mode)]},
                  {"width", int64_t(s.width)},
                  {"height", int64_t(s.height)},
                  {"render_percent", int64_t(s.render_percent)},
                  {"fps_cap", int64_t(s.fps_cap)},
                  {"colour_blind", int64_t(s.colour_blind)},
                  {"vsync", s.vsync},
                  {"hdr_output", s.hdr_output},
                  {"msaa", int64_t(s.msaa)},
                  {"anisotropic_filtering", int64_t(s.aniso)},
                  {"fxaa", s.fxaa},
                  {"fsr", s.fsr},
                  {"sharpening", int64_t(s.sharpening)},
                  {"stereo_mode", StereoModeName(s.stereo_mode)},
                  {"stereo_separation", int64_t(s.stereo_separation)},
                  {"xr_separation", int64_t(s.xr_separation)},
                  {"stereo_convergence", int64_t(s.stereo_convergence)},
                  {"stereo_auto_convergence", s.stereo_auto_convergence},
                  {"stereo_hud_depth", int64_t(s.stereo_hud_depth)},
                  {"stereo_crosshair_depth", int64_t(s.stereo_crosshair_depth)},
                  {"stereo_swap_eyes", s.stereo_swap_eyes},
                  {"leiasr_linear_weave", s.leiasr_linear_weave},
                  {"xr_screen_width", int64_t(s.xr_screen_width)},
                  {"xr_distance", int64_t(s.xr_distance)},
                  {"xr_head_look", s.xr_head_look},
                  {"xr_level_horizon", s.xr_level_horizon},
                  {"xr_hud_scale", int64_t(s.xr_hud_scale)},
                  {"xr_hud_lock", s.xr_hud_lock},
                  {"xr_camera_back", int64_t(s.xr_camera_back)},
                  {"xr_boost_effect", s.xr_boost_effect},
                  {"xr_eye_height", int64_t(s.xr_eye_height)},
                  {"xr_fov", int64_t(s.xr_fov)},
                  {"original_aspect", s.original_aspect},
                  {"fit_hud", s.fit_hud},
                  {"upscale_videos", s.upscale_videos},
                  {"ai_movies", s.ai_movies},
                  {"renderer", kRenderers[uint32_t(s.renderer)]},
                  {"custom_textures", s.custom_textures},
                  {"ai_textures", s.ai_textures},
                  {"sharp_text", s.sharp_text},
                  {"dump_textures", s.dump_textures},
                  {"texture_dump_format", int64_t(s.texture_dump_format)},
                  {"async_shaders", s.async_shaders},
                  {"join_ip", s.join_ip},
                  {"game_path", s.game_path},
                  {"accepted_release", s.accepted_release},
                  {"pause_on_focus_loss", s.pause_on_focus_loss},
                  {"audio_output", int64_t(s.audio_output)},
                  {"language", int64_t(s.language)}};
    // a game option under a runtime key is the one kept
    for (const Option& o : kGame.options) {
        if (o.flag) t.insert_or_assign(o.key, *o.flag);
        else t.insert_or_assign(o.key, int64_t(*o.value));
    }
    toml::table game;
    if (kGame.save) kGame.save(&game);
    for (const auto& [key, value] : game) t.insert_or_assign(key, value);
    return t;
}

}  // namespace

// written beside the real file and renamed over it, so a crash mid save keeps the old settings
void Save() {
    std::filesystem::path tmp = File();
    tmp += ".tmp";
    std::ofstream f(tmp);
    f << Table() << "\n";
    f.close();
    if (f) MoveFileExW(tmp.c_str(), File().c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
}

void LogSettings() {
    std::ostringstream text;
    text << Table();
    std::istringstream lines(text.str());
    LOGR("Settings:");
    for (std::string line; std::getline(lines, line);)
        if (!line.empty()) LOGR("  %s", line.c_str());
}

Mode Desktop() {
    HMONITOR mon = MonitorFromWindow(static_cast<HWND>(Window()), MONITOR_DEFAULTTOPRIMARY);
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    if (GetMonitorInfoW(mon, &mi) && EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &dm))
        return {dm.dmPelsWidth, dm.dmPelsHeight};
    return {uint32_t(GetSystemMetrics(SM_CXSCREEN)), uint32_t(GetSystemMetrics(SM_CYSCREEN))};
}

namespace {

BOOL CALLBACK AddMonitor(HMONITOR monitor, HDC, LPRECT, LPARAM list) {
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    if (!GetMonitorInfoW(monitor, &mi)) return TRUE;
    bool saved = EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &dm) && dm.dmPelsWidth;
    // a monitor that was only just plugged in has no saved mode
    if (!saved && !EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &dm)) return TRUE;
    Monitor m{{}, 0, {dm.dmPelsWidth, dm.dmPelsHeight}, (mi.dwFlags & MONITORINFOF_PRIMARY) != 0};
    for (const wchar_t* c = mi.szDevice; *c; c++) m.device += char(*c);
    m.number = std::atoi(m.device.c_str() + m.device.find_last_not_of("0123456789") + 1);
    reinterpret_cast<std::vector<Monitor>*>(list)->push_back(m);
    return TRUE;
}

struct MonitorSearch {
    std::wstring device;
    HMONITOR found;
};

BOOL CALLBACK MatchMonitor(HMONITOR monitor, HDC, LPRECT, LPARAM param) {
    MonitorSearch& search = *reinterpret_cast<MonitorSearch*>(param);
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (!GetMonitorInfoW(monitor, &mi) || search.device != mi.szDevice) return TRUE;
    search.found = monitor;
    return FALSE;
}

}  // namespace

std::vector<Monitor> Monitors() {
    std::vector<Monitor> list;
    EnumDisplayMonitors(nullptr, nullptr, AddMonitor, LPARAM(&list));
    if (list.empty()) list.push_back({"", 1, Desktop(), true});
    std::sort(list.begin(), list.end(), [](const Monitor& a, const Monitor& b) { return a.number < b.number; });
    return list;
}

void* FindMonitor(const std::string& device) {
    MonitorSearch search{std::wstring(device.begin(), device.end()), nullptr};
    if (!device.empty()) EnumDisplayMonitors(nullptr, nullptr, MatchMonitor, LPARAM(&search));
    return search.found ? search.found : MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
}

Mode Output() {
    const Settings& s = Get();
    if (s.width && s.height) return {s.width, s.height};
    return Desktop();
}

// Output for every frame: the desktop mode lookup reads the registry, so it runs again only when the resolution
// setting or the window's monitor changes
Mode CachedOutput() {
    struct Key {
        uint32_t width;
        uint32_t height;
        HMONITOR monitor;
        bool operator==(const Key&) const = default;
    };
    static std::mutex lock;
    static Key key{};
    static Mode mode{};
    const Settings& s = Get();
    Key now{s.width, s.height, MonitorFromWindow(static_cast<HWND>(Window()), MONITOR_DEFAULTTOPRIMARY)};
    std::lock_guard<std::mutex> guard(lock);
    if (!(now == key) || !mode.height) {
        key = now;
        mode = Output();
    }
    return mode;
}

namespace {
// one eye's part of the output: half of it in the full side by side and over under modes
Mode ViewOutput() {
    Mode m = CachedOutput();
    // stereoscopic 3D and the headset are Direct3D 12 outputs; Vulkan and Direct3D 11 draw the whole picture
    if (Get().renderer != Renderer::D3D12) return m;
    uint32_t mode = Get().stereo_mode;
    if (mode == stereo::kSideBySideFull) m.width /= 2;
    if (mode == stereo::kOverUnderFull) m.height /= 2;
    if (mode == stereo::kOpenXR) {  // the headset's pictures have their own size, whatever the monitor's
        m.width = xr::EyeWidth();
        m.height = xr::EyeHeight();
    }
    return m;
}
}  // namespace

// asked per frame and per HUD quad: CachedOutput costs a monitor lookup, the registry only on a change
bool Widescreen() {
    if (Get().original_aspect) return false;
    Mode m = ViewOutput();
    return m.width * 2 >= m.height * 3;  // 3:2 or wider
}

float PresentAspect() {
    Mode m = ViewOutput();
    if (!m.height || !Widescreen()) return 4.0f / 3.0f;
    return std::clamp(float(m.width) / float(m.height), 16.0f / 9.0f, 32.0f / 9.0f);
}

namespace {
std::mutex g_note_lock;
std::string g_note;
constexpr wchar_t kRelaunchNote[] = L"XBE_RELAUNCH_NOTE";
}  // namespace

void PostNote(const std::string& text, bool relaunch) {
    if (relaunch) {
        std::wstring w(text.begin(), text.end());  // ASCII notes
        SetEnvironmentVariableW(kRelaunchNote, w.c_str());
        return;
    }
    std::lock_guard<std::mutex> guard(g_note_lock);
    g_note = text;
}

std::string TakeNote() {
    static std::once_flag handed;  // a note the previous instance left for this one
    std::call_once(handed, [] {
        wchar_t w[256];
        DWORD n = GetEnvironmentVariableW(kRelaunchNote, w, 256);
        if (n > 0 && n < 256) {
            SetEnvironmentVariableW(kRelaunchNote, nullptr);  // not handed on again by itself
            std::lock_guard<std::mutex> guard(g_note_lock);
            for (DWORD i = 0; i < n; i++) g_note += char(w[i]);
        }
    });
    std::lock_guard<std::mutex> guard(g_note_lock);
    return std::exchange(g_note, {});
}

float FrameAspect() {
    if (kGame.frame_aspect) return kGame.frame_aspect();
    return Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f;
}

float RenderScale(uint32_t guest_height) {
    uint32_t percent = Get().render_percent;
    // VR draws two large pictures: supersampling them leaves the headset's runtime no GPU time (it halves the rate)
    if (Get().renderer == Renderer::D3D12 && Get().stereo_mode == stereo::kOpenXR && percent > 100) {
        static bool said = false;
        if (!said) LOGR("xr: render size limited to 100%% in VR (render_percent is %u)", percent);
        said = true;
        percent = 100;
    }
    float h = ViewOutput().height * (percent / 100.0f);
    return guest_height ? std::max(h / guest_height, 0.1f) : 1.0f;
}

}  // namespace app
