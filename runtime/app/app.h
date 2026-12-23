#pragma once
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace input {
struct Pad;
}

// the host side: window, settings
namespace app {

enum class DisplayMode : uint32_t { Fullscreen, Borderless, Windowed };
inline constexpr uint32_t kFpsCapRefresh = 1;  // fps_cap: the monitor's refresh rate

// what draws the frame
enum class Renderer : uint32_t { D3D11, D3D12, Vulkan };
inline const char* RendererName(Renderer r) {
    if (r == Renderer::D3D11) return "Direct3D 11";
    return r == Renderer::Vulkan ? "Vulkan" : "Direct3D 12";
}
Renderer DefaultRenderer();  // Vulkan on Wine and Proton, Direct3D 12 where it runs, else Direct3D 11

struct Settings {
    DisplayMode display_mode = DisplayMode::Borderless;
    uint32_t width = 0, height = 0;  // 0 is the desktop mode
    uint32_t render_percent = 100;   // of the output height
    uint32_t fps_cap = 60;           // 0 unlimited, kFpsCapRefresh the monitor's refresh rate
    bool vsync = true;
    uint32_t aniso = 0;              // 0 as the game asks
    bool fxaa = false;               // FXAA on the presented frame
    bool fsr = true;                 // a frame stretched up to the output: FSR 1 upscaling instead of bilinear
    uint32_t sharpening = 0;         // FSR 1 RCAS on the presented frame, 0 (off) to 100%
    uint32_t stereo_mode = 0;         // stereoscopic 3D: stereo::Mode (gpu/stereo.h), 0 off
    uint32_t stereo_separation = 25;  // how far apart the eyes see the horizon: tenths of a percent of the width
    uint32_t stereo_convergence = 14;  // the distance that lies on the screen, in the title's units
    bool stereo_auto_convergence = true;  // brought closer while something nearer would stand out of the screen
    uint32_t stereo_hud_depth = 0;    // the HUD's depth: 0 on the screen, 100 at the horizon
    int32_t stereo_crosshair_depth = -1;  // the crosshair's, the same way; -1 by the output (CrosshairDepth)
    bool stereo_swap_eyes = false;
    bool leiasr_linear_weave = true;  // LeiaSR: the views woven in linear light, off as gamma encoded values
    uint32_t xr_screen_width = 320;   // OpenXR output: the floating screen's width, centimetres
    uint32_t xr_distance = 250;       // and its distance from the player, centimetres
    bool xr_head_look = false;        // OpenXR: the head turns the view of the world (experimental, off keeps the floating screen)
    bool xr_level_horizon = true;     // and the game camera's own roll is taken out, so only the head tilts the horizon
    uint32_t xr_hud_scale = 60;       // VR head look: the fixed HUD is drawn this percent of the picture (100 = as the game draws it)
    bool xr_hud_lock = false;         // VR head look: the HUD stays with the plane while the head turns (off: it follows the head)
    uint32_t xr_camera_back = 12;     // VR head look: the chase camera pulled back by this many game units (the plane looks smaller)
    bool xr_boost_effect = false;     // VR head look: the afterburner's lens effect is left out unless this is on
    uint32_t xr_eye_height = 1800;    // VR: the height in pixels of each eye's picture (16:9); the game draws it at this size
    uint32_t xr_fov = 100;            // the world picture's width in degrees
    uint32_t xr_separation = 3;       // the eyes' depth in the headset (a monitor's setting is far too strong there)
    // the depth setting of the output in use: stereo::kOpenXR (6) has its own
    uint32_t& Separation() { return stereo_mode == 6 ? xr_separation : stereo_separation; }
    uint32_t Separation() const { return stereo_mode == 6 ? xr_separation : stereo_separation; }
    // the crosshair's depth, 0 to 100, on the output in use. Left to the output: on the screen with stereo::kLeiaSR (5),
    // whose eyes' pictures leak into each other, elsewhere at the horizon, where it is aimed. A headset's stays there
    uint32_t CrosshairDepth() const {
        if (stereo_mode == 6) return 100;
        return stereo_crosshair_depth >= 0 ? uint32_t(stereo_crosshair_depth) : stereo_mode == 5 ? 0 : 100;
    }
    bool original_aspect = false;    // 4:3 with bars at the sides on any output, the console told of a 4:3 TV
    bool fit_hud = true;             // wider than 4:3: 2D (HUD, menus) keeps its shape and 4:3 layout, centered
    bool upscale_videos = true;      // video frames and stills: bicubic and deinterlaced instead of bilinear
    bool ai_movies = true;           // movies/ai/<movie>.mp4 beside the exe drawn in place of the movie (gpu/movies.h)
    Renderer renderer = DefaultRenderer();  // one that fails to start, or loses the GPU, gives way to the others
    bool custom_textures = true;     // images in textures\replacement\ beside the exe replace the game's
    bool ai_textures = false;        // images in textures\ai\ (made on the player's PC) too, below the player's own
    bool sharp_text = false;         // the game's text redrawn sharp with a matching Windows font
    bool dump_textures = false;      // each texture once into textures\dumps\ beside the exe
    uint32_t texture_dump_format = 0;  // 0 PNG, 1 DDS
    uint32_t language = 1;             // the console's language (XC_LANGUAGE): 1 English, 2 Japanese, 3 German,
                                       // 4 French, 5 Spanish, 6 Italian, 7 Korean, 8 Chinese (traditional)
    uint32_t audio_output = 0;         // audio::kOutputAuto, Stereo, Surround or Mono
    std::string join_ip;                   // co-op: a host past the LAN the system link search also asks
    std::string game_path;                 // the game: a disc image (.iso) or a folder with the xbe; empty: assets
    std::string accepted_release;          // SHA-1 of another release's xbe the player chose to start: not asked again
};

Settings& Get();
void Load();
void Save();
// every setting and GameInfo option back to its default but the game's path, the accepted release and the options
// named in keep; what GameInfo::load reads (key bindings) stays. The caller saves
void ResetToDefaults(const std::vector<std::string>& keep);
void LogSettings();  // every setting, as the settings file has them
void LogSystem();    // the machine and the settings, at a run's start
void ApplyDisplay();  // any thread
struct Mode {
    uint32_t width, height;
};
Mode Desktop();
Mode Output();
float RenderScale(uint32_t guest_height);
// the output is 3:2 or wider: the console reports a widescreen TV and the frame is shown 16:9, else 4:3 as on a 4:3 TV
bool Widescreen();
// the shape the frame is shown in: 4:3, or on a widescreen output the output's own shape from 16:9 up to 32:9
// (ultrawide monitors), so a game that widens its view to match fills the screen
float PresentAspect();
const char* StereoModeName(uint32_t mode);  // as the settings file has it

std::filesystem::path ExeDir();
// the game in assets (game_files.cpp): its folder and this executable's xbe, from the extracted files or a disc
// image (.iso), which it mounts as D:; false after telling the player what is missing
struct GameFiles {
    std::filesystem::path dir;
    std::vector<uint8_t> xbe;
};
bool FindGame(GameFiles& game);
// what a disc image or game folder holds, for a launcher to show before the game starts
enum class GameProbe { Missing, Match, OtherRelease };
GameProbe ProbeGame(const std::filesystem::path& path);
std::filesystem::path DefaultGamePath();  // the assets folder beside the exe or above it, empty without one
std::string Sha1(const std::vector<uint8_t>& data);  // lower case hex
// the recompiled code, <exe>.dll, built from the game in assets when missing or out of date (game_code.cpp) and
// loaded; false after telling the player why the game cannot start, or when they chose not to start it yet
bool PrepareGameCode(const GameFiles& game);
int Instance();  // --instance N on the command line, 0 without: a second copy on this PC for system link tests
void* Window();  // HWND
// boot splash: GameInfo::splash .bmp or .png beside the exe, up before the game window
bool OpenSplash();        // window thread, at launch; false without one, and the game window opens at once
void SplashFirstFrame();  // the game's first Swap: waits out the splash's minimum, then opens the game window
void CloseSplash();       // window thread
void OpenGameWindow(bool apply = true);  // any thread but the window thread's; returns once the window is up
// relaunched: the previous instance keeps its window up until this one has shown its first frames (handover.cpp)
bool StartHandover();   // window thread, at launch; true: the game window starts hidden
bool HandingOver();
bool PreviousInstanceGone();  // a relaunch's old process has exited (true when there was none)
void FinishHandover();  // any thread but the window thread's: opens the game window, lets the old instance go

// a short line for the player at the bottom of the screen, which the game's ui draws for a few seconds; a note posted
// with relaunch set waits for the next instance (a title relaunch), handed over in the environment
void PostNote(const std::string& text, bool relaunch = false);
std::string TakeNote();  // a note posted since the last call, once; empty without one

// held around ImGui: the window thread's messages and the renderer's frame
std::recursive_mutex& UiLock();

// what the game repo defines once
struct Option {  // a setting in the settings file, flag or value
    const char* key;
    bool* flag;
    uint32_t* value;
};
struct GameInfo {
    const wchar_t* title;        // window and splash
    const wchar_t* short_title;  // message boxes
    const wchar_t* name;         // window classes, crash dumps, handover event
    const char* log;             // log prefix
    const char* settings;        // settings file beside the exe
    const wchar_t* splash;       // .bmp or .png beside the exe
    const wchar_t* missing;      // message when neither the game files nor a disc image are found
    std::vector<std::pair<const char*, const char*>> images;  // xbe file name, executable name
    std::vector<Option> options;
    // the settings file's toml::table, for what options cannot hold
    void (*load)(const void* table);
    void (*save)(void* table);
    void (*init)();                // after the settings load, before the window and boot
    void (*loaded)();              // image in memory, before its entry runs
    void (*window)(void* hwnd);    // the game window is up, before boot
    // window thread, each message after ImGui's; true returns result instead of the host's handling
    bool (*message)(void* hwnd, uint32_t msg, uintptr_t wp, intptr_t lp, intptr_t* result);
    void (*ui)(double fps);        // each frame inside the ImGui frame, UiLock held
    void (*pad)(int port, input::Pad& pad);  // a polled pad before the game gets it
    void (*rumble)(int port, uint16_t& left, uint16_t& right);
    // xbe file name, SHA-1: other releases the executable runs, each from its own [xbe] named config
    std::vector<std::pair<const char*, const char*>> releases;
    const char* version = nullptr;  // the release, in the log's first line
};
extern const GameInfo kGame;

// sleeps out the rest of the frame for the fps cap
void Pace();

}  // namespace app
