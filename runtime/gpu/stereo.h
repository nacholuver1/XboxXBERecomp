#pragma once
#include <atomic>
#include <cstdint>

// Stereoscopic 3D: every draw runs once per eye into targets of that eye's own, through an off-axis camera moved
// sideways from the title's. The title renders one view and knows nothing of it.
namespace stereo {

// app::Settings::stereo_mode, names in settings.cpp
enum Mode : uint32_t {
    kOff,
    kSideBySide,      // both eyes squeezed into the frame: what 3D TVs and AR glasses take
    kSideBySideFull,  // each half of the output is a whole view (a 32:9 window or display)
    kOverUnder,
    kOverUnderFull,
    kLeiaSR,          // woven for a glasses-free display (gpu/leiasr.h)
    kOpenXR,          // a screen floating in front of a headset, one quad layer per eye (gpu/xr.h)
    kModes,
};

// asked for by a key, taken by the OpenXR output: the screen goes in front of the headset again
inline std::atomic<bool> g_xr_recenter{false};
// a test of the headset's world layer (F5 in VR): how far each eye's field of view is shifted for the off-axis shear, in
// whole shears: 1 as drawn, 0 not shifted, -1 the other way
inline std::atomic<int> g_xr_shift{1};
// the headset draws each eye with its own, off-centre field of view whatever a layer says (Meta's PC runtime), so the world
// pictures are made for it: how far each eye's picture is shifted for that, in clip units at the horizon, and when it was
// last set (steady clock, milliseconds; a picture that is not a head-turned world picture has none)
inline std::atomic<float> g_xr_native[2]{0.0f, 0.0f};
inline std::atomic<int64_t> g_xr_native_ms{0};
// a trim of that shift, left right, for the eyes' real distance (Ctrl+F10 in VR)
inline std::atomic<float> g_xr_trim{0.0f};
// where the plane's forward direction lies in the head-turned picture, in half pictures from the middle (x right, y down),
// and when it was set: the fixed HUD follows it, so that it stays with the plane while the head turns
inline std::atomic<float> g_xr_hud[2]{0.0f, 0.0f};
inline std::atomic<int64_t> g_xr_hud_ms{0};
// a test: the world drawn this many times wider and taller than the headset says it shows (Ctrl+F6 in VR)
inline std::atomic<float> g_xr_zoom{1.0f};

// on the render thread, updated between frames: the title's frames are drawn for two eyes
inline bool g_on = false;

// a point of the world the title draws 2D over (a target's bracket, an objective's marker): where it is on the
// console's screen before the HUD is fit to a wide output, and its distance from the camera
struct Anchor {
    float x = 0, y = 0;
    float w = 0;  // 0: none
};
constexpr int kAnchors = 8;

}  // namespace stereo
