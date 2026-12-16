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
