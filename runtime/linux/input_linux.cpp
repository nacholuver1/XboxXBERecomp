// Linux milestone M2: input from SDL3, minimal. The keyboard and the mouse buttons are always the controller on port 0,
// with the Windows build's default keys (Poll); the first SDL gamepad, when there is one, is added to it. Events
// are pumped by the window thread (linuxwin::Pump), which also keeps the keyboard and gamepad state current.
// Without a window (the null renderer) the keyboard state stays empty and the pad idle.
#include <SDL3/SDL.h>
#ifdef __ANDROID__
#include <jni.h>
#endif

#include <algorithm>
#include <atomic>
#include <mutex>
#include <utility>

#ifdef __ANDROID__
#include <cstring>

#include "app/game_info.h"
#endif
#include "core/input.h"
#include "core/log.h"

namespace input {

namespace {

std::mutex g_lock;
std::atomic<bool> g_sdl = false;  // set by Init; the Android UI thread reads it too
SDL_Gamepad* g_pad = nullptr;
SDL_MouseButtonFlags g_mouse = 0;  // the mouse buttons, taken with the keys
bool g_keys[SDL_SCANCODE_COUNT] = {};  // the keyboard as of the window thread's last pump (under g_lock)
#ifdef __ANDROID__
// the app's on-screen controls, as last reported by its UI thread (under g_lock); used only without a gamepad
struct Touch {
    uint16_t buttons = 0;
    uint8_t analog = 0;  // bit i: Pad::analog[i] held
    int16_t lx = 0, ly = 0, rx = 0, ry = 0;
} g_touch;
#endif

// the first connected gamepad, opened again when it was unplugged (called with g_lock held)
void UpdatePad() {
    if (g_pad && !SDL_GamepadConnected(g_pad)) {
        SDL_CloseGamepad(g_pad);
        g_pad = nullptr;
    }
    if (g_pad) return;
    int count = 0;
    if (SDL_JoystickID* ids = SDL_GetGamepads(&count)) {
        if (count > 0 && (g_pad = SDL_OpenGamepad(ids[0]))) {
            LOGR("input: gamepad %s", SDL_GetGamepadName(g_pad));
        }
        SDL_free(ids);
    }
}

}  // namespace

// window thread, right after it pumped events: publish a copy of SDL's keyboard array for the guest threads
void PublishKeyboard() {
    int n = 0;
    const bool* keys = SDL_GetKeyboardState(&n);
    const SDL_MouseButtonFlags mouse = SDL_GetMouseFocus() ? SDL_GetMouseState(nullptr, nullptr) : 0;
    std::lock_guard lock(g_lock);
    g_mouse = mouse;
    for (int i = 0; i < SDL_SCANCODE_COUNT; i++) g_keys[i] = keys && i < n && keys[i];
}

namespace {

bool Key(const bool* keys, SDL_Scancode a, SDL_Scancode b = SDL_SCANCODE_UNKNOWN) {
    return keys && (keys[a] || (b != SDL_SCANCODE_UNKNOWN && keys[b]));
}

}  // namespace

void Init() {
    if (g_sdl) return;
    if (!SDL_InitSubSystem(SDL_INIT_GAMEPAD)) {
        LOGE("input: SDL gamepads unavailable: %s", SDL_GetError());
        return;
    }
    g_sdl = true;
}

bool AnyController() {
    std::lock_guard lock(g_lock);
    if (!g_sdl) return false;
    UpdatePad();
    return g_pad != nullptr;
}

uint16_t HeldOnAnyController() {
    std::lock_guard lock(g_lock);
    if (!g_sdl) return 0;
    UpdatePad();
    if (!g_pad) return 0;
    constexpr std::pair<SDL_GamepadButton, uint16_t> kFaceButtons[] = {
        {SDL_GAMEPAD_BUTTON_SOUTH, 0x1000}, {SDL_GAMEPAD_BUTTON_EAST, 0x2000},
        {SDL_GAMEPAD_BUTTON_WEST, 0x4000},  {SDL_GAMEPAD_BUTTON_NORTH, 0x8000}};
    uint16_t held = 0;
    for (auto [button, mask] : kFaceButtons)
        if (SDL_GetGamepadButton(g_pad, button)) held |= mask;
    return held;
}

// port 0 is the keyboard (and the first gamepad), connected even when idle so the game does not stop at its "reconnect
// the controller" prompt; the other ports are empty
Pad Poll(int port) {
    Pad p;
    if (port != 0) return p;
    p.connected = true;
#ifndef __ANDROID__
    if (!g_sdl) return p;  // Android goes on: the on-screen controls need no SDL gamepads
#endif
    // a copy of the keys the window thread took after its last pump (SDL's own array changes under a pump)
    bool keys_copy[SDL_SCANCODE_COUNT];
    const bool* keys = nullptr;
    {
        std::lock_guard lock(g_lock);
        std::copy(std::begin(g_keys), std::end(g_keys), keys_copy);
        keys = keys_copy;
    }
    if (Key(keys, SDL_SCANCODE_UP)) p.buttons |= 0x01;
    if (Key(keys, SDL_SCANCODE_DOWN)) p.buttons |= 0x02;
    if (Key(keys, SDL_SCANCODE_LEFT)) p.buttons |= 0x04;
    if (Key(keys, SDL_SCANCODE_RIGHT)) p.buttons |= 0x08;
    if (Key(keys, SDL_SCANCODE_ESCAPE)) p.buttons |= 0x10;  // Start
    if (Key(keys, SDL_SCANCODE_TAB)) p.buttons |= 0x20;     // Back
    // the Windows build's default keys (src/common/kbm.cpp, release/README.txt)
    auto stick = [&](SDL_Scancode low, SDL_Scancode high) {
        return int16_t(Key(keys, low) == Key(keys, high) ? 0 : Key(keys, high) ? 32767 : -32768);
    };
    p.lx = stick(SDL_SCANCODE_A, SDL_SCANCODE_D);  // turn
    p.ly = stick(SDL_SCANCODE_S, SDL_SCANCODE_W);  // nose up, nose down
    p.rx = stick(SDL_SCANCODE_Q, SDL_SCANCODE_E);  // roll
    p.ry = stick(SDL_SCANCODE_F, SDL_SCANCODE_R);  // slower, faster
    if (Key(keys, SDL_SCANCODE_C)) p.buttons |= 0x40;                            // L3
    if (Key(keys, SDL_SCANCODE_V)) p.buttons |= 0x80;                            // R3
    if (Key(keys, SDL_SCANCODE_RETURN, SDL_SCANCODE_1)) p.analog[0] = 0xFF;      // A
    if (Key(keys, SDL_SCANCODE_BACKSPACE, SDL_SCANCODE_SPACE)) p.analog[1] = 0xFF;  // B, the brake
    if (Key(keys, SDL_SCANCODE_2)) p.analog[2] = 0xFF;                           // X
    if (Key(keys, SDL_SCANCODE_LSHIFT, SDL_SCANCODE_RSHIFT)) p.analog[3] = 0xFF;  // Y, boost
    if (Key(keys, SDL_SCANCODE_Z)) p.analog[4] = 0xFF;                           // black
    if (Key(keys, SDL_SCANCODE_X)) p.analog[5] = 0xFF;                           // white
    std::lock_guard lock(g_lock);
#ifndef __ANDROID__  // SDL turns a touch into mouse clicks: the screen controls have their own buttons
    if (g_mouse & SDL_BUTTON_RMASK) p.analog[6] = 0xFF;  // LT, secondary weapon
    if (g_mouse & SDL_BUTTON_LMASK) p.analog[7] = 0xFF;  // RT, main guns
    if (g_mouse & SDL_BUTTON_MMASK) p.buttons |= 0x80;
#endif
    if (g_sdl) UpdatePad();
    if (SDL_Gamepad* pad = g_pad) {
        constexpr SDL_GamepadButton kButtons[] = {
            SDL_GAMEPAD_BUTTON_DPAD_UP,    SDL_GAMEPAD_BUTTON_DPAD_DOWN, SDL_GAMEPAD_BUTTON_DPAD_LEFT,
            SDL_GAMEPAD_BUTTON_DPAD_RIGHT, SDL_GAMEPAD_BUTTON_START,     SDL_GAMEPAD_BUTTON_BACK,
            SDL_GAMEPAD_BUTTON_LEFT_STICK, SDL_GAMEPAD_BUTTON_RIGHT_STICK};
        for (int i = 0; i < 8; i++) p.buttons |= uint16_t(SDL_GetGamepadButton(pad, kButtons[i]) << i);
        // A B X Y black white
        constexpr SDL_GamepadButton kAnalog[] = {SDL_GAMEPAD_BUTTON_SOUTH,          SDL_GAMEPAD_BUTTON_EAST,
                                                 SDL_GAMEPAD_BUTTON_WEST,           SDL_GAMEPAD_BUTTON_NORTH,
                                                 SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER};
        for (int i = 0; i < 6; i++)
            if (SDL_GetGamepadButton(pad, kAnalog[i])) p.analog[i] = 0xFF;
        auto axis = [&](SDL_GamepadAxis a) { return int(SDL_GetGamepadAxis(pad, a)); };
        // 0 to 32767 into 0 to 255
        p.analog[6] = std::max(p.analog[6], uint8_t(std::max(axis(SDL_GAMEPAD_AXIS_LEFT_TRIGGER), 0) >> 7));
        p.analog[7] = std::max(p.analog[7], uint8_t(std::max(axis(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER), 0) >> 7));
        // SDL's sticks have y down; not plain negation: -32768 has no positive
        // a key held on an axis wins over the stick
        if (!p.lx) p.lx = int16_t(axis(SDL_GAMEPAD_AXIS_LEFTX));
        if (!p.ly) p.ly = int16_t(-1 - axis(SDL_GAMEPAD_AXIS_LEFTY));
        if (!p.rx) p.rx = int16_t(axis(SDL_GAMEPAD_AXIS_RIGHTX));
        if (!p.ry) p.ry = int16_t(-1 - axis(SDL_GAMEPAD_AXIS_RIGHTY));
    }
#ifdef __ANDROID__
    else {
        p.buttons |= g_touch.buttons;
        for (int i = 0; i < 8; i++)
            if (g_touch.analog >> i & 1) p.analog[i] = 0xFF;
        // a key held on an axis wins over the screen's stick, as it does over a gamepad's
        if (!p.lx) p.lx = g_touch.lx;
        if (!p.ly) p.ly = g_touch.ly;
        if (!p.rx) p.rx = g_touch.rx;
        if (!p.ry) p.ry = g_touch.ry;
    }
#endif
    return p;
}

#ifdef __ANDROID__
// CsActivity's natives, called on the app's UI thread
extern "C" JNIEXPORT void JNICALL Java_org_csrecomp_crimsonskies_CsActivity_nativeTouchPad(
    JNIEnv*, jclass, jint buttons, jint analog, jint lx, jint ly, jint rx, jint ry) {
    std::lock_guard lock(g_lock);
    g_touch = {uint16_t(buttons), uint8_t(analog), int16_t(lx), int16_t(ly), int16_t(rx), int16_t(ry)};
}

// the in-game cheats menu: the game's switch of that name, while it runs. The hooks read these bools each time
extern "C" JNIEXPORT void JNICALL Java_org_csrecomp_crimsonskies_CsActivity_nativeSetOption(JNIEnv* env, jclass,
                                                                                         jstring key, jboolean on) {
    const char* name = env->GetStringUTFChars(key, nullptr);
    if (!name) return;
    for (const app::Option& o : app::kGame.options)
        if (o.flag && !std::strcmp(o.key, name)) {
            const bool value = on == JNI_TRUE;
            __atomic_store_n(o.flag, value, __ATOMIC_RELAXED);  // the game's threads read it meanwhile
            LOGR("Option %s %s (in game)", o.key, value ? "on" : "off");
        }
    env->ReleaseStringUTFChars(key, name);
}

extern "C" JNIEXPORT jboolean JNICALL Java_org_csrecomp_crimsonskies_CsActivity_nativeHasGamepad(JNIEnv*, jclass) {
    return AnyController() ? JNI_TRUE : JNI_FALSE;
}
#endif

void Rumble(int, uint16_t, uint16_t) {}
bool RumbleTriggers(int, uint16_t, uint16_t, uint32_t) { return false; }
uint32_t ConnectedPorts() { return 0; }

}  // namespace input
