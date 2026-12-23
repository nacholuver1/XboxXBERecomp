// Linux milestone M2: input from SDL3, minimal. The keyboard is always the controller on port 0 (Enter or Space = A,
// Backspace = B, Esc = Start, Tab = Back, arrows = d-pad); the first SDL gamepad, when there is one, is added to it. Events
// are pumped by the window thread (linuxwin::Pump), which also keeps the keyboard and gamepad state current.
// Without a window (the null renderer) the keyboard state stays empty and the pad idle.
#include <SDL3/SDL.h>

#include <algorithm>
#include <mutex>
#include <utility>

#include "core/input.h"
#include "core/log.h"

namespace input {

namespace {

std::mutex g_lock;
bool g_sdl = false;
SDL_Gamepad* g_pad = nullptr;
bool g_keys[SDL_SCANCODE_COUNT] = {};  // the keyboard as of the window thread's last pump (under g_lock)

// the first connected gamepad, opened again when it was unplugged (called with g_lock held)
void UpdatePad() {
    if (g_pad && !SDL_GamepadConnected(g_pad)) {
        SDL_CloseGamepad(g_pad);
        g_pad = nullptr;
    }
    if (g_pad) return;
    int count = 0;
    if (SDL_JoystickID* ids = SDL_GetGamepads(&count)) {
        if (count > 0 && (g_pad = SDL_OpenGamepad(ids[0]))) LOGR("input: gamepad %s", SDL_GetGamepadName(g_pad));
        SDL_free(ids);
    }
}

}  // namespace

// window thread, right after it pumped events: publish a copy of SDL's keyboard array for the guest threads
void PublishKeyboard() {
    int n = 0;
    const bool* keys = SDL_GetKeyboardState(&n);
    std::lock_guard lock(g_lock);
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
    if (!g_sdl) return p;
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
    if (Key(keys, SDL_SCANCODE_RETURN, SDL_SCANCODE_SPACE)) p.analog[0] = 0xFF;  // A
    if (Key(keys, SDL_SCANCODE_BACKSPACE)) p.analog[1] = 0xFF;                   // B
    std::lock_guard lock(g_lock);
    UpdatePad();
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
        p.analog[6] = uint8_t(std::max(axis(SDL_GAMEPAD_AXIS_LEFT_TRIGGER), 0) >> 7);
        p.analog[7] = uint8_t(std::max(axis(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER), 0) >> 7);
        // SDL's sticks have y down; not plain negation: -32768 has no positive
        p.lx = int16_t(axis(SDL_GAMEPAD_AXIS_LEFTX));
        p.ly = int16_t(-1 - axis(SDL_GAMEPAD_AXIS_LEFTY));
        p.rx = int16_t(axis(SDL_GAMEPAD_AXIS_RIGHTX));
        p.ry = int16_t(-1 - axis(SDL_GAMEPAD_AXIS_RIGHTY));
    }
    return p;
}

void Rumble(int, uint16_t, uint16_t) {}
bool RumbleTriggers(int, uint16_t, uint16_t, uint32_t) { return false; }
uint32_t ConnectedPorts() { return 0; }

}  // namespace input
