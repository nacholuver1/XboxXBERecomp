// Linux milestone M0: no input device (SDL3 input comes with M1).
#include "core/input.h"

namespace input {

void Init() {}
bool AnyController() { return false; }
uint16_t HeldOnAnyController() { return 0; }
// port 0 reads as an idle controller, so the game does not stop at its "reconnect the controller" prompt
Pad Poll(int port) {
    Pad p;
    p.connected = port == 0;
    return p;
}
void Rumble(int, uint16_t, uint16_t) {}
bool RumbleTriggers(int, uint16_t, uint16_t, uint32_t) { return false; }
uint32_t ConnectedPorts() { return 0; }

}  // namespace input
