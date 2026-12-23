// Linux milestone M0: the mixer pulled every 10 ms by the clock, its output dropped. Shaped after
// falk/crimson-skies-hrr-nx (MIT) sdk/harness/null_audio.cpp.
#include <chrono>
#include <thread>
#include <vector>

#include "audio/audio.h"

namespace audio {

void StartOutput(std::function<void(float*, uint32_t)> render) {
    std::thread([render] {
        std::vector<float> b(size_t(kRate / 100) * kChannels);
        auto next = std::chrono::steady_clock::now();
        for (;;) {
            render(b.data(), kRate / 100);
            next += std::chrono::milliseconds(10);
            std::this_thread::sleep_until(next);
        }
    }).detach();
}

bool IsSurround() { return false; }
bool IsMono() { return false; }
void SetOutputMode(uint32_t) {}
void SetPaused(bool) {}

}  // namespace audio
