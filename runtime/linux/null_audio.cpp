// Linux milestone M0: the mixer pulled every 10 ms by the clock, its output dropped. Shaped after
// falk/crimson-skies-hrr-nx (MIT) sdk/harness/null_audio.cpp. The audio:: functions are in audio_sdl_linux.cpp, which
// chooses between this sink and SDL3's (--audio null|sdl).
#include <chrono>
#include <thread>
#include <vector>

#include "audio/audio.h"
#include "linux/audio_linux.h"

namespace linuxaudio {

void StartNull(std::function<void(float*, unsigned)> render) {
    std::thread([render] {
        std::vector<float> b(size_t(audio::kRate / 100) * audio::kChannels);
        auto next = std::chrono::steady_clock::now();
        for (;;) {
            render(b.data(), audio::kRate / 100);
            next += std::chrono::milliseconds(10);
            std::this_thread::sleep_until(next);
        }
    }).detach();
}

}  // namespace linuxaudio
