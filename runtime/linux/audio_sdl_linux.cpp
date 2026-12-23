// Linux milestone M3: the SDL3 audio sink. The runtime's mixer makes audio::kChannels (5.1 bins) at audio::kRate; this
// first sink plays the stereo fold the Windows output uses without a surround device (L = FL + 0.707 C + 0.707 BL, R
// likewise, no sub; mono is their average) as a 2 channel float stream, and SDL converts it to the device. A thread
// keeps about 60 ms queued. Surround output is a later step.
#include <SDL3/SDL.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include "audio/audio.h"
#include "core/log.h"
#include "linux/audio_linux.h"

namespace audio {
namespace {
std::atomic<uint32_t> g_mode{kOutputAuto};
std::atomic<bool> g_paused{false};
std::atomic<bool> g_mono{false};
std::atomic<SDL_AudioStream*> g_stream{nullptr};
}  // namespace

bool IsSurround() { return false; }
bool IsMono() { return g_mono; }
void SetOutputMode(uint32_t mode) {
    g_mode = mode;
    g_mono = mode == kOutputMono;
}
void SetPaused(bool paused) {
    g_paused = paused;
    if (SDL_AudioStream* s = g_stream) paused ? SDL_PauseAudioStreamDevice(s) : SDL_ResumeAudioStreamDevice(s);
}

void StartOutput(std::function<void(float*, uint32_t)> render) {
    if (linuxaudio::g_output == linuxaudio::Output::Sdl && linuxaudio::StartSdl(render)) return;
    if (linuxaudio::g_output == linuxaudio::Output::Sdl) LOGE("audio: SDL audio unavailable, no sound");
    linuxaudio::StartNull(std::move(render));
}

}  // namespace audio

namespace linuxaudio {

const char* Name() { return g_output == Output::Sdl ? "SDL3" : "null"; }

namespace {
std::atomic<bool> g_inited{false};
}

bool InitSdl() {
    if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
        LOGE("audio: SDL_InitSubSystem(audio) failed: %s", SDL_GetError());
        return false;
    }
    g_inited = true;
    return true;
}

bool StartSdl(std::function<void(float*, unsigned)> render) {
    using namespace audio;
    // the subsystem was started on the main thread; here, on a guest thread, the stream is only opened
    if (!g_inited) return false;
    SDL_AudioSpec spec{SDL_AUDIO_F32, 2, int(kRate)};
    SDL_AudioStream* stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, nullptr, nullptr);
    if (!stream) {
        LOGE("audio: SDL_OpenAudioDeviceStream failed: %s", SDL_GetError());
        return false;
    }
    SDL_AudioDeviceID dev = SDL_GetAudioStreamDevice(stream);
    LOGR("audio: SDL stream opened, driver %s, device '%s', %u Hz stereo float", SDL_GetCurrentAudioDriver(),
         SDL_GetAudioDeviceName(dev) ? SDL_GetAudioDeviceName(dev) : "?", kRate);
    g_stream = stream;
    SDL_ResumeAudioStreamDevice(stream);
    std::thread([render, stream] {
        constexpr uint32_t kBlock = kRate / 100;  // 10 ms
        constexpr int kAhead = int(kRate * 60 / 1000) * 2 * int(sizeof(float));
        constexpr float kFold = 0.707f;
        std::vector<float> mix(size_t(kBlock) * kChannels), out(size_t(kBlock) * 2);
        for (;;) {
            while (SDL_GetAudioStreamQueued(stream) < kAhead) {
                render(mix.data(), kBlock);
                const bool mono = g_mono;
                for (uint32_t i = 0; i < kBlock; i++) {
                    const float* f = &mix[size_t(i) * kChannels];  // FL FR C LFE BL BR
                    float l = f[0] + kFold * f[2] + kFold * f[4], r = f[1] + kFold * f[2] + kFold * f[5];
                    if (mono) l = r = (l + r) * 0.5f;
                    out[size_t(i) * 2] = l;
                    out[size_t(i) * 2 + 1] = r;
                }
                if (!SDL_PutAudioStreamData(stream, out.data(), int(out.size() * sizeof(float)))) break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }).detach();
    return true;
}

}  // namespace linuxaudio
