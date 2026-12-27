// Linux milestone M3: the choice of the audio output. --audio sdl plays the mix through SDL3's audio (PipeWire, Pulse,
// ALSA by SDL's own choice, or SDL_AUDIODRIVER); --audio null pulls the mix at its rate and drops it, as the headless runs do.
#pragma once
#include <functional>

namespace linuxaudio {

// set from the command line before the guest boots; the default follows the renderer (sdl with a window, else null)
enum class Output { Null, Sdl };
inline Output g_output = Output::Null;
inline bool g_chosen = false;  // --audio was given

// the two sinks: StartNull never fails; StartSdl returns false (reason logged) when no device opened
void StartNull(std::function<void(float*, unsigned)> render);
// SDL wants its audio subsystem started on the main thread: main calls this before the guest boots (false: not available;
// StartSdl then fails too and the sink falls back to null)
bool InitSdl();
bool StartSdl(std::function<void(float*, unsigned)> render);
const char* Name();

}  // namespace linuxaudio
