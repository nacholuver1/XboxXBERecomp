#pragma once
#include <cstdint>
#include <memory>
#include <string>

struct ID3D12CommandQueue;
struct ID3D12Device;
struct ID3D12Fence;
struct ID3D12Resource;

// OpenXR output for stereoscopic 3D: the two finished eye views shown on a screen that floats in front of a headset, one
// quad layer per eye. The headset's frame loop (xrWaitFrame blocks to its refresh rate, not the game's) runs on a thread
// of its own; the render thread only hands over the newest pair through a small mailbox and never waits on the headset.
// openxr_loader.dll is loaded when asked for: nothing of it is needed to start the game.
namespace xr {

// each eye's view, whatever the window's size: 16:9, as tall as the setting xr_eye_height says (read once, when first asked)
uint32_t EyeHeight();
uint32_t EyeWidth();
// The headset's refresh rate while a session runs, 0 without one: the game is paced to it
uint32_t DisplayHz();

class Output {
public:
    virtual ~Output() = default;

    // A free mailbox set for the next pair, whose textures (BGRA8, kEyeWidth x kEyeHeight, simultaneous access, so they
    // sit in COMMON between uses) the caller copies the two eyes into, left then right. The game's queue must wait
    // wait_fence at wait_value (the headset thread's last read of this set) before that copy runs.
    struct Slot {
        int set = -1;
        ID3D12Resource* eye[2] = {};
        ID3D12Fence* wait_fence = nullptr;
        uint64_t wait_value = 0;
    };
    virtual bool Acquire(Slot& slot) = 0;
    // The set is written once game_fence reaches value: it becomes the newest pair.
    // frame: the index of the present this pair comes from (the game thread's NoteFramePresented told what it was drawn for)
    virtual void Commit(const Slot& slot, ID3D12Fence* game_fence, uint64_t value, uint64_t frame) = 0;
    // the game could not finish what it was going to put into the slot: the slot is given back, the output ends
    virtual void Abort(const Slot& slot) = 0;
    // false once the session ended or failed: drop the output and show 2D
    virtual bool Alive() const = 0;
    // the screen is put in front of the headset again, level with where it looks now
    virtual void Recenter() = 0;
    // the OpenXR runtime's name, for the log
    virtual const std::string& RuntimeName() const = 0;
};

// null, and why in error (a sentence for the player): no loader, no runtime, no headset, another graphics adapter
std::unique_ptr<Output> Create(ID3D12Device* device, std::string& error);

// Head look (xr_head_look, docs/openxr-phase2-design.md). Game thread, where the game builds its camera: the head's
// rotation in the game's view axes (x right, y up, z forward; r[input][output], the matrix taking head directions to the
// room's, turned about the vertical so that straight ahead is where the player recentred), and the picture's half width and
// height as tangents, which the headset's layer needs. false when no headset shows the world (the camera stays as it is).
bool SampleHead(float r[3][3], float* tan_x, float* tan_y);
// game thread, at the present of frame n (counted from 0): the pair drawn for it is a world picture if SampleHead ran since
// the last present, else a flat screen picture (menus, movies)
void NoteFramePresented(uint64_t n);
// closes the headset session cleanly (the game is about to relaunch: the old process must not exit with a live session)
void StopForExit();

}  // namespace xr
