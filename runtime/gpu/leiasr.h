#pragma once
#include <cstdint>
#include <memory>
#include <string>

struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

// Glasses-free 3D displays driven by the LeiaSR (Simulated Reality) runtime: Acer SpatialLabs, Samsung Odyssey 3D and
// others. The runtime tracks the player's eyes and weaves a left | right picture into the display's own pixel pattern.
// It comes with the display's software and is loaded when asked for: nothing of it is needed to start the game.
namespace leiasr {

class Weaver {
public:
    virtual ~Weaver() = default;
    // the left | right texture, each eye view_w x view_h, a BGRA8 shader resource whenever Weave runs
    virtual bool SetInput(ID3D12Resource* texture, uint32_t view_w, uint32_t view_h) = 0;
    // draws the woven picture over the bound BGRA8 render target, which has to be the window's own pixels; it leaves
    // its own pipeline, root signature and descriptor heaps on the list. false: the runtime failed, drop the weaver
    virtual bool Weave(ID3D12GraphicsCommandList* list, uint32_t w, uint32_t h) = 0;
    // the views are gamma encoded bytes: woven in linear light, or as they are. Taken by the next Weave
    virtual void SetLinear(bool on) = 0;
    // the window lies on the 3D display; true too when the runtime cannot say where that is
    virtual bool OnDisplay() const = 0;
};

// null, and why in error (a sentence for the player), without a runtime, its service or a 3D display
std::unique_ptr<Weaver> Create(ID3D12Device* device, void* hwnd, std::string& error);

}  // namespace leiasr
