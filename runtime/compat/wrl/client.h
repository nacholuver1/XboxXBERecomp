#pragma once
// Linux only: Microsoft::WRL::ComPtr for the few reference counted types the shared GPU sources hold (ID3DBlob)
#include <cstddef>
#include <memory>
#include <utility>

namespace Microsoft::WRL {

template <class T>
class ComPtr {
public:
    ComPtr() = default;
    ComPtr(std::nullptr_t) {}
    ComPtr(T* p) : p_(p) {
        if (p_) p_->AddRef();
    }
    ComPtr(const ComPtr& o) : p_(o.p_) {
        if (p_) p_->AddRef();
    }
    ComPtr(ComPtr&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
    ~ComPtr() { Reset(); }
    ComPtr& operator=(const ComPtr& o) {
        if (this != std::addressof(o)) {
            ComPtr t(o);
            std::swap(p_, t.p_);
        }
        return *this;
    }
    ComPtr& operator=(ComPtr&& o) noexcept {
        if (this != std::addressof(o)) {
            Reset();
            p_ = o.p_;
            o.p_ = nullptr;
        }
        return *this;
    }
    ComPtr& operator=(std::nullptr_t) {
        Reset();
        return *this;
    }
    T* Get() const { return p_; }
    T* operator->() const { return p_; }
    T& operator*() const { return *p_; }
    explicit operator bool() const { return p_ != nullptr; }
    T** operator&() {
        Reset();
        return &p_;
    }
    T** GetAddressOf() { return &p_; }
    T* Detach() { return std::exchange(p_, nullptr); }
    void Attach(T* p) {
        Reset();
        p_ = p;
    }
    void Reset() {
        if (p_) {
            T* p = std::exchange(p_, nullptr);
            p->Release();
        }
    }

private:
    T* p_ = nullptr;
};

}  // namespace Microsoft::WRL
