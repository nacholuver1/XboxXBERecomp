#pragma once
// Linux only (on the include path before the system's): the few Win32 names the portable runtime sources touch. Shaped
// after falk/crimson-skies-hrr-nx (MIT) sdk/harness/compat/windows.h
#include <cstdint>
#include <cstdlib>

typedef long HRESULT;
typedef void* HANDLE;
typedef void* HMODULE;
typedef void* HWND;
typedef void* HCURSOR;
typedef const wchar_t* PCWSTR;
typedef unsigned int UINT;
typedef int BOOL;
typedef uint32_t DWORD;
typedef uint16_t WORD;
typedef uint8_t BYTE;
#define WINAPI
#ifndef TRUE
#define TRUE 1
#define FALSE 0
#endif
typedef uint64_t ULONGLONG;
typedef int32_t LONG;
struct tagRECT {
    LONG left, top, right, bottom;
};
typedef tagRECT RECT;
#define MAX_PATH 260

#include <chrono>
#include <cstdio>
#include <cwchar>
#include <thread>

inline ULONGLONG GetTickCount64() {
    return ULONGLONG(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
inline void Sleep(DWORD ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// a message box is the log's stderr on Linux (the window-less builds have nobody to click it)
enum { MB_OK = 0, MB_YESNO = 4, MB_ICONERROR = 0x10, MB_ICONQUESTION = 0x20, MB_ICONWARNING = 0x30, MB_DEFBUTTON2 = 0x100,
       MB_TOPMOST = 0x40000, IDOK = 1, IDYES = 6, IDNO = 7 };
inline int MessageBoxW(HWND, const wchar_t* text, const wchar_t* caption, UINT) {
    std::fprintf(stderr, "[%ls] %ls\n", caption ? caption : L"", text ? text : L"");
    return IDOK;
}

inline HMODULE GetModuleHandleW(const wchar_t*) { return nullptr; }
inline void* GetProcAddress(HMODULE, const char*) { return nullptr; }
inline HANDLE GetCurrentThread() { return nullptr; }

struct SYSTEMTIME {
    uint16_t wYear, wMonth, wDayOfWeek, wDay, wHour, wMinute, wSecond, wMilliseconds;
};
#include <ctime>
inline void GetLocalTime(SYSTEMTIME* t) {
    std::time_t now = std::time(nullptr);
    std::tm lt;
    localtime_r(&now, &lt);
    *t = {uint16_t(lt.tm_year + 1900), uint16_t(lt.tm_mon + 1), uint16_t(lt.tm_wday), uint16_t(lt.tm_mday),
          uint16_t(lt.tm_hour), uint16_t(lt.tm_min), uint16_t(lt.tm_sec), 0};
}

inline const wchar_t* GetCommandLineW() { return L""; }

// window messages and keys a game's GameInfo::message names; no window sends them here
enum : uint32_t {
    WM_ACTIVATE = 0x0006, WM_SETCURSOR = 0x0020, WM_INPUT = 0x00FF, WM_KEYDOWN = 0x0100, WM_SYSKEYDOWN = 0x0104,
    WM_LBUTTONUP = 0x0202,
};
enum { WA_INACTIVE = 0, HTCLIENT = 1 };
enum {
    VK_RETURN = 0x0D, VK_ESCAPE = 0x1B, VK_F1 = 0x70, VK_F2 = 0x71, VK_F3 = 0x72, VK_F4 = 0x73, VK_F5 = 0x74, VK_F6 = 0x75,
    VK_F7 = 0x76, VK_F8 = 0x77, VK_F9 = 0x78, VK_F10 = 0x79, VK_OEM_3 = 0xC0
};
