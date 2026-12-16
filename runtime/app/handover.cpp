// A title may relaunch itself between the front end and a level (a quick reboot on the Xbox, a new process here).
// The old instance keeps its window up in kernel::Relaunch until this one has presented its first frames, so the
// kept picture stays on screen through the switch. Here the window is created hidden and opens at that point.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <atomic>

#include "app/app.h"
#include "core/log.h"
#include "kernel/kernel.h"

namespace app {

namespace {
HANDLE g_ready = nullptr;
HANDLE g_previous = nullptr;  // the instance that relaunched into this one, until it has exited
std::atomic<bool> g_handing{false};
}  // namespace

bool StartHandover() {
    g_ready = OpenEventW(EVENT_MODIFY_STATE, FALSE, kernel::HandoverEvent(GetCurrentProcessId()).c_str());
    g_handing = g_ready != nullptr;
    wchar_t pid[32];
    DWORD n = GetEnvironmentVariableW(kernel::kRelaunchParent, pid, 32);
    if (n > 0 && n < 32) {
        SetEnvironmentVariableW(kernel::kRelaunchParent, nullptr);  // not handed on again by itself
        wchar_t* end = nullptr;
        unsigned long id = wcstoul(pid, &end, 10);
        if (end && *end == 0 && id) {
            g_previous = OpenProcess(SYNCHRONIZE, FALSE, DWORD(id));
            // the old instance is already gone when it cannot be opened by its number; any other failure is worth a line
            if (!g_previous && GetLastError() != ERROR_INVALID_PARAMETER)
                LOGW("handover: the previous instance could not be watched (%lu)", GetLastError());
        }
    }
    LOGR("handover: event %s, previous instance %s", g_handing ? "open" : "not found",
         g_previous ? "being watched" : "none");
    return g_handing;
}

bool HandingOver() { return g_handing; }

bool PreviousInstanceGone() {
    if (!g_previous) return true;
    DWORD r = WaitForSingleObject(g_previous, 0);
    if (r == WAIT_TIMEOUT) return false;
    if (r != WAIT_OBJECT_0) LOGW("handover: waiting for the previous instance failed (%lu)", GetLastError());
    CloseHandle(g_previous);
    g_previous = nullptr;
    LOGR("handover: previous instance has exited");
    return true;
}

void FinishHandover() {
    if (!g_handing.exchange(false)) return;
    LOGR("handover: first frames shown, previous instance told");
    OpenGameWindow(false);
    SetEvent(g_ready);
    CloseHandle(g_ready);
}

}  // namespace app
