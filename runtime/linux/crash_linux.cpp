// Linux milestone M3: the fatal signal handler of crash_linux.h. The handler runs on its own stack (a stack overflow
// is a SIGSEGV too) and uses only async-signal-safe calls: write, read, backtrace_symbols_fd, raise. The backtrace goes
// through a pipe made at install, so its module paths can be masked before they reach the file.
#include "linux/crash_linux.h"

#ifndef __ANDROID__
#include <execinfo.h>
#else
static int backtrace(void**, int) { return 0; }
static void backtrace_symbols_fd(void* const*, int, int) {}
#endif
#include <fcntl.h>
#include <signal.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace linuxcrash {

namespace {

constexpr int kFrames = 48;
constexpr size_t kStackSize = 256 * 1024;
std::atomic<int> g_first_fault{0};  // the first fault writes the report; any other one just ends the process
constexpr int kSignals[] = {SIGSEGV, SIGABRT, SIGFPE, SIGBUS};

int g_file = -1;         // crash.txt, opened by the handler (no empty file in a run that does not crash)
char g_crash_path[1024];
int g_pipe[2] = {-1, -1};  // backtrace_symbols_fd writes here, the handler reads it back to mask it
char g_where[1024];      // "log folder: <masked path>\n", made at install
size_t g_where_len = 0;

// a name runs to the next '/' (or the line's end): spaces, quotes and the like belong to it (O'Neil, Jo Smith)
bool NameChar(char c) { return c != '/' && c != '\n' && c != '\0'; }

// text with the name after /home/ and /Users/ replaced by <user>, to both outputs; async-signal-safe
void Out(const char* s, size_t n) {
    if (g_file >= 0) {
        ssize_t r = write(g_file, s, n);
        (void)r;
    }
    ssize_t r = write(STDERR_FILENO, s, n);
    (void)r;
}
void OutMasked(const char* s, size_t n) {
    size_t from = 0;
    for (size_t i = 0; i < n; i++) {
        size_t dir = 0;
        if (i + 6 <= n && !memcmp(s + i, "/home/", 6)) dir = 6;
        else if (i + 7 <= n && !memcmp(s + i, "/Users/", 7)) dir = 7;
        if (!dir) continue;
        Out(s + from, i + dir - from);
        size_t name = i + dir, end = name;
        while (end < n && NameChar(s[end])) end++;
        if (end > name) Out("<user>", 6);
        from = end;
        i = end - 1;
    }
    Out(s + from, n - from);
}

size_t Append(char* dst, size_t at, size_t cap, const char* text) {
    while (*text && at + 1 < cap) dst[at++] = *text++;
    dst[at] = 0;
    return at;
}
size_t AppendHex(char* dst, size_t at, size_t cap, unsigned long v) {
    char t[24];
    int n = 0;
    do t[n++] = "0123456789abcdef"[v & 15], v >>= 4; while (v && n < 20);
    at = Append(dst, at, cap, "0x");
    while (n && at + 1 < cap) dst[at++] = t[--n];
    dst[at] = 0;
    return at;
}

const char* Name(int sig) {
    switch (sig) {
        case SIGSEGV: return "SIGSEGV";
        case SIGABRT: return "SIGABRT";
        case SIGFPE: return "SIGFPE";
        case SIGBUS: return "SIGBUS";
    }
    return "signal";
}

// the default action ends the process as this signal would (core dump, the shell's status): unblocked, then raised
[[noreturn]] void Die(int sig) {
    signal(sig, SIG_DFL);
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, sig);
    sigprocmask(SIG_UNBLOCK, &set, nullptr);
    raise(sig);
    _exit(128 + sig);
}

void Handler(int sig, siginfo_t* info, void*) {
    // one report only: a fault inside the handler, or on another thread meanwhile, ends the process at once
    if (g_first_fault.exchange(1)) Die(sig);
    // backtrace() is not async-signal-safe (the loader or unwinder may lock): the header lines are written before it,
    // and if it hangs, SIGALRM (default action: terminate) ends the process after 5 s, crash.txt holding the header
    alarm(5);
    if (g_crash_path[0]) g_file = open(g_crash_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    char line[160];
    size_t n = Append(line, 0, sizeof line, "\ncrash: ");
    n = Append(line, n, sizeof line, Name(sig));
    n = Append(line, n, sizeof line, " at address ");
    n = AppendHex(line, n, sizeof line, info ? reinterpret_cast<unsigned long>(info->si_addr) : 0);
    n = Append(line, n, sizeof line, "\n");
    Out(line, n);
    OutMasked(g_where, g_where_len);
    void* frames[kFrames];
    int count = backtrace(frames, kFrames);
    if (g_pipe[1] >= 0) {
        backtrace_symbols_fd(frames, count, g_pipe[1]);
        char buf[8192];
        ssize_t got = read(g_pipe[0], buf, sizeof buf);  // the pipe is non-blocking: what fit, or nothing
        if (got > 0) OutMasked(buf, size_t(got));
    }
    alarm(0);
    Die(sig);
}

// the alternate stack of the calling thread, given back when the thread ends
struct ThreadStack {
    void* mem = nullptr;
    ~ThreadStack() {
        if (!mem) return;
        stack_t off{};
        off.ss_flags = SS_DISABLE;
        sigaltstack(&off, nullptr);
        munmap(mem, kStackSize);
    }
};

}  // namespace

void InstallThreadStack() {
    thread_local ThreadStack t;
    if (t.mem) return;
    void* stack = mmap(nullptr, kStackSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (stack == MAP_FAILED) return;
    stack_t ss{};
    ss.ss_sp = stack;
    ss.ss_size = kStackSize;
    if (sigaltstack(&ss, nullptr) == 0) t.mem = stack;
    else munmap(stack, kStackSize);
}

void Install(const char* log_dir) {
    // the stack the handler runs on, and a first backtrace so libgcc is loaded before it is needed in the handler
    InstallThreadStack();
    void* warm[4];
    backtrace(warm, 4);
#ifdef __APPLE__
    if (pipe(g_pipe) != 0) g_pipe[0] = g_pipe[1] = -1;
    for (int fd : g_pipe) {
        if (fd < 0) continue;
        fcntl(fd, F_SETFL, O_NONBLOCK);
        fcntl(fd, F_SETFD, FD_CLOEXEC);
    }
#else
    if (pipe2(g_pipe, O_NONBLOCK | O_CLOEXEC) != 0) g_pipe[0] = g_pipe[1] = -1;
#endif
    // a folder name too long for the buffer: no file output rather than a cut-off name opened with O_TRUNC
    int written = snprintf(g_crash_path, sizeof g_crash_path, "%s/crash.txt", log_dir);
    if (written < 0 || size_t(written) >= sizeof g_crash_path) g_crash_path[0] = 0;
    size_t n = Append(g_where, 0, sizeof g_where, "log folder: ");
    n = Append(g_where, n, sizeof g_where, log_dir);
    g_where_len = Append(g_where, n, sizeof g_where, "\n");

    struct sigaction sa{};
    sa.sa_sigaction = Handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    for (int sig : kSignals) sigaction(sig, &sa, nullptr);
}

}  // namespace linuxcrash
