// Linux milestone M3: a fatal signal (SIGSEGV, SIGABRT, SIGFPE, SIGBUS) writes the signal, the fault address and a
// backtrace to the standard error and to <log folder>/crash.txt, then ends the process the way the signal would have.
// User names in paths (/home/<name>/, /Users/<name>/) print as <user>, as the log does.
#pragma once

namespace linuxcrash {

// once, early, on the main thread; log_dir is where crash.txt goes and what the message names as the log folder
void Install(const char* log_dir);
// on each other thread that may fault (a guest thread): its own alternate signal stack, so a stack overflow there is reported
void InstallThreadStack();

}  // namespace linuxcrash
