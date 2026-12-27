#pragma once
// Linux only, force included into every runtime source (-include): Windows C runtime names the portable sources use
// where an #ifdef at each call would only add noise. Paths are UTF-8 here, so the wide file functions take char paths.
#include <pthread.h>

#include <cstdio>
#include <string>

inline FILE* _wfopen(const char* path, const wchar_t* mode) {
    std::string m;
    for (; *mode; mode++) m += char(*mode);
    return std::fopen(path, m.c_str());
}
