// libcsdisc.so (Android app): the setup screen's look into the disc image the player picked, before any game code
// exists. libmain.so cannot be loaded then, so this is a small library of its own (the disc reader and nothing else).
#include <jni.h>
#include <unistd.h>

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "kernel/disc.h"

// Writes the disc's default.xbe to `out`. Returns "" or the reason in plain words. `fd` stays the caller's.
extern "C" JNIEXPORT jstring JNICALL Java_org_csrecomp_crimsonskies_SetupActivity_nativeExtractXbe(JNIEnv* env, jclass,
                                                                                               jint fd, jstring out) {
    const char* chars = env->GetStringUTFChars(out, nullptr);
    if (!chars) return nullptr;
    const std::string dest = chars;
    env->ReleaseStringUTFChars(out, chars);

    kernel::Disc disc;
    std::string error;
    std::vector<uint8_t> xbe;
    bool loaded = false;
    try {  // a damaged image can ask for gigabytes, in its folder tables as much as in the file
        if (!disc.Open("/proc/self/fd/" + std::to_string(fd), error))
            return env->NewStringUTF("This file is not an Xbox disc image.");
        loaded = disc.Load("default.xbe", xbe);
    } catch (const std::exception&) {
        return env->NewStringUTF("This disc image is damaged.");
    }
    if (!loaded || xbe.empty()) return env->NewStringUTF("This disc image has no game on it.");
    FILE* f = std::fopen(dest.c_str(), "wb");
    if (!f) return env->NewStringUTF("The phone's storage could not be written.");
    const bool wrote = std::fwrite(xbe.data(), 1, xbe.size(), f) == xbe.size();
    if (std::fclose(f) != 0 || !wrote) return env->NewStringUTF("The phone's storage could not be written. Is it full?");
    return env->NewStringUTF("");
}
