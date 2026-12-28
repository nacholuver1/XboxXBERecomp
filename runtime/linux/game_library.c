// libgame.so (Android, XBE_SPLIT_GAME): the generated code. Loading it pulls in libmain.so, and Java looks JNI_OnLoad up
// through the loaded library's dependencies too: this one keeps SDL's from running twice. No headers: it must compile
// with a bare compiler.
__attribute__((visibility("default"))) int JNI_OnLoad(void* vm, void* reserved) {
    (void)vm;
    (void)reserved;
    return 0x00010006;  // JNI_VERSION_1_6
}
