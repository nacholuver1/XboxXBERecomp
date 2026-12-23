# Toolchain file: build the Linux program against an older glibc (a Ubuntu 22.04 "jammy" root folder, glibc 2.35, libstdc++
# 11 headers) with a clang that lives anywhere (no install, no root). The result needs at most GLIBC_2.35 and
# GLIBCXX_3.4.29. Use: cmake --preset linux-release -DCMAKE_TOOLCHAIN_FILE=<this file> -DCS_SYSROOT=<folder> ...
# (or set the environment variable CS_SYSROOT and CMAKE_TOOLCHAIN_FILE). The compiler comes from CMAKE_C_COMPILER and
# CMAKE_CXX_COMPILER as usual (clang 16 or newer).
#
# The sysroot must hold: libc6-dev, linux-libc-dev, libcrypt-dev, libgcc-11-dev, libstdc++-11-dev, gcc-11-base and the
# -dev headers of the libraries SDL3 uses (X11, Wayland, KMS/DRM, ALSA, PulseAudio, GL/EGL, dbus and udev). Clang finds the
# gcc 11 folder inside the sysroot by itself.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

if(NOT CS_SYSROOT AND DEFINED ENV{CS_SYSROOT})
    set(CS_SYSROOT "$ENV{CS_SYSROOT}")
endif()
if(NOT CS_SYSROOT)
    message(FATAL_ERROR "toolchain-linux-sysroot.cmake: set CS_SYSROOT (the unpacked 22.04 folder)")
endif()
if(NOT EXISTS "${CS_SYSROOT}/usr/include/stdio.h")
    message(FATAL_ERROR "toolchain-linux-sysroot.cmake: ${CS_SYSROOT} has no usr/include/stdio.h (libc6-dev missing)")
endif()
set(CS_SYSROOT "${CS_SYSROOT}" CACHE PATH "glibc 2.35 sysroot" FORCE)

set(CMAKE_SYSROOT "${CS_SYSROOT}")
set(CMAKE_C_COMPILER_TARGET x86_64-linux-gnu)
set(CMAKE_CXX_COMPILER_TARGET x86_64-linux-gnu)

# lld resolves the sysroot's linker scripts (libc.so) and symlinks inside the sysroot; the host's ld would also work, but
# lld is part of the same LLVM folder as clang
set(CMAKE_EXE_LINKER_FLAGS_INIT "-fuse-ld=lld")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-fuse-ld=lld")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "-fuse-ld=lld")

# libraries and headers only from the sysroot, programs (cmake helpers, python, wayland-scanner) from the host
set(CMAKE_FIND_ROOT_PATH "${CS_SYSROOT}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# pkg-config reads the sysroot's .pc files and prefixes their paths with the sysroot
set(ENV{PKG_CONFIG_SYSROOT_DIR} "${CS_SYSROOT}")
set(ENV{PKG_CONFIG_LIBDIR} "${CS_SYSROOT}/usr/lib/x86_64-linux-gnu/pkgconfig:${CS_SYSROOT}/usr/lib/pkgconfig:${CS_SYSROOT}/usr/share/pkgconfig")
