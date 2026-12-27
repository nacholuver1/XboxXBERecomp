// Linux: where the executable keeps what it writes. Portable by default. The folder, in this order:
//   - CS_DATA_DIR (and CS_CONFIG_DIR): what the first-start driver chose, handed to the game it starts;
//   - RECOMPLAUNCHER_DATA set and not empty: that folder holds everything (the launcher owns it);
//   - a file named portable.txt beside the install (the older switch): everything beside the install;
//   - <install>/data (settings, logs, saves in hdd, screenshots, shadercache, gamecode, dxc) when the install folder is
//     writable: nothing is written outside the install folder;
//   - else (a read-only install) the XDG folders: $XDG_CONFIG_HOME (default ~/.config) for settings, $XDG_DATA_HOME
//     (default ~/.local/share) for the rest, each in CrimsonSkies.
// "The install" is where CS_APP_DIR says (the first-start driver passes its own folder to the game it starts), else the
// folder of the executable.
#pragma once
#include <filesystem>
#include <string>

namespace linuxpaths {

// the folder name under the XDG folders
constexpr const char* kFolder = "CrimsonSkies";

// this program's own file, links resolved; empty when the system does not say
std::filesystem::path SelfExe();
// true when the folders are not the XDG ones (RECOMPLAUNCHER_DATA, portable.txt or <install>/data)
bool Overridden();
// settings files (read first, written by the settings code once Linux has any)
std::filesystem::path ConfigDir();
// logs and the guest hard disk (saves); the folders are made by their users
std::filesystem::path DataDir();
// why <install>/data was not used (empty when it was, or was not tried); for a log or stderr line
std::string FallbackNote();
// the first-start driver: puts the chosen folders in CS_DATA_DIR and CS_CONFIG_DIR, which the game it starts (and any
// child) honours before every other rule, so both always use the same root. The choice is made once per process.
void Export();

}  // namespace linuxpaths
