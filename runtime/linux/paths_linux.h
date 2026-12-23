// Linux milestone M3: where the executable keeps what it writes. A player's install is read only (an AppImage, a
// system folder), so settings, logs and saves go to the XDG folders: $XDG_CONFIG_HOME (default ~/.config) for settings,
// $XDG_DATA_HOME (default ~/.local/share) for logs and saves, each in CrimsonSkies. Two overrides, in this order:
//   - RECOMPLAUNCHER_DATA set and not empty: that folder holds everything (the launcher owns it);
//   - a file named portable.txt beside the executable: everything stays beside the executable (as on Windows).
#pragma once
#include <filesystem>

namespace linuxpaths {

// the folder name under the XDG folders
constexpr const char* kFolder = "CrimsonSkies";

// true when everything is beside the executable (portable.txt) or in RECOMPLAUNCHER_DATA
bool Overridden();
// settings files (read first, written by the settings code once Linux has any)
std::filesystem::path ConfigDir();
// logs and the guest hard disk (saves); the folders are made by their users
std::filesystem::path DataDir();

}  // namespace linuxpaths
