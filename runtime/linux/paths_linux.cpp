// Linux milestone M3: the folders of paths_linux.h.
#include "linux/paths_linux.h"

#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>

#include "app/app.h"

namespace linuxpaths {

namespace {
enum class Mode { Xdg, Launcher, Portable, Beside };

std::filesystem::path Env(const char* name) {
    const char* e = std::getenv(name);
    return e && *e ? std::filesystem::path(e) : std::filesystem::path();
}

// the folder portable.txt is looked for in: beside the executable, or where CS_APP_DIR says (the first-start driver
// starts the game's executable from the data folder and passes its own folder)
std::filesystem::path BaseDir() {
    std::filesystem::path e = Env("CS_APP_DIR");
    return e.empty() ? app::ExeDir() : e;
}

// true when <install>/data can be used: it is a folder we can write to, or it does not exist yet and the install folder
// itself is writable. Nothing is created here (the users of the folder make it); only access() is asked, so the answer
// is the same in the first-start driver and in the game it starts.
bool InstallIsWritable(const std::filesystem::path& base) {
    std::filesystem::path d = base / "data";
    struct stat st;
    if (lstat(d.c_str(), &st) == 0) return S_ISDIR(st.st_mode) && access(d.c_str(), W_OK | X_OK) == 0;
    return access(base.c_str(), W_OK | X_OK) == 0;
}

// order: RECOMPLAUNCHER_DATA; portable.txt (everything beside the install, the older switch); <install>/data when the
// install folder is writable (the default: portable); else the XDG folders (a read-only install)
Mode Choose(std::filesystem::path& root) {
    root = Env("RECOMPLAUNCHER_DATA");
    if (!root.empty()) return Mode::Launcher;
    std::error_code ec;
    if (std::filesystem::exists(BaseDir() / "portable.txt", ec)) {
        root = BaseDir();
        return Mode::Portable;
    }
    if (InstallIsWritable(BaseDir())) {
        root = BaseDir() / "data";
        return Mode::Beside;
    }
    return Mode::Xdg;
}

// an XDG folder: the variable when it is an absolute path (the spec says a relative one is ignored), else ~/<fallback>
std::filesystem::path Xdg(const char* var, const char* fallback) {
    std::filesystem::path p = Env(var);
    if (p.is_absolute()) return p / kFolder;
    std::filesystem::path home = Env("HOME");
    if (home.empty()) return BaseDir();  // no home folder at all: beside the executable, as a last resort
    return home / fallback / kFolder;
}
}  // namespace

bool Overridden() {
    std::filesystem::path root;
    return Choose(root) != Mode::Xdg;
}

std::filesystem::path ConfigDir() {
    std::filesystem::path root;
    return Choose(root) == Mode::Xdg ? Xdg("XDG_CONFIG_HOME", ".config") : root;
}

std::filesystem::path DataDir() {
    std::filesystem::path root;
    return Choose(root) == Mode::Xdg ? Xdg("XDG_DATA_HOME", ".local/share") : root;
}

}  // namespace linuxpaths
