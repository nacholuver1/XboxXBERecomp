// Linux milestone M3: the folders of paths_linux.h.
#include "linux/paths_linux.h"

#include <sys/stat.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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

// a real folder (not a link to one) at p
bool RealDir(const std::filesystem::path& p, struct stat* out = nullptr) {
    struct stat st;
    if (p.empty() || lstat(p.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
    if (out) *out = st;
    return true;
}

// <install>/data made usable once: created when missing, then checked with lstat to be a real folder (not a link, so a
// replaced `data` cannot send the writes elsewhere), ours, and writable (access plus a file made and removed). `why`
// says what is wrong when it is not.
bool PrepareBeside(const std::filesystem::path& base, std::string& why) {
    std::filesystem::path d = base / "data";
    if (mkdir(d.c_str(), 0755) != 0 && errno != EEXIST) {
        why = d.string() + " cannot be made (" + std::strerror(errno) + ")";
        return false;
    }
    struct stat st;
    if (!RealDir(d, &st)) {
        why = d.string() + " is not a plain folder (a link or a file)";
        return false;
    }
    if (st.st_uid != geteuid()) {
        why = d.string() + " belongs to another user";
        return false;
    }
    if (access(d.c_str(), W_OK | X_OK) != 0) {
        why = d.string() + " is not writable";
        return false;
    }
    std::string tmpl = (d / ".write-test-XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = mkstemp(buf.data());
    if (fd < 0) {
        why = d.string() + " is not writable (" + std::strerror(errno) + ")";
        return false;
    }
    close(fd);
    unlink(buf.data());
    return true;
}

struct Resolved {
    Mode mode = Mode::Xdg;
    std::filesystem::path data, config;
    std::string note;  // why the portable folder was not used, when it was not
};

// resolved once per process (a function-local static: thread safe). Order: CS_DATA_DIR / CS_CONFIG_DIR (what the
// first-start driver chose, so the game it starts cannot choose differently); RECOMPLAUNCHER_DATA; portable.txt
// (everything beside the install, the older switch); <install>/data when it is usable (the default: portable); else the
// XDG folders (a read-only install, or an unusable data folder)
const Resolved& Get() {
    static const Resolved r = [] {
        Resolved x;
        std::filesystem::path d = Env("CS_DATA_DIR");
        if (d.is_absolute() && RealDir(d)) {
            x.mode = Mode::Launcher;
            x.data = d;
            std::filesystem::path c = Env("CS_CONFIG_DIR");
            x.config = c.is_absolute() ? c : d;
            return x;
        }
        std::filesystem::path root = Env("RECOMPLAUNCHER_DATA");
        if (!root.empty()) {
            x.mode = Mode::Launcher;
            x.data = x.config = root;
            return x;
        }
        std::error_code ec;
        if (std::filesystem::exists(BaseDir() / "portable.txt", ec)) {
            x.mode = Mode::Portable;
            x.data = x.config = BaseDir();
            return x;
        }
        if (PrepareBeside(BaseDir(), x.note)) {
            x.mode = Mode::Beside;
            x.data = x.config = BaseDir() / "data";
            return x;
        }
        x.mode = Mode::Xdg;
        return x;
    }();
    return r;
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

std::filesystem::path SelfExe() {
    std::error_code ec;
#ifdef __APPLE__
    char buf[4096];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) != 0) return {};
    std::filesystem::path self = std::filesystem::canonical(buf, ec);
#else
    std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", ec);
#endif
    return ec ? std::filesystem::path() : self;
}

bool Overridden() { return Get().mode != Mode::Xdg; }

std::filesystem::path ConfigDir() { return Get().mode == Mode::Xdg ? Xdg("XDG_CONFIG_HOME", ".config") : Get().config; }

std::filesystem::path DataDir() { return Get().mode == Mode::Xdg ? Xdg("XDG_DATA_HOME", ".local/share") : Get().data; }

std::string FallbackNote() {
    const Resolved& r = Get();
    return r.mode == Mode::Xdg && !r.note.empty() ? r.note + "; using the XDG folders instead" : std::string();
}

void Export() {
    setenv("CS_DATA_DIR", DataDir().c_str(), 1);
    setenv("CS_CONFIG_DIR", ConfigDir().c_str(), 1);
}

}  // namespace linuxpaths
