// Linux first start: `crimsonskies --game <iso | default.xbe | folder> [game options]`.
//
// The release carries no game code. This small program (no SDL, no Vulkan, no recompiled code in it) is what a player
// starts: it finds the game's default.xbe, checks it is a release this build supports, and makes the game's own
// executable from it the first time (and again whenever the xbe, the runtime or the compiler changed):
//   1. xbe_recomp translates the xbe to C++ (a few seconds);
//   2. the system clang++ compiles the generated parts in parallel with the flags of recipe/recipe.txt;
//   3. clang++ links them with the runtime's object files shipped in recipe/objs into <data>/gamecode/<game exe>
//      (a plain executable: no PIC, no shared object, nothing exported).
// Then it execs that executable with the game path and the options it was given. A stamp file written last says which
// inputs the executable was made from; a start that finds it current goes straight to the exec.
//
// It writes only in the data folder (runtime/linux/paths_linux.h). Progress goes to stdout as RecompLauncher's
// `progress <0-1> <text>` lines, the compiler's output to <data>/gamecode/build.log. Exit status: 0 when the game
// ran and ended well (the game's own status otherwise), 1 on any failure here, with the reason on stderr.
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "kernel/crypto.h"
#include "kernel/disc.h"
#include "linux/paths_linux.h"

extern char** environ;

namespace fs = std::filesystem;

// Android (the app's build step): this program is libcsbuild.so in the app's native library folder, the only place
// an app may run programs from. The app names the folders: CS_RECIPE_DIR (unpacked from the APK) and CS_CODE_DIR (the
// result, libgame.so, in private storage). The compiler is the bundled Zig (libzig.so, ZIG_LIB_DIR set by the app),
// the result is linked against the app's own libmain.so, and the game is never started from here.

// paths_linux.cpp asks for the folder of the executable (portable.txt, last-resort data folder)
namespace app {
fs::path ExeDir() {
    std::error_code ec;
    fs::path p = fs::read_symlink("/proc/self/exe", ec);
    return ec ? fs::path(".") : p.parent_path();
}
}  // namespace app

namespace {

#ifdef __ANDROID__
constexpr bool kLowPriority = false;  // the player is waiting on this screen, nothing else runs for them
#else
constexpr bool kLowPriority = true;
#endif
constexpr const char* kStampMagic = "crimsonskies-first-start 1";
constexpr uint64_t kNeedBytes = 700ull << 20;  // generated sources 118 MB + objects 15 MB + the executable, with room
constexpr uint64_t kJobBytes = 512ull << 20;   // the compile budget per job, as the Windows build
#ifdef __ANDROID__
constexpr const char* kRecompName = "libxbe_recomp.so";
constexpr const char* kZigName = "libzig.so";
#else
constexpr const char* kRecompName = "xbe_recomp";
#endif

fs::path g_log;  // build.log, once the folder exists
double g_lo = 0, g_hi = 1;  // the part of the progress bar the running step may use

// RecompLauncher's `progress <0-1> <text>` line; v is the step's own 0..1, mapped into [g_lo, g_hi]
void Progress(double v, const std::string& text) {
    std::printf("progress %.3f %s\n", g_lo + (g_hi - g_lo) * v, text.c_str());
    std::fflush(stdout);
}

// the reason, the log's place, then (last, where the launcher shows it) the reason's first line in plain words
[[noreturn]] void Fail(const std::string& why) {
    std::fflush(stdout);
    std::fprintf(stderr, "Crimson Skies first start failed: %s\n", why.c_str());
    if (!g_log.empty() && fs::exists(g_log)) std::fprintf(stderr, "Log: %s\n", g_log.c_str());
    std::string first = why.substr(0, why.find('\n'));
    while (!first.empty() && (first.back() == ':' || first.back() == ' ')) first.pop_back();
    std::fprintf(stderr, "Setup stopped: %s\n", first.c_str());
    std::fflush(stderr);
    std::exit(1);
}

// a wrong game file (RecompLauncher sends the player back to the game row); never returns
[[noreturn]] void WrongInput(bool prepare, const std::string& why) {
    if (prepare) {
        std::printf("wrong-input game %s\n", why.substr(0, why.find('\n')).c_str());
        std::fflush(stdout);
    }
    Fail(why);
}

std::string Hex(const uint8_t* d, size_t n) {
    std::string s;
    for (size_t i = 0; i < n; i++) {
        s += "0123456789abcdef"[d[i] >> 4];
        s += "0123456789abcdef"[d[i] & 15];
    }
    return s;
}

std::string Sha1(const uint8_t* data, size_t len) {
    alignas(8) uint8_t ctx[128];
    uint8_t digest[20];
    crypto::ShaInit(ctx);
    crypto::ShaUpdate(ctx, data, len);
    crypto::ShaFinal(ctx, digest);
    return Hex(digest, 20);
}

std::string Sha1(const std::string& s) { return Sha1(reinterpret_cast<const uint8_t*>(s.data()), s.size()); }

bool ReadFile(const fs::path& p, std::string& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}

std::string FileSha1(const fs::path& p) {
    std::string d;
    return ReadFile(p, d) ? Sha1(d) : std::string();
}

std::string Lower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = char(c + 32);
    return s;
}

std::vector<std::string> Split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    for (std::string item; std::getline(ss, item, sep);)
        if (!item.empty()) out.push_back(item);
    return out;
}

// ---- the game ------------------------------------------------------------------------------------------------------

// The xbe of the game at `path`: an image, the xbe itself, or a folder holding either (a loose default.xbe first).
bool LoadXbe(const fs::path& path, std::vector<uint8_t>& xbe, std::string& where, std::string& why) {
    std::error_code ec;
    auto from_iso = [&](const fs::path& iso) {
        kernel::Disc disc;
        std::string err;
        if (!disc.Open(iso, err)) {
            why = iso.string() + " is not an Xbox disc image (" + err + ")";
            return false;
        }
        if (!disc.Load("default.xbe", xbe)) {
            why = iso.string() + " has no default.xbe";
            return false;
        }
        where = iso.string();
        return true;
    };
    auto from_file = [&](const fs::path& f) {
        std::ifstream in(f, std::ios::binary);
        if (!in) {
            why = "cannot read " + f.string();
            return false;
        }
        xbe.assign(std::istreambuf_iterator<char>(in), {});
        where = f.string();
        return true;
    };
    auto is_iso = [](const fs::path& p) { return Lower(p.extension().string()) == ".iso"; };
    if (fs::is_directory(path, ec)) {
        std::vector<fs::path> isos;
        for (auto& e : fs::directory_iterator(path, ec)) {
            if (!e.is_regular_file(ec)) continue;
            if (Lower(e.path().filename().string()) == "default.xbe") return from_file(e.path());
            if (is_iso(e.path())) isos.push_back(e.path());
        }
        std::sort(isos.begin(), isos.end());
        for (auto& iso : isos)
            if (from_iso(iso)) return true;
        if (isos.empty()) why = path.string() + " holds no default.xbe and no .iso";
        return false;
    }
    if (!fs::is_regular_file(path, ec)) {
        why = path.string() + " does not exist";
        return false;
    }
    if (is_iso(path)) return from_iso(path);
    if (Lower(path.filename().string()) == "default.xbe") return from_file(path);
    why = path.string() + " is neither a disc image (.iso), a default.xbe nor a folder";
    return false;
}

// ---- the recipe ----------------------------------------------------------------------------------------------------

struct Recipe {
    fs::path dir;
    std::string text;  // recipe.txt as read
    std::map<std::string, std::string> one;
    std::vector<std::string> cflags, lflags, objs, libs, syslibs;
    std::map<std::string, std::string> gen_sha1;
};

bool LoadRecipe(const fs::path& dir, Recipe& r, std::string& why) {
    r.dir = dir;
    if (!ReadFile(dir / "recipe.txt", r.text)) {
        why = "the recipe " + (dir / "recipe.txt").string() + " is missing (an incomplete installation)";
        return false;
    }
    std::stringstream ss(r.text);
    for (std::string line; std::getline(ss, line);) {
        if (line.empty() || line[0] == '#') continue;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string k = line.substr(0, sp), v = line.substr(sp + 1);
        if (k == "cflag") r.cflags.push_back(v);
        else if (k == "lflag") r.lflags.push_back(v);
        else if (k == "obj") r.objs.push_back(v);
        else if (k == "lib") r.libs.push_back(v);
        else if (k == "syslib") r.syslibs.push_back(v);
        else if (k == "gen_file_sha1") {
            size_t s2 = v.find(' ');
            if (s2 != std::string::npos) r.gen_sha1[v.substr(0, s2)] = v.substr(s2 + 1);
        } else r.one[k] = v;
    }
    for (const char* k : {"version", "game_exe", "host_id", "xdk_id"})
        if (!r.one.count(k)) {
            why = std::string("recipe.txt has no ") + k;
            return false;
        }
#ifdef __ANDROID__
    const bool no_objs = false;  // the runtime is the app's libmain.so
#else
    const bool no_objs = r.objs.empty();
#endif
    if (no_objs || r.cflags.empty()) {
        why = "recipe.txt lists no objects or flags";
        return false;
    }
    for (auto& o : r.objs)
        if (!fs::exists(dir / o)) {
            why = "recipe object missing: " + (dir / o).string();
            return false;
        }
    return true;
}

// $RECIPE and $GEN replaced in one pass: the inserted paths are literal text, never searched again
// ---- the system ------------------------------------------------------------------------------------------------

struct OsInfo {
    std::string id, like, version, name;
};

OsInfo ReadOsInfo() {
    std::string text;
    if (!ReadFile("/etc/os-release", text)) ReadFile("/usr/lib/os-release", text);
    OsInfo os;
    std::stringstream ss(text);
    for (std::string line; std::getline(ss, line);) {
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'') && v.back() == v.front()) v = v.substr(1, v.size() - 2);
        if (k == "ID") os.id = v;
        else if (k == "ID_LIKE") os.like = v;
        else if (k == "VERSION_ID") os.version = v;
        else if (k == "PRETTY_NAME") os.name = v;
    }
    return os;
}

// what to install for a compiler that can build the game, in one line, for this system
std::string InstallHint() {
    OsInfo os = ReadOsInfo();
    auto like = [&](const char* what) { return os.id == what || (" " + os.like + " ").find(std::string(" ") + what + " ") != std::string::npos; };
    if (os.id == "steamos")
        return "SteamOS (Steam Deck) is not supported by the Linux version yet: use the Windows version through Proton.";
    if (os.id == "ubuntu" && os.version == "22.04")
        return "Ubuntu 22.04's own packages are too old: install clang 18 from https://apt.llvm.org, and run "
               "sudo apt install build-essential";
    if (os.id == "debian" && os.version == "12") return "Run: sudo apt install clang-16 build-essential";
    if (like("debian") || like("ubuntu"))
        return "Run: sudo apt install clang build-essential (clang must be version 16 or newer; if clang --version "
               "shows an older one, also run: sudo apt install clang-16)";
    if (like("fedora")) return "Run: sudo dnf install clang gcc-c++";
    if (like("arch")) return "Run: sudo pacman -S clang base-devel";
    return "Install clang 16 or newer and your system's C++ development package.";
}

// the system and compiler lines at the top of a log a player sends
std::string SystemLines(const std::string& compiler, const fs::path& cxx) {
    OsInfo os = ReadOsInfo();
    return "== system " + (os.name.empty() ? std::string("unknown") : os.name) + "\n== compiler " + compiler + " (" +
           cxx.string() + ")\n";
}

std::string Expand(const std::string& s, const Recipe& r, const fs::path& gen) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, 7, "$RECIPE") == 0) {
            out += r.dir.string();
            i += 7;
        } else if (s.compare(i, 4, "$GEN") == 0) {
            out += gen.string();
            i += 4;
        } else out += s[i++];
    }
    return out;
}

// ---- processes -----------------------------------------------------------------------------------------------------

// starts argv (a full path in argv[0]) with stdout and stderr on log_fd, in cwd when not empty; -1 when it cannot
pid_t Start(const std::vector<std::string>& argv, int log_fd, const fs::path& cwd, bool low_priority,
             const fs::path& stdin_file = {}) {
    std::vector<char*> av;
    for (auto& a : argv) av.push_back(const_cast<char*>(a.c_str()));
    av.push_back(nullptr);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    int null_in = open(stdin_file.empty() ? "/dev/null" : stdin_file.c_str(), O_RDONLY | O_CLOEXEC);
    posix_spawn_file_actions_adddup2(&fa, null_in, 0);
    if (log_fd >= 0) {
        posix_spawn_file_actions_adddup2(&fa, log_fd, 1);
        posix_spawn_file_actions_adddup2(&fa, log_fd, 2);
    }
#ifdef __ANDROID__
    (void)cwd;  // needs Android 14; every path given is a full one
#else
    if (!cwd.empty()) posix_spawn_file_actions_addchdir_np(&fa, cwd.c_str());
#endif
    pid_t pid = -1;
    int rc = posix_spawn(&pid, argv[0].c_str(), &fa, nullptr, av.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    close(null_in);
    if (rc != 0) return -1;
    if (low_priority) setpriority(PRIO_PROCESS, static_cast<id_t>(pid), 19);
    return pid;
}

// the exit status of pid; -1 when the wait itself failed or reported another process
int Wait(pid_t pid) {
    int st = 0;
    pid_t got;
    while ((got = waitpid(pid, &st, 0)) < 0 && errno == EINTR) {}
    if (got != pid) return -1;
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
}

// the output of `argv` (stdout and stderr), "" when it did not run or failed
std::string Capture(const std::vector<std::string>& argv, const fs::path& tmp, const fs::path& stdin_file = {}) {
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return {};
    pid_t pid = Start(argv, fd, {}, false, stdin_file);
    close(fd);
    std::string out;
    if (pid > 0 && Wait(pid) == 0) ReadFile(tmp, out);
    std::error_code ec;
    fs::remove(tmp, ec);
    return out;
}

// ---- the compiler --------------------------------------------------------------------------------------------------

fs::path OnPath(const std::string& name) {
    if (name.find('/') != std::string::npos) return access(name.c_str(), X_OK) == 0 ? fs::path(name) : fs::path();
    const char* path = std::getenv("PATH");
    for (auto& dir : Split(path ? path : "", ':')) {
        fs::path c = fs::path(dir) / name;
        std::error_code ec;
        if (fs::is_regular_file(c, ec) && access(c.c_str(), X_OK) == 0) return c;
    }
    return {};
}

// $CXX, else clang++ (then clang++-23 .. 16) on PATH. Returns the path and its first version line; Fail()s with the
// advice for the player when there is none usable. `required` false: a missing compiler returns empty instead.
fs::path FindCompiler(std::string& version_line, const fs::path& tmp, bool required) {
    std::vector<std::string> names;
    const char* cxx = std::getenv("CXX");
    if (cxx && *cxx) names.push_back(cxx);
    else {
        names.push_back("clang++");
        for (int v = 23; v >= 16; v--) names.push_back("clang++-" + std::to_string(v));
    }
    std::string problem;
    for (auto& n : names) {
        fs::path p = OnPath(n);
        if (p.empty()) continue;
        std::string out = Capture({p.string(), "--version"}, tmp);
        size_t at = out.find("clang version ");
        if (at == std::string::npos) {
            problem = p.string() + " is not clang (the recompiled code needs clang 16 or newer; gcc cannot build it)";
            continue;
        }
        int major = std::atoi(out.c_str() + at + 14);
        if (major < 16) {
            problem = p.string() + " is clang " + std::to_string(major) + ", the game needs clang 16 or newer";
            continue;
        }
        version_line = out.substr(0, out.find('\n'));
        return p;
    }
    if (!required) return {};
    if (problem.empty()) problem = "no clang 16 or newer was found";
    Fail("clang is needed to build the game's code (" + problem + "). " + InstallHint() +
         "\nThen start again (or set CXX to a clang++). The code is built on this computer from your own game files, once.");
}

int Cores() {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) return std::max(1, CPU_COUNT(&set));
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? int(n) : 1;
}

std::optional<uint64_t> AvailableRam() {
    std::ifstream f("/proc/meminfo");
    for (std::string k, unit; f >> k;) {
        uint64_t kb;
        f >> kb >> unit;
        if (k == "MemAvailable:") return kb << 10;
    }
    return std::nullopt;
}

// the memory the compile jobs may use: the host's available memory, capped by the limits of this process's own cgroup
// and every ancestor of it (containers: /proc/meminfo shows the host's), minus what each already uses. nullopt when
// nothing is known; 0 is a real answer (exhausted: one job still runs)
// where the cgroup file system is mounted (v2: "cgroup2", v1: the one with the memory controller), from mountinfo
fs::path CgroupMount(bool v2) {
    std::string mi;
    ReadFile("/proc/self/mountinfo", mi);
    std::stringstream ss(mi);
    for (std::string line; std::getline(ss, line);) {
        size_t dash = line.find(" - ");
        if (dash == std::string::npos) continue;
        std::stringstream post(line.substr(dash + 3));
        std::string type, src, opts;
        post >> type >> src >> opts;
        std::stringstream pre(line.substr(0, dash));
        std::string f[5];
        for (auto& x : f) pre >> x;  // id parent dev root mountpoint
        if (f[4].empty()) continue;
        if (v2 ? type == "cgroup2" : (type == "cgroup" && ("," + opts + ",").find(",memory,") != std::string::npos))
            return f[4];
    }
    return v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/memory";
}

std::optional<uint64_t> MemoryBudget() {
    std::optional<uint64_t> best;
    best = AvailableRam();
    auto num = [](const fs::path& path, uint64_t& v) {
        std::ifstream f(path);
        std::string t;
        if (!(f >> t) || t[0] < '0' || t[0] > '9') return false;  // "max" and the like: no limit here
        v = std::strtoull(t.c_str(), nullptr, 10);
        return v < (1ull << 60);
    };
    std::string cg;
    ReadFile("/proc/self/cgroup", cg);
    std::stringstream ss(cg);
    for (std::string line; std::getline(ss, line);) {
        size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
        if (c2 == std::string::npos) continue;
        std::string ctrl = line.substr(c1 + 1, c2 - c1 - 1), rel = line.substr(c2 + 1);
        bool v2 = ctrl.empty(), v1 = !v2 && ("," + ctrl + ",").find(",memory,") != std::string::npos;
        if (!v2 && !v1) continue;
        fs::path root = CgroupMount(v2);
        fs::path dir = root / fs::path(rel).relative_path();
        for (;;) {
            uint64_t limit, used = 0;
            if (num(dir / (v2 ? "memory.max" : "memory.limit_in_bytes"), limit)) {
                num(dir / (v2 ? "memory.current" : "memory.usage_in_bytes"), used);
                uint64_t room = limit > used ? limit - used : 0;
                best = best ? std::min(*best, room) : room;
            }
            if (dir == root || !dir.has_parent_path() || dir.parent_path() == dir) break;
            dir = dir.parent_path();
        }
    }
    return best;
}

// ---- the build -----------------------------------------------------------------------------------------------------

std::string LogTail(const fs::path& log, size_t bytes) {
    std::ifstream f(log, std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::streamoff size = f.tellg();
    std::streamoff from = size > std::streamoff(bytes) ? size - std::streamoff(bytes) : 0;
    f.seekg(from);
    std::string out(size_t(size - from), '\0');
    f.read(out.data(), std::streamsize(out.size()));
    out.resize(size_t(f.gcount()));
    return out;
}

// the stamp: the inputs of the executable. The compiler line only counts when a compiler is at hand (a player may
// remove it after the first start; the built executable does not need it).
std::string StampText(const Recipe& r, const std::string& xbe_sha1, const fs::path& bindir, const std::string& compiler) {
    std::string s = std::string(kStampMagic) + "\n";
    s += "version " + r.one.at("version") + "\n";
    s += "xbe " + xbe_sha1 + "\n";
    s += "host " + r.one.at("host_id") + "\n";
    s += "xdk " + r.one.at("xdk_id") + "\n";
    s += "recipe " + Sha1(r.text) + "\n";
    s += "recomp " + FileSha1(bindir / kRecompName) + "\n";
#ifdef __ANDROID__
    // the link's and the fixed sources' flags are in this program, not in the recipe
    s += "driver " + FileSha1(bindir / "libcsbuild.so") + "\n";
#endif
    s += "config " + FileSha1(r.dir / "config" / "game.toml") + "\n";
    s += "compiler " + compiler + "\n";
    return s;
}

bool StampMatches(const std::string& have, const std::string& want, bool compare_compiler) {
    if (compare_compiler) return have == want;
    auto strip = [](const std::string& s) {
        size_t at = s.find("compiler ");
        return at == std::string::npos ? s : s.substr(0, at);
    };
    return strip(have) == strip(want);
}

void RemoveGenerated(const fs::path& gen) {
    std::error_code ec;
    if (!fs::is_directory(gen, ec)) return;
    for (auto& e : fs::directory_iterator(gen, ec)) {
        std::string ext = e.path().extension().string(), name = e.path().filename().string();
        if (e.is_regular_file(ec) &&
            (ext == ".cpp" || ext == ".h" || ext == ".o" || ext == ".tmp" || ext == ".def" || ext == ".txt" ||
             name == "default.xbe"))
            fs::remove(e.path(), ec);
    }
    fs::remove(gen, ec);  // only when empty
}

struct Job {
    fs::path src, obj;
};

// a quick compile and link of an empty program with the build's own flags, so a missing linker or C/C++
// development file is reported before the long compile, not after it
void TrialBuild(const Recipe& r, const fs::path& cxx, const fs::path& code, const std::string& compiler) {
    fs::path src = code / "trial.cpp", obj = code / "trial.o", out = code / "trial.bin", log = code / "trial.log";
    std::error_code ec;
    auto cleanup = [&] {
        for (auto& p : {src, obj, out}) fs::remove(p, ec);
    };
    {
        std::ofstream o(src);
        o << "int main() { return 0; }\n";
        if (!o) Fail("cannot write " + src.string());
    }
    int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) Fail("cannot write " + log.string());
    g_log = log;  // a failure here names this log, not an older build.log
    std::string system = SystemLines(compiler, cxx);
    if (write(fd, system.data(), system.size()) < 0) {}
    std::vector<std::string> compile = {cxx.string()};
    for (auto& f : r.cflags) compile.push_back(Expand(f, r, code));
    compile.insert(compile.end(), {"-c", src.string(), "-o", obj.string()});
    std::vector<std::string> link = {cxx.string()};
    for (auto& f : r.lflags) link.push_back(Expand(f, r, code));
    link.push_back(obj.string());
    for (auto& l : r.syslibs) link.push_back(l);
    link.insert(link.end(), {"-o", out.string()});
    bool ok = true;
    for (auto* av : {&compile, &link}) {
        pid_t pid = ok ? Start(*av, fd, {}, false) : -1;
        ok = ok && pid > 0 && Wait(pid) == 0;
    }
    close(fd);
    cleanup();
    if (!ok) Fail("the compiler cannot build a test program. " + InstallHint() + "\n" + LogTail(log, 800));
    fs::remove(log, ec);
    g_log = code / "build.log";
}

void Build(const Recipe& r, const fs::path& bindir, const fs::path& cxx, const std::vector<uint8_t>& xbe,
           const std::string& xbe_sha1, bool retail, const fs::path& code, const std::string& stamp_text,
           const fs::path& exe, const std::string& compiler) {
    std::error_code ec;
    fs::path gen = code / "gen";
    fs::path recomp = bindir / kRecompName;
    if (access(recomp.c_str(), X_OK) != 0) Fail("the recompiler is missing (" + recomp.string() + "): reinstall the app");
    if (!r.one.count("xdk_id") || !fs::is_directory(r.dir / "xdk", ec)) Fail("the recipe's xdk folder is missing");

    int log_fd = open(g_log.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (log_fd < 0) Fail("cannot write " + g_log.string());

    std::string system = SystemLines(compiler, cxx);
    if (write(log_fd, system.data(), system.size()) < 0) {}
    if (compiler.find("clang version 19.") == std::string::npos)
        std::fprintf(stderr, "note: only clang 19 has been tested; this is: %s\n", compiler.c_str());

    // 1. the translation
    Progress(0.02, "Translating the game code");
    RemoveGenerated(gen);
    fs::create_directories(gen, ec);
    fs::path xbe_file = gen / "default.xbe";
    {
        std::ofstream o(xbe_file, std::ios::binary);
        o.write(reinterpret_cast<const char*>(xbe.data()), std::streamsize(xbe.size()));
        if (!o) Fail("cannot write " + xbe_file.string());
    }
    std::string head = "== xbe_recomp " + xbe_sha1 + "\n";
    if (write(log_fd, head.data(), head.size()) < 0) {}
    pid_t pid = Start({recomp.string(), (r.dir / "config" / "game.toml").string(), xbe_file.string(), gen.string(), "--xdk",
                       (r.dir / "xdk").string()},
                      log_fd, code, true);
    if (pid < 0 || Wait(pid) != 0) Fail("the recompiler (xbe_recomp) failed:\n" + LogTail(g_log, 1500));
    fs::remove(xbe_file, ec);
    for (auto& [name, want] : r.gen_sha1) {
        std::string got = FileSha1(gen / name);
        if (got == want) continue;
        std::string msg = "the recompiler wrote a different " + name + " than this build was made against";
        if (retail) Fail(msg + " (the runtime and the recompiler are out of step)");
        std::fprintf(stderr, "warning: %s (a non-retail xbe; going on)\n", msg.c_str());
    }

    // 2. the generated parts, in parallel
    std::vector<Job> jobs;
    for (auto& e : fs::directory_iterator(gen, ec)) {
        std::string n = e.path().filename().string();
        if (e.path().extension() == ".cpp" && (n.rfind("x86_recomp.", 0) == 0 || n == "x86_func_mapping.cpp"))
            jobs.push_back({e.path(), fs::path(e.path()).replace_extension(".o")});
    }
    if (jobs.empty()) Fail("the recompiler wrote no code");
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) {  // biggest first: the long ones start early
        return fs::file_size(a.src) > fs::file_size(b.src);
    });
#ifndef __ANDROID__  // the app's libmain.so carries the hash it was built for
    {
        std::ofstream h(gen / "xbe_hash.cpp");
        h << "extern const char kImageSha1[] = \"" << xbe_sha1 << "\";\n";
        jobs.push_back({gen / "xbe_hash.cpp", gen / "xbe_hash.o"});
    }
#endif
    std::optional<uint64_t> ram = MemoryBudget();
    int n_jobs = std::max(1, Cores() - 1);
    if (const char* j = std::getenv("CS_BUILD_JOBS")) {  // the whole string digits, 1..64; still capped by memory below
        char* end = nullptr;
        errno = 0;
        long want = std::strtol(j, &end, 10);
        if (errno == 0 && end != j && *end == '\0' && std::isdigit(static_cast<unsigned char>(*j)) && want >= 1 && want <= 64)
            n_jobs = int(want);
        else std::fprintf(stderr, "warning: CS_BUILD_JOBS=%s ignored (digits only, 1 to 64)\n", j);
    }
    if (ram) n_jobs = int(std::min<uint64_t>(n_jobs, std::max<uint64_t>(1, *ram / kJobBytes)));
    Progress(0.08, "Compiling the game code (" + std::to_string(jobs.size()) + " parts, " + std::to_string(n_jobs) + " at a time)");

    std::vector<std::string> base = {cxx.string()};
#ifdef __ANDROID__
    base.push_back("c++");  // zig's C++ compiler
#endif
    for (auto& f : r.cflags) base.push_back(Expand(f, r, gen));
    std::map<pid_t, size_t> running;
    size_t next = 0, done = 0;
    std::string failed;
    while (done < jobs.size() && (failed.empty() || !running.empty())) {
        while (failed.empty() && next < jobs.size() && int(running.size()) < n_jobs) {
            std::vector<std::string> av = base;
            av.insert(av.end(), {"-c", jobs[next].src.string(), "-o", jobs[next].obj.string() + ".tmp"});
            std::string line = "== compile " + jobs[next].src.filename().string() + "\n";
            if (write(log_fd, line.data(), line.size()) < 0) {}
            pid_t p = Start(av, log_fd, {}, kLowPriority);
            if (p < 0) {
                failed = "cannot start " + cxx.string();
                break;
            }
            running[p] = next++;
        }
        if (running.empty()) break;
        int st = 0;
        pid_t p = waitpid(-1, &st, 0);
        if (p < 0) {
            if (errno == EINTR) continue;
            if (failed.empty()) failed = std::string("waiting for the compiler failed: ") + std::strerror(errno);
            break;
        }
        auto it = running.find(p);
        if (it == running.end()) continue;
        Job& j = jobs[it->second];
        running.erase(it);
        if (WIFEXITED(st) && WEXITSTATUS(st) == 0) {
            std::error_code rec;
            fs::rename(j.obj.string() + ".tmp", j.obj, rec);
            if (rec) {
                if (failed.empty()) failed = "cannot store " + j.obj.filename().string() + ": " + rec.message();
                continue;
            }
            done++;
            Progress(0.08 + 0.84 * double(done) / double(jobs.size()),
                     "Compiling the game code (" + std::to_string(done) + " of " + std::to_string(jobs.size()) + ")");
        } else if (failed.empty()) {
            failed = "the compiler failed on " + j.src.filename().string();
        }
    }
    if (failed.empty() && done != jobs.size()) failed = "the compile stopped early (" + std::to_string(done) + " of " + std::to_string(jobs.size()) + " parts)";
    if (!failed.empty()) {
        for (auto& [p, idx] : running) kill(p, SIGTERM);
        for (auto& [p, idx] : running) Wait(p);
        Fail(failed + ":\n" + LogTail(g_log, 1500));
    }

#ifdef __ANDROID__
    // 3. the link: the generated objects and the two small fixed sources, against the app's libmain.so
    Progress(0.93, "Linking the game");
    const std::string target = "--target=aarch64-linux-android";
    std::vector<std::string> link = {cxx.string(), "ld.lld", "-shared", "-soname", "libgame.so", "--eh-frame-hdr",
                                     "--hash-style=both", "-z", "now", "-z", "relro", "-z", "undefs", "--gc-sections",
                                     "--strip-debug"};
    for (const char* name : {"game_library.c", "outline_atomics.S"}) {
        fs::path obj = gen / (std::string(name) + ".o");
        std::vector<std::string> av = {cxx.string(), "cc", "-target", "aarch64-linux-android", "-c", "-O2", "-fPIC",
                                       "-fno-sanitize=undefined", "-nostdinc", (r.dir / name).string(), "-o",
                                       obj.string()};
        pid = Start(av, log_fd, {}, kLowPriority);
        if (pid < 0 || Wait(pid) != 0) Fail(std::string("the compiler failed on ") + name + ":\n" + LogTail(g_log, 1500));
        link.push_back(obj.string());
    }
    for (auto& j : jobs) link.push_back(j.obj.string());
    link.push_back((bindir / "libmain.so").string());
    fs::path tmp_exe = exe.string() + ".tmp";
    link.insert(link.end(), {"-o", tmp_exe.string()});
    std::string line = "== link " + exe.filename().string() + "\n";
    if (write(log_fd, line.data(), line.size()) < 0) {}
    pid = Start(link, log_fd, {}, kLowPriority);
    if (pid < 0 || Wait(pid) != 0) Fail("the link failed:\n" + LogTail(g_log, 1500));
#else
    // 3. the link: the runtime's objects, the generated ones, SDL
    Progress(0.93, "Linking the game");
    std::vector<std::string> link = {cxx.string()};
    for (auto& f : r.lflags) link.push_back(Expand(f, r, gen));
    for (auto& o : r.objs) link.push_back((r.dir / o).string());
    for (auto& j : jobs) link.push_back(j.obj.string());
    for (auto& l : r.libs) link.push_back((r.dir / l).string());
    for (auto& l : r.syslibs) link.push_back(l);
    fs::path tmp_exe = exe.string() + ".tmp";
    link.insert(link.end(), {"-o", tmp_exe.string()});
    std::string line = "== link " + exe.filename().string() + "\n";
    if (write(log_fd, line.data(), line.size()) < 0) {}
    pid = Start(link, log_fd, {}, true);
    if (pid < 0 || Wait(pid) != 0) Fail("the link failed:\n" + LogTail(g_log, 1500));
#endif
    close(log_fd);
    fs::rename(tmp_exe, exe, ec);
    if (ec) Fail("cannot move the game into place: " + ec.message());
#ifdef __ANDROID__
    // Android loads only read-only code from an app's own files
    if (chmod(exe.c_str(), 0500) != 0) Fail("The game file could not be made ready");
#else
    chmod(exe.c_str(), 0755);
#endif
    RemoveGenerated(gen);

    // the stamp, last
    fs::path stamp = code / "stamp";
    {
        std::ofstream o(stamp.string() + ".tmp", std::ios::binary);
        o << stamp_text;
        o.close();
        if (!o) {
            fs::remove(stamp.string() + ".tmp", ec);
            Fail("cannot write the stamp in " + code.string());
        }
    }
    fs::rename(stamp.string() + ".tmp", stamp, ec);
    if (ec) Fail("cannot write the stamp: " + ec.message());
    Progress(1.0, "The game is ready");
}


// ---- the shader compiler (DXC) -------------------------------------------------------------------------------------
// The Vulkan renderer compiles shaders with Microsoft's DXC (libdxcompiler.so, opened at run time). It is not shipped:
// the build step downloads Microsoft's own Linux release into a private staging folder (mkdtemp, mode 0700, so nobody
// else can swap the file), makes the archive read only, checks size and SHA-256 and lists it, and unpacks from that
// same file: only the two libraries, only as plain files. They go to <data>/dxc/lib and dxc.ok (their sizes) is
// written last. The game is started with XBE_DXC_DIR pointing there (a XBE_DXC_DIR the player set themselves wins and
// skips the fetch). A test build (CS_TEST_HOOKS) may take the archive from CS_DXC_URL (file://); a release never does.
constexpr const char* kDxcUrl =
    "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.8.2505.1/linux_dxc_2025_07_14.x86_64.tar.gz";
constexpr uint64_t kDxcSize = 12648060;
constexpr const char* kDxcSha256 = "f2213da1fc99dc8778c8823078e16ba97c7f80f86a1d4520ab1adf4b462bc48c";
const char* const kDxcLibs[] = {"lib/libdxcompiler.so", "lib/libdxil.so"};

fs::path DxcRoot() { return linuxpaths::DataDir() / "dxc"; }

std::string DxcHead() { return std::string("dxc 1.8.2505.1 ") + std::to_string(kDxcSize) + " " + kDxcSha256 + "\n"; }

// size of an installed library when it is a plain file (not a link) of at least one byte; 0 otherwise
uint64_t PlainFileSize(const fs::path& p) {
    struct stat st;
    if (lstat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_nlink != 1) return 0;  // not a link, not a hard link
    return uint64_t(st.st_size);
}

// dxc.ok: the pin, then "<library> <size>" per library as the verified extraction produced them
bool DxcCurrent() {
    std::string have;
    if (!ReadFile(DxcRoot() / "dxc.ok", have)) return false;
    std::string head = DxcHead();
    if (have.compare(0, head.size(), head) != 0) return false;
    std::stringstream ss(have.substr(head.size()));
    size_t seen = 0;
    for (const char* lib : kDxcLibs) {
        std::string name, size_text;
        if (!(ss >> name >> size_text) || name != lib) return false;
        uint64_t want = std::strtoull(size_text.c_str(), nullptr, 10);
        if (want == 0 || PlainFileSize(DxcRoot() / lib) != want) return false;
        seen++;
    }
    return seen == 2;
}

bool DxcFromEnvironment() {
    const char* e = std::getenv("XBE_DXC_DIR");
    return e && *e;
}

// a tool of the system (curl, tar, sha256sum): its full path, or the advice for the player
fs::path NeedTool(const std::string& name, const std::string& package) {
    fs::path p = OnPath(name);
    if (p.empty())
        Fail(name + " not found: install " + package + " (for example sudo apt install " + package +
             "), then try again. It is needed once, to fetch the shader compiler.");
    return p;
}

// true when the archive is safe to unpack. `names` is `tar -tzf`, `verbose` is `tar -tvzf` (same entries, same order):
// no absolute or `..` path anywhere, and both libraries present as plain files (a link, hard link or device type
// letter other than '-' is refused). `members` gets the entries to unpack, spelled as the archive lists them
// (Microsoft's start with "./")
bool DxcEntriesSafe(const std::string& names_text, const std::string& verbose, std::vector<std::string>& members,
                    std::string& why) {
    std::vector<std::string> names = Split(names_text, '\n'), types = Split(verbose, '\n');
    members.clear();
    if (names.size() != types.size()) {
        why = "the archive listing is inconsistent";
        return false;
    }
    std::vector<std::string> plain_names;  // each name once: a repeated name could be a second entry (a hard link) that tar extracts last
    for (auto& n : names) {
        std::string plain = n.rfind("./", 0) == 0 ? n.substr(2) : n;
        while (!plain.empty() && plain.back() == '/') plain.pop_back();
        if (std::find(plain_names.begin(), plain_names.end(), plain) != plain_names.end()) {
            why = "the archive lists " + n + " twice";
            return false;
        }
        plain_names.push_back(plain);
        if (n.empty() || n[0] == '/' || n[0] == '~' || n.find('\\') != std::string::npos) {
            why = "the archive has an unsafe path (" + n + ")";
            return false;
        }
        for (auto& part : Split(n, '/'))
            if (part == "..") {
                why = "the archive has an unsafe path (" + n + ")";
                return false;
            }
    }
    for (const char* lib : kDxcLibs) {
        bool found = false;
        for (size_t i = 0; i < names.size() && !found; i++) {
            std::string plain = names[i].rfind("./", 0) == 0 ? names[i].substr(2) : names[i];
            if (plain != lib) continue;
            if (types[i].empty() || types[i][0] != '-') {
                why = std::string(lib) + " is not a plain file in the archive (a link or special file)";
                return false;
            }
            members.push_back(names[i]);
            found = true;
        }
        if (!found) {
            why = std::string("the archive does not hold ") + lib;
            return false;
        }
    }
    return true;
}

// downloads, verifies and unpacks DXC; Fail()s with plain words
void FetchDxc() {
    std::error_code ec;
    fs::path root = DxcRoot();
    fs::create_directories(root, ec);
    if (ec) Fail("cannot make " + root.string() + ": " + ec.message());
    fs::remove(root / "dxc.ok", ec);  // no stamp until everything is in place

    fs::path curl = NeedTool("curl", "curl"), tar = NeedTool("tar", "tar"), sum = NeedTool("sha256sum", "coreutils");
    std::string url = kDxcUrl;
    bool test_source = false;
#ifdef CS_TEST_HOOKS
    if (const char* over = std::getenv("CS_DXC_URL"); over && *over) {
        url = over;
        test_source = true;
    }
#endif

    // staging folders of runs that were killed (this runs under the first-start lock, so none is in use)
    for (auto& e : fs::directory_iterator(root, ec))
        if (e.path().filename().string().rfind("stage-", 0) == 0) fs::remove_all(e.path(), ec);
    // a private staging folder (0700, ours alone) holds the archive from download to extraction
    std::string tmpl = (root / "stage-XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    if (!mkdtemp(buf.data())) Fail("cannot make a private folder in " + root.string() + ": " + std::strerror(errno));
    fs::path stage = buf.data();
    auto cleanup = [&] {
        std::error_code e2;
        fs::remove_all(stage, e2);
    };
    auto fail = [&](const std::string& why) {
        cleanup();
        Fail(why);
    };
    fs::path part = stage / "dxc.tar.gz", log = stage / "dxc.log", scratch = stage / "capture.tmp";

    Progress(0.0, "Downloading the shader compiler (DXC, 12 MB)");
    int log_fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (log_fd < 0) fail("cannot write " + log.string());
    std::vector<std::string> cv = {curl.string(), "--fail", "--location", "--silent", "--show-error", "--connect-timeout", "30",
                                   "--retry", "2", "--max-filesize", "20000000"};
    if (test_source) cv.insert(cv.end(), {"--proto", "=https,http,file"});
    else cv.insert(cv.end(), {"--proto", "=https", "--proto-redir", "=https"});
    cv.insert(cv.end(), {"-o", part.string(), "--url", url});
    pid_t pid = Start(cv, log_fd, {}, false);
    close(log_fd);
    if (pid < 0) fail("cannot start curl");
    int status = -1;
    double shown = 0;
    for (;;) {
        int st = 0;
        pid_t got = waitpid(pid, &st, WNOHANG);
        if (got == pid) {
            status = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
            break;
        }
        if (got < 0 && errno != EINTR) break;
        std::error_code sec;
        uint64_t have = fs::exists(part, sec) ? uint64_t(fs::file_size(part, sec)) : 0;
        double f = std::min(0.95, double(have) / double(kDxcSize));
        if (f - shown >= 0.05) {
            shown = f;
            Progress(f * 0.8, "Downloading the shader compiler (DXC, 12 MB)");
        }
        usleep(200 * 1000);
    }
    if (status != 0) {
        std::string tail = LogTail(log, 400);
        fail("could not download the shader compiler (DXC) from " + url + ": " + tail +
             "Check your internet connection, then try again.");
    }

    // verify before anything is unpacked. From here the file is read only inside a folder nobody else can write to,
    // and the hash, the listing and the extraction all read this one file
    Progress(0.82, "Checking the shader compiler download");
    chmod(part.c_str(), 0400);
    uint64_t size = fs::exists(part, ec) ? uint64_t(fs::file_size(part, ec)) : 0;
    if (size != kDxcSize)
        fail("the downloaded shader compiler has the wrong size (" + std::to_string(size) + " bytes, expected " +
             std::to_string(kDxcSize) + "); it was refused and nothing was unpacked. Try again later.");
    std::string out = Capture({sum.string()}, scratch, part);  // the file on stdin: the output is "<hash>  -"
    if (out.size() < 64 || Lower(out.substr(0, 64)) != kDxcSha256)
        fail("the downloaded shader compiler does not match its published checksum; it was refused and nothing was "
             "unpacked. Try again later.");
    std::string names = Capture({tar.string(), "-tzf", part.string()}, scratch);
    std::string verbose = Capture({tar.string(), "-tvzf", part.string()}, scratch), why;
    std::vector<std::string> members;
    if (names.empty() || verbose.empty() || !DxcEntriesSafe(names, verbose, members, why))
        fail((names.empty() || verbose.empty() ? std::string("the shader compiler archive cannot be read") : why) +
             "; it was refused and nothing was unpacked.");

    // unpack only the two libraries, into a folder of the staging area, then move them into place
    Progress(0.9, "Unpacking the shader compiler");
    fs::path unpack = stage / "unpack";
    fs::create_directories(unpack, ec);
    std::vector<std::string> xv = {tar.string(), "-xzf", part.string(), "--no-same-owner", "-C", unpack.string()};
    for (auto& m : members) xv.push_back(m);
    int xlog = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    pid = Start(xv, xlog, {}, false);
    if (xlog >= 0) close(xlog);
    bool ok = pid > 0 && Wait(pid) == 0;
    uint64_t sizes[2] = {0, 0};
    for (int i = 0; i < 2; i++) {
        sizes[i] = PlainFileSize(unpack / kDxcLibs[i]);  // a link or a missing file gives 0: refused
        if (sizes[i] == 0) ok = false;
    }
    if (!ok) fail("could not unpack the shader compiler: " + LogTail(log, 400) + "Try again.");
    fs::create_directories(root / "lib", ec);
    for (const char* lib : kDxcLibs) {
        fs::path dest = root / lib;
        fs::remove(dest, ec);  // a link or old file there is replaced, never followed
        fs::rename(unpack / lib, dest, ec);
        if (ec) fail(std::string("cannot place ") + lib + " in " + root.string());
    }
    cleanup();
    {
        std::ofstream o(root / "dxc.ok.tmp", std::ios::binary);
        o << DxcHead();
        for (int i = 0; i < 2; i++) o << kDxcLibs[i] << " " << sizes[i] << "\n";
        o.close();
        if (!o) Fail("cannot write the shader compiler stamp in " + root.string());
    }
    fs::rename(root / "dxc.ok.tmp", root / "dxc.ok", ec);
    if (ec) Fail("cannot write the shader compiler stamp: " + ec.message());
    if (!DxcCurrent()) Fail("the installed shader compiler did not pass its own check");
    Progress(1.0, "The shader compiler is ready");
}

}  // namespace

int main(int argc, char** argv) {
    std::string game;
    bool rebuild = false, build_only = false, prepare = false;
    std::vector<std::string> pass;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--game" && i + 1 < argc) game = argv[++i];
        else if (a.rfind("--game=", 0) == 0) game = a.substr(7);
        else if (a == "--prepare") prepare = true;
        else if (a == "--no-launcher" || a == "--no-update-check") {}  // the Windows program's flags; nothing to do here
        else if (a == "--rebuild") rebuild = true;
        else if (a == "--build-only") build_only = true;
        else if (a == "--help" || a == "-h") {
            std::printf("usage: %s --game <disc image (.iso) | default.xbe | folder> [--prepare] [--rebuild] [--build-only] [game options]\n"
                        "  Builds the game's code from your own files on the first start (needs clang 16 or newer),\n"
                        "  then starts the game with the remaining options. --rebuild forces the build again,\n"
                        "  --build-only stops after it. --prepare is the setup step RecompLauncher runs: it builds, fetches the\n"
                        "  shader compiler, prints progress lines and does not start the game.\n",
                        argv[0]);
            return 0;
        } else pass.push_back(a);
    }
    if (prepare) build_only = true;
    if (game.empty() && prepare) WrongInput(true, "no game file was chosen");
    if (game.empty()) {
        std::fprintf(stderr, "Pass the game with --game <its disc image (.iso), default.xbe, or the folder holding it>.\n");
        return 1;
    }

    fs::path bindir = app::ExeDir();
    Recipe r;
    std::string why;
#ifdef __ANDROID__
    const char* recipe_dir = std::getenv("CS_RECIPE_DIR");
    if (!recipe_dir || !*recipe_dir) Fail("CS_RECIPE_DIR is not set");
    if (!LoadRecipe(recipe_dir, r, why)) Fail(why);
    build_only = true;
#else
    if (!LoadRecipe(bindir / "recipe", r, why)) Fail(why);
#endif

    // 1. the game: which xbe, and is it one this build supports
    std::vector<uint8_t> xbe;
    std::string where;
    if (!LoadXbe(game, xbe, where, why)) WrongInput(prepare, why);
    std::string sha = Sha1(xbe.data(), xbe.size());
    std::vector<std::string> known = Split(CS_KNOWN_XBE_SHA1, ',');
    if (std::find(known.begin(), known.end(), sha) == known.end()) {
        std::string list;
        for (auto& k : known) list += (list.empty() ? "" : ", ") + k;
        WrongInput(prepare, "the default.xbe in " + where + " (SHA-1 " + sha + ") is not a release this version supports (" +
                                list + "). Use the retail disc image of the original Xbox game.");
    }
    bool retail = !known.empty() && sha == known[0];

    // 2. the stamp
    if (std::string n = linuxpaths::FallbackNote(); !n.empty()) std::fprintf(stderr, "note: %s\n", n.c_str());
#ifndef __ANDROID__
    linuxpaths::Export();  // the game and every child use the folders chosen here
#endif
#ifdef __ANDROID__
    const char* code_dir = std::getenv("CS_CODE_DIR");
    if (!code_dir || !*code_dir) Fail("CS_CODE_DIR is not set");
    fs::path code = code_dir;
#else
    fs::path code = linuxpaths::DataDir() / "gamecode";
#endif
    std::error_code ec;
    fs::create_directories(code, ec);
    if (ec) Fail("cannot make " + code.string() + ": " + ec.message());
    g_log = code / "build.log";
    fs::path exe = code / r.one.at("game_exe");
    fs::path stamp = code / "stamp";

    int lock = open((code / "lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (lock >= 0 && flock(lock, LOCK_EX | LOCK_NB) != 0) {
        Progress(0.0, "Another first start is building the game; waiting for it");
        flock(lock, LOCK_EX);
    }

#ifdef __ANDROID__
    const fs::path cxx = bindir / kZigName;
    if (access(cxx.c_str(), X_OK) != 0) Fail("the compiler is missing (" + cxx.string() + "): reinstall the app");
    // one Zig is shipped with each app version: the recipe's host_id (libmain.so) covers it
    const std::string compiler_line = "zig (bundled)";
    const std::string want = StampText(r, sha, bindir, compiler_line);
    std::string have;
    ReadFile(stamp, have);
    bool current = !rebuild && access(exe.c_str(), R_OK) == 0 && have == want;
    if (current) Progress(1.0, "Already built");
    else {
        struct statvfs vfs;
        if (statvfs(code.c_str(), &vfs) == 0 && uint64_t(vfs.f_bavail) * vfs.f_frsize < kNeedBytes)
            Fail("Not enough free space: free about 1 GB on the phone, then try again");
        fs::remove(stamp, ec);  // the last library stays until the new one is renamed over it
        fs::remove(exe.string() + ".tmp", ec);
        Progress(0.0, "Preparing the game from your disc (first start, a few minutes)");
        Build(r, bindir, cxx, xbe, sha, retail, code, want, exe, compiler_line);
    }
#else
    std::string compiler_line;
    fs::path cxx = FindCompiler(compiler_line, code / "cxx-version.tmp", false);
    std::string want = StampText(r, sha, bindir, cxx.empty() ? "" : compiler_line);
    std::string have;
    ReadFile(stamp, have);
    bool current = !rebuild && access(exe.c_str(), X_OK) == 0 && StampMatches(have, want, !cxx.empty());
    bool need_dxc = !DxcFromEnvironment() && !DxcCurrent();
    if (!current) {
        if (cxx.empty()) cxx = FindCompiler(compiler_line, code / "cxx-version.tmp", true);  // fails with the advice
        want = StampText(r, sha, bindir, compiler_line);
        struct statvfs vfs;
        if (statvfs(code.c_str(), &vfs) == 0 && uint64_t(vfs.f_bavail) * vfs.f_frsize < kNeedBytes)
            Fail("not enough free space in " + code.string() + " (about 700 MB are needed while the game's code is built)");
        TrialBuild(r, cxx, code, compiler_line);
    }
    if (current && !need_dxc) Progress(1.0, "Already built");
    if (need_dxc) {  // first: it is small, and a missing curl should show before the long compile
        g_lo = 0;
        g_hi = current ? 1.0 : 0.08;
        FetchDxc();
    }
    if (!current) {
        g_lo = need_dxc ? 0.08 : 0.0;
        g_hi = 1.0;
        fs::remove(stamp, ec);  // from here on no stamp until the build is whole
        Progress(0.0, "Building the game's code from your game files (first start, a few minutes)");
        Build(r, bindir, cxx, xbe, sha, retail, code, want, exe, compiler_line);
    }
#endif
    if (lock >= 0) close(lock);
    if (build_only) return 0;

    // 3. the game
    setenv("CS_APP_DIR", bindir.c_str(), 1);
    if (!DxcFromEnvironment()) setenv("XBE_DXC_DIR", (DxcRoot() / "lib").c_str(), 1);  // a folder the player named is kept; empty is not one
    std::vector<std::string> args = {exe.string(), game};
    args.insert(args.end(), pass.begin(), pass.end());
    std::vector<char*> av;
    for (auto& a : args) av.push_back(const_cast<char*>(a.c_str()));
    av.push_back(nullptr);
    std::fflush(stdout);
    execv(exe.c_str(), av.data());
    Fail(std::string("cannot start ") + exe.string() + ": " + std::strerror(errno));
}
