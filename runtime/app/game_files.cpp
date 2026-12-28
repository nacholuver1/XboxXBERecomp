// The game in its folder, assets unless the config's [xbe] path names another: its files, or a disc image (.iso) with
// this executable's xbe on it. The xbe must be the one this executable was recompiled from; another release's would run
// its own data under this code.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cwchar>
#include <cwctype>
#include <fstream>
#include <string_view>

#include "app/app.h"
#include "core/log.h"
#include "image_symbols.h"
#include "kernel/crypto.h"
#include "kernel/disc.h"

extern const char kImageSha1[];  // the xbe recompiled into this executable, written by CMake

namespace app {

namespace {

namespace fs = std::filesystem;

// the game folder beside the exe or in any folder above it (the build output)
fs::path FindAssets() {
    auto dir = ExeDir();
    std::error_code ec;
    for (int i = 0; i < 6; i++) {
        if (fs::is_directory(dir / IMAGE_ASSETS, ec)) return dir / IMAGE_ASSETS;
        if (!dir.has_parent_path() || dir.parent_path() == dir) break;
        dir = dir.parent_path();
    }
    return {};
}

// the xbe this executable was recompiled from, or another release of it with its own config
bool Runs(const std::string& sha) {
    if (sha == kImageSha1) return true;
    for (auto& [xbe, release] : kGame.releases)
        if (std::string_view(xbe) == IMAGE_XBE && sha == release) return true;
    return false;
}

#ifndef _WIN32
// ASCII lower case of a native (byte) string; nothing here can throw on non-ASCII names
std::string LowerAscii(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = char(c + 32);
    return s;
}

// Linux file systems are case sensitive, a dump may hold DEFAULT.XBE: find the file whatever its case
fs::path FindIgnoringCase(const fs::path& path) {
    std::error_code ec;
    if (fs::exists(path, ec)) return path;
    fs::path dir = path.parent_path();
    std::string want = LowerAscii(path.filename().native());
    for (auto& e : fs::directory_iterator(dir.empty() ? fs::path(".") : dir, ec))
        if (LowerAscii(e.path().filename().native()) == want) return e.path();
    return path;
}
#endif

bool ReadHostFile(const fs::path& path, std::vector<uint8_t>& out) {
#ifdef _WIN32
    std::ifstream f(path, std::ios::binary);
#else
    std::ifstream f(FindIgnoringCase(path), std::ios::binary);
#endif
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}

}  // namespace

std::string Sha1(const std::vector<uint8_t>& data) {
    alignas(8) uint8_t ctx[128];
    uint8_t digest[20];
    crypto::ShaInit(ctx);
    crypto::ShaUpdate(ctx, data.data(), data.size());
    crypto::ShaFinal(ctx, digest);
    std::string hex;
    for (uint8_t b : digest) {
        hex += "0123456789abcdef"[b >> 4];
        hex += "0123456789abcdef"[b & 15];
    }
    return hex;
}

namespace {

bool IsIso(const fs::path& p) {
#ifdef _WIN32
    std::wstring ext = p.extension().wstring();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](wchar_t c) { return wchar_t(std::towlower(c)); });
    return ext == L".iso";
#else
#ifdef __ANDROID__
    if (p.native().rfind("/proc/self/fd/", 0) == 0) return true;  // the disc image the player picked, held open
#endif
    return LowerAscii(p.extension().native()) == ".iso";  // native bytes: a non-ASCII extension cannot throw
#endif
}

// the folder the game's files are read from and the disc images to try, in order: game_path when set (an image
// itself, or a folder and the images in it), else the assets folder
void GameSources(fs::path& dir, std::vector<fs::path>& isos) {
    std::error_code ec;
    dir.clear();
    isos.clear();
    fs::path chosen = Get().game_path.empty() ? fs::path() : fs::u8path(Get().game_path);
    if (!chosen.empty() && fs::is_regular_file(chosen, ec)) {
        dir = chosen.parent_path();
        if (IsIso(chosen)) isos.push_back(chosen);
        return;
    }
    dir = !chosen.empty() && fs::is_directory(chosen, ec) ? chosen : FindAssets();
    if (dir.empty()) return;
    for (auto& e : fs::directory_iterator(dir, ec))
        if (IsIso(e.path()) && e.is_regular_file(ec)) isos.push_back(e.path());
    std::sort(isos.begin(), isos.end());
}

}  // namespace

fs::path DefaultGamePath() { return FindAssets(); }

GameProbe ProbeGame(const fs::path& path) {
    std::error_code ec;
    std::vector<uint8_t> xbe;
    bool found = false;
    if (fs::is_directory(path, ec)) {
        found = ReadHostFile(path / IMAGE_XBE, xbe);
        if (!found)
            for (auto& e : fs::directory_iterator(path, ec))
                if (IsIso(e.path()) && ProbeGame(e.path()) == GameProbe::Match) return GameProbe::Match;
    } else if (IsIso(path)) {
        kernel::Disc disc;
        std::string error;
        found = disc.Open(path, error) && disc.Load(IMAGE_XBE, xbe);
#ifdef _WIN32
    } else if (path.filename() == IMAGE_XBE) {
#else
    } else if (LowerAscii(path.filename().native()) == LowerAscii(IMAGE_XBE)) {
#endif
        found = ReadHostFile(path, xbe);
    }
    if (!found) return GameProbe::Missing;
    return Runs(Sha1(xbe)) ? GameProbe::Match : GameProbe::OtherRelease;
}

bool FindGame(GameFiles& game) {
    fs::path assets;
    std::vector<fs::path> isos;
    GameSources(assets, isos);

    // the first copy with this xbe wins, the extracted files before any image; another release is kept to offer
    GameFiles other;
    std::unique_ptr<kernel::Disc> other_disc;
    fs::path other_name;
    auto consider = [&](const fs::path& name, std::vector<uint8_t> xbe, std::unique_ptr<kernel::Disc> disc) {
        std::string sha = Sha1(xbe);
        bool match = Runs(sha);
        LOGR("Game: %s in %s, sha1 %s%s", IMAGE_XBE, name.string().c_str(), sha.c_str(), match ? "" : ", another release");
        if (match) {
            game = {assets, std::move(xbe)};
            kernel::MountDisc(std::move(disc));
            return true;
        }
        if (other_name.empty()) {
            other = {assets, std::move(xbe)};
            other_disc = std::move(disc);
            other_name = name;
        }
        return false;
    };

    std::vector<uint8_t> xbe;
    if (!assets.empty() && ReadHostFile(assets / IMAGE_XBE, xbe) && consider(assets, std::move(xbe), nullptr)) return true;
    for (const fs::path& iso : isos) {
        auto disc = std::make_unique<kernel::Disc>();
        std::string error;
        if (!disc->Open(iso, error)) {
            LOGW("game: %s: %s", iso.string().c_str(), error.c_str());
            continue;
        }
        if (!disc->Load(IMAGE_XBE, xbe)) {
            LOGW("game: %s has no %s", iso.string().c_str(), IMAGE_XBE);
            continue;
        }
        if (consider(iso, std::move(xbe), std::move(disc))) return true;
    }

    if (other_name.empty()) {
        MessageBoxW(nullptr, kGame.missing, kGame.short_title, MB_ICONERROR);
        return false;
    }
    // asked once per release: a yes is kept in the settings, and a relaunch (front end <-> level) was already asked
    std::string sha = Sha1(other.xbe);
    bool relaunched = std::wcsstr(GetCommandLineW(), L"--relaunched") != nullptr;
    if (!relaunched && sha != Get().accepted_release) {
        std::wstring text = other_name.filename().wstring() +
                            L" is a different release of the game than this build was made from, and may crash.\n\n"
                            L"Start it anyway? Yes is remembered for this release.";
        if (MessageBoxW(nullptr, text.c_str(), kGame.short_title, MB_ICONWARNING | MB_YESNO | MB_DEFBUTTON2) != IDYES)
            return false;
        Get().accepted_release = sha;
        Save();
    }
    LOGR("Game: starting another release (%s)", relaunched ? "relaunch" : "accepted");
    game = std::move(other);
    kernel::MountDisc(std::move(other_disc));
    return true;
}

}  // namespace app
