// Linux milestone M0: the entry point. <exe> <game path> [--seconds N]: finds the game (a disc image or a folder),
// boots the guest and keeps the process alive; the guest's threads do the rest.
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>

#include "app/app.h"
#include "core/input.h"
#include "core/log.h"
#include "image_symbols.h"
#include "kernel/kernel.h"

int main(int argc, char** argv) {
    int seconds = 0;
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--seconds") && i + 1 < argc) seconds = std::atoi(argv[++i]);
        else if (argv[i][0] != '-') app::Get().game_path = argv[i];
    }
    std::signal(SIGPIPE, SIG_IGN);
    std::string log = app::kGame.log;
    if (app::Instance() > 1) log += "-" + std::to_string(app::Instance());
    logx::Init((app::ExeDir() / "logs").string(), log, false);
    app::Load();
    if (app::kGame.init) app::kGame.init();
    app::LogSystem();

    app::GameFiles game;
    if (!app::FindGame(game)) return 1;
    if (!app::PrepareGameCode(game)) return 1;
    input::Init();
    if (app::kGame.window) app::kGame.window(nullptr);
    std::string hdd = app::Instance() > 1 ? "hdd" + std::to_string(app::Instance()) : "hdd";
    if (!kernel::Boot(std::move(game.xbe), IMAGE_XBE, game.dir.string(), (app::ExeDir() / hdd).string())) {
        LOGE("The game failed to start");
        logx::Flush();
        return 1;
    }
    // the guest threads run it; this one only waits out the time (no window to pump)
    if (seconds > 0) {
        std::this_thread::sleep_for(std::chrono::seconds(seconds));
        LOGR("headless run of %d s over", seconds);
        logx::Flush();
        kernel::Shutdown(0);
    }
    for (;;) pause();
}
