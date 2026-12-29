#include "install.hpp"
#include "steam.hpp"

#include <QCryptographicHash>
#include <QDir>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QProcess>
#include <QProcessEnvironment>
#include <QScopeGuard>
#include <QTemporaryDir>
#include <QTimer>

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace installer {
namespace {

enum class Outcome { Done, Failed, Stopped };

// Runs one of the player's own programs without anything of the AppImage or of Steam in its environment.
Outcome execute(const QString& program, const QStringList& arguments, const Progress& progress, QByteArray* errors = nullptr) {
    QProcess process;
    auto environment = QProcessEnvironment::systemEnvironment();
    for (const auto* name : {"LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH"})
        environment.remove(name);
    environment.insert("PYTHONDONTWRITEBYTECODE", "1");
    process.setProcessEnvironment(environment);
    process.setStandardInputFile(QProcess::nullDevice());
    // A group of its own: stopping it also stops everything it started. It must not outlive the installer either.
    process.setChildProcessModifier([] {
        setpgid(0, 0);
        prctl(PR_SET_PDEATHSIG, SIGKILL);
    });
    prctl(PR_SET_CHILD_SUBREAPER, 1);
    process.start(program, arguments);
    const auto group = pid_t(process.processId());
    if (group <= 0 || !process.waitForStarted(-1))
        return Outcome::Failed;

    QEventLoop loop;
    QObject::connect(&process, &QProcess::finished, &loop, &QEventLoop::quit);
    QTimer timer;
    int percent = 0;
    QObject::connect(&timer, &QTimer::timeout, &loop, [&] {
        while (process.canReadLine()) {
            const auto line = process.readLine().trimmed();
            if (line.startsWith("progress "))
                percent = qBound(0, line.mid(9).toInt(), 100);
        }
        if (!progress(percent))
            loop.quit();
    });
    if (progress)
        timer.start(100);
    if (process.state() != QProcess::NotRunning)
        loop.exec();
    // The loop also ends when the window is closed.
    const bool stopped = process.state() != QProcess::NotRunning;
    if (stopped) {
        kill(-group, SIGKILL);
        process.waitForFinished(-1);
    }
    // Its helpers are ours now. None may still write into the folder that is removed next.
    if (waitpid(-group, nullptr, WNOHANG) >= 0)
        kill(-group, SIGKILL);
    while (waitpid(-group, nullptr, 0) > 0) {}
    if (errors)
        *errors = process.readAllStandardError();
    return stopped ? Outcome::Stopped
         : process.exitStatus() == QProcess::NormalExit && process.exitCode() == 0 ? Outcome::Done : Outcome::Failed;
}

}

bool isSourceTree(const QString& root) {
    return QFileInfo::exists(root + "/gravel-native/.git") || QFileInfo::exists(root + "/gravel-native/Makefile");
}

void removeLeftovers(const QString& folder, const QStringList& patterns) {
    const QDir dir(folder);
    for (const auto& name : dir.entryList(patterns, QDir::Dirs | QDir::Hidden | QDir::NoSymLinks))
        QDir(dir.filePath(name)).removeRecursively();
}

QString install(const QString& root, const QString& payload, const QString& appImage, const Progress& progress) {
    if (!isNativeGame(root))
        return "Select the game folder containing the native Linux version of Gravel.";
    if (isSourceTree(root))
        return "This game folder contains a source checkout. Use the source build instead of replacing your changes.";
    const QFileInfo source(payload);
    if (!source.isAbsolute() || source.isSymLink() || !source.isDir())
        return "The installer payload folder is missing or unsafe.";

    // Pin all destination directories so a symlink cannot redirect the update.
    constexpr int flags = O_DIRECTORY | O_RDONLY | O_NOFOLLOW | O_CLOEXEC;
    const int game = open(QFile::encodeName(root), flags);
    if (game < 0)
        return "Cannot open the game folder. It must not be a symbolic link.";
    const auto closeGame = qScopeGuard([&] { close(game); });
    if (flock(game, LOCK_EX | LOCK_NB) != 0)
        return "Another installation is using this game folder. Try again after it finishes.";
    int mod = openat(game, "gravel-native", flags);
    if (mod < 0 && errno != ENOENT)
        return "Cannot open gravel-native. It must be a folder, not a symbolic link.";
    const auto closeMod = qScopeGuard([&] { if (mod >= 0) close(mod); });
    int build = mod < 0 ? -1 : openat(mod, "build", flags);
    if (mod >= 0 && build < 0 && errno != ENOENT)
        return "Cannot open gravel-native/build. It must be a folder, not a symbolic link.";
    const auto closeBuild = qScopeGuard([&] { if (build >= 0) close(build); });

    struct Entry {
        const char* name;
        const int* dir;
        QString source; // empty for the converted game files
        bool exists = false;
        QByteArray staged = {};
        mode_t type() const { return source.isEmpty() ? S_IFDIR : S_IFREG; }
    };
    std::vector<Entry> entries;
    entries.push_back({"game", &mod, {}});
    entries.push_back({"gravel-vulkan.so", &build, payload + "/gravel-vulkan.so"});
    entries.push_back({"gravel-enhance.so", &build, payload + "/gravel-enhance.so"});
    entries.push_back({"run", &mod, payload + "/run"});
    entries.push_back({imageName, &mod, appImage});
    for (auto& entry : entries) {
        const QFileInfo input(entry.source);
        if (entry.type() == S_IFREG &&
            (!input.isAbsolute() || input.isSymLink() || !input.isFile() || !input.isReadable() || input.size() == 0))
            return QString("Missing, empty or unsafe installer file: %1").arg(entry.name);
        if (*entry.dir < 0)
            continue;
        struct stat info;
        entry.exists = fstatat(*entry.dir, entry.name, &info, AT_SYMLINK_NOFOLLOW) == 0;
        if (entry.exists ? (info.st_mode & S_IFMT) != entry.type() : errno != ENOENT)
            return QString("Cannot safely replace %1. Check for symbolic links or unexpected files.").arg(entry.name);
    }

    QFile list(payload + "/SHA256SUMS");
    if (!list.open(QIODevice::ReadOnly))
        return "Missing, empty or unsafe installer file: SHA256SUMS";
    const auto sums = list.readAll().split('\n');
    // The AppImage runtime does not notice a full disk while it unpacks and leaves files cut short.
    const auto intact = [&](const QString& path, const QByteArray& name) {
        QFile file(path);
        QCryptographicHash hash(QCryptographicHash::Sha256);
        return file.open(QIODevice::ReadOnly) && hash.addData(&file) && sums.contains(hash.result().toHex() + "  " + name);
    };
    const auto damaged = [](const QString& name) {
        return name + " is damaged. Free some space in the temporary folder and try again.";
    };

    const QString pinned = QString("/proc/self/fd/%1").arg(game);
    removeLeftovers(pinned, {".gravel-install-*"});
    QTemporaryDir stage(pinned + "/.gravel-install-XXXXXX");
    if (!stage.isValid())
        return "Cannot stage files in the game folder: " + stage.errorString();
    for (auto& entry : entries) {
        const QString path = stage.filePath(entry.name);
        entry.staged = QFile::encodeName(path);
        if (entry.type() == S_IFDIR)
            continue;
        QFile input(entry.source);
        if (!input.copy(path))
            return QString("Cannot stage %1: %2").arg(entry.name, input.errorString());
        if (chmod(entry.staged, 0755) != 0)
            return QString("Cannot set permissions on %1: %2").arg(entry.name, strerror(errno));
        if (entry.source != appImage && !intact(path, entry.name))
            return damaged(entry.name);
    }

    const QString prepare = payload + "/cook/prepare.py";
    if (!intact(prepare, "cook/prepare.py"))
        return damaged("cook/prepare.py");
    for (const auto& line : sums) {
        const auto name = line.mid(66); // 64 digits and two spaces
        if (name.startsWith("cook/") && !intact(payload + '/' + QFile::decodeName(name), name))
            return damaged(QFile::decodeName(name));
    }
    if (execute("python3", {"-c", "import sys; sys.exit(sys.version_info < (3, 10))"}, {}) != Outcome::Done)
        return "Python 3.10 or newer is needed. Install the python3 package of your distribution and try again.";
    if (entries.front().exists &&
        execute("python3", {prepare, "--game", root, "--current", root + "/gravel-native/game"}, {}) == Outcome::Done) {
        entries.erase(entries.begin());
    } else {
        // It checks the game's version and the free space itself. Its links fit here too: one folder below the game, like
        // the final place.
        const auto out = QFileInfo(stage.path()).canonicalFilePath() + "/game";
        QByteArray errors;
        const auto outcome = execute("python3", {prepare, "--game", root, out}, progress, &errors);
        if (outcome == Outcome::Stopped)
            return "Stopped. Nothing was changed.";
        if (outcome == Outcome::Failed) {
            const auto reason = QString::fromUtf8(errors.trimmed().split('\n').last()).trimmed();
            return reason.isEmpty() ? "The game files could not be converted." : reason;
        }
    }

    bool newMod = false, newBuild = false;
    const auto create = [&](int parent, const char* name, int& dir, bool& created) {
        if (dir >= 0)
            return true;
        created = mkdirat(parent, name, 0755) == 0;
        if (created)
            dir = openat(parent, name, flags);
        return dir >= 0;
    };
    const auto removeNew = [&] {
        if (newBuild)
            unlinkat(mod, "build", AT_REMOVEDIR);
        if (newMod)
            unlinkat(game, "gravel-native", AT_REMOVEDIR);
    };
    if (!create(game, "gravel-native", mod, newMod) || !create(mod, "build", build, newBuild)) {
        const auto error = QString("Cannot create gravel-native/build: %1").arg(strerror(errno));
        removeNew();
        return error;
    }

    // Exchange keeps the previous version in staging until every entry commits.
    for (auto entry = entries.begin(); entry != entries.end(); ++entry) {
        const bool installed = renameat2(AT_FDCWD, entry->staged, *entry->dir, entry->name,
                                         entry->exists ? RENAME_EXCHANGE : RENAME_NOREPLACE) == 0;
        // Never let staging cleanup delete something swapped in after preflight.
        struct stat backup;
        if (installed && (!entry->exists || (lstat(entry->staged, &backup) == 0 && (backup.st_mode & S_IFMT) == entry->type())))
            continue;
        QString error = installed ? QString("Destination changed during installation: %1").arg(entry->name)
                                  : QString("Cannot install %1: %2").arg(entry->name, strerror(errno));
        for (auto old = installed ? entry + 1 : entry; old != entries.begin();) {
            --old;
            if ((old->exists ? renameat2(AT_FDCWD, old->staged, *old->dir, old->name, RENAME_EXCHANGE)
                             : renameat2(*old->dir, old->name, AT_FDCWD, old->staged, RENAME_NOREPLACE)) != 0)
                stage.setAutoRemove(false);
        }
        removeNew();
        if (!stage.autoRemove()) {
            // Another name, or the next installation would remove it.
            const auto name = QFileInfo(stage.path()).fileName();
            auto kept = name;
            kept.replace("install", "recovery");
            if (renameat(game, QFile::encodeName(name), game, QFile::encodeName(kept)) != 0)
                kept = name;
            error += "\nCould not undo every change. Recovery files: " + root + '/' + kept;
        }
        return error;
    }
    return {};
}

}
