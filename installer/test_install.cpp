#include "install.hpp"

#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDebug>
#include <QDir>
#include <QDirIterator>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QMap>
#include <QTemporaryDir>

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#define CHECK(condition) do { if (!(condition)) { qCritical() << __LINE__ << #condition; return 1; } } while (false)

static bool writeFile(const QString& path, const QByteArray& data) {
    QFile file(path);
    return file.open(QIODevice::WriteOnly) && file.write(data) == data.size() && file.flush();
}

static QByteArray contents(const QString& path) {
    QFile file(path);
    return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray();
}

// Stands before glibc's: lets one exchange of the installer fail, also for root.
static int exchanges = 0, failing = 0;
extern "C" int renameat2(int from, const char* source, int to, const char* target, unsigned flags) noexcept {
    if (to != AT_FDCWD && ++exchanges == failing) {
        errno = EIO;
        return -1;
    }
    return int(syscall(SYS_renameat2, from, source, to, target, flags));
}

// Everything below a folder, so that nothing left behind goes unnoticed.
static QMap<QString, QByteArray> snapshot(const QString& root) {
    QMap<QString, QByteArray> found;
    QDirIterator it(root, QDir::AllEntries | QDir::Hidden | QDir::System | QDir::NoDotAndDotDot, QDirIterator::Subdirectories);
    while (it.hasNext()) {
        const QFileInfo info(it.next());
        found[info.filePath()] = info.isSymLink() ? "link" : info.isDir() ? "folder" : "file " + contents(info.filePath());
    }
    return found;
}

// In place of the converter. The file `mode` next to it says what it does, `ids` gets the processes that must be stopped.
static const char fakePrepare[] = R"PY(import os, pathlib, subprocess, sys, time
here = pathlib.Path(__file__).parent
mode = (here / "mode").read_text()
root = pathlib.Path(sys.argv[2])
assert sys.argv[1] == "--game" and (root / "gravel.x86_64").exists()
assert not {"LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH"} & set(os.environ)
assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
if sys.argv[3] == "--current":
    stamp = pathlib.Path(sys.argv[4], ".cook")
    sys.exit(not (stamp.exists() and stamp.read_text() == (here / "cook-id").read_text()))
out = pathlib.Path(sys.argv[3])
(out / "gravel").mkdir(parents=True)
(out / "gravel" / "Content").symlink_to("../../../gravel/Content")
assert (out / "gravel" / "Content" / "level").read_text() == "original"
print("progress 40", flush=True)
if mode == "fail":
    print("Traceback", "Your copy of the game is not supported.", sep="\n", file=sys.stderr)
    sys.exit(1)
if mode == "hang":
    child = subprocess.Popen(["sleep", "600"])
    (here / "ids").write_text(f"{os.getpid()} {child.pid}")
    child.wait()
time.sleep(0.3)
(out / "converted").write_text((here / "cook-id").read_text())
(out / ".cook").write_text((here / "cook-id").read_text())
print("progress 100", flush=True)
)PY";

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    QTemporaryDir temp;
    CHECK(temp.isValid());
    const QString root = temp.filePath("Game Folder");
    const QString mod = root + "/gravel-native";
    const QString library = mod + "/build/gravel-vulkan.so";
    const QString payload = temp.filePath("payload");
    const QString cook = payload + "/cook";
    const QString image = temp.filePath("Downloaded Installer.AppImage");
    const QStringList files{"gravel-vulkan.so", "gravel-enhance.so", "run", "cook/prepare.py", "cook/cook-id", "cook/build/compile"};
    const auto place = [&](const QString& name) { return (name.endsWith(".so") ? mod + "/build/" : mod + '/') + name; };
    // As sha256sum does it in package.sh.
    const auto install = [&](const installer::Progress& progress = {}) {
        QByteArray sums;
        for (const auto& name : files)
            sums += QCryptographicHash::hash(contents(payload + '/' + name), QCryptographicHash::Sha256).toHex() + "  " + name.toUtf8() + '\n';
        return writeFile(payload + "/SHA256SUMS", sums) ? installer::install(root, payload, image, progress) : "No list";
    };
    const auto mode = [&](const QByteArray& text) { return writeFile(cook + "/mode", text); };
    const auto pack = [&](const QByteArray& version) {
        return writeFile(payload + "/gravel-vulkan.so", "library " + version) &&
               writeFile(payload + "/gravel-enhance.so", "enhance " + QByteArray(100'000, '\0') + version) &&
               writeFile(payload + "/run", "launcher " + version) && writeFile(image, "installer " + version);
    };
    const auto delivered = [&] {
        for (const QString name : {"gravel-vulkan.so", "gravel-enhance.so", "run"}) {
            if (contents(place(name)) != contents(payload + '/' + name) || !QFileInfo(place(name)).isExecutable())
                return false;
        }
        const QString saved = mod + '/' + installer::imageName;
        return contents(saved) == contents(image) && QFileInfo(saved).isExecutable() &&
               contents(mod + "/game/converted") == contents(cook + "/cook-id") &&
               contents(mod + "/game/gravel/Content/level") == "original";
    };
    CHECK(QDir().mkpath(cook + "/build") && QDir().mkpath(root + "/gravel/Content"));
    CHECK(writeFile(root + "/gravel/Content/level", "original"));
    CHECK(pack("1") && writeFile(cook + "/prepare.py", fakePrepare) && writeFile(cook + "/cook-id", "one") && mode("work"));
    CHECK(writeFile(cook + "/build/compile", "converter") && writeFile(payload + "/extra", "ignored"));
    for (const auto* name : {"LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH"})
        qputenv(name, "/nowhere");

    CHECK(!install().isEmpty() && !QFileInfo::exists(mod));
    CHECK(QFile::copy("/bin/true", root + "/gravel.x86_64") && QFile::copy("/bin/true", root + "/gravel.run"));

    // Whatever goes wrong, the game folder is as before: each exchange once, a full disk, a converter that fails
    // and one that is stopped.
    signal(SIGXFSZ, SIG_IGN);
    const auto undone = [&](int count) {
        const auto before = snapshot(root);
        for (failing = 1; failing <= count; ++failing) {
            exchanges = 0;
            if (!install().startsWith("Cannot install") || snapshot(root) != before) {
                qCritical() << "exchange" << failing;
                return false;
            }
        }
        failing = 0;
        rlimit old;
        getrlimit(RLIMIT_FSIZE, &old);
        for (const auto* name : {"/run", "/gravel-enhance.so"}) {
            const rlimit full{rlim_t(QFileInfo(payload + name).size() - 1), old.rlim_max};
            setrlimit(RLIMIT_FSIZE, &full);
            const auto error = installer::install(root, payload, image);
            setrlimit(RLIMIT_FSIZE, &old);
            if (!error.startsWith("Cannot stage") || snapshot(root) != before) {
                qCritical() << "full disk" << name << error;
                return false;
            }
        }
        return true;
    };
    const auto conversionUndone = [&] {
        const auto before = snapshot(root);
        if (!mode("fail") || install() != "Your copy of the game is not supported." || snapshot(root) != before)
            return false;
        QElapsedTimer clock;
        clock.start();
        int seen = 0;
        if (!mode("hang") || install([&](int percent) {
                seen = percent;
                return !QFileInfo::exists(cook + "/ids") || contents(cook + "/ids").isEmpty();
            }) != "Stopped. Nothing was changed." || seen != 40 || clock.elapsed() > 20'000)
            return false;
        const auto ids = contents(cook + "/ids").split(' ');
        for (const auto& id : ids) {
            if (ids.size() != 2 || kill(id.toInt(), 0) == 0 || errno != ESRCH) {
                qCritical() << "still running" << id;
                return false;
            }
        }
        return QFile::remove(cook + "/ids") && mode("work") && snapshot(root) == before;
    };
    CHECK(undone(5) && conversionUndone() && !QFileInfo::exists(mod));

    int last = -1;
    CHECK(install([&](int percent) { last = percent; return true; }).isEmpty() && delivered() && last >= 40);
    CHECK(!QFileInfo::exists(mod + "/extra"));
    // The saved installer installs itself again and keeps a conversion that still fits.
    CHECK(writeFile(mod + "/game/converted", "one") && writeFile(mod + "/game/kept", "same folder"));
    CHECK(installer::install(root, payload, mod + '/' + installer::imageName).isEmpty() && delivered());
    CHECK(contents(mod + "/game/kept") == "same folder");

    // An update without a new conversion, then one with it.
    CHECK(writeFile(mod + "/notes.txt", "player's own") && pack("2") && !delivered());
    CHECK(undone(4));
    last = -1;
    CHECK(install([&](int percent) { last = percent; return true; }).isEmpty() && delivered() && last == -1);
    CHECK(QFileInfo::exists(mod + "/game/kept"));
    CHECK(pack("3") && writeFile(cook + "/cook-id", "two") && undone(5) && conversionUndone());
    CHECK(contents(library) == "library 2" && contents(mod + "/game/converted") == "one");
    // Left by an installer that was killed. What it links to stays.
    CHECK(QDir().mkpath(root + "/.gravel-install-killed/game") &&
          QFile::link(root + "/gravel", root + "/.gravel-install-killed/game/gravel"));
    CHECK(QDir().mkdir(root + "/.gravel-recovery-kept"));
    CHECK(install().isEmpty() && delivered() && !QFileInfo::exists(mod + "/game/kept"));
    CHECK(!QFileInfo::exists(root + "/.gravel-install-killed") && QFileInfo::exists(root + "/.gravel-recovery-kept"));
    CHECK(contents(root + "/gravel/Content/level") == "original" && contents(mod + "/notes.txt") == "player's own");

    CHECK(pack("4"));
    const auto refused = [&](const QString& start = {}) {
        const auto before = snapshot(root);
        const auto error = install();
        return !error.isEmpty() && error.startsWith(start) && snapshot(root) == before;
    };
    for (const QString name : {"/.git", "/Makefile"}) {
        CHECK(writeFile(mod + name, "source") && refused("This game folder contains a source checkout"));
        CHECK(QFile::remove(mod + name));
    }
    CHECK(QFile::remove(payload + "/run") && refused("Missing, empty or unsafe"));
    CHECK(QFile::link(image, payload + "/run") && refused("Missing, empty or unsafe"));
    CHECK(QFile::remove(payload + "/run") && pack("5") && install().isEmpty() && delivered());
    // Cut short while the AppImage was unpacked: the list still has the whole file.
    for (const QString name : {"gravel-enhance.so", "cook/prepare.py", "cook/build/compile"}) {
        const auto whole = contents(payload + '/' + name);
        const auto before = snapshot(root);
        CHECK(writeFile(payload + '/' + name, whole.chopped(1)));
        CHECK(!whole.isEmpty() && installer::install(root, payload, image).startsWith(name + " is damaged") && snapshot(root) == before);
        CHECK(writeFile(payload + '/' + name, whole));
    }
    const auto path = qgetenv("PATH");
    CHECK(QDir().mkdir(temp.filePath("no python")) && qputenv("PATH", temp.filePath("no python").toUtf8()));
    CHECK(refused("Python 3.10 or newer is needed"));
    CHECK(writeFile(temp.filePath("no python/python3"), "#!/bin/sh\nexit 1\n") &&
          QFile::setPermissions(temp.filePath("no python/python3"), QFile::ReadOwner | QFile::ExeOwner));
    CHECK(refused("Python 3.10 or newer is needed") && qputenv("PATH", path));

    CHECK(pack("6"));
    const int lock = open(QFile::encodeName(root), O_RDONLY | O_DIRECTORY);
    CHECK(lock >= 0 && flock(lock, LOCK_EX | LOCK_NB) == 0 && refused("Another installation") && close(lock) == 0);
    CHECK(QFile::remove(library) && QFile::link(mod + "/notes.txt", library) && refused("Cannot safely replace"));
    CHECK(QFile::remove(library) && writeFile(library, "library"));
    CHECK(QDir().rename(mod + "/game", root + "/elsewhere") && QFile::link(root + "/elsewhere", mod + "/game"));
    CHECK(refused("Cannot safely replace game"));
    CHECK(QFile::remove(mod + "/game") && writeFile(mod + "/game", "a file") && refused("Cannot safely replace game"));
    CHECK(QFile::remove(mod + "/game") && QDir().rename(root + "/elsewhere", mod + "/game"));
    CHECK(QFile::remove(mod + "/run") && QDir().mkdir(mod + "/run") && refused("Cannot safely replace run"));
    CHECK(QDir().rmdir(mod + "/run") && QDir().rename(mod + "/build", root + "/elsewhere") && QFile::link(root + "/elsewhere", mod + "/build"));
    CHECK(refused("Cannot open gravel-native/build"));
    CHECK(QFile::remove(mod + "/build") && QDir().rename(root + "/elsewhere", mod + "/build"));
    CHECK(QDir().rename(mod, root + "/elsewhere") && QFile::link(root + "/elsewhere", mod) && refused("Cannot open gravel-native."));
    CHECK(QFile::remove(mod) && QDir().rename(root + "/elsewhere", mod) && install().isEmpty() && delivered());
    return 0;
}
