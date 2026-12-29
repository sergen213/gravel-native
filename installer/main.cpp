#include "install.hpp"
#include "steam.hpp"
#include "update.hpp"

#include <QApplication>
#include <QClipboard>
#include <QDialog>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFontDatabase>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QLockFile>
#include <QMessageBox>
#include <QProcess>
#include <QProgressBar>
#include <QPushButton>
#include <QSaveFile>
#include <QSocketNotifier>
#include <QStackedLayout>
#include <QTimer>
#include <QVBoxLayout>
#include <csignal>
#include <cstdio>
#include <unistd.h>

namespace {
using namespace installer;

constexpr int cancelledByPlayer = 2;
volatile std::sig_atomic_t terminated = 0;

QString payload() {
    return QCoreApplication::applicationDirPath() + "/../share/gravel-native";
}

QString installedRoot(const QString& image) {
    QDir dir = QFileInfo(image).absoluteDir();
    if (dir.dirName() != "gravel-native" || !dir.cdUp() || !isNativeGame(dir.path())) return {};
    return dir.path();
}

bool hasCompanion(const QString& root) {
    const auto mod = root + "/gravel-native/";
    return QFileInfo(mod + "run").isExecutable() && QFileInfo(mod + "build/gravel-vulkan.so").isFile() &&
           QFileInfo(mod + "build/gravel-enhance.so").isFile() && QFileInfo(mod + "game/.cook").isFile();
}

int fail(const QString& reason) {
    std::fprintf(stderr, "%s\n", qPrintable(reason));
    return 1;
}

// The window is a process of its own: without a usable display the update goes on unseen.
int upgrade(const QString& root, const QString& image, bool display) {
    QProcess window;
    bool shown = false;
    int last = -1;
    const auto error = install(root, payload(), image, [&](int percent) {
        if (terminated) return false;
        if (display && !shown) {
            shown = true;
            window.setProcessChannelMode(QProcess::ForwardedChannels);
            window.start(QCoreApplication::applicationFilePath(), {"--progress"});
        }
        if (window.state() == QProcess::NotRunning)
            return !(shown && window.exitStatus() == QProcess::NormalExit && window.exitCode() == cancelledByPlayer);
        if (percent != last) window.write(QByteArray::number(last = percent) + '\n');
        return true;
    });
    window.closeWriteChannel();
    if (window.state() != QProcess::NotRunning) window.waitForFinished(3000);
    return error.isEmpty() ? 0 : fail(error);
}

int headless(const QStringList& args, const QString& image) {
    const auto action = args.value(1);
    const bool upgrading = action == "--upgrade" && args.size() == 3;
    if (upgrading || action == "--decky-install") {
        // Steam or Decky stop us: end the conversion and leave the folder as it was.
        for (const int number : {SIGHUP, SIGINT, SIGTERM}) std::signal(number, [](int) { terminated = 1; });
    }
    if (upgrading)
        return upgrade(args.at(2), image, !qEnvironmentVariableIsEmpty("DISPLAY") || !qEnvironmentVariableIsEmpty("WAYLAND_DISPLAY"));
    if (args.size() != 2) return 1;
    if (action == "--decky-install") {
        const auto games = findGames();
        if (games.isEmpty()) return fail("Install the native Linux version in Steam and turn off forced Proton.");
        if (games.size() != 1) return fail("Multiple copies found. Choose a game folder in the Desktop Mode installer.");
        const auto& root = games.first();
        // A bundled plugin can be older than the companion on the SD card.
        if (hasCompanion(root) && (QFileInfo(root + "/gravel-native/" + imageName).isExecutable() || isSourceTree(root))) return 0;
        return upgrade(root, image, false);
    }
    if (action != "--check" && action != "--apply") return 1;
    const auto root = installedRoot(image);
    const auto dir = root + "/gravel-native/";
    if (root.isEmpty() || image != dir + imageName || !hasCompanion(root) ||
        QFileInfo(root + "/gravel-native").isSymLink() || isSourceTree(root)) return 1;
    QLockFile lock(dir + ".update-lock");
    if (!lock.tryLock()) return 1;
    removeLeftovers(dir, {".apply-*", ".download-*"});
    QFile key(payload() + "/release-public.pem");
    if (!key.open(QFile::ReadOnly)) return 1;
    if (action == "--apply") return applyUpdate(root, key.readAll());
    // Rate-limit offline failures too. Steam may start the same game several times a day.
    QSaveFile stamp(dir + ".last-check");
    if (!stamp.open(QFile::WriteOnly) || !stamp.commit()) return 1;
    return checkUpdate(root, key.readAll());
}

QLabel* label(const QString& text, const char* name = "") {
    auto* view = new QLabel;
    view->setTextFormat(Qt::PlainText);
    view->setText(text);
    view->setObjectName(name);
    view->setWordWrap(true);
    return view;
}

QVBoxLayout* prepareWindow(QDialog& window) {
    const QIcon icon(QCoreApplication::applicationDirPath() + "/../share/icons/hicolor/256x256/apps/gravel-native.png");
    window.setWindowIcon(icon);
    window.setWindowTitle("Gravel Native Installer");
    window.setObjectName("setup");
    window.resize(650, 410);
    window.setStyleSheet(R"(
        #setup { background: #101a20; }
        #setup QLabel { color: #eaf3f4; font-size: 16px; }
        #setup #title { font-size: 24px; font-weight: bold; }
        #setup #detail { color: #b5c9d1; }
        #setup #step { color: #7de2c0; font-size: 18px; font-weight: bold; }
        #setup QPushButton { background: #24353e; color: #eff5f7; border: 2px solid transparent;
                             border-radius: 7px; font-size: 16px; padding: 0 18px; min-height: 42px; }
        #setup QPushButton:hover { background: #324a57; }
        #setup QPushButton#primary { background: #74e1bf; color: #10252d; font-weight: bold; min-width: 90px; }
        #setup QPushButton#primary:hover { background: #abf7dd; }
        #setup QPushButton#primary:disabled { background: #30434b; color: #9aadb5; }
        #setup QPushButton:focus, #setup QListWidget:focus, #setup QLineEdit:focus { border-color: #fbc37d; }
        #setup QLineEdit, #setup QListWidget, #setup QProgressBar { border: 2px solid #3c535d; border-radius: 7px;
                         background: #0b1319; color: #eaf3f4; font-size: 16px; padding: 5px; }
        #setup QLineEdit { min-height: 34px; padding: 4px 12px; }
        #setup QListWidget::item { padding: 8px; }
        #setup QListWidget::item:selected { background: #21423f; color: #f1fffa; }
        #setup QProgressBar { min-height: 22px; padding: 2px; text-align: center; }
        #setup QProgressBar::chunk { background: #2f7f6b; border-radius: 4px; }
        #setup QMessageBox { background: #101a20; }
    )");
    auto* layout = new QVBoxLayout(&window);
    layout->setContentsMargins(28, 26, 28, 24);
    layout->setSpacing(20);
    auto* header = new QHBoxLayout;
    header->setSpacing(16);
    auto* logo = new QLabel;
    logo->setPixmap(icon.pixmap(68));
    header->addWidget(logo);
    auto* heading = new QVBoxLayout;
    heading->setSpacing(4);
    heading->addWidget(label("Gravel", "title"));
    heading->addWidget(label("Native Vulkan renderer for Linux   ·   v" GRAVEL_VERSION, "detail"));
    header->addLayout(heading, 1);
    layout->addLayout(header);
    return layout;
}

struct ProgressPage {
    QWidget* page = new QWidget;
    QProgressBar* bar = new QProgressBar;
    QPushButton* cancel = new QPushButton("Cancel");

    explicit ProgressPage(const QString& detail) {
        auto* layout = new QVBoxLayout(page);
        layout->setContentsMargins(0, 0, 0, 0);
        layout->setSpacing(14);
        layout->addWidget(label("Preparing the game files", "step"));
        layout->addWidget(label("Gravel’s shaders are being converted to Vulkan. This takes about a minute on a fast computer and up to ten on a slow one."));
        bar->setAccessibleName("Conversion progress");
        layout->addWidget(bar);
        layout->addWidget(label(detail, "detail"));
        layout->addStretch();
        layout->addWidget(cancel, 0, Qt::AlignRight);
    }
};

// Reads one percentage per line from the installer that started it, until that closes the pipe.
int showProgress() {
    QDialog window;
    auto* layout = prepareWindow(window);
    ProgressPage progress("This update needs it once. Cancel starts the game with the installed version.");
    layout->addWidget(progress.page, 1);
    QObject::connect(progress.cancel, &QPushButton::clicked, &window, &QDialog::reject);
    QByteArray input;
    QSocketNotifier notifier(STDIN_FILENO, QSocketNotifier::Read);
    QObject::connect(&notifier, &QSocketNotifier::activated, &window, [&] {
        char data[256];
        const auto size = read(STDIN_FILENO, data, sizeof(data));
        if (size <= 0) return window.accept();
        input.append(data, size);
        for (qsizetype end; (end = input.indexOf('\n')) >= 0; input.remove(0, end + 1))
            progress.bar->setValue(input.first(end).toInt());
    });
    return window.exec() == QDialog::Accepted ? 0 : cancelledByPlayer;
}

int showInstaller(const QString& image) {
    QDialog window;
    auto* layout = prepareWindow(window);

    auto* pages = new QStackedLayout;
    layout->addLayout(pages, 1);
    auto* setup = new QWidget;
    pages->addWidget(setup);
    auto* choose = new QVBoxLayout(setup);
    choose->setContentsMargins(0, 0, 0, 0);
    choose->setSpacing(12);
    auto* location = new QHBoxLayout;
    auto* folder = label("Game folder", "step");
    location->addWidget(folder, 1);
    auto* browse = new QPushButton("Browse…");
    location->addWidget(browse);
    choose->addLayout(location);
    auto* games = new QListWidget;
    games->setAccessibleName("Native Linux game folder");
    games->setWordWrap(true);
    games->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    games->setTextElideMode(Qt::ElideMiddle);
    games->setMinimumHeight(80);
    choose->addWidget(games, 1);
    auto* info = label({}, "detail");
    choose->addWidget(info);
    auto* actions = new QHBoxLayout;
    auto* cancel = new QPushButton("Cancel");
    auto* start = new QPushButton("Install");
    start->setObjectName("primary");
    actions->addStretch();
    actions->addWidget(cancel);
    actions->addWidget(start);
    choose->addLayout(actions);

    ProgressPage progress("Keep the game closed. Cancel leaves the game folder as it was.");
    pages->addWidget(progress.page);

    auto* done = new QWidget;
    pages->addWidget(done);
    auto* finish = new QVBoxLayout(done);
    finish->setContentsMargins(0, 0, 0, 0);
    finish->setSpacing(14);
    finish->addWidget(label("Installed. Set your Steam launch options", "step"));
    finish->addWidget(label("Open this game in Steam → Properties → General → Launch Options. Save any existing options, then paste this line:"));
    auto* row = new QHBoxLayout;
    auto* command = new QLineEdit("./gravel-native/run %command%");
    command->setReadOnly(true);
    command->setAccessibleName("Steam launch command");
    command->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
    auto* copy = new QPushButton("Copy");
    copy->setObjectName("primary");
    row->addWidget(command, 1);
    row->addWidget(copy);
    finish->addLayout(row);
    auto* hint = label("Keep this window open until you paste the command.", "detail");
    finish->addWidget(hint);
    finish->addStretch();
    auto* close = new QPushButton("Close");
    finish->addWidget(close, 0, Qt::AlignRight);
    QObject::connect(close, &QPushButton::clicked, &window, &QDialog::accept);
    QObject::connect(cancel, &QPushButton::clicked, &window, &QDialog::reject);
    QObject::connect(copy, &QPushButton::clicked, [&] {
        auto* clipboard = QApplication::clipboard();
        clipboard->setText(command->text());
        if (clipboard->text() != command->text()) {
            command->setFocus();
            command->selectAll();
            hint->setText("Clipboard unavailable. Copy the selected command manually.");
            return;
        }
        copy->setText("Copied");
        hint->setText("Paste into Launch Options before closing this window.");
        QTimer::singleShot(2500, copy, [copy] { copy->setText("Copy"); });
    });
    const auto showCommand = [&] {
        pages->setCurrentWidget(done);
        copy->setDefault(true);
        copy->setFocus();
    };
    const auto select = [&] {
        auto* selected = games->currentItem();
        games->setVisible(games->count() != 0);
        start->setEnabled(selected);
        start->setText(selected && hasCompanion(selected->text()) ? "Reinstall" : "Install");
        if (!games->count()) {
            info->setText("No native Linux copy found. Mount the Steam drive and turn off forced Proton, or browse to the folder containing gravel.run.");
        } else if (!selected) {
            info->setText("Select the Steam installation you want to use.");
        } else {
            info->setText("Close the game first. Everything stays in the gravel-native folder inside the game folder, about 2 GB. Signed updates install automatically on later launches.");
        }
    };
    QObject::connect(games, &QListWidget::currentRowChanged, select);
    const auto addGame = [&](const QString& path) {
        const auto matches = games->findItems(path, Qt::MatchExactly);
        auto* item = matches.isEmpty() ? new QListWidgetItem(path, games) : matches.first();
        item->setToolTip(path);
        return item;
    };
    QObject::connect(browse, &QPushButton::clicked, [&] {
        const auto path = QFileDialog::getExistingDirectory(&window, "Select the game folder");
        if (path.isEmpty()) return;
        const auto root = QFileInfo(path).canonicalFilePath();
        if (!isNativeGame(root)) {
            QMessageBox::warning(&window, "Not a native game folder", "Choose the folder containing gravel.run and gravel.x86_64, not a folder inside it or a Proton installation.");
            return;
        }
        games->setCurrentItem(addGame(root));
        start->setFocus();
    });
    bool stopped = false;
    QObject::connect(progress.cancel, &QPushButton::clicked, [&] { stopped = true; });
    QObject::connect(&window, &QDialog::finished, [&] { stopped = true; });
    QObject::connect(start, &QPushButton::clicked, [&] {
        if (!games->currentItem()) return;
        stopped = false;
        progress.bar->setValue(0);
        // Events are handled during the installation, so nothing may start a second one.
        setup->setEnabled(false);
        const auto error = install(games->currentItem()->text(), payload(), image, [&](int percent) {
            progress.bar->setValue(percent);
            if (pages->currentWidget() != progress.page) {
                pages->setCurrentWidget(progress.page);
                progress.cancel->setFocus();
            }
            return !stopped;
        });
        setup->setEnabled(true);
        if (error.isEmpty()) return showCommand();
        pages->setCurrentWidget(setup);
        start->setFocus();
        if (stopped) return;
        QMessageBox dialog(QMessageBox::Warning, "Installation failed", error, QMessageBox::Ok, &window);
        dialog.setTextFormat(Qt::PlainText);
        dialog.exec();
    });
    for (const auto& path : findGames()) addGame(path);
    const auto retained = installedRoot(image);
    if (!retained.isEmpty()) games->setCurrentItem(addGame(retained));
    else if (games->count() == 1) games->setCurrentRow(0);
    select();
    if (!retained.isEmpty() && hasCompanion(retained) && image == retained + "/gravel-native/" + imageName) showCommand();
    else if (start->isEnabled()) start->setFocus();
    else browse->setFocus();
    window.exec();
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    if (geteuid() == 0) return fail("Run the installer as your Steam user, not root.");
    const auto image = QFileInfo(qEnvironmentVariable("APPIMAGE")).canonicalFilePath();
    const bool progress = argc == 2 && qstrcmp(argv[1], "--progress") == 0;
    if (argc > 1 && !progress) {
        QCoreApplication app(argc, argv);
        return headless(app.arguments(), image);
    }
    QApplication app(argc, argv);
    QApplication::setStyle("Fusion");
    return progress ? showProgress() : showInstaller(image);
}
