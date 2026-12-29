#pragma once

#include <QString>
#include <QStringList>

#include <functional>

namespace installer {
inline constexpr auto imageName = "Gravel-Native-Installer-x86_64.AppImage";

// Called about ten times a second, only while the game files are converted. False stops the installation.
using Progress = std::function<bool(int percent)>;

// Empty when installed, else one sentence for the player and an unchanged game folder.
QString install(const QString& root, const QString& payload, const QString& appImage, const Progress& progress = {});

// A folder somebody builds the companion in. Nothing here may touch it.
bool isSourceTree(const QString& root);

// Folders of an installer that was killed. The caller holds the lock under which they are made.
void removeLeftovers(const QString& folder, const QStringList& patterns);
}
