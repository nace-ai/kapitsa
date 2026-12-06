// swift-tools-version:5.9
// Kapitsa for Mac: a SwiftUI app that talks to a running `kapitsa serve` over HTTP (the OpenAI API for chat, the
// engine view's /engine routes for status). It links no engine code, so it builds with the Xcode command line
// tools alone: `swift build -c release`, then `./build_app.sh` for the .app bundle.
import PackageDescription

let package = Package(
    name: "KapitsaMac",
    defaultLocalization: "zh-Hans",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "KapitsaKit", targets: ["KapitsaKit"]),
        .executable(name: "Kapitsa", targets: ["Kapitsa"]),
    ],
    targets: [
        .target(name: "KapitsaKit"),
        .executableTarget(name: "Kapitsa", dependencies: ["KapitsaKit"]),
        .testTarget(name: "KapitsaKitTests", dependencies: ["KapitsaKit"]),
    ]
)
