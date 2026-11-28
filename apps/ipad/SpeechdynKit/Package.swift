// swift-tools-version:5.9
// The iPad app's non-UI core: wire contract, API client, retry rules.
// Plain Foundation so `swift test` runs on macOS CI (and on Linux).
import PackageDescription

let package = Package(
    name: "SpeechdynKit",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [.library(name: "SpeechdynKit", targets: ["SpeechdynKit"])],
    targets: [
        .target(name: "SpeechdynKit"),
        .testTarget(name: "SpeechdynKitTests", dependencies: ["SpeechdynKit"], resources: [.copy("Fixtures")]),
    ]
)
