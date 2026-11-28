import SwiftUI

@main
struct SpeechdynApp: App {
    @State private var model = AppModel()
    @State private var network = NetworkMonitor()

    var body: some Scene {
        WindowGroup {
            Group {
                if model.session == nil {
                    SignInView()
                } else {
                    RootView()
                }
            }
            .environment(model)
            .environment(network)
            .preferredColorScheme(.dark)
        }
    }
}
