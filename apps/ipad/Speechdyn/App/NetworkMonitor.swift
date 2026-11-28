import Foundation
import Network
import Observation

/// Whether the iPad has a network path at all. Drives the offline banner; it
/// does not prove the server is reachable, which only a request can tell.
@MainActor
@Observable
final class NetworkMonitor {
    private(set) var isOnline = true
    private let monitor = NWPathMonitor()

    init() {
        monitor.pathUpdateHandler = { [weak self] path in
            let online = path.status == .satisfied
            Task { @MainActor in self?.isOnline = online }
        }
        monitor.start(queue: DispatchQueue(label: "speechdyn.network"))
    }

    deinit { monitor.cancel() }
}
