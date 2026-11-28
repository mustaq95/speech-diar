import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

public enum APIError: Error, Equatable, Sendable {
    /// No valid session: the app returns to the sign-in screen.
    case unauthorized
    /// The server answered with an error; `detail` is FastAPI's message.
    case server(status: Int, detail: String)
    /// The request never reached the server (no network, host unreachable).
    /// Always safe to retry, including uploads.
    case offline
    /// The connection dropped or timed out mid-request. The server MAY have
    /// acted on it, so this is never auto-retried for a request that creates
    /// something (an upload): retrying could store the recording twice.
    case interrupted
    case invalidServerURL
    case decoding(String)

    public var userMessage: String {
        switch self {
        case .unauthorized: return "Your session has ended. Sign in again."
        case let .server(status, detail): return detail.isEmpty ? "The server returned an error (\(status))." : detail
        case .offline: return "Can't reach the server. Check your connection."
        case .interrupted: return "The connection dropped before the server answered."
        case .invalidServerURL: return "The server address is not a valid http(s) URL."
        case let .decoding(what): return "The server sent a response this app does not understand (\(what))."
        }
    }

    /// Maps a transport failure onto the two cases that matter for retrying.
    public static func from(_ error: Error) -> APIError {
        if let api = error as? APIError { return api }
        guard let urlError = error as? URLError else { return .interrupted }
        switch urlError.code {
        case .notConnectedToInternet, .cannotConnectToHost, .cannotFindHost, .dnsLookupFailed,
             .internationalRoamingOff, .dataNotAllowed, .secureConnectionFailed:
            return .offline
        default:
            return .interrupted
        }
    }
}

public enum Retry {
    /// Runs `operation`, retrying while `shouldRetry` allows, with exponential
    /// backoff (base, 2x base, 4x base, ...). The last error is rethrown.
    public static func run<T: Sendable>(
        attempts: Int = 3,
        baseDelay: Duration = .milliseconds(500),
        shouldRetry: @Sendable (APIError) -> Bool,
        sleep: @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) },
        _ operation: @Sendable () async throws -> T
    ) async throws -> T {
        precondition(attempts >= 1)
        var delay = baseDelay
        for attempt in 1...attempts {
            do {
                return try await operation()
            } catch {
                let apiError = APIError.from(error)
                if attempt == attempts || !shouldRetry(apiError) { throw apiError }
                try await sleep(delay)
                delay = delay * 2
            }
        }
        fatalError("unreachable: the loop returns or throws on its last attempt")
    }

    /// Reads change nothing on the server, so any transport failure is retryable.
    public static let forReads: @Sendable (APIError) -> Bool = { $0 == .offline || $0 == .interrupted }
    /// Writes retry only when the request provably never arrived.
    public static let forWrites: @Sendable (APIError) -> Bool = { $0 == .offline }
}
