import Foundation
import Observation
import SpeechdynKit

/// App-wide state: which server, who is signed in, and the client for both.
@MainActor
@Observable
final class AppModel {
    struct Session: Equatable {
        let token: String
        let user: AuthUser
    }

    private(set) var session: Session?
    /// The API address. Stored, not hardcoded: where the backend runs is a
    /// deployment decision, and changing it must not need a new build.
    var serverAddress: String {
        didSet { UserDefaults.standard.set(serverAddress, forKey: Keys.server) }
    }

    private enum Keys {
        static let server = "serverAddress"
        static let token = "sessionToken"
        static let email = "sessionEmail"
        static let userId = "sessionUserId"
    }

    init() {
        serverAddress = UserDefaults.standard.string(forKey: Keys.server) ?? ""
        if let token = Keychain.read(Keys.token),
           let email = UserDefaults.standard.string(forKey: Keys.email) {
            let id = UserDefaults.standard.integer(forKey: Keys.userId)
            session = Session(token: token, user: AuthUser(id: id, email: email))
        }
    }

    /// A client for the current server and session. Nil until the address is valid.
    var client: APIClient? {
        guard let url = try? APIClient.serverURL(from: serverAddress) else { return nil }
        return APIClient(baseURL: url, token: session?.token)
    }

    func signIn(email: String, password: String) async throws {
        let url = try APIClient.serverURL(from: serverAddress)
        let response = try await APIClient(baseURL: url).login(email: email, password: password)
        // The token goes to the Keychain; only non-secret identity goes to UserDefaults.
        try Keychain.write(response.token, for: Keys.token)
        UserDefaults.standard.set(response.user.email, forKey: Keys.email)
        UserDefaults.standard.set(response.user.id, forKey: Keys.userId)
        session = Session(token: response.token, user: response.user)
    }

    /// Always succeeds locally; telling the server is best effort (it may be offline).
    func signOut() {
        if let client { Task { try? await client.logout() } }
        Keychain.delete(Keys.token)
        UserDefaults.standard.removeObject(forKey: Keys.email)
        UserDefaults.standard.removeObject(forKey: Keys.userId)
        session = nil
    }

    /// Every screen routes its errors here, so an expired session returns to
    /// sign-in from wherever it was noticed. Returns the message to show.
    func message(for error: Error) -> String {
        let apiError = APIError.from(error)
        if apiError == .unauthorized { signOut() }
        return apiError.userMessage
    }
}
