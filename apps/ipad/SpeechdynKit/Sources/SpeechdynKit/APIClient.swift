import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Talks to the Speechdyn API. Stateless apart from the server address and the
/// session token; create a new one after signing in.
public final class APIClient: Sendable {
    public let baseURL: URL
    public let token: String?
    private let session: URLSession

    public init(baseURL: URL, token: String? = nil, session: URLSession = .shared) {
        self.baseURL = baseURL
        self.token = token
        self.session = session
    }

    /// Validates an address typed by the operator ("https://evals.example.com").
    public static func serverURL(from text: String) throws -> URL {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: trimmed), let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https", url.host != nil else {
            throw APIError.invalidServerURL
        }
        return url
    }

    // MARK: - Auth

    public func login(email: String, password: String) async throws -> LoginResponse {
        struct Body: Encodable { let email: String; let password: String }
        var request = makeRequest("auth/login", method: "POST")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONEncoder().encode(Body(email: email, password: password))
        // Not retried: a sign-in is cheap to repeat by hand and must not loop on a wrong password.
        // A 401 here is a wrong password, not an expired session: show the server's message.
        return try await send(request, sessionAuth: false)
    }

    public func me() async throws -> AuthUser {
        try await get("auth/me")
    }

    /// Ends this device's session on the server. Errors are ignored by callers:
    /// signing out locally must always succeed.
    public func logout() async throws {
        let _: EmptyResponse = try await send(makeRequest("auth/logout", method: "POST"), allowEmpty: true)
    }

    // MARK: - Reads

    public func models() async throws -> [ModelMetadata] { try await get("models") }

    public func recordings(surface: Surface) async throws -> [RecordingSummary] {
        try await get("recordings", query: [URLQueryItem(name: "surface", value: surface.rawValue)])
    }

    public func evaluation(id: Int) async throws -> DiarizationEvaluation { try await get("evaluations/\(id)") }

    public func transcripts(id: Int) async throws -> [TranscriptRun] { try await get("evaluations/\(id)/transcript") }

    /// Nil when the recording has no reference (a 404 from the API).
    public func reference(id: Int) async throws -> TranscriptReference? {
        do {
            return try await get("evaluations/\(id)/reference")
        } catch APIError.server(status: 404, _) {
            return nil
        }
    }

    /// Downloads the recording's audio to a temporary file. The audio route needs
    /// the session header, which AVPlayer cannot send through a documented API,
    /// so it is fetched first and played from disk.
    public func downloadAudio(id: Int) async throws -> URL {
        try await Retry.run(shouldRetry: Retry.forReads) { [self] in
            let (location, response) = try await session.download(for: makeRequest("evaluations/\(id)/audio"))
            try check(response, body: nil)
            let destination = FileManager.default.temporaryDirectory.appendingPathComponent("recording-\(id).wav")
            try? FileManager.default.removeItem(at: destination)
            try FileManager.default.moveItem(at: location, to: destination)
            return destination
        }
    }

    // MARK: - Upload

    /// Uploads an audio file and queues one job per model. Retried only when the
    /// request provably never reached the server (see `APIError.interrupted`).
    public func upload(
        fileURL: URL,
        modelIds: [String],
        progress: @escaping @Sendable (Double) -> Void = { _ in }
    ) async throws -> UploadAck {
        let boundary = "speechdyn-\(UUID().uuidString)"
        let body = try MultipartFile.write(fileURL: fileURL, field: "file", boundary: boundary)
        defer { try? FileManager.default.removeItem(at: body) }

        var building = makeRequest("upload", method: "POST",
                                   query: [URLQueryItem(name: "models", value: modelIds.joined(separator: ","))])
        building.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        // Long files take minutes to canonicalize server-side.
        building.timeoutInterval = 600
        let request = building  // a `let`, so the @Sendable retry closure may capture it

        return try await Retry.run(shouldRetry: Retry.forWrites) { [self] in
            let delegate = UploadProgress(progress)
            let (data, response) = try await session.upload(for: request, fromFile: body, delegate: delegate)
            try check(response, body: data)
            return try decode(UploadAck.self, from: data)
        }
    }

    // MARK: - Plumbing

    private struct EmptyResponse: Decodable {}

    private func get<T: Decodable & Sendable>(_ path: String, query: [URLQueryItem] = []) async throws -> T {
        let request = makeRequest(path, query: query)
        return try await Retry.run(shouldRetry: Retry.forReads) { [self] in
            try await send(request)
        }
    }

    func makeRequest(_ path: String, method: String = "GET", query: [URLQueryItem] = []) -> URLRequest {
        var components = URLComponents(url: baseURL.appendingPathComponent(path), resolvingAgainstBaseURL: false)!
        if !query.isEmpty { components.queryItems = query }
        var request = URLRequest(url: components.url!)
        request.httpMethod = method
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let token { request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
        return request
    }

    private func send<T: Decodable>(_ request: URLRequest, allowEmpty: Bool = false, sessionAuth: Bool = true) async throws -> T {
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: request)
        } catch {
            throw APIError.from(error)
        }
        try check(response, body: data, sessionAuth: sessionAuth)
        if allowEmpty, data.isEmpty, let empty = EmptyResponse() as? T { return empty }
        return try decode(T.self, from: data)
    }

    private func check(_ response: URLResponse, body: Data?, sessionAuth: Bool = true) throws {
        guard let http = response as? HTTPURLResponse else { throw APIError.interrupted }
        guard !(200..<300).contains(http.statusCode) else { return }
        if http.statusCode == 401 && sessionAuth { throw APIError.unauthorized }
        throw APIError.server(status: http.statusCode, detail: Self.detail(from: body))
    }

    /// FastAPI puts the message in `detail`: a string, or a list for 422s.
    static func detail(from body: Data?) -> String {
        guard let body, let object = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
              let detail = object["detail"] else { return "" }
        if let text = detail as? String { return text }
        if let data = try? JSONSerialization.data(withJSONObject: detail), let text = String(data: data, encoding: .utf8) {
            return text
        }
        return ""
    }

    private func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            throw APIError.decoding(String(describing: type))
        }
    }
}

/// Builds a multipart body on disk, streaming the source in chunks, so a
/// two-hour recording is never held in memory.
enum MultipartFile {
    static func write(fileURL: URL, field: String, boundary: String) throws -> URL {
        let output = FileManager.default.temporaryDirectory.appendingPathComponent("upload-\(UUID().uuidString)")
        FileManager.default.createFile(atPath: output.path, contents: nil)
        let writer = try FileHandle(forWritingTo: output)
        defer { try? writer.close() }
        let reader = try FileHandle(forReadingFrom: fileURL)
        defer { try? reader.close() }

        let filename = fileURL.lastPathComponent.replacingOccurrences(of: "\"", with: "")
        try writer.write(contentsOf: Data((
            "--\(boundary)\r\n" +
            "Content-Disposition: form-data; name=\"\(field)\"; filename=\"\(filename)\"\r\n" +
            "Content-Type: application/octet-stream\r\n\r\n"
        ).utf8))
        while let chunk = try reader.read(upToCount: 1 << 20), !chunk.isEmpty {
            try writer.write(contentsOf: chunk)
        }
        try writer.write(contentsOf: Data("\r\n--\(boundary)--\r\n".utf8))
        return output
    }
}

/// Real bytes-sent progress from URLSession, never a simulated percentage.
final class UploadProgress: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    private let onProgress: @Sendable (Double) -> Void

    init(_ onProgress: @escaping @Sendable (Double) -> Void) { self.onProgress = onProgress }

    func urlSession(_ session: URLSession, task: URLSessionTask, didSendBodyData bytesSent: Int64,
                    totalBytesSent: Int64, totalBytesExpectedToSend: Int64) {
        guard totalBytesExpectedToSend > 0 else { return }
        onProgress(Double(totalBytesSent) / Double(totalBytesExpectedToSend))
    }
}
