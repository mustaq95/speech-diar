import XCTest
@testable import SpeechdynKit

/// Fixtures are generated from the backend's Pydantic contract by
/// `scripts/ipad_fixtures.py`, so these fail if the wire format drifts.
final class ContractDecodingTests: XCTestCase {
    private func fixture<T: Decodable>(_ name: String, as type: T.Type) throws -> T {
        let url = try XCTUnwrap(Bundle.module.url(forResource: name, withExtension: "json", subdirectory: "Fixtures"))
        return try JSONDecoder().decode(type, from: Data(contentsOf: url))
    }

    func testLogin() throws {
        let login = try fixture("login", as: LoginResponse.self)
        XCTAssertEqual(login.token, "tok_abc")
        XCTAssertEqual(login.user, AuthUser(id: 1, email: "dev@example.com"))
    }

    func testModelsExposeRunnable() throws {
        let models = try fixture("models", as: [ModelMetadata].self)
        XCTAssertEqual(models.map(\.id), ["azure", "diarizen"])
        XCTAssertFalse(models[0].runnable, "implemented but not configured is not runnable")
        XCTAssertTrue(models[1].runnable)
    }

    func testRecordings() throws {
        let rows = try fixture("recordings", as: [RecordingSummary].self)
        XCTAssertEqual(rows[0].surface, .transcript)
        XCTAssertFalse(rows[0].hasAudio)
        XCTAssertNil(rows[0].bestWer)
        XCTAssertEqual(rows[1].durationSec, 61.5)
        XCTAssertEqual(rows[1].failedCount, 1)
    }

    func testEvaluationKeepsEverySegmentAndKnowsWhenToPoll() throws {
        let evaluation = try fixture("evaluation", as: DiarizationEvaluation.self)
        XCTAssertEqual(evaluation.models[0].segs, [
            DiarizationSegment(spk: 0, s: 0.0, e: 1.25),
            DiarizationSegment(spk: 1, s: 1.3, e: 2.0),
        ])
        XCTAssertEqual(evaluation.models[0].numSpk, 2)
        XCTAssertTrue(evaluation.inFlight, "a running model means keep polling")
        XCTAssertEqual(evaluation.models[1].segs, [])
    }

    func testTranscriptsAndReference() throws {
        let runs = try fixture("transcripts", as: [TranscriptRun].self)
        XCTAssertEqual(runs[0].metrics?.wer, 0.25)
        XCTAssertEqual(runs[0].metrics?.refWordCount, 4)
        XCTAssertNil(runs[0].metrics?.rtf, "a streaming engine has no RTF")
        XCTAssertEqual(runs[1].status, .failed)
        XCTAssertNil(runs[1].metrics)
        let reference = try fixture("reference", as: TranscriptReference.self)
        XCTAssertEqual(reference.text, "مرحبا hello")
    }

    func testUploadAck() throws {
        let ack = try fixture("upload_ack", as: UploadAck.self)
        XCTAssertEqual(ack.audioFileId, 9)
        XCTAssertEqual(ack.models, [QueuedModel(id: "diarizen", status: .queued)])
    }
}

final class RetryTests: XCTestCase {
    private final class Counter: @unchecked Sendable {
        var calls = 0
        var sleeps: [Duration] = []
    }

    func testReadsRetryTransportFailuresWithBackoff() async throws {
        let counter = Counter()
        let value: Int = try await Retry.run(attempts: 3, shouldRetry: Retry.forReads, sleep: { counter.sleeps.append($0) }) {
            counter.calls += 1
            if counter.calls < 3 { throw URLError(counter.calls == 1 ? .notConnectedToInternet : .timedOut) }
            return 42
        }
        XCTAssertEqual(value, 42)
        XCTAssertEqual(counter.calls, 3)
        XCTAssertEqual(counter.sleeps, [.milliseconds(500), .milliseconds(1000)])
    }

    func testWritesDoNotRetryAnInterruptedRequest() async {
        // The server may already have stored the upload; retrying could store it twice.
        let counter = Counter()
        do {
            let _: Int = try await Retry.run(shouldRetry: Retry.forWrites, sleep: { _ in }) {
                counter.calls += 1
                throw URLError(.networkConnectionLost)
            }
            XCTFail("expected a throw")
        } catch {
            XCTAssertEqual(error as? APIError, .interrupted)
        }
        XCTAssertEqual(counter.calls, 1)
    }

    func testWritesRetryWhenTheRequestNeverLeft() async throws {
        let counter = Counter()
        let value: Int = try await Retry.run(shouldRetry: Retry.forWrites, sleep: { _ in }) {
            counter.calls += 1
            if counter.calls == 1 { throw URLError(.cannotConnectToHost) }
            return 1
        }
        XCTAssertEqual(value, 1)
        XCTAssertEqual(counter.calls, 2)
    }

    func testServerErrorsAreNeverRetried() async {
        let counter = Counter()
        do {
            let _: Int = try await Retry.run(shouldRetry: Retry.forReads, sleep: { _ in }) {
                counter.calls += 1
                throw APIError.server(status: 500, detail: "boom")
            }
        } catch {
            XCTAssertEqual(error as? APIError, .server(status: 500, detail: "boom"))
        }
        XCTAssertEqual(counter.calls, 1)
    }
}

final class APIClientTests: XCTestCase {
    func testServerURLValidation() throws {
        XCTAssertEqual(try APIClient.serverURL(from: "  https://evals.example.com/api "), URL(string: "https://evals.example.com/api"))
        XCTAssertThrowsError(try APIClient.serverURL(from: "evals.example.com"))
        XCTAssertThrowsError(try APIClient.serverURL(from: "ftp://evals.example.com"))
    }

    func testRequestsCarryTheBearerTokenAndQuery() throws {
        let client = APIClient(baseURL: URL(string: "https://evals.example.com/api")!, token: "tok")
        let request = client.makeRequest("recordings", query: [URLQueryItem(name: "surface", value: "transcript")])
        XCTAssertEqual(request.url?.absoluteString, "https://evals.example.com/api/recordings?surface=transcript")
        XCTAssertEqual(request.value(forHTTPHeaderField: "Authorization"), "Bearer tok")
        XCTAssertNil(APIClient(baseURL: client.baseURL).makeRequest("models").value(forHTTPHeaderField: "Authorization"))
    }

    func testErrorDetailParsing() {
        XCTAssertEqual(APIClient.detail(from: Data(#"{"detail":"Incorrect email or password"}"#.utf8)), "Incorrect email or password")
        XCTAssertTrue(APIClient.detail(from: Data(#"{"detail":[{"loc":["body"]}]}"#.utf8)).contains("loc"))
        XCTAssertEqual(APIClient.detail(from: Data("not json".utf8)), "")
        XCTAssertEqual(APIClient.detail(from: nil), "")
    }

    func testMultipartBodyWrapsTheFileBytesUnchanged() throws {
        let source = FileManager.default.temporaryDirectory.appendingPathComponent("probe.wav")
        let payload = Data((0..<3_000_000).map { UInt8($0 % 251) })  // spans several 1 MiB chunks
        try payload.write(to: source)
        let body = try MultipartFile.write(fileURL: source, field: "file", boundary: "B")
        let written = try Data(contentsOf: body)
        let header = Data("--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"probe.wav\"\r\nContent-Type: application/octet-stream\r\n\r\n".utf8)
        let footer = Data("\r\n--B--\r\n".utf8)
        XCTAssertEqual(written, header + payload + footer)
    }
}

/// Serves one canned response for every request, so APIClient's status
/// handling is tested end to end without a server.
final class StubProtocol: URLProtocol {
    nonisolated(unsafe) static var status = 200
    nonisolated(unsafe) static var body = Data()

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        let response = HTTPURLResponse(url: request.url!, statusCode: Self.status, httpVersion: nil, headerFields: nil)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Self.body)
        client?.urlProtocolDidFinishLoading(self)
    }
    override func stopLoading() {}
}

final class StatusHandlingTests: XCTestCase {
    private func client() -> APIClient {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [StubProtocol.self]
        return APIClient(baseURL: URL(string: "https://evals.example.com")!, token: "tok", session: URLSession(configuration: config))
    }

    func testWrongPasswordShowsTheServersMessageNotSessionExpired() async {
        // Found by the simulator UI test: a 401 from /auth/login was reported
        // as "your session has ended", which also signed the app out.
        StubProtocol.status = 401
        StubProtocol.body = Data(#"{"detail":"Incorrect email or password"}"#.utf8)
        do {
            _ = try await client().login(email: "a@example.com", password: "wrong")
            XCTFail("expected a throw")
        } catch {
            XCTAssertEqual(error as? APIError, .server(status: 401, detail: "Incorrect email or password"))
        }
    }

    func testA401OnAnyOtherRouteMeansTheSessionEnded() async {
        StubProtocol.status = 401
        StubProtocol.body = Data(#"{"detail":"Not signed in"}"#.utf8)
        do {
            _ = try await client().me()
            XCTFail("expected a throw")
        } catch {
            XCTAssertEqual(error as? APIError, .unauthorized)
        }
    }
}
