import Foundation

// Swift mirror of the wire contract (packages/shared_contracts/schemas.py).
// Only the fields this app reads; Codable ignores the rest. The wire is
// camelCase, so property names match it and no key strategy is needed.
// Timestamps stay String: Python's isoformat (microseconds, +00:00) is not
// what JSONDecoder's .iso8601 strategy accepts, and nothing here does date math.

public enum Surface: String, Codable, CaseIterable, Identifiable, Sendable {
    case diarization, transcript
    public var id: String { rawValue }
}

public enum RunStatus: String, Codable, Sendable {
    case queued, running, done, failed
}

public struct AuthUser: Codable, Equatable, Sendable {
    public let id: Int
    public let email: String

    // Memberwise inits are internal; the app rebuilds this from stored values.
    public init(id: Int, email: String) {
        self.id = id
        self.email = email
    }
}

public struct LoginResponse: Codable, Sendable {
    public let token: String
    public let user: AuthUser
}

public struct ModelMetadata: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let short: String
    public let description: String
    public let available: Bool
    public let configured: Bool

    /// Runnable on this server: implemented AND configured. Same rule the web app uses.
    public var runnable: Bool { available && configured }
}

public struct RecordingSummary: Codable, Identifiable, Equatable, Sendable {
    public let audioFileId: Int
    public let surface: Surface
    public let filename: String
    public let durationSec: Double
    public let createdAt: String
    public let hasAudio: Bool
    public let modelCount: Int
    public let speakerCount: Int
    public let doneCount: Int
    public let failedCount: Int
    public let engineCount: Int
    public let scored: Bool
    public let bestWer: Double?
    public let ttsCount: Int

    public var id: Int { audioFileId }
}

public struct DiarizationSegment: Codable, Equatable, Sendable {
    /// Zero-based speaker index.
    public let spk: Int
    /// Start and end, seconds from the start of the audio.
    public let s: Double
    public let e: Double
}

public struct DiarizationModelRun: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let short: String
    public let description: String
    public let segs: [DiarizationSegment]
    public let numSpk: Int
    public let status: RunStatus?
    public let error: String?
    public let processingMs: Int?
}

public struct DiarizationEvaluation: Codable, Equatable, Sendable {
    public let audioFileId: Int
    public let durationSec: Double
    public let models: [DiarizationModelRun]

    /// Still worth polling: some model has not finished.
    public var inFlight: Bool {
        models.contains { $0.status == .queued || $0.status == .running }
    }
}

public struct QueuedModel: Codable, Equatable, Sendable {
    public let id: String
    public let status: RunStatus
}

public struct UploadAck: Codable, Equatable, Sendable {
    public let audioFileId: Int
    public let models: [QueuedModel]
}

public struct TranscriptMetrics: Codable, Equatable, Sendable {
    public let wer: Double
    public let cer: Double
    public let werRaw: Double
    public let cerRaw: Double
    /// The tokenized reference count every WER divides by. Report this one,
    /// not `TranscriptReference.wordCount` (see CLAUDE.md).
    public let refWordCount: Int
    public let subCount: Int
    public let delCount: Int
    public let insCount: Int
    public let rtf: Double?
}

public struct TranscriptRun: Codable, Equatable, Sendable {
    public let audioFileId: Int
    public let status: RunStatus
    public let asrId: String
    public let asrName: String
    public let text: String
    public let error: String?
    public let source: String
    /// "stream" | "chunks" | "file". Every rate must be labelled with it.
    public let transport: String?
    public let metrics: TranscriptMetrics?
}

public struct TranscriptReference: Codable, Equatable, Sendable {
    public let audioFileId: Int
    public let source: String
    public let text: String
    public let wordCount: Int
}
