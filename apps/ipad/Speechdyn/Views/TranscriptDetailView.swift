import SwiftUI
import SpeechdynKit

/// A read-aloud recording: its reference script and how each engine scored.
/// Every rate carries the transport that produced it, as on the web: these
/// measure two pipelines, not two models in the abstract.
struct TranscriptDetailView: View {
    let recording: RecordingSummary
    @Environment(AppModel.self) private var model
    @State private var reference: TranscriptReference?
    @State private var runs: [TranscriptRun] = []
    @State private var loaded = false
    @State private var error: String?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                if let error {
                    ErrorRow(message: error) { Task { await load() } }
                } else if !loaded {
                    ProgressView().frame(maxWidth: .infinity)
                } else {
                    referenceSection
                    if runs.isEmpty {
                        Text(recording.hasAudio ? "No engine has transcribed this recording." : "Not recorded yet. Record it on the web app.")
                            .foregroundStyle(.secondary)
                    } else {
                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 320), spacing: 16)], spacing: 16) {
                            // Not keyed by asrId: one engine can have both a live and a batch run.
                            ForEach(Array(runs.enumerated()), id: \.offset) { EngineCard(run: $0.element) }
                        }
                    }
                }
            }
            .padding()
        }
        .navigationTitle(recording.filename)
        .navigationBarTitleDisplayMode(.inline)
        .refreshable { await load() }
        .task { await load() }
    }

    @ViewBuilder private var referenceSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Reference").font(.headline)
            if let reference {
                Text(reference.text)
                    .font(.body)
                    .lineSpacing(6)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding()
                    .background(.background.secondary, in: RoundedRectangle(cornerRadius: 10))
            } else {
                Text("No reference script for this recording.").foregroundStyle(.secondary)
            }
        }
    }

    private func load() async {
        guard let client = model.client else { return }
        do {
            async let referenceRead = client.reference(id: recording.audioFileId)
            async let runsRead = client.transcripts(id: recording.audioFileId)
            (reference, runs) = try await (referenceRead, runsRead)
            error = nil
            loaded = true
        } catch {
            self.error = model.message(for: error)
        }
    }
}

private struct EngineCard: View {
    let run: TranscriptRun

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text(run.asrName).font(.headline)
                Spacer()
                if let transport = run.transport {
                    Text(transport.uppercased())
                        .font(.caption2.weight(.bold))
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(.tint.opacity(0.2), in: Capsule())
                        .accessibilityLabel("Transport: \(transport)")
                }
            }
            switch run.status {
            case .failed:
                Text(run.error ?? "Failed").foregroundStyle(.red)
            case .queued, .running:
                Label("Transcribing…", systemImage: "hourglass")
            case .done:
                if let metrics = run.metrics {
                    Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 6) {
                        GridRow {
                            Text("")
                            Text("Normalized").font(.caption).foregroundStyle(.secondary)
                            Text("Raw").font(.caption).foregroundStyle(.secondary)
                        }
                        GridRow {
                            Text("WER")
                            Text(Format.percent(metrics.wer)).monospacedDigit()
                            Text(Format.percent(metrics.werRaw)).monospacedDigit()
                        }
                        GridRow {
                            Text("CER")
                            Text(Format.percent(metrics.cer)).monospacedDigit()
                            Text(Format.percent(metrics.cerRaw)).monospacedDigit()
                        }
                    }
                    Text("\(metrics.subCount) substituted · \(metrics.delCount) deleted · \(metrics.insCount) inserted of \(metrics.refWordCount) reference words")
                        .font(.caption).foregroundStyle(.secondary)
                    // A streaming engine consumes audio at 1x, so it has no RTF to report.
                    if let rtf = metrics.rtf {
                        Text(String(format: "RTF %.2f", rtf)).font(.caption).foregroundStyle(.secondary)
                    }
                } else {
                    Text("Not scored: no reference.").foregroundStyle(.secondary)
                }
                if !run.text.isEmpty {
                    Text(run.text).font(.callout).textSelection(.enabled).lineLimit(8)
                }
            }
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 12))
    }
}
