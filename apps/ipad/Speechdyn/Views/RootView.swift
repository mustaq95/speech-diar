import SwiftUI
import SpeechdynKit

/// Sidebar: the surface toggle and that surface's recordings. Detail: the
/// selected recording. The two surfaces never share a list, as on the web.
struct RootView: View {
    @Environment(AppModel.self) private var model
    @Environment(NetworkMonitor.self) private var network
    @State private var surface: Surface = .diarization
    @State private var recordings: [RecordingSummary] = []
    @State private var selection: RecordingSummary.ID?
    @State private var loading = false
    @State private var error: String?
    @State private var showUpload = false
    @State private var showSettings = false

    var body: some View {
        NavigationSplitView {
            List(selection: $selection) {
                Section {
                    Picker("Surface", selection: $surface) {
                        Text("Diarization").tag(Surface.diarization)
                        Text("Transcript").tag(Surface.transcript)
                    }
                    .pickerStyle(.segmented)
                    .listRowBackground(Color.clear)
                }
                if let error {
                    Section { ErrorRow(message: error, retry: { Task { await load() } }) }
                }
                Section(recordings.isEmpty ? "" : "\(recordings.count) recordings") {
                    ForEach(recordings) { RecordingRow(recording: $0) }
                }
            }
            .overlay {
                if recordings.isEmpty && !loading && error == nil {
                    ContentUnavailableView(
                        "No recordings yet",
                        systemImage: "waveform",
                        description: Text(surface == .diarization
                            ? "Upload audio to compare diarization models."
                            : "Transcript recordings are made on the web app for now.")
                    )
                }
            }
            .refreshable { await load() }
            .navigationTitle("Recordings")
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button { showSettings = true } label: { Image(systemName: "gearshape") }
                        .accessibilityLabel("Settings")
                }
                if surface == .diarization {
                    ToolbarItem(placement: .primaryAction) {
                        Button { showUpload = true } label: { Image(systemName: "plus") }
                            .accessibilityLabel("Upload audio")
                    }
                }
            }
            .safeAreaInset(edge: .top) {
                if !network.isOnline { OfflineBanner() }
            }
        } detail: {
            if let recording = recordings.first(where: { $0.id == selection }) {
                switch recording.surface {
                case .diarization: DiarizationDetailView(recording: recording).id(recording.id)
                case .transcript: TranscriptDetailView(recording: recording).id(recording.id)
                }
            } else {
                ContentUnavailableView("Select a recording", systemImage: "sidebar.left")
            }
        }
        .task(id: surface) {
            selection = nil
            await load()
        }
        // Coming back online: refresh rather than leave a stale error on screen.
        .onChange(of: network.isOnline) { _, online in
            if online && error != nil { Task { await load() } }
        }
        .sheet(isPresented: $showUpload) {
            UploadView { audioFileId in
                Task {
                    await load()
                    selection = audioFileId
                }
            }
        }
        .sheet(isPresented: $showSettings) { SettingsView() }
    }

    private func load() async {
        guard let client = model.client else { return }
        loading = true
        defer { loading = false }
        do {
            recordings = try await client.recordings(surface: surface)
            error = nil
        } catch {
            self.error = model.message(for: error)
        }
    }
}

struct RecordingRow: View {
    let recording: RecordingSummary

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(recording.filename).font(.headline).lineLimit(1)
            HStack(spacing: 10) {
                // `durationSec` is 0 for a script with no audio: that 0 is not a duration.
                if recording.hasAudio {
                    Text(Format.duration(recording.durationSec))
                } else {
                    Text("No audio yet")
                }
                switch recording.surface {
                case .diarization:
                    Text("\(recording.doneCount)/\(recording.modelCount) models")
                    if recording.failedCount > 0 {
                        Text("\(recording.failedCount) failed").foregroundStyle(.red)
                    }
                case .transcript:
                    if let wer = recording.bestWer {
                        Text("best WER \(Format.percent(wer))")
                    } else {
                        Text(recording.scored ? "scored" : "not scored")
                    }
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        .padding(.vertical, 2)
    }
}

struct OfflineBanner: View {
    var body: some View {
        Label("Offline. Showing what was last loaded.", systemImage: "wifi.slash")
            .font(.footnote.weight(.medium))
            .frame(maxWidth: .infinity)
            .padding(8)
            .background(.orange.opacity(0.2))
    }
}

struct ErrorRow: View {
    let message: String
    let retry: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label(message, systemImage: "exclamationmark.triangle").foregroundStyle(.red)
            Button("Try again", action: retry)
        }
    }
}

enum Format {
    static func duration(_ seconds: Double) -> String {
        let total = Int(seconds.rounded())
        return total >= 3600
            ? String(format: "%d:%02d:%02d", total / 3600, total / 60 % 60, total % 60)
            : String(format: "%d:%02d", total / 60, total % 60)
    }

    static func percent(_ rate: Double) -> String {
        String(format: "%.1f%%", rate * 100)
    }
}
