import AVFoundation
import SwiftUI
import SpeechdynKit

/// Every model's segments on one shared timeline, exactly as each engine
/// reported them: one bar per segment, never merged, gaps kept.
struct DiarizationDetailView: View {
    let recording: RecordingSummary
    @Environment(AppModel.self) private var model
    @State private var evaluation: DiarizationEvaluation?
    @State private var error: String?
    @State private var zoom: Double = 1
    @State private var player = AudioPlayback()

    /// Matches the web app's poll interval default.
    private let pollInterval: Duration = .milliseconds(1500)

    var body: some View {
        Group {
            if let evaluation {
                ScrollView(.vertical) {
                    VStack(alignment: .leading, spacing: 16) {
                        header(evaluation)
                        PlaybackBar(player: player, duration: evaluation.durationSec, load: loadAudio)
                        Timeline(evaluation: evaluation, zoom: zoom, playhead: player.currentTime) { time in
                            player.seek(to: time)
                        }
                    }
                    .padding()
                }
            } else if let error {
                ErrorRow(message: error) { Task { await poll() } }.padding()
            } else {
                ProgressView()
            }
        }
        .navigationTitle(recording.filename)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Button { zoom = max(1, zoom / 2) } label: { Image(systemName: "minus.magnifyingglass") }
                    .disabled(zoom <= 1).accessibilityLabel("Zoom out")
                Text("\(Int(zoom))×").monospacedDigit().foregroundStyle(.secondary)
                Button { zoom = min(64, zoom * 2) } label: { Image(systemName: "plus.magnifyingglass") }
                    .disabled(zoom >= 64).accessibilityLabel("Zoom in")
            }
        }
        .task { await poll() }
        .onDisappear { player.stop() }
    }

    private func header(_ evaluation: DiarizationEvaluation) -> some View {
        HStack(spacing: 16) {
            Label(Format.duration(evaluation.durationSec), systemImage: "clock")
            Label("\(evaluation.models.count) models", systemImage: "square.stack.3d.up")
            let done = evaluation.models.filter { $0.status == .done }.count
            Label("\(done) done", systemImage: "checkmark.circle")
            if evaluation.inFlight { ProgressView().controlSize(.small) }
        }
        .font(.subheadline)
        .foregroundStyle(.secondary)
    }

    /// Loads, then keeps polling while any model is queued or running. A read
    /// failure while polling keeps the last good data on screen.
    private func poll() async {
        guard let client = model.client else { return }
        while !Task.isCancelled {
            do {
                let latest = try await client.evaluation(id: recording.audioFileId)
                evaluation = latest
                error = nil
                if !latest.inFlight { return }
            } catch {
                let message = model.message(for: error)
                if evaluation == nil { self.error = message; return }
            }
            try? await Task.sleep(for: pollInterval)
        }
    }

    private func loadAudio() async throws {
        guard let client = model.client else { return }
        let file = try await client.downloadAudio(id: recording.audioFileId)
        try player.load(file)
    }
}

// MARK: - Timeline

private let speakerColors: [Color] = [
    "#4C9AFF", "#F5A623", "#2DD4BF", "#F471B5", "#A3E635",
    "#B57BFF", "#FF6B6B", "#22D3EE", "#FACC15", "#34D399",
    "#E879F9", "#FB923C", "#38BDF8", "#C084FC", "#4ADE80",
].map(Color.init(hex:))

func speakerColor(_ index: Int) -> Color { speakerColors[index % speakerColors.count] }

private struct Timeline: View {
    let evaluation: DiarizationEvaluation
    let zoom: Double
    let playhead: Double
    let onSeek: (Double) -> Void

    private let labelWidth: CGFloat = 170
    private let rowHeight: CGFloat = 44

    var body: some View {
        HStack(alignment: .top, spacing: 0) {
            VStack(alignment: .leading, spacing: 0) {
                ForEach(evaluation.models) { run in
                    ModelLabel(run: run).frame(width: labelWidth, height: rowHeight, alignment: .leading)
                }
            }
            GeometryReader { geometry in
                let width = max(geometry.size.width, geometry.size.width * zoom)
                ScrollView(.horizontal) {
                    ZStack(alignment: .topLeading) {
                        VStack(spacing: 0) {
                            ForEach(evaluation.models) { run in
                                SegmentLane(run: run, duration: evaluation.durationSec)
                                    .frame(width: width, height: rowHeight)
                            }
                        }
                        if evaluation.durationSec > 0 {
                            Rectangle()
                                .fill(Color.accentColor)
                                .frame(width: 2, height: rowHeight * CGFloat(evaluation.models.count))
                                .offset(x: width * playhead / evaluation.durationSec)
                                .allowsHitTesting(false)
                        }
                    }
                    .contentShape(Rectangle())
                    .onTapGesture { location in
                        guard evaluation.durationSec > 0 else { return }
                        onSeek(max(0, min(1, location.x / width)) * evaluation.durationSec)
                    }
                }
            }
            .frame(height: rowHeight * CGFloat(evaluation.models.count))
        }
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 10))
    }
}

private struct ModelLabel: View {
    let run: DiarizationModelRun

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(run.short).font(.subheadline.weight(.semibold)).lineLimit(1)
            Group {
                switch run.status {
                case .done?: Text("\(run.numSpk) speakers · \(run.segs.count) segments")
                case .failed?: Text(run.error ?? "Failed").foregroundStyle(.red)
                case .running?: Text("Running…")
                case .queued?: Text("Queued")
                case nil: Text("No status")
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .lineLimit(1)
        }
        .padding(.horizontal, 12)
        .accessibilityElement(children: .combine)
    }
}

private struct SegmentLane: View {
    let run: DiarizationModelRun
    let duration: Double

    var body: some View {
        Canvas { context, size in
            guard duration > 0 else { return }
            for segment in run.segs {
                let x = size.width * segment.s / duration
                let w = max(1, size.width * (segment.e - segment.s) / duration)
                let rect = CGRect(x: x, y: 8, width: w, height: size.height - 16)
                context.fill(Path(roundedRect: rect, cornerRadius: 3), with: .color(speakerColor(segment.spk).opacity(0.85)))
            }
        }
        .overlay(alignment: .bottom) { Divider() }
        .accessibilityLabel("\(run.name): \(run.segs.count) segments")
    }
}

// MARK: - Playback

/// Plays the downloaded recording. `currentTime` is refreshed while playing,
/// so the playhead is the player's real position.
@MainActor
@Observable
final class AudioPlayback {
    private(set) var isLoaded = false
    private(set) var isPlaying = false
    private(set) var currentTime: Double = 0
    private var player: AVAudioPlayer?
    private var ticker: Task<Void, Never>?

    func load(_ file: URL) throws {
        try AVAudioSession.sharedInstance().setCategory(.playback)
        player = try AVAudioPlayer(contentsOf: file)
        player?.prepareToPlay()
        isLoaded = true
    }

    func toggle() {
        guard let player else { return }
        if player.isPlaying {
            player.pause()
            isPlaying = false
            ticker?.cancel()
        } else {
            try? AVAudioSession.sharedInstance().setActive(true)
            player.play()
            isPlaying = true
            ticker = Task { [weak self] in
                while !Task.isCancelled {
                    guard let self, let player = self.player else { return }
                    self.currentTime = player.currentTime
                    if !player.isPlaying { self.isPlaying = false; return }
                    try? await Task.sleep(for: .milliseconds(50))
                }
            }
        }
    }

    func seek(to time: Double) {
        player?.currentTime = time
        currentTime = time
    }

    func stop() {
        ticker?.cancel()
        player?.stop()
        isPlaying = false
    }
}

private struct PlaybackBar: View {
    let player: AudioPlayback
    let duration: Double
    let load: () async throws -> Void
    @Environment(AppModel.self) private var model
    @State private var loading = false
    @State private var error: String?

    var body: some View {
        HStack(spacing: 14) {
            if player.isLoaded {
                Button { player.toggle() } label: {
                    Image(systemName: player.isPlaying ? "pause.circle.fill" : "play.circle.fill").font(.system(size: 40))
                }
                .accessibilityLabel(player.isPlaying ? "Pause" : "Play")
                Text("\(Format.duration(player.currentTime)) / \(Format.duration(duration))")
                    .monospacedDigit()
            } else {
                Button {
                    loading = true
                    error = nil
                    Task {
                        do { try await load() } catch { self.error = model.message(for: error) }
                        loading = false
                    }
                } label: {
                    Label(loading ? "Downloading audio…" : "Load audio", systemImage: "arrow.down.circle")
                }
                .disabled(loading)
                if let error { Text(error).foregroundStyle(.red).font(.footnote) }
            }
            Spacer()
        }
        .buttonStyle(.borderless)
    }
}

private extension Color {
    init(hex: String) {
        let value = UInt64(hex.dropFirst(), radix: 16) ?? 0
        self.init(red: Double((value >> 16) & 0xFF) / 255, green: Double((value >> 8) & 0xFF) / 255, blue: Double(value & 0xFF) / 255)
    }
}
