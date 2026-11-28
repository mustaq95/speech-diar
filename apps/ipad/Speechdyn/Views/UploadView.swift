import SwiftUI
import UniformTypeIdentifiers
import SpeechdynKit

/// Pick an audio file, pick models, upload. Only models runnable on this server
/// can be selected; the rest are listed with the reason.
struct UploadView: View {
    let onUploaded: (Int) -> Void
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @State private var catalog: [ModelMetadata] = []
    @State private var selected: Set<String> = []
    @State private var file: URL?
    @State private var showPicker = false
    @State private var progress: Double?
    @State private var error: String?

    var body: some View {
        NavigationStack {
            Form {
                Section("Audio") {
                    Button {
                        showPicker = true
                    } label: {
                        Label(file?.lastPathComponent ?? "Choose an audio file", systemImage: "waveform")
                    }
                    .disabled(progress != nil)
                }
                Section {
                    ForEach(catalog) { meta in
                        Toggle(isOn: binding(for: meta.id)) {
                            VStack(alignment: .leading) {
                                Text(meta.name)
                                if !meta.runnable {
                                    Text("Not configured on this server").font(.caption).foregroundStyle(.secondary)
                                }
                            }
                        }
                        .disabled(!meta.runnable || progress != nil)
                    }
                } header: {
                    Text("Models")
                } footer: {
                    Text("\(selected.count) of \(catalog.count) will run.")
                }
                if let progress {
                    Section("Uploading") { ProgressView(value: progress) }
                }
                if let error {
                    Section { Text(error).foregroundStyle(.red) }
                }
            }
            .navigationTitle("Upload")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }.disabled(progress != nil)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Upload", action: upload).disabled(file == nil || selected.isEmpty || progress != nil)
                }
            }
            .fileImporter(isPresented: $showPicker, allowedContentTypes: [.audio]) { result in
                switch result {
                case let .success(url): file = url
                case let .failure(failure): error = failure.localizedDescription
                }
            }
            .task { await loadCatalog() }
            .interactiveDismissDisabled(progress != nil)
        }
    }

    private func binding(for id: String) -> Binding<Bool> {
        Binding(
            get: { selected.contains(id) },
            set: { on in if on { selected.insert(id) } else { selected.remove(id) } }
        )
    }

    private func loadCatalog() async {
        guard let client = model.client else { return }
        do {
            catalog = try await client.models()
            selected = Set(catalog.filter(\.runnable).map(\.id))
        } catch {
            self.error = model.message(for: error)
        }
    }

    private func upload() {
        guard let client = model.client, let file else { return }
        progress = 0
        error = nil
        let ids = catalog.filter { selected.contains($0.id) }.map(\.id)
        Task {
            // Files from the picker are security-scoped: access must be opened for the read.
            let scoped = file.startAccessingSecurityScopedResource()
            defer { if scoped { file.stopAccessingSecurityScopedResource() } }
            do {
                let ack = try await client.upload(fileURL: file, modelIds: ids) { fraction in
                    Task { @MainActor in progress = fraction }
                }
                onUploaded(ack.audioFileId)
                dismiss()
            } catch APIError.interrupted {
                progress = nil
                error = "The connection dropped during the upload. The server may already have it: check the list before uploading again."
            } catch {
                progress = nil
                self.error = model.message(for: error)
            }
        }
    }
}
