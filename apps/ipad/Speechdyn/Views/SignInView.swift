import SwiftUI
import SpeechdynKit

struct SignInView: View {
    @Environment(AppModel.self) private var model
    @Environment(NetworkMonitor.self) private var network
    @State private var email = ""
    @State private var password = ""
    @State private var busy = false
    @State private var error: String?

    var body: some View {
        @Bindable var model = model
        NavigationStack {
            Form {
                Section {
                    TextField("https://evals.example.com", text: $model.serverAddress)
                        .keyboardType(.URL)
                        .textContentType(.URL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                } header: {
                    Text("Server")
                } footer: {
                    Text("The address of your Speechdyn API.")
                }
                Section("Account") {
                    TextField("Email", text: $email)
                        .keyboardType(.emailAddress)
                        .textContentType(.username)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    SecureField("Password", text: $password)
                        .textContentType(.password)
                        .onSubmit(submit)
                }
                if !network.isOnline {
                    Section { Label("This iPad is offline.", systemImage: "wifi.slash").foregroundStyle(.orange) }
                }
                if let error {
                    Section { Text(error).foregroundStyle(.red) }
                }
                Section {
                    Button(action: submit) {
                        HStack {
                            Text(busy ? "Signing in…" : "Sign in")
                            if busy { Spacer(); ProgressView() }
                        }
                    }
                    .disabled(busy || email.isEmpty || password.isEmpty || model.serverAddress.isEmpty)
                }
            }
            .frame(maxWidth: 560)
            .frame(maxWidth: .infinity)
            .navigationTitle("Speechdyn")
        }
    }

    private func submit() {
        guard !busy else { return }
        busy = true
        error = nil
        Task {
            do {
                try await model.signIn(email: email, password: password)
            } catch {
                self.error = model.message(for: error)
            }
            busy = false
        }
    }
}
