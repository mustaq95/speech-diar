import XCTest

/// Drives the real app in the iPad simulator against a real API seeded by
/// `scripts/ipad_ui_seed.py` (see .github/workflows/ipad.yml). Every step
/// attaches a screenshot, exported as a CI artifact.
///
/// Credentials and server come from the test runner's environment
/// (xcodebuild forwards `TEST_RUNNER_<NAME>` as `<NAME>`).
final class SpeechdynUITests: XCTestCase {
    private var app: XCUIApplication!
    private let env = ProcessInfo.processInfo.environment
    private var email: String { env["UI_TEST_EMAIL"] ?? "ui@example.com" }
    private var password: String { env["UI_TEST_PASSWORD"] ?? "ui-test-password" }

    override func setUp() {
        continueAfterFailure = false
        XCUIDevice.shared.orientation = .landscapeLeft  // sidebar and detail side by side
        app = XCUIApplication()
        // `-key value` launch arguments land in UserDefaults, which is where the app reads the server address.
        app.launchArguments += ["-serverAddress", env["UI_TEST_SERVER"] ?? "http://localhost:8010"]
        app.launch()
        signOutIfSignedIn()
    }

    func testWrongPasswordIsRefused() {
        signIn(password: "definitely-not-it")
        XCTAssertTrue(element(containing: "Incorrect email or password").waitForExistence(timeout: 15))
        snapshot("01 wrong password")
        XCTAssertTrue(app.buttons["Sign in"].exists, "still on the sign-in screen")
    }

    func testBrowseBothSurfacesThenSignOut() {
        snapshot("02 sign in")
        signIn(password: password)

        // Diarization: the list, then the timeline with every model's own result.
        let call = app.staticTexts["board_meeting.wav"]
        XCTAssertTrue(call.waitForExistence(timeout: 20), "the seeded diarization recording is listed")
        XCTAssertTrue(element(containing: "1 failed").exists)
        snapshot("03 diarization list")
        call.tap()
        XCTAssertTrue(element(containing: "3 speakers · 4 segments").waitForExistence(timeout: 15), "DiariZen's run, unmerged")
        XCTAssertTrue(element(containing: "2 speakers · 3 segments").exists, "NeMo's run")
        XCTAssertTrue(element(containing: "AZURE_SPEECH_KEY").exists, "a failed model shows why")
        snapshot("04 diarization timeline")
        app.buttons["Zoom in"].tap()
        XCTAssertTrue(app.staticTexts["2×"].waitForExistence(timeout: 5))
        snapshot("05 zoomed timeline")

        // Transcript: the other surface has its own list.
        app.buttons["Transcript"].tap()
        let read = app.staticTexts["recording_ui_seed"]
        XCTAssertTrue(read.waitForExistence(timeout: 15))
        XCTAssertFalse(app.staticTexts["board_meeting.wav"].exists, "surfaces never share a list")
        snapshot("06 transcript list")
        read.tap()
        XCTAssertTrue(element(containing: "TryHamsa").waitForExistence(timeout: 15))
        XCTAssertTrue(element(containing: "Transport: stream").exists, "every rate carries its transport")
        XCTAssertTrue(element(containing: "10.0%").exists, "normalized WER")
        XCTAssertTrue(element(containing: "Welcome to the quarterly review").exists, "the reference script")
        snapshot("07 transcript scores")

        // Sign out returns to the sign-in screen.
        app.buttons["Settings"].tap()
        app.buttons["Sign out"].tap()
        XCTAssertTrue(app.buttons["Sign in"].waitForExistence(timeout: 10))
        snapshot("08 signed out")
    }

    // MARK: - Helpers

    private func signIn(password: String) {
        let emailField = app.textFields["Email"]
        XCTAssertTrue(emailField.waitForExistence(timeout: 15))
        emailField.tap()
        emailField.typeText(email)
        let passwordField = app.secureTextFields["Password"]
        passwordField.tap()
        passwordField.typeText(password)
        app.buttons["Sign in"].tap()
    }

    private func signOutIfSignedIn() {
        let settings = app.buttons["Settings"]
        guard settings.waitForExistence(timeout: 3) else { return }
        settings.tap()
        app.buttons["Sign out"].tap()
        _ = app.buttons["Sign in"].waitForExistence(timeout: 10)
    }

    private func element(containing text: String) -> XCUIElement {
        app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS %@", text)).firstMatch
    }

    private func snapshot(_ name: String) {
        let attachment = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }
}
