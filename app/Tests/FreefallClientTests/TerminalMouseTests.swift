import CoreGraphics
import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Background mode in Ghostty: a click posted to its process never reaches
/// the program inside (measured: a real click does). It was reported as done
/// (via ax-focus) and the planner clicked again and again. Now it goes through
/// Ghostty's AppleScript `send mouse` commands, at the terminal's own
/// coordinates; when the terminal cannot be pinned down, nothing is sent and
/// the brain gets a code it turns into a hint.
@Suite struct TerminalMouseTests {
    static let click = Command.click(x: 120, y: 80, button: .left, count: 1)

    @Test func ghosttyDropsClicksAndDragsOnly() {
        let ghostty = "com.mitchellh.ghostty"
        #expect(Executor.dropsBackgroundMouse(Self.click, bundleID: ghostty))
        #expect(Executor.dropsBackgroundMouse(.drag(x1: 1, y1: 1, x2: 9, y2: 9), bundleID: "COM.MITCHELLH.GHOSTTY"))
        #expect(!Executor.dropsBackgroundMouse(.press(keys: ["enter"]), bundleID: ghostty), "keys still go")
        #expect(!Executor.dropsBackgroundMouse(.type(text: "ls"), bundleID: ghostty))
        #expect(!Executor.dropsBackgroundMouse(Self.click, bundleID: "com.apple.Safari"))
        #expect(!Executor.dropsBackgroundMouse(Self.click, bundleID: nil))
    }

    static let target = GhosttyMouse.Target(windowTitle: "Herdr", origin: CGPoint(x: 0, y: 65))

    func ghosttyExecutor(_ poster: RecordingPoster) -> Executor {
        let e = Executor(mode: .background, poster: poster)
        e.resolveOpen = { _ in .app(path: "/Applications/Ghostty.app") }
        e.performOpen = { _, _ in nil }
        e.runningPID = { _ in 4242 }
        e.bundleIDOf = { _ in "com.mitchellh.ghostty" }
        #expect(e.execute(.open(target: "Ghostty"), mapping: nil).ok)
        return e
    }

    static let mapping = Mapping(shotW: 1512, shotH: 982, display: DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 1512, heightPt: 982, scale: 1))

    @Test func aBackgroundClickInGhosttyGoesThroughItsScripting() {
        let poster = RecordingPoster()
        let e = ghosttyExecutor(poster)
        var located: CGPoint?
        e.locateGhostty = { _, p in located = p; return .success(Self.target) }
        var scripts: [String] = []
        e.runAppleScript = { scripts.append($0); return (0, "") }
        let out = e.execute(Self.click, mapping: Self.mapping)
        #expect(out.ok)
        #expect(out.via == "ghostty-script")
        #expect(poster.log.isEmpty, "no event is posted to the process")
        #expect(located == CGPoint(x: 120.5, y: 80.5), "the pixel centre")
        let script = try! #require(scripts.first)
        #expect(script.contains("every window whose name is \"Herdr\""))
        #expect(script.contains("send mouse position x 120.5 y 15.5 to t"), "terminal coordinates: screen point minus the view's origin")
        #expect(script.contains("send mouse button left button action press to t"))
        #expect(script.contains("send mouse button left button action release to t"))
    }

    @Test func anUnpinnedTerminalSendsNothing() {
        let poster = RecordingPoster()
        let e = ghosttyExecutor(poster)
        e.locateGhostty = { _, _ in .failure(GhosttyMouse.Failure(code: "terminal_mouse", detail: "split")) }
        var ran = false
        e.runAppleScript = { _ in ran = true; return (0, "") }
        let out = e.execute(Self.click, mapping: Self.mapping)
        #expect(!out.ok && out.error == "terminal_mouse")
        #expect(!ran && poster.log.isEmpty)
    }

    @Test func noAutomationPermissionHasItsOwnCode() {
        let poster = RecordingPoster()
        let e = ghosttyExecutor(poster)
        e.locateGhostty = { _, _ in .success(Self.target) }
        e.runAppleScript = { _ in (1, "execution error: Not authorized to send Apple events to Ghostty. (-1743)") }
        let out = e.execute(Self.click, mapping: Self.mapping)
        #expect(!out.ok && out.error == "terminal_automation")
    }

    @Test func theScriptCarriesDragsModifiersAndRightClicks() {
        let t = GhosttyMouse.Target(windowTitle: "say \"hi\" \\ there", origin: CGPoint(x: 10, y: 20))
        let down = OSEvent(.mouseDown, x: 110, y: 220, button: .right, flags: 0x20000 | 0x100000)
        let pause = OSEvent(.sleep, ms: 40)
        let drag = OSEvent(.mouseDrag, x: 150, y: 220)
        let up = OSEvent(.mouseUp, x: 150, y: 220, button: .right)
        let s = try! #require(GhosttyMouse.script(for: [down, pause, drag, up], on: t))
        #expect(s.contains("whose name is \"say \\\"hi\\\" \\\\ there\""), "the title is an escaped AppleScript string")
        #expect(s.contains("send mouse position x 100.0 y 200.0 modifiers \"shift,command\" to t"))
        #expect(s.contains("send mouse button right button action press modifiers \"shift,command\" to t"))
        #expect(s.contains("delay 0.040"))
        #expect(s.contains("send mouse position x 140.0 y 200.0 to t"))
        #expect(s.contains("send mouse button right button action release to t"))
        let key = OSEvent(.keyDown, key: "a")
        #expect(GhosttyMouse.script(for: [key], on: t) == nil, "keys are not mouse commands")
    }
}
