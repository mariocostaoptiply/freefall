import CoreGraphics
import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Background mode in Ghostty: a click posted to its process never reaches
/// the program inside (measured: a real click does). It was reported as done
/// (via ax-focus) and the planner clicked again and again. Now it is refused
/// before anything is posted, with a code the brain turns into a hint.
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

    @Test func aBackgroundClickInGhosttyIsRefusedAndPostsNothing() {
        let poster = RecordingPoster()
        let e = Executor(mode: .background, poster: poster)
        e.resolveOpen = { _ in .app(path: "/Applications/Ghostty.app") }
        e.performOpen = { _, _ in nil }
        e.runningPID = { _ in 4242 }
        e.bundleIDOf = { _ in "com.mitchellh.ghostty" }
        #expect(e.execute(.open(target: "Ghostty"), mapping: nil).ok)
        let m = Mapping(shotW: 1512, shotH: 982, display: DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 1512, heightPt: 982, scale: 1))
        let out = e.execute(Self.click, mapping: m)
        #expect(!out.ok)
        #expect(out.error == "terminal_mouse")
        #expect(poster.log.isEmpty, "nothing posted")
    }
}
