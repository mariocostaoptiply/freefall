import AppKit
import FreefallCore

/// Background-mode clicks and drags for Ghostty, through its AppleScript
/// dictionary (Ghostty 1.3+: `send mouse position` and `send mouse button`).
///
/// Ghostty ignores mouse events posted to its process, so a program in the
/// terminal (a TUI such as herdr) never saw a Background click. Its own
/// scripting delivers the click to the terminal like a real one, while the
/// user's pointer stays put and Ghostty may stay behind other apps.
///
/// The terminal is found by its window's title: the click goes through only
/// when exactly one Ghostty window has that title and its tab holds one
/// terminal (no splits), so it can never land in another terminal.
public enum GhosttyMouse {
    public static let bundleID = "com.mitchellh.ghostty"

    /// The terminal under a screen point: its window's title and the
    /// top-left of the terminal view in global points.
    public struct Target: Equatable, Sendable {
        public var windowTitle: String
        public var origin: CGPoint
        public init(windowTitle: String, origin: CGPoint) {
            self.windowTitle = windowTitle
            self.origin = origin
        }
    }

    /// Why a Ghostty click could not be made; `code` goes back to the brain.
    public struct Failure: Error, Equatable {
        public var code: String
        public var detail: String
    }

    /// Find the terminal view under `point` with Accessibility: the text
    /// area of a "Terminal pane", inside an AXWindow with a title.
    public static func locate(pid: pid_t, at point: CGPoint) -> Result<Target, Failure> {
        guard let hit = AXNode.application(pid: pid).element(at: point) else {
            return .failure(Failure(code: "terminal_mouse", detail: "no Ghostty element at the point"))
        }
        var node: AXNode? = hit
        var area: CGRect?
        var window: AXNode?
        for _ in 0..<12 {
            guard let n = node else { break }
            if area == nil, n.role == "AXTextArea", let f = n.frame, f.contains(point) { area = f }
            if n.role == "AXWindow" { window = n; break }
            node = n.parent
        }
        guard let area else {
            return .failure(Failure(code: "terminal_mouse", detail: "the point is not on a Ghostty terminal"))
        }
        guard let window, !window.title.isEmpty else {
            return .failure(Failure(code: "terminal_mouse", detail: "the Ghostty window has no title"))
        }
        if terminalPanes(in: window, depth: 0) > 1 {
            return .failure(Failure(code: "terminal_mouse", detail: "the Ghostty window is split"))
        }
        return .success(Target(windowTitle: window.title, origin: area.origin))
    }

    static func terminalPanes(in node: AXNode, depth: Int) -> Int {
        if node.role == "AXGroup" && node.label == "Terminal pane" { return 1 }
        guard depth < 6 else { return 0 }
        return node.children.reduce(0) { $0 + terminalPanes(in: $1, depth: depth + 1) }
    }

    /// The AppleScript for `events` (screen points) on `target`, or nil when
    /// the plan holds an event Ghostty's scripting cannot send (keys, scroll).
    public static func script(for events: [OSEvent], on target: Target) -> String? {
        var lines: [String] = []
        for e in events {
            switch e.kind {
            case .sleep:
                if e.ms > 0 { lines.append("delay \(seconds(e.ms))") }
            case .mouseMove, .mouseDrag, .mouseDown, .mouseUp:
                guard let x = e.x, let y = e.y else { return nil }
                let local = "x \(number(x - target.origin.x)) y \(number(y - target.origin.y))"
                lines.append("send mouse position \(local)\(modifiers(e.flags)) to t")
                if e.kind == .mouseDown || e.kind == .mouseUp {
                    let action = e.kind == .mouseDown ? "press" : "release"
                    lines.append("send mouse button \(button(e.button)) action \(action)\(modifiers(e.flags)) to t")
                }
            default:
                return nil
            }
        }
        guard !lines.isEmpty else { return nil }
        let title = quoted(target.windowTitle)
        return """
            tell application id "\(bundleID)"
            set ws to (every window whose name is \(title))
            if (count of ws) is not 1 then error "freefall: " & (count of ws) & " Ghostty windows have this title" number 9001
            set tb to selected tab of (item 1 of ws)
            if (count of terminals of tb) is not 1 then error "freefall: the Ghostty tab is split" number 9002
            set t to focused terminal of tb
            \(lines.joined(separator: "\n"))
            end tell
            """
    }

    /// Run a script with /usr/bin/osascript: (exit status, stderr).
    public static func osascript(_ source: String) -> (Int32, String) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        let input = Pipe(), errors = Pipe()
        p.standardInput = input
        p.standardOutput = FileHandle.nullDevice
        p.standardError = errors
        do { try p.run() } catch { return (-1, "\(error)") }
        input.fileHandleForWriting.write(Data(source.utf8))
        try? input.fileHandleForWriting.close()
        let deadline = Date().addingTimeInterval(10)
        while p.isRunning && Date() < deadline { usleep(10_000) }
        if p.isRunning {
            p.terminate()
            return (-1, "osascript timed out")
        }
        let err = String(data: errors.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        return (p.terminationStatus, err)
    }

    /// The brain's error code for a failed script: no Automation permission
    /// (-1743) gets its own, so the user can be told what to allow.
    public static func failureCode(stderr: String) -> String {
        stderr.contains("-1743") || stderr.contains("Not authorized") ? "terminal_automation" : "terminal_mouse"
    }

    static func button(_ b: MouseButton) -> String {
        switch b {
        case .left: return "left button"
        case .right: return "right button"
        case .middle: return "middle button"
        }
    }

    static func modifiers(_ flags: UInt64) -> String {
        let names: [(UInt64, String)] = [(0x20000, "shift"), (0x40000, "control"), (0x80000, "option"), (0x100000, "command")]
        let on = names.filter { flags & $0.0 != 0 }.map(\.1)
        return on.isEmpty ? "" : " modifiers \"\(on.joined(separator: ","))\""
    }

    static func number(_ v: Double) -> String { String(format: "%.1f", max(0, v)) }
    static func seconds(_ ms: Int) -> String { String(format: "%.3f", Double(ms) / 1000) }

    /// An AppleScript string literal.
    static func quoted(_ s: String) -> String {
        "\"" + s.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"") + "\""
    }
}
