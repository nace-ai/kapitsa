// Incremental Server-Sent Events parser: bytes in, frames out. Accepts \n, \r\n and a lone \r as line ends, joins
// several `data:` lines with \n, ignores comment lines (": keepalive") and unknown fields, and keeps a partial line
// (even half a UTF-8 sequence) until the rest arrives.
import Foundation

struct SSEFrame: Equatable, Sendable {
    var id: String?
    var event: String?
    var data: String
}

struct SSEParser {
    private var line: [UInt8] = []
    private var skipLF = false              // the last byte was \r: a \n right after it belongs to the same line end
    private var id: String?
    private var event: String?
    private var data: [String] = []

    /// Feeds bytes; returns the frames they completed.
    mutating func feed<S: Sequence>(_ bytes: S) -> [SSEFrame] where S.Element == UInt8 {
        var out: [SSEFrame] = []
        for b in bytes { feed(byte: b, into: &out) }
        return out
    }

    /// The connection ended: a last line without its newline still counts; an unfinished frame is dropped, as the spec says.
    mutating func finish() -> [SSEFrame] {
        var out: [SSEFrame] = []
        if !line.isEmpty { endLine(into: &out) }
        reset()
        return out
    }

    private mutating func feed(byte b: UInt8, into out: inout [SSEFrame]) {
        if skipLF {
            skipLF = false
            if b == 0x0A { return }
        }
        switch b {
        case 0x0A: endLine(into: &out)
        case 0x0D: skipLF = true; endLine(into: &out)
        default: line.append(b)
        }
    }

    private mutating func endLine(into out: inout [SSEFrame]) {
        let text = String(decoding: line, as: UTF8.self)
        line.removeAll(keepingCapacity: true)
        if text.isEmpty {                   // a blank line dispatches the frame
            if !data.isEmpty { out.append(SSEFrame(id: id, event: event, data: data.joined(separator: "\n"))) }
            reset()
            return
        }
        if text.hasPrefix(":") { return }
        let name: Substring, value: Substring
        if let colon = text.firstIndex(of: ":") {
            name = text[..<colon]
            var rest = text[text.index(after: colon)...]
            if rest.hasPrefix(" ") { rest = rest.dropFirst() }
            value = rest
        } else {
            name = text[...]; value = ""
        }
        switch name {
        case "data": data.append(String(value))
        case "event": event = String(value)
        case "id": if !value.contains("\0") { id = String(value) }
        default: break
        }
    }

    private mutating func reset() { id = nil; event = nil; data.removeAll(keepingCapacity: true) }
}
