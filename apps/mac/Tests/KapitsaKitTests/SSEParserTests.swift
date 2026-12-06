import XCTest
@testable import KapitsaKit

final class SSEParserTests: XCTestCase {
    private func parse(_ text: String, chunk: Int? = nil) -> [SSEFrame] {
        var p = SSEParser(); var out: [SSEFrame] = []
        let bytes = Array(text.utf8)
        let size = chunk ?? max(bytes.count, 1)
        for i in stride(from: 0, to: bytes.count, by: size) { out += p.feed(bytes[i..<min(i + size, bytes.count)]) }
        return out + p.finish()
    }

    func testFieldsAndFrames() {
        let f = parse("id: a.1\nevent: log\ndata: {\"x\":1}\n\ndata: second\n\n")
        XCTAssertEqual(f, [SSEFrame(id: "a.1", event: "log", data: "{\"x\":1}"), SSEFrame(id: nil, event: nil, data: "second")])
    }

    func testCRLFAndLoneCR() {
        XCTAssertEqual(parse("event: e\r\ndata: 1\r\n\r\n").map(\.data), ["1"])
        XCTAssertEqual(parse("data: 1\r\rdata: 2\r\r").map(\.data), ["1", "2"])
        XCTAssertEqual(parse("data: 1\r\n\r\ndata: 2\n\n").map(\.data), ["1", "2"])
    }

    func testMultiLineDataJoinsWithNewline() {
        XCTAssertEqual(parse("data: a\ndata: b\ndata\n\n").map(\.data), ["a\nb\n"])
    }

    func testCommentsAndUnknownFieldsAreIgnored() {
        let f = parse(": keepalive\n\nretry: 100\n: more\nid: 7\ndata: x\n\n")
        XCTAssertEqual(f, [SSEFrame(id: "7", event: nil, data: "x")])
    }

    func testOnlyOneLeadingSpaceIsDropped() {
        XCTAssertEqual(parse("data:  two\n\n").map(\.data), [" two"])
        XCTAssertEqual(parse("data:none\n\n").map(\.data), ["none"])
    }

    func testFrameWithoutDataIsNotDispatchedAndDoesNotLeak() {
        XCTAssertEqual(parse("id: 1\nevent: x\n\ndata: y\n\n"), [SSEFrame(id: nil, event: nil, data: "y")])
    }

    func testEveryChunkSizeGivesTheSameFrames() {
        let text = "id: 1\r\nevent: a\r\ndata: 你好，世界\r\n\r\n: keepalive\n\nid: 2\ndata: x\ndata: y\n\n"
        let whole = parse(text)
        XCTAssertEqual(whole.count, 2)
        for size in 1...text.utf8.count { XCTAssertEqual(parse(text, chunk: size), whole, "chunk \(size)") }
    }

    func testLastLineWithoutNewlineIsKeptButUnfinishedFrameIsDropped() {
        var p = SSEParser()
        XCTAssertTrue(p.feed(Array("data: partial".utf8)).isEmpty)
        XCTAssertTrue(p.finish().isEmpty)
    }
}
