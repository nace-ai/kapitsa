import XCTest
@testable import KapitsaKit

/// A URLProtocol that answers from a closure, records what it was sent, and can leave a stream open.
final class MockURLProtocol: URLProtocol, @unchecked Sendable {
    struct Reply {
        var status = 200
        var headers: [String: String] = [:]
        var chunks: [Data] = []
        var failure: URLError?
        var keepOpen = false                // after the chunks, neither finish nor fail: a stream the client must cancel
        static func sse(_ text: String, chunk: Int? = nil) -> Reply {
            let bytes = Array(text.utf8)
            let size = chunk ?? bytes.count
            let parts = stride(from: 0, to: max(bytes.count, 1), by: max(size, 1)).map { Data(bytes[$0..<min($0 + size, bytes.count)]) }
            return Reply(headers: ["Content-Type": "text/event-stream"], chunks: parts)
        }
        static func json(_ text: String, status: Int = 200) -> Reply {
            Reply(status: status, headers: ["Content-Type": "application/json"], chunks: [Data(text.utf8)])
        }
    }
    struct Captured { var request: URLRequest; var body: Data }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var handler: (@Sendable (URLRequest) -> Reply)?
    nonisolated(unsafe) private static var captured: [Captured] = []
    nonisolated(unsafe) private static var stopCount = 0

    static func install(_ handler: @escaping @Sendable (URLRequest) -> Reply) {
        lock.lock(); defer { lock.unlock() }
        self.handler = handler; captured = []; stopCount = 0
    }
    static func reply(_ reply: Reply) { install { _ in reply } }
    static var requests: [Captured] { lock.lock(); defer { lock.unlock() }; return captured }
    static var stopped: Int { lock.lock(); defer { lock.unlock() }; return stopCount }

    static func session() -> URLSession { makeSession { $0.protocolClasses = [MockURLProtocol.self] } }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let body = Self.readBody(request)
        Self.lock.lock()
        Self.captured.append(Captured(request: request, body: body))
        let handler = Self.handler
        Self.lock.unlock()
        let reply = handler?(request) ?? Reply(status: 500)
        if let failure = reply.failure { client?.urlProtocol(self, didFailWithError: failure); return }
        let response = HTTPURLResponse(url: request.url!, statusCode: reply.status, httpVersion: "HTTP/1.1", headerFields: reply.headers)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        for c in reply.chunks { client?.urlProtocol(self, didLoad: c) }
        if !reply.keepOpen { client?.urlProtocolDidFinishLoading(self) }
    }

    override func stopLoading() { Self.lock.lock(); Self.stopCount += 1; Self.lock.unlock() }

    private static func readBody(_ request: URLRequest) -> Data {
        if let b = request.httpBody { return b }
        guard let stream = request.httpBodyStream else { return Data() }
        stream.open(); defer { stream.close() }
        var data = Data(); var buf = [UInt8](repeating: 0, count: 4096)
        while stream.hasBytesAvailable {
            let n = stream.read(&buf, maxLength: buf.count)
            if n <= 0 { break }
            data.append(buf, count: n)
        }
        return data
    }
}

func collect<T>(_ stream: AsyncThrowingStream<T, Error>) async throws -> [T] {
    var out: [T] = []
    for try await x in stream { out.append(x) }
    return out
}

func jsonObject(_ data: Data, file: StaticString = #filePath, line: UInt = #line) -> NSDictionary {
    guard let o = (try? JSONSerialization.jsonObject(with: data)) as? NSDictionary else {
        XCTFail("not a JSON object: \(String(decoding: data, as: UTF8.self))", file: file, line: line)
        return [:]
    }
    return o
}

/// schema/control/examples, found from this file's place in the repo (apps/mac/Tests/KapitsaKitTests/).
enum Examples {
    static let directory: URL = {
        var url = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { url.deleteLastPathComponent() }
        return url.appendingPathComponent("schema/control/examples", isDirectory: true)
    }()
    static func names(prefix: String) throws -> [String] {
        let all = try FileManager.default.contentsOfDirectory(atPath: directory.path)
        return all.filter { $0.hasPrefix(prefix) && $0.hasSuffix(".json") }.sorted()
    }
    static func data(_ name: String) throws -> Data { try Data(contentsOf: directory.appendingPathComponent(name)) }
    static func text(_ name: String) throws -> String { String(decoding: try data(name), as: UTF8.self) }
}

extension ChatEvent {
    var tag: String {
        switch self {
        case .reasoning(let s): return "r:" + s
        case .content(let s): return "c:" + s
        case .finish(let s): return "f:" + s
        case .usage: return "usage"
        }
    }
}
