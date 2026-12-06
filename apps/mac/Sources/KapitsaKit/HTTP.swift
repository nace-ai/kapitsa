// What the three services share: the URLSession, request building, status and transport error mapping, and the SSE pump.
import Foundation

/// A session with no proxy and no cache: /engine refuses requests that look proxied, and a stale cached answer is worse than none.
func makeSession(configure: (URLSessionConfiguration) -> Void = { _ in }) -> URLSession {
    let c = URLSessionConfiguration.ephemeral
    c.connectionProxyDictionary = [:]
    c.urlCache = nil
    c.requestCachePolicy = .reloadIgnoringLocalCacheData
    c.waitsForConnectivity = false
    c.httpShouldSetCookies = false
    c.httpCookieStorage = nil
    configure(c)
    return URLSession(configuration: c)
}

struct HTTPClient: Sendable {
    var baseURL: URL
    var bearer: String?
    var session: URLSession

    func request(_ path: String, method: String = "GET", json: Data? = nil, timeout: TimeInterval = 30,
                 headers: [String: String] = [:]) -> URLRequest {
        var r = URLRequest(url: baseURL.appendingPathComponent(path), cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: timeout)
        r.httpMethod = method
        if let bearer, !bearer.isEmpty { r.setValue("Bearer \(bearer)", forHTTPHeaderField: "Authorization") }
        if let json { r.httpBody = json; r.setValue("application/json", forHTTPHeaderField: "Content-Type") }
        for (k, v) in headers { r.setValue(v, forHTTPHeaderField: k) }
        return r
    }

    /// One whole answer. Throws `KapitsaError` for transport failures and non-2xx statuses.
    func data(for request: URLRequest) async throws -> Data {
        do {
            let (data, response) = try await session.data(for: request)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            guard (200..<300).contains(status) else { throw HTTPStatusError(status: status, body: data) }
            return data
        } catch { throw HTTPError.map(error) }
    }

    func decode<T: Decodable>(_ type: T.Type, from request: URLRequest) async throws -> T {
        let data = try await data(for: request)
        do { return try JSONDecoder().decode(type, from: data) }
        catch { throw KapitsaError.badResponse(HTTPError.describe(error)) }
    }

    /// A streamed answer, frame by frame through `handler`. Cancelling the consumer cancels the URLSession task and ends
    /// the stream without an error.
    func sse<H: SSEFrameHandler>(_ request: URLRequest, handler: H) -> AsyncThrowingStream<H.Output, Error> {
        let session = self.session
        return AsyncThrowingStream { continuation in
            let task = Task {
                var handler = handler
                do {
                    let (bytes, response) = try await session.bytes(for: request)
                    let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                    guard (200..<300).contains(status) else {
                        var body = Data()
                        for try await b in bytes { body.append(b); if body.count >= 65_536 { break } }
                        throw HTTPStatusError(status: status, body: body)
                    }
                    var parser = SSEParser()
                    for try await b in bytes {
                        for frame in parser.feed(CollectionOfOne(b)) {
                            for item in try handler.handle(frame) { continuation.yield(item) }
                            if handler.isFinished { continuation.finish(); return }
                        }
                    }
                    for frame in parser.finish() {
                        for item in try handler.handle(frame) { continuation.yield(item) }
                    }
                    continuation.finish()
                } catch {
                    if Task.isCancelled || HTTPError.isCancellation(error) { continuation.finish() }
                    else { continuation.finish(throwing: HTTPError.map(error)) }
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

protocol SSEFrameHandler: Sendable {
    associatedtype Output: Sendable
    mutating func handle(_ frame: SSEFrame) throws -> [Output]
    /// True once the stream's own end marker came (`[DONE]`): the pump stops reading.
    var isFinished: Bool { get }
}
extension SSEFrameHandler { var isFinished: Bool { false } }

/// An internal carrier for a non-2xx answer; `HTTPError.map` turns it into a `KapitsaError`.
struct HTTPStatusError: Error { var status: Int; var body: Data }

enum HTTPError {
    static func isCancellation(_ error: Error) -> Bool {
        error is CancellationError || (error as? URLError)?.code == .cancelled
    }

    /// Anything thrown on the way to or from the server, as the `KapitsaError` the views know.
    static func map(_ error: Error) -> Error {
        if let e = error as? KapitsaError { return e }
        if isCancellation(error) { return CancellationError() }
        if let e = error as? HTTPStatusError { return fromStatus(e.status, body: e.body) }
        if let e = error as? URLError {
            switch e.code {
            case .cannotConnectToHost, .cannotFindHost, .dnsLookupFailed, .networkConnectionLost, .notConnectedToInternet:
                return KapitsaError.unreachable
            case .timedOut: return KapitsaError.badResponse("请求超时")
            default: return KapitsaError.badResponse(e.localizedDescription)
            }
        }
        return KapitsaError.badResponse(error.localizedDescription)
    }

    static func fromStatus(_ status: Int, body: Data) -> KapitsaError {
        if status == 401 || status == 403 { return .unauthorized }
        return .server(status: status, message: errorMessage(in: body) ?? "HTTP \(status)")
    }

    /// `error.message` of an OpenAI-style or control-socket error body; also accepts `{"error": "text"}`.
    static func errorMessage(in body: Data) -> String? {
        guard let obj = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else { return nil }
        if let e = obj["error"] as? [String: Any], let m = e["message"] as? String, !m.isEmpty { return m }
        if let m = obj["error"] as? String, !m.isEmpty { return m }
        return nil
    }

    static func describe(_ error: Error) -> String {
        if let d = error as? DecodingError {
            switch d {
            case .keyNotFound(let k, _): return "缺少字段 \(k.stringValue)"
            case .typeMismatch(_, let c), .valueNotFound(_, let c), .dataCorrupted(let c):
                return c.codingPath.map(\.stringValue).joined(separator: ".") + ": " + c.debugDescription
            @unknown default: break
            }
        }
        return error.localizedDescription
    }
}
