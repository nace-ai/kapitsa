import XCTest
@testable import KapitsaKit

final class ChatServiceTests: XCTestCase {
    private func service(apiKey: String? = nil, base: String = "http://127.0.0.1:8000") -> ChatService {
        LiveChatService(endpoint: ServerEndpoint(baseURL: URL(string: base)!, apiKey: apiKey), session: MockURLProtocol.session())
    }

    private let stream = """
    data: {"choices":[{"delta":{"reasoning_content":"想"}}]}

    data: {"choices":[{"delta":{"reasoning_content":"一下"}}]}

    : keepalive

    data: {"choices":[{"delta":{"content":"你"}}]}

    data: {"choices":[{"delta":{"content":"好"},"finish_reason":null}]}

    data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

    data: {"choices":[],"usage":{"completion_tokens":58,"prompt_tokens":40,"prompt_tokens_details":{"cached_tokens":16},"kapitsa":{"prefill_ms":120,"kflash":{"source":"DFlash2","cycles":11}}}}

    data: [DONE]


    """.replacingOccurrences(of: "\n    ", with: "\n").trimmingCharacters(in: .whitespaces) + "\n"

    // MARK: request body

    func testBodyWithEverything() async throws {
        MockURLProtocol.reply(.sse("data: [DONE]\n\n"))
        var o = SamplingOptions()
        o.systemPrompt = "Be brief."; o.temperature = 0.7; o.topP = 0.9; o.topK = 40; o.maxTokens = 512; o.enableThinking = false
        let png = Data([0x89, 0x50, 0x4E, 0x47, 1, 2]), jpg = Data([0xFF, 0xD8, 1])
        let msgs = [ChatMessage(role: .user, content: "look", images: [png, jpg]),
                    ChatMessage(role: .assistant, content: "ok"),
                    ChatMessage(role: .user, content: "", images: [jpg]),
                    ChatMessage(role: .user, content: "and?")]
        _ = try await collect(service().stream(model: "m", messages: msgs, options: o, contextFit: 32768))

        let sent = try XCTUnwrap(MockURLProtocol.requests.first)
        XCTAssertEqual(sent.request.url?.absoluteString, "http://127.0.0.1:8000/v1/chat/completions")
        XCTAssertEqual(sent.request.httpMethod, "POST")
        XCTAssertEqual(sent.request.value(forHTTPHeaderField: "Content-Type"), "application/json")
        let expected: NSDictionary = [
            "model": "m", "stream": true, "stream_options": ["include_usage": true],
            "chat_template_kwargs": ["enable_thinking": false],
            "temperature": 0.7, "top_p": 0.9, "top_k": 40, "max_tokens": 512,
            "messages": [
                ["role": "system", "content": "Be brief."],
                ["role": "user", "content": [
                    ["type": "image_url", "image_url": ["url": "data:image/png;base64,\(png.base64EncodedString())"]],
                    ["type": "image_url", "image_url": ["url": "data:image/jpeg;base64,\(jpg.base64EncodedString())"]],
                    ["type": "text", "text": "look"]]],
                ["role": "assistant", "content": "ok"],
                ["role": "user", "content": [["type": "image_url", "image_url": ["url": "data:image/jpeg;base64,\(jpg.base64EncodedString())"]]]],
                ["role": "user", "content": "and?"],
            ],
        ]
        XCTAssertEqual(jsonObject(sent.body), expected)
    }

    func testBodyDefaultsOmitUnsetFieldsAndUseContextFit() async throws {
        MockURLProtocol.reply(.sse("data: [DONE]\n\n"))
        _ = try await collect(service().stream(model: "", messages: [ChatMessage(role: .user, content: "hi")],
                                               options: SamplingOptions(), contextFit: 8192))
        let body = jsonObject(try XCTUnwrap(MockURLProtocol.requests.first).body)
        let expected: NSDictionary = [
            "model": "default", "stream": true, "stream_options": ["include_usage": true],
            "chat_template_kwargs": ["enable_thinking": true], "max_tokens": 8192,
            "messages": [["role": "user", "content": "hi"]],
        ]
        XCTAssertEqual(body, expected)
    }

    func testNoMaxTokensWithoutContextFit() async throws {
        MockURLProtocol.reply(.sse("data: [DONE]\n\n"))
        var o = SamplingOptions(); o.systemPrompt = "  \n"
        _ = try await collect(service().stream(model: "m", messages: [ChatMessage(role: .user, content: "hi")], options: o, contextFit: 0))
        let body = jsonObject(try XCTUnwrap(MockURLProtocol.requests.first).body)
        XCTAssertNil(body["max_tokens"])
        XCTAssertEqual((body["messages"] as? [Any])?.count, 1, "a blank system prompt is not sent")
    }

    func testAuthorizationHeader() async throws {
        MockURLProtocol.reply(.sse("data: [DONE]\n\n"))
        _ = try await collect(service(apiKey: "sk-test").stream(model: "m", messages: [], options: SamplingOptions(), contextFit: 0))
        XCTAssertEqual(MockURLProtocol.requests[0].request.value(forHTTPHeaderField: "Authorization"), "Bearer sk-test")
        XCTAssertEqual(MockURLProtocol.requests[0].request.value(forHTTPHeaderField: "Accept"), "text/event-stream")
        _ = try await collect(service().stream(model: "m", messages: [], options: SamplingOptions(), contextFit: 0))
        XCTAssertNil(MockURLProtocol.requests[1].request.value(forHTTPHeaderField: "Authorization"))
    }

    func testBaseURLWithTrailingSlashAndPath() async throws {
        MockURLProtocol.reply(.sse("data: [DONE]\n\n"))
        _ = try await collect(service(base: "http://localhost:9000/").stream(model: "m", messages: [], options: SamplingOptions(), contextFit: 0))
        XCTAssertEqual(MockURLProtocol.requests[0].request.url?.absoluteString, "http://localhost:9000/v1/chat/completions")
    }

    // MARK: response

    func testStreamParsing() async throws {
        for chunk in [nil, 1, 7, 64] as [Int?] {
            MockURLProtocol.reply(.sse(stream, chunk: chunk))
            let events = try await collect(service().stream(model: "m", messages: [], options: SamplingOptions(), contextFit: 0))
            XCTAssertEqual(events.map(\.tag), ["r:想", "r:一下", "c:你", "c:好", "f:stop", "usage"], "chunk \(String(describing: chunk))")
            guard case .usage(let s) = events.last else { return XCTFail() }
            XCTAssertEqual(s.completionTokens, 58)
            XCTAssertEqual(s.cachedPromptTokens, 16)
            XCTAssertEqual(s.freshPromptTokens, 24)
            XCTAssertEqual(try XCTUnwrap(s.prefillTokensPerSecond), 200, accuracy: 1e-9)
            XCTAssertEqual(s.kflash, KFlashInfo(source: "DFlash2", cycles: 11))
            XCTAssertEqual(s.finishReason, "stop")
            XCTAssertNil(s.tokensPerSecond); XCTAssertNil(s.timeToFirstToken)
        }
    }

    func testUsageWithoutCacheOrPrefillTime() async throws {
        MockURLProtocol.reply(.sse("data: {\"usage\":{\"completion_tokens\":3,\"prompt_tokens\":10}}\n\ndata: [DONE]\n\n"))
        let events = try await collect(service().stream(model: "m", messages: [], options: SamplingOptions(), contextFit: 0))
        guard case .usage(let s) = events.first else { return XCTFail("no usage") }
        XCTAssertEqual(s.freshPromptTokens, 10)
        XCTAssertNil(s.cachedPromptTokens); XCTAssertNil(s.prefillTokensPerSecond); XCTAssertNil(s.kflash)
    }

    func testStreamEndsAtDoneEvenIfTheConnectionStaysOpen() async throws {
        var reply = MockURLProtocol.Reply.sse("data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata: [DONE]\n\n")
        reply.keepOpen = true
        MockURLProtocol.reply(reply)
        let events = try await collect(service().stream(model: "m", messages: [], options: SamplingOptions(), contextFit: 0))
        XCTAssertEqual(events.map(\.tag), ["c:a"])
    }

    // MARK: errors

    private func failure(_ reply: MockURLProtocol.Reply) async -> KapitsaError? {
        MockURLProtocol.reply(reply)
        do { _ = try await collect(service().stream(model: "m", messages: [], options: SamplingOptions(), contextFit: 0)); return nil }
        catch { return error as? KapitsaError }
    }

    func testErrorMapping() async {
        var refused = MockURLProtocol.Reply(); refused.failure = URLError(.cannotConnectToHost)
        let r1 = await failure(refused)
        XCTAssertEqual(r1, .unreachable)
        var lost = MockURLProtocol.Reply(); lost.failure = URLError(.networkConnectionLost)
        let r2 = await failure(lost)
        XCTAssertEqual(r2, .unreachable)
        let r3 = await failure(.json("{}", status: 401))
        XCTAssertEqual(r3, .unauthorized)
        let r4 = await failure(.json("{\"error\":{\"message\":\"no\"}}", status: 403))
        XCTAssertEqual(r4, .unauthorized)
        let r5 = await failure(.json("{\"error\":{\"message\":\"context too long\",\"type\":\"x\"}}", status: 400))
        XCTAssertEqual(r5, .server(status: 400, message: "context too long"))
        let r6 = await failure(.json("not json", status: 503))
        XCTAssertEqual(r6, .server(status: 503, message: "HTTP 503"))
        let r7 = await failure(.sse("data: {\"error\":{\"message\":\"boom\"}}\n\n"))
        XCTAssertEqual(r7, .server(status: 200, message: "boom"))
        let r8 = await failure(.sse("data: {oops\n\n"))
        guard case .badResponse = r8 else { return XCTFail("\(String(describing: r8))") }
    }

    func testEventsBeforeAnErrorAreStillDelivered() async {
        MockURLProtocol.reply(.sse("data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata: {\"error\":{\"message\":\"boom\"}}\n\n"))
        var got: [String] = []
        do {
            for try await e in service().stream(model: "m", messages: [], options: SamplingOptions(), contextFit: 0) { got.append(e.tag) }
            XCTFail("should throw")
        } catch { XCTAssertEqual(error as? KapitsaError, .server(status: 200, message: "boom")) }
        XCTAssertEqual(got, ["c:a"])
    }

    // MARK: cancellation

    func testCancellingTheConsumerCancelsTheRequest() async throws {
        var reply = MockURLProtocol.Reply.sse("data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n")
        reply.keepOpen = true
        MockURLProtocol.reply(reply)
        let chat = service()
        let task = Task { () -> [String] in
            var got: [String] = []
            for try await e in chat.stream(model: "m", messages: [], options: SamplingOptions(), contextFit: 0) { got.append(e.tag) }
            return got
        }
        for _ in 0..<200 where MockURLProtocol.requests.isEmpty { try await Task.sleep(nanoseconds: 10_000_000) }
        try await Task.sleep(nanoseconds: 100_000_000)
        task.cancel()
        _ = try? await task.value
        for _ in 0..<200 where MockURLProtocol.stopped == 0 { try await Task.sleep(nanoseconds: 10_000_000) }
        XCTAssertEqual(MockURLProtocol.stopped, 1, "the URLSession task was cancelled")
    }
}
