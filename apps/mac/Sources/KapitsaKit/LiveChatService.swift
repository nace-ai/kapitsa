// POST /v1/chat/completions, streamed. The body is the one src/server/chat.html builds (bodyFor/ask).
import Foundation

struct LiveChatService: ChatService {
    let http: HTTPClient

    init(endpoint: ServerEndpoint, session: URLSession) {
        http = HTTPClient(baseURL: endpoint.baseURL, bearer: endpoint.apiKey, session: session)
    }

    func stream(model: String, messages: [ChatMessage], options: SamplingOptions, contextFit: Int)
        -> AsyncThrowingStream<ChatEvent, Error> {
        let body = ChatRequestBody(model: model, messages: messages, options: options, contextFit: contextFit)
        guard let json = try? JSONEncoder().encode(body) else {
            return AsyncThrowingStream { $0.finish(throwing: KapitsaError.badResponse("请求无法编码")) }
        }
        // A long prompt can take minutes to prefill before the first byte: the idle timeout must outlast it.
        let request = http.request("v1/chat/completions", method: "POST", json: json, timeout: 3600,
                                   headers: ["Accept": "text/event-stream"])
        return http.sse(request, handler: ChatChunkHandler())
    }
}

// MARK: - Request

struct ChatRequestBody: Encodable {
    struct Message: Encodable {
        var role: String
        var content: Content
    }
    enum Content: Encodable {
        case text(String)
        case parts([Part])
        func encode(to encoder: Encoder) throws {
            var c = encoder.singleValueContainer()
            switch self {
            case .text(let t): try c.encode(t)
            case .parts(let p): try c.encode(p)
            }
        }
    }
    struct Part: Encodable {
        struct Image: Encodable { var url: String }
        var type: String
        var text: String?
        var imageURL: Image?
        enum CodingKeys: String, CodingKey { case type, text, imageURL = "image_url" }
    }
    struct StreamOptions: Encodable { var includeUsage = true; enum CodingKeys: String, CodingKey { case includeUsage = "include_usage" } }
    struct TemplateKwargs: Encodable { var enableThinking: Bool; enum CodingKeys: String, CodingKey { case enableThinking = "enable_thinking" } }

    var model: String
    var messages: [Message]
    var stream = true
    var streamOptions = StreamOptions()
    var chatTemplateKwargs: TemplateKwargs
    var temperature: Double?
    var topP: Double?
    var topK: Int?
    var maxTokens: Int?

    enum CodingKeys: String, CodingKey {
        case model, messages, stream, temperature
        case streamOptions = "stream_options", chatTemplateKwargs = "chat_template_kwargs"
        case topP = "top_p", topK = "top_k", maxTokens = "max_tokens"
    }

    init(model: String, messages: [ChatMessage], options: SamplingOptions, contextFit: Int) {
        self.model = model.isEmpty ? "default" : model
        var out: [Message] = []
        if !options.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            out.append(Message(role: "system", content: .text(options.systemPrompt)))
        }
        for m in messages {
            if m.images.isEmpty {
                out.append(Message(role: m.role.rawValue, content: .text(m.content)))
            } else {
                var parts = m.images.map { Part(type: "image_url", text: nil, imageURL: .init(url: Self.dataURL($0))) }
                if !m.content.isEmpty { parts.append(Part(type: "text", text: m.content, imageURL: nil)) }
                out.append(Message(role: m.role.rawValue, content: .parts(parts)))
            }
        }
        self.messages = out
        chatTemplateKwargs = TemplateKwargs(enableThinking: options.enableThinking)
        temperature = options.temperature
        topP = options.topP
        topK = options.topK
        // The reply's budget is the model's context unless the reader chose one: without max_tokens the API caps at 16384.
        maxTokens = options.maxTokens ?? (contextFit > 0 ? contextFit : nil)
    }

    static func dataURL(_ data: Data) -> String {
        let mime: String
        if data.starts(with: [0x89, 0x50, 0x4E, 0x47]) { mime = "image/png" }
        else if data.starts(with: [0x47, 0x49, 0x46]) { mime = "image/gif" }
        else if data.starts(with: [0x52, 0x49, 0x46, 0x46]) { mime = "image/webp" }
        else { mime = "image/jpeg" }
        return "data:\(mime);base64,\(data.base64EncodedString())"
    }
}

// MARK: - Response

struct ChatChunkHandler: SSEFrameHandler {
    private struct Chunk: Decodable {
        struct Choice: Decodable {
            struct Delta: Decodable { var reasoningContent: String?; var content: String?
                enum CodingKeys: String, CodingKey { case reasoningContent = "reasoning_content", content } }
            var delta: Delta?
            var finishReason: String?
            enum CodingKeys: String, CodingKey { case delta, finishReason = "finish_reason" }
        }
        struct Usage: Decodable {
            struct Details: Decodable { var cachedTokens: Int?; enum CodingKeys: String, CodingKey { case cachedTokens = "cached_tokens" } }
            struct Kapitsa: Decodable {
                var prefillMs: Double?
                var kflash: KFlashInfo?
                enum CodingKeys: String, CodingKey { case prefillMs = "prefill_ms", kflash }
                init(from decoder: Decoder) throws {
                    let c = try decoder.container(keyedBy: CodingKeys.self)
                    prefillMs = try? c.decodeIfPresent(Double.self, forKey: .prefillMs)
                    kflash = try? c.decodeIfPresent(KFlashInfo.self, forKey: .kflash)   // extra keys are the server's business
                }
            }
            var completionTokens: Int?
            var promptTokens: Int?
            var details: Details?
            var kapitsa: Kapitsa?
            enum CodingKeys: String, CodingKey {
                case completionTokens = "completion_tokens", promptTokens = "prompt_tokens"
                case details = "prompt_tokens_details", kapitsa
            }
        }
        struct Failure: Decodable { var message: String? }
        var choices: [Choice]?
        var usage: Usage?
        var error: Failure?
    }

    private(set) var isFinished = false
    private var finishReason: String?

    mutating func handle(_ frame: SSEFrame) throws -> [ChatEvent] {
        let text = frame.data.trimmingCharacters(in: .whitespaces)
        if text == "[DONE]" { isFinished = true; return [] }
        guard let data = text.data(using: .utf8), let chunk = try? JSONDecoder().decode(Chunk.self, from: data) else {
            throw KapitsaError.badResponse("无法解读的数据块：\(text.prefix(120))")
        }
        if let e = chunk.error { throw KapitsaError.server(status: 200, message: e.message ?? "error") }
        var out: [ChatEvent] = []
        if let choice = chunk.choices?.first {
            if let r = choice.delta?.reasoningContent, !r.isEmpty { out.append(.reasoning(r)) }
            if let c = choice.delta?.content, !c.isEmpty { out.append(.content(c)) }
            if let f = choice.finishReason, !f.isEmpty { finishReason = f; out.append(.finish(f)) }
        }
        if let u = chunk.usage { out.append(.usage(stats(u))) }
        return out
    }

    private func stats(_ u: Chunk.Usage) -> ReplyStats {
        var s = ReplyStats()
        s.completionTokens = u.completionTokens
        s.finishReason = finishReason
        s.kflash = u.kapitsa?.kflash
        let cached = u.details?.cachedTokens
        s.cachedPromptTokens = cached
        if let prompt = u.promptTokens {
            let fresh = prompt - (cached ?? 0)
            s.freshPromptTokens = fresh
            // The prompt tokens the engine read over the time it took on its own clock.
            if fresh > 0, let ms = u.kapitsa?.prefillMs, ms > 0 { s.prefillTokensPerSecond = Double(fresh) / (ms / 1000) }
        }
        return s
    }
}
