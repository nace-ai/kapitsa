// The contract between the views and the network layer: what the app asks of `kapitsa serve`. Shapes follow the
// OpenAI-compatible API (docs/usage.md). `Live*` implement them against a real server, `Mock*` against made-up data.
import Foundation

// MARK: - Where the server is

public struct ServerEndpoint: Equatable, Sendable {
    public var baseURL: URL                 // the inference port, default http://127.0.0.1:8000
    public var apiKey: String?              // `kapitsa serve --api-key`
    public var engineToken: String?         // this run's key for /engine (see TokenFile)
    public init(baseURL: URL = URL(string: "http://127.0.0.1:8000")!, apiKey: String? = nil, engineToken: String? = nil) {
        self.baseURL = baseURL; self.apiKey = apiKey; self.engineToken = engineToken
    }
}

// MARK: - Chat

public enum ChatRole: String, Codable, Sendable { case system, user, assistant }

public struct KFlashInfo: Codable, Equatable, Sendable {      // usage.kapitsa.kflash
    public var source: String
    public var cycles: Int
    public init(source: String, cycles: Int) { self.source = source; self.cycles = cycles }
}

public struct ReplyStats: Codable, Equatable, Sendable {
    public var completionTokens: Int?
    public var tokensPerSecond: Double?
    public var timeToFirstToken: Double?          // seconds
    public var thinkSeconds: Double?
    public var freshPromptTokens: Int?            // prompt tokens the engine read (not served from the cache)
    public var cachedPromptTokens: Int?
    public var prefillTokensPerSecond: Double?
    public var finishReason: String?              // "stop", "length", ...
    public var stopped: Bool = false              // the reader pressed Stop
    public var kflash: KFlashInfo?
    public init() {}
}

public struct ChatMessage: Codable, Identifiable, Equatable, Sendable {
    public var id: UUID
    public var role: ChatRole
    public var content: String
    public var reasoning: String                  // the model's thinking, shown folded
    public var images: [Data]                     // JPEG or PNG bytes; sent as data: URLs
    public var stats: ReplyStats?
    public var error: String?
    public var createdAt: Date
    public init(id: UUID = UUID(), role: ChatRole, content: String = "", reasoning: String = "", images: [Data] = [],
                stats: ReplyStats? = nil, error: String? = nil, createdAt: Date = Date()) {
        self.id = id; self.role = role; self.content = content; self.reasoning = reasoning; self.images = images
        self.stats = stats; self.error = error; self.createdAt = createdAt
    }
}

/// What is sent besides the messages. Only fields the reader changed are non-nil; nil is not sent (the model's own default).
public struct SamplingOptions: Codable, Equatable, Sendable {
    public var systemPrompt: String = ""
    public var temperature: Double?
    public var topP: Double?
    public var topK: Int?
    public var maxTokens: Int?                    // nil: the model's context (`contextFit`) as the budget
    public var enableThinking: Bool = true        // chat_template_kwargs.enable_thinking
    public init() {}
}

public enum ChatEvent: Sendable {
    case reasoning(String)                        // a delta of delta.reasoning_content
    case content(String)                          // a delta of delta.content
    case usage(ReplyStats)                        // the final usage chunk (tokens, cached, prefill, kflash); no timing fields
    case finish(String)                           // finish_reason
}

public protocol ChatService: Sendable {
    /// Streams one reply. Cancelling the task that iterates the stream cancels the request (that is Stop).
    /// Throws `KapitsaError` on HTTP or transport failure; the stream ends after the last chunk.
    func stream(model: String, messages: [ChatMessage], options: SamplingOptions, contextFit: Int)
        -> AsyncThrowingStream<ChatEvent, Error>
}

// MARK: - Models on the inference port (GET /v1/models, POST /v1/models/switch)

public struct ModelOption: Identifiable, Equatable, Sendable {
    public var id: String
    public var displayName: String
    public var active: Bool
    public var downloaded: Bool
    public var contextFit: Int                    // 0 until the engine reports it
    public init(id: String, displayName: String, active: Bool, downloaded: Bool, contextFit: Int) {
        self.id = id; self.displayName = displayName; self.active = active; self.downloaded = downloaded; self.contextFit = contextFit
    }
}

public protocol ModelService: Sendable {
    func list() async throws -> [ModelOption]
    /// Loads another model; returns the id now active. Slow (seconds to minutes).
    func switchModel(to id: String) async throws -> String
}

// MARK: - Errors

public enum KapitsaError: Error, Equatable, Sendable, LocalizedError {
    case unreachable                              // nothing listens: the server is not running
    case unauthorized                             // 401/403: a missing or wrong API key / engine token
    case server(status: Int, message: String)     // the server's error.message
    case badResponse(String)
    public var errorDescription: String? {
        switch self {
        case .unreachable: return "无法连接 Kapitsa，它还在运行吗？"
        case .unauthorized: return "服务器拒绝了密钥，请检查 API 密钥或引擎密钥。"
        case .server(_, let m): return m
        case .badResponse(let m): return "服务器的回答无法解读：\(m)"
        }
    }
}
