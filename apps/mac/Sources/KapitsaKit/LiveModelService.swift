// GET /v1/models and POST /v1/models/switch on the inference port, as src/server/chat.html's loadModel/switchModel use them.
import Foundation

struct LiveModelService: ModelService {
    let http: HTTPClient

    init(endpoint: ServerEndpoint, session: URLSession) {
        http = HTTPClient(baseURL: endpoint.baseURL, bearer: endpoint.apiKey, session: session)
    }

    private struct ListBody: Decodable {
        struct Item: Decodable {
            var id: String
            var displayName: String?
            var active: Bool?
            var downloaded: Bool?
            var contextFit: Int?
            var contextLength: Int?
            enum CodingKeys: String, CodingKey {
                case id, active, downloaded
                case displayName = "display_name", contextFit = "context_fit", contextLength = "context_length"
            }
        }
        var data: [Item]?
    }

    private struct SwitchBody: Decodable { var status: String?; var model: String? }

    func list() async throws -> [ModelOption] {
        let body = try await http.decode(ListBody.self, from: http.request("v1/models", timeout: 30))
        return (body.data ?? []).map { item in
            let name = item.displayName.flatMap { $0.isEmpty ? nil : $0 } ?? item.id
            // context_fit, else context_length, as the web page reads them; 0 until the engine reports one
            let fit = [item.contextFit, item.contextLength].compactMap { $0 }.first { $0 > 0 } ?? 0
            return ModelOption(id: item.id, displayName: name, active: item.active ?? false,
                               downloaded: item.downloaded ?? false, contextFit: fit)
        }
    }

    func switchModel(to id: String) async throws -> String {
        let json = try JSONEncoder().encode(["model": id])
        // A switch downloads what is missing and loads the weights: minutes.
        let data = try await http.data(for: http.request("v1/models/switch", method: "POST", json: json, timeout: 600))
        guard let body = try? JSONDecoder().decode(SwitchBody.self, from: data), body.status == "ok" else {
            throw KapitsaError.server(status: 200, message: HTTPError.errorMessage(in: data) ?? "切换模型失败")
        }
        return body.model ?? id
    }
}
