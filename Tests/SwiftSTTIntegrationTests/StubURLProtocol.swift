import Foundation
import Synchronization

/// Answers every request in a test session without touching the network.
///
/// It claims every request, so nothing a stubbed session sends leaves the machine.
/// `ggml-tiny.bin` gets ``modelBytes`` with status 200 and every other path gets 404.
/// Each answer is held back for a short delay, so a caller that stops waiting early
/// looks for the model before it has landed. ``holdAnswers(for:)`` holds an answer
/// until ``releaseHeldAnswers()``, for a test that needs a download to stay in flight.
final class StubURLProtocol: URLProtocol, @unchecked Sendable {

    /// The bytes served for `ggml-tiny.bin`.
    static let modelBytes = Data("stub tiny model bytes".utf8)

    /// The delay before each answer.
    static let answerDelay = DispatchTimeInterval.milliseconds(200)

    private static let requestCounts = Mutex<[String: Int]>([:])
    private static let answeredStatuses = Mutex<[String: [Int]]>([:])
    private static let requestAction = Mutex<(@Sendable (String) -> Void)?>(nil)

    private static let gate = Mutex<Gate>(Gate())

    private struct Gate {
        var heldFileNames: Set<String> = []
        var heldAnswers: [@Sendable () -> Void] = []
    }

    /// Releases any held answer, then forgets every request and status recorded so far,
    /// and any request action.
    static func reset() {
        releaseHeldAnswers()
        requestCounts.withLock { $0 = [:] }
        answeredStatuses.withLock { $0 = [:] }
        requestAction.withLock { $0 = nil }
    }

    /// Runs `action` with the file name of each request before the request is answered.
    static func onRequest(_ action: @escaping @Sendable (String) -> Void) {
        requestAction.withLock { $0 = action }
    }

    /// Holds the answer to each later request for `fileName` until it is released.
    static func holdAnswers(for fileName: String) {
        gate.withLock { _ = $0.heldFileNames.insert(fileName) }
    }

    /// The number of requests now waiting for an answer to be released.
    static var heldAnswerCount: Int {
        gate.withLock { $0.heldAnswers.count }
    }

    /// Sends every held answer and stops holding new ones.
    static func releaseHeldAnswers() {
        let answers = gate.withLock { gate in
            defer { gate = Gate() }
            return gate.heldAnswers
        }
        for answer in answers {
            answer()
        }
    }

    /// The HTTP status of each answer sent for `fileName`, oldest first.
    static func statuses(for fileName: String) -> [Int] {
        answeredStatuses.withLock { $0[fileName, default: []] }
    }

    /// The number of requests whose URL ends in `fileName`.
    static func requestCount(for fileName: String) -> Int {
        requestCounts.withLock { $0[fileName, default: 0] }
    }

    /// Every file name requested so far, with its count.
    static var allRequestCounts: [String: Int] {
        requestCounts.withLock { $0 }
    }

    /// An ephemeral session whose requests are all answered by this stub.
    static func makeSession() -> URLSession {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubURLProtocol.self]
        return URLSession(configuration: configuration)
    }

    override class func canInit(with request: URLRequest) -> Bool { true }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }
        let fileName = url.lastPathComponent
        Self.requestCounts.withLock { $0[fileName, default: 0] += 1 }
        Self.requestAction.withLock { $0 }?(fileName)
        let isModel = fileName == "ggml-tiny.bin"
        let body = isModel ? Self.modelBytes : Data()
        let response = HTTPURLResponse(
            url: url, statusCode: isModel ? 200 : 404, httpVersion: "HTTP/1.1",
            headerFields: ["Content-Length": "\(body.count)"])
        let answer: @Sendable () -> Void = { [self] in
            if let response {
                // Read back from the response, so the record is what was sent.
                Self.answeredStatuses.withLock {
                    $0[fileName, default: []].append(response.statusCode)
                }
                client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            }
            client?.urlProtocol(self, didLoad: body)
            client?.urlProtocolDidFinishLoading(self)
        }
        let isHeld = Self.gate.withLock { gate in
            guard gate.heldFileNames.contains(fileName) else { return false }
            gate.heldAnswers.append(answer)
            return true
        }
        if !isHeld {
            DispatchQueue.global().asyncAfter(
                deadline: .now() + Self.answerDelay, execute: answer)
        }
    }

    override func stopLoading() {}
}
