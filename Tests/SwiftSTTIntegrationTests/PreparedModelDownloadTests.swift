import Foundation
import SwiftSTTCore
import SwiftSTTKit
import Synchronization
import Testing

/// Drives the download path of model preparation against ``StubURLProtocol``, and checks
/// the stub's own counting and holding.
///
/// Runs in the default gate. Every request goes to the stub, so no request leaves the
/// machine. The tests share the stub's records, so they run one at a time and each
/// starts with them empty.
@Suite("Prepared model download", .serialized, .timeLimit(.minutes(1)))
struct PreparedModelDownloadTests {

    private let cache: URL

    init() {
        StubURLProtocol.reset()
        cache = FileManager.default.temporaryDirectory
            .appendingPathComponent("prepared-model-\(UUID().uuidString)", isDirectory: true)
    }

    private func modelFile() -> URL {
        cache.appendingPathComponent("tiny/tiny.bin")
    }

    /// Starts one stubbed request for `fileName` and returns without waiting for it.
    private func startRequest(
        for fileName: String, in session: URLSession
    ) throws -> Task<Void, any Error> {
        let url = try #require(URL(string: "https://stub.invalid/\(fileName)"))
        return Task { _ = try await session.data(from: url) }
    }

    @Test("A missing model is downloaded and reported as downloaded")
    func missingModelIsDownloaded() async throws {
        defer { try? FileManager.default.removeItem(at: cache) }
        let downloader = ModelDownloader(
            cacheDirectory: cache, urlSession: StubURLProtocol.makeSession())

        let prepared = try await PreparedModel.prepare(.tiny, using: downloader)

        #expect(prepared.wasDownloaded == true)
        #expect(prepared.label == "tiny model: downloaded")
        #expect(
            prepared.bundle.ggmlModelURL.standardizedFileURL.path
                == modelFile().standardizedFileURL.path)
        #expect(try Data(contentsOf: modelFile()) == Data("stub tiny model bytes".utf8))
        #expect(
            FileManager.default.fileExists(
                atPath: cache.appendingPathComponent("tiny/.complete").path))
        #expect(StubURLProtocol.requestCount(for: "ggml-tiny.bin") == 1)
        #expect(StubURLProtocol.requestCount(for: "ggml-tiny-encoder.mlmodelc.zip") == 1)
    }

    @Test("An encoder request answered 404 keeps the downloaded model")
    func missingEncoderKeepsModel() async throws {
        defer { try? FileManager.default.removeItem(at: cache) }
        let downloader = ModelDownloader(
            cacheDirectory: cache, urlSession: StubURLProtocol.makeSession())

        _ = try await PreparedModel.prepare(.tiny, using: downloader)

        #expect(StubURLProtocol.statuses(for: "ggml-tiny.bin") == [200])
        #expect(StubURLProtocol.statuses(for: "ggml-tiny-encoder.mlmodelc.zip") == [404])
        #expect(try Data(contentsOf: modelFile()) == Data("stub tiny model bytes".utf8))
        #expect(
            FileManager.default.fileExists(
                atPath: cache.appendingPathComponent("tiny/.complete").path))
    }

    @Test("A download that ends without the model on disk throws modelFileMissing")
    func downloadWithoutModelFileThrows() async throws {
        defer { try? FileManager.default.removeItem(at: cache) }
        let downloader = ModelDownloader(
            cacheDirectory: cache, urlSession: StubURLProtocol.makeSession())
        let modelFile = modelFile()
        let removedModel = Mutex(false)
        // The encoder is requested after the model is in place and before the download
        // reports complete. Removing the model then ends the download without it.
        StubURLProtocol.onRequest { fileName in
            guard fileName == "ggml-tiny-encoder.mlmodelc.zip" else { return }
            do {
                try FileManager.default.removeItem(at: modelFile)
                removedModel.withLock { $0 = true }
            } catch {
                Issue.record("The stub could not remove the model: \(error)")
            }
        }
        defer { StubURLProtocol.reset() }

        await #expect {
            _ = try await PreparedModel.prepare(.tiny, using: downloader)
        } throws: { error in
            guard case .modelFileMissing = error as? SwiftSTTError else { return false }
            return true
        }
        #expect(removedModel.withLock { $0 })
        #expect(!FileManager.default.fileExists(atPath: modelFile.path))
    }

    @Test("The held answer count is 0, then 1 with a held request, then 0 after release")
    func heldAnswerCountFollowsHeldRequests() async throws {
        // Releases the held answer even when the test fails early.
        defer { StubURLProtocol.reset() }
        let session = StubURLProtocol.makeSession()
        StubURLProtocol.holdAnswers(for: "held-probe.bin")
        #expect(StubURLProtocol.heldAnswerCount == 0)

        let request = try startRequest(for: "held-probe.bin", in: session)
        try await BoundedWaitTimedOut.wait(for: "the probe request to be held") {
            StubURLProtocol.heldAnswerCount == 1
        }
        #expect(StubURLProtocol.statuses(for: "held-probe.bin") == [])

        StubURLProtocol.releaseHeldAnswers()
        try await BoundedWaitTimedOut.value(of: request, for: "the released request to finish")
        #expect(StubURLProtocol.heldAnswerCount == 0)
        #expect(StubURLProtocol.statuses(for: "held-probe.bin") == [404])
    }

    @Test("Two requests for one file name are counted as two")
    func requestsAreCountedPerFileName() async throws {
        let session = StubURLProtocol.makeSession()

        for (fileName, position) in [("twice.bin", 1), ("twice.bin", 2), ("once.bin", 3)] {
            let request = try startRequest(for: fileName, in: session)
            try await BoundedWaitTimedOut.value(of: request, for: "request \(position) to finish")
        }

        #expect(StubURLProtocol.requestCount(for: "twice.bin") == 2)
        #expect(StubURLProtocol.requestCount(for: "once.bin") == 1)
        #expect(StubURLProtocol.requestCount(for: "never.bin") == 0)
        #expect(StubURLProtocol.allRequestCounts == ["twice.bin": 2, "once.bin": 1])
        #expect(StubURLProtocol.statuses(for: "twice.bin") == [404, 404])
        #expect(StubURLProtocol.statuses(for: "once.bin") == [404])
        #expect(StubURLProtocol.statuses(for: "never.bin") == [])
    }

    @Test("A reset forgets the request counts, the statuses and the request action")
    func resetForgetsRecords() async throws {
        defer { StubURLProtocol.reset() }
        let session = StubURLProtocol.makeSession()
        let seen = Mutex<[String]>([])
        StubURLProtocol.onRequest { fileName in seen.withLock { $0.append(fileName) } }
        let first = try startRequest(for: "before.bin", in: session)
        try await BoundedWaitTimedOut.value(of: first, for: "the request before the reset")

        StubURLProtocol.reset()

        #expect(StubURLProtocol.allRequestCounts == [:])
        #expect(StubURLProtocol.statuses(for: "before.bin") == [])
        let second = try startRequest(for: "after.bin", in: session)
        try await BoundedWaitTimedOut.value(of: second, for: "the request after the reset")
        #expect(seen.withLock { $0 } == ["before.bin"])
    }

    @Test("The request action sees its request counted and not yet answered")
    func requestActionRunsBeforeAnswer() async throws {
        defer { StubURLProtocol.reset() }
        let seen = Mutex<[String]>([])
        StubURLProtocol.onRequest { fileName in
            // Outlasts the answer delay, so an answer already on its way would land here.
            Thread.sleep(forTimeInterval: 0.5)
            let count = StubURLProtocol.requestCount(for: fileName)
            let statuses = StubURLProtocol.statuses(for: fileName)
            seen.withLock { $0.append("\(fileName) \(count) \(statuses)") }
        }

        let request = try startRequest(for: "action.bin", in: StubURLProtocol.makeSession())
        try await BoundedWaitTimedOut.value(of: request, for: "the watched request to finish")

        #expect(seen.withLock { $0 } == ["action.bin 1 []"])
    }

    @Test("While one name is held, a request for another name is still answered")
    func otherNameIsAnsweredWhileOneIsHeld() async throws {
        // Releases the held answer even when the test fails early.
        defer { StubURLProtocol.reset() }
        let session = StubURLProtocol.makeSession()
        StubURLProtocol.holdAnswers(for: "held.bin")
        let held = try startRequest(for: "held.bin", in: session)
        try await BoundedWaitTimedOut.wait(for: "the first request to be held") {
            StubURLProtocol.heldAnswerCount == 1
        }

        let other = try startRequest(for: "other.bin", in: session)
        try await BoundedWaitTimedOut.value(of: other, for: "the other name to be answered")

        #expect(StubURLProtocol.statuses(for: "other.bin") == [404])
        #expect(StubURLProtocol.heldAnswerCount == 1)
        #expect(StubURLProtocol.statuses(for: "held.bin") == [])

        StubURLProtocol.releaseHeldAnswers()
        try await BoundedWaitTimedOut.value(of: held, for: "the held request to finish")
        #expect(StubURLProtocol.statuses(for: "held.bin") == [404])
    }

    @Test("One release answers every held request and stops holding later ones")
    func releaseAnswersEveryHeldRequest() async throws {
        // Releases the held answers even when the test fails early.
        defer { StubURLProtocol.reset() }
        let session = StubURLProtocol.makeSession()
        StubURLProtocol.holdAnswers(for: "first.bin")
        StubURLProtocol.holdAnswers(for: "second.bin")
        let held = try ["first.bin", "first.bin", "second.bin"].map {
            try startRequest(for: $0, in: session)
        }
        try await BoundedWaitTimedOut.wait(for: "all three requests to be held") {
            StubURLProtocol.heldAnswerCount == 3
        }

        StubURLProtocol.releaseHeldAnswers()

        for (position, request) in held.enumerated() {
            try await BoundedWaitTimedOut.value(
                of: request, for: "held request \(position + 1) to finish")
        }
        #expect(StubURLProtocol.heldAnswerCount == 0)
        #expect(StubURLProtocol.statuses(for: "first.bin") == [404, 404])
        #expect(StubURLProtocol.statuses(for: "second.bin") == [404])

        let later = try startRequest(for: "first.bin", in: session)
        try await BoundedWaitTimedOut.value(of: later, for: "a request after the release")
        #expect(StubURLProtocol.heldAnswerCount == 0)
    }

    @Test("A model on disk is used while the same downloader still has a download in flight")
    func cachedModelIsUsedDuringDownload() async throws {
        defer { try? FileManager.default.removeItem(at: cache) }
        // Releases the held answer even when the test fails early.
        defer { StubURLProtocol.reset() }
        let downloader = ModelDownloader(
            cacheDirectory: cache, urlSession: StubURLProtocol.makeSession())
        StubURLProtocol.holdAnswers(for: "ggml-tiny.bin")
        let inFlight = try await downloader.download(.tiny)
        try await BoundedWaitTimedOut.wait(for: "the model request to be in flight") {
            StubURLProtocol.heldAnswerCount == 1
        }
        try FileManager.default.createDirectory(
            at: modelFile().deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("stub tiny model bytes".utf8).write(to: modelFile())
        try Data().write(to: cache.appendingPathComponent("tiny/.complete"))

        let prepared = try await PreparedModel.prepare(.tiny, using: downloader)

        #expect(prepared.wasDownloaded == false)
        #expect(prepared.label == "tiny model: cached")
        #expect(
            prepared.bundle.ggmlModelURL.standardizedFileURL.path
                == modelFile().standardizedFileURL.path)
        #expect(try Data(contentsOf: modelFile()) == Data("stub tiny model bytes".utf8))
        // The download was still waiting for its first answer the whole time.
        #expect(StubURLProtocol.heldAnswerCount == 1)
        #expect(StubURLProtocol.statuses(for: "ggml-tiny.bin") == [])

        StubURLProtocol.releaseHeldAnswers()
        let drain = Task {
            for try await _ in inFlight {}
        }
        try await BoundedWaitTimedOut.value(of: drain, for: "the released download to finish")
        #expect(StubURLProtocol.requestCount(for: "ggml-tiny.bin") == 1)
    }

    @Test("Two concurrent prepares on one empty cache make one request")
    func concurrentPreparesMakeOneRequest() async throws {
        defer { try? FileManager.default.removeItem(at: cache) }
        let cache = self.cache

        // Each result is kept, thrown or not, so the request count is checked either way.
        let results = await withTaskGroup(of: Result<PreparedModel, any Error>.self) { group in
            for _ in 0..<2 {
                group.addTask {
                    let downloader = ModelDownloader(
                        cacheDirectory: cache, urlSession: StubURLProtocol.makeSession())
                    do {
                        return .success(try await PreparedModel.prepare(.tiny, using: downloader))
                    } catch {
                        return .failure(error)
                    }
                }
            }
            return await group.reduce(into: [Result<PreparedModel, any Error>]()) { $0.append($1) }
        }

        let modelRequests = StubURLProtocol.requestCount(for: "ggml-tiny.bin")
        print("concurrent prepares: requests \(StubURLProtocol.allRequestCounts)")
        #expect(modelRequests == 1)
        let prepared = try results.map { try $0.get() }
        #expect(prepared.count == 2)
        #expect(prepared.filter(\.wasDownloaded).count == 1)
        #expect(try Data(contentsOf: modelFile()) == Data("stub tiny model bytes".utf8))
    }
}
