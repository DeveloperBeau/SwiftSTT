import Foundation
import SwiftSTTCore
import SwiftSTTKit
import Synchronization
import Testing

/// Drives the download path of model preparation against ``StubURLProtocol``.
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
        let url = try #require(URL(string: "https://stub.invalid/held-probe.bin"))
        let session = StubURLProtocol.makeSession()
        StubURLProtocol.holdAnswers(for: "held-probe.bin")
        #expect(StubURLProtocol.heldAnswerCount == 0)

        let request = Task { try await session.data(from: url) }
        try await BoundedWaitTimedOut.wait(for: "the probe request to be held") {
            StubURLProtocol.heldAnswerCount == 1
        }
        #expect(StubURLProtocol.statuses(for: "held-probe.bin") == [])

        StubURLProtocol.releaseHeldAnswers()
        _ = try await request.value
        #expect(StubURLProtocol.heldAnswerCount == 0)
        #expect(StubURLProtocol.statuses(for: "held-probe.bin") == [404])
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
        let finished = Mutex(false)
        let drain = Task {
            for try await _ in inFlight {}
            finished.withLock { $0 = true }
        }
        try await BoundedWaitTimedOut.wait(for: "the released download to finish") {
            finished.withLock { $0 }
        }
        try await drain.value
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
