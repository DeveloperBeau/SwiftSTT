import Foundation
import SwiftSTTCore
import SwiftSTTKit
import Testing

/// Checks the model preparation shared by the integration suites.
///
/// Runs in the default gate. Each test uses its own temporary cache and makes no
/// network request. Every downloader gets the stub session, so a regression that
/// sends a request is answered on this machine.
@Suite("Prepared model", .timeLimit(.minutes(1)))
struct PreparedModelTests {

    private func stubbedDownloader(cache: URL) -> ModelDownloader {
        ModelDownloader(cacheDirectory: cache, urlSession: StubURLProtocol.makeSession())
    }

    private func temporaryURL() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("prepared-model-\(UUID().uuidString)", isDirectory: true)
    }

    private func writeCachedModel(in cache: URL) throws {
        let modelDirectory = cache.appendingPathComponent("tiny", isDirectory: true)
        try FileManager.default.createDirectory(
            at: modelDirectory, withIntermediateDirectories: true)
        try Data([1]).write(to: modelDirectory.appendingPathComponent("tiny.bin"))
        try Data().write(to: modelDirectory.appendingPathComponent(".complete"))
    }

    @Test("A cached model is returned without a download")
    func cachedModelIsReturned() async throws {
        let cache = temporaryURL()
        defer { try? FileManager.default.removeItem(at: cache) }
        try writeCachedModel(in: cache)

        let prepared = try await PreparedModel.prepare(
            .tiny, using: stubbedDownloader(cache: cache))

        #expect(!prepared.wasDownloaded)
        #expect(prepared.label == "tiny model: cached")
        #expect(
            prepared.bundle.ggmlModelURL.standardizedFileURL.path
                == cache.standardizedFileURL.path + "/tiny/tiny.bin")
    }

    @Test("A missing model whose download fails throws the download error")
    func failedDownloadThrows() async throws {
        // A regular file where the cache directory's parent should be makes the download
        // fail when it creates the model directory, before any request is made.
        let blocker = FileManager.default.temporaryDirectory
            .appendingPathComponent("prepared-model-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: blocker) }
        try Data([1]).write(to: blocker)
        let downloader = stubbedDownloader(
            cache: blocker.appendingPathComponent("Models", isDirectory: true))

        await #expect {
            _ = try await PreparedModel.prepare(.tiny, using: downloader)
        } throws: { error in
            guard case .modelDownloadFailed = error as? SwiftSTTError else { return false }
            return true
        }
    }

    @Test("A successful prepare releases the lock exactly once")
    func successReleasesLockOnce() async throws {
        let cache = temporaryURL()
        defer { try? FileManager.default.removeItem(at: cache) }
        try writeCachedModel(in: cache)

        try await expectOneRelease(
            using: stubbedDownloader(cache: cache), outcome: "prepare returned")
    }

    @Test("A failed prepare releases the lock exactly once")
    func failureReleasesLockOnce() async throws {
        let blocker = temporaryURL()
        defer { try? FileManager.default.removeItem(at: blocker) }
        try Data([1]).write(to: blocker)

        try await expectOneRelease(
            using: stubbedDownloader(
                cache: blocker.appendingPathComponent("Models", isDirectory: true)),
            outcome: "prepare threw")
    }

    /// Expects one prepare to release the lock once.
    ///
    /// It queues the prepare and then a caller that keeps the lock. Once the prepare has
    /// ended, a further caller must wait. A second release would let it in.
    private func expectOneRelease(
        using downloader: ModelDownloader, outcome: String
    ) async throws {
        let lock = AsyncLock()
        let log = LockEventLog()
        try await lock.acquire()
        Task {
            do {
                _ = try await PreparedModel.prepare(.tiny, using: downloader, lock: lock)
                log.append("prepare returned")
            } catch {
                log.append("prepare threw")
            }
        }
        try await lock.waitForWaiters(1)
        log.startCaller("next", on: lock, keepsLock: true)
        try await lock.waitForWaiters(2)

        await lock.release()
        try await log.wait(for: outcome)
        try await log.wait(for: "next acquired")
        log.startCaller("third", on: lock)
        try await BoundedWaitTimedOut.wait(for: "the third caller to queue or acquire") {
            let queued = await lock.waiterCount
            return queued == 1 || log.events.contains("third acquired")
        }

        #expect(await lock.waiterCount == 1)
        #expect(!log.events.contains("third acquired"))

        await lock.release()
        try await log.wait(for: "third acquired")
    }
}
