import Synchronization

/// Records, in order, what happened to the callers of a lock under test.
final class LockEventLog: Sendable {

    private let recorded = Mutex<[String]>([])

    /// Every event so far, oldest first.
    var events: [String] { recorded.withLock { $0 } }

    func append(_ event: String) {
        recorded.withLock { $0.append(event) }
    }

    /// Waits, with a deadline, until `event` has been recorded.
    func wait(for event: String) async throws {
        try await BoundedWaitTimedOut.wait(for: "the event '\(event)'") {
            events.contains(event)
        }
    }

    /// Starts a caller that takes `lock` and records the outcome under `name`.
    ///
    /// The caller records `<name> acquired` while it holds the lock, or
    /// `<name> cancelled`. It then releases the lock unless `keepsLock` is true. The
    /// test never awaits the task itself, so a caller that is never resumed cannot hang
    /// the test. With `cancelsItselfFirst` the caller is already cancelled when it asks
    /// for the lock.
    @discardableResult
    func startCaller(
        _ name: String,
        on lock: AsyncLock,
        keepsLock: Bool = false,
        priority: TaskPriority? = nil,
        cancelsItselfFirst: Bool = false
    ) -> Task<Void, Never> {
        Task(priority: priority) {
            if cancelsItselfFirst {
                withUnsafeCurrentTask { $0?.cancel() }
            }
            do {
                try await lock.acquire()
                append("\(name) acquired")
                if !keepsLock { await lock.release() }
            } catch is CancellationError {
                append("\(name) cancelled")
            } catch {
                append("\(name) failed: \(error)")
            }
        }
    }
}

extension AsyncLock {

    /// Waits, with a deadline, until exactly `count` callers are queued.
    func waitForWaiters(_ count: Int) async throws {
        try await BoundedWaitTimedOut.wait(for: "\(count) queued lock callers") {
            waiterCount == count
        }
    }
}
