import Synchronization

/// A wait that gave up, named after the thing that never happened.
struct BoundedWaitTimedOut: Error, CustomStringConvertible {

    /// What the test was waiting for.
    let awaited: String

    var description: String { "Timed out waiting for \(awaited)" }

    /// Yields until `condition` holds, and throws when it has not within `timeout`.
    ///
    /// It has its own deadline because a test time limit only cancels the test. That
    /// does not end a wait on a lock whose cancellation is the thing that is broken.
    static func wait(
        for awaited: String,
        timeout: Duration = .seconds(10),
        until condition: () async -> Bool
    ) async throws {
        let deadline = ContinuousClock.now + timeout
        while !(await condition()) {
            try Task.checkCancellation()
            guard ContinuousClock.now < deadline else {
                throw BoundedWaitTimedOut(awaited: awaited)
            }
            await Task.yield()
        }
    }

    /// Returns the value of `task`, or throws its error, once it ends within `timeout`.
    ///
    /// A test time limit does not cancel an unstructured task, so awaiting one directly
    /// can hang. This throws a named ``BoundedWaitTimedOut`` instead.
    static func value<Value: Sendable>(
        of task: Task<Value, any Error>,
        for awaited: String,
        timeout: Duration = .seconds(10)
    ) async throws -> Value {
        let finished = Mutex(false)
        Task {
            _ = await task.result
            finished.withLock { $0 = true }
        }
        try await wait(for: awaited, timeout: timeout) { finished.withLock { $0 } }
        return try await task.value
    }
}
