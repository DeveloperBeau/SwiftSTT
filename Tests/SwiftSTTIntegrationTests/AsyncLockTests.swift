import Testing

/// Checks the lock that serialises model preparation.
///
/// Runs in the default gate. It uses no file, no model and no network. A caller is
/// known to be queued before the next one starts, so no test depends on timing.
@Suite("Async lock", .timeLimit(.minutes(1)))
struct AsyncLockTests {

    @Test("Three queued callers acquire in the order they queued")
    func queuedCallersAcquireInOrder() async throws {
        // A lock that picks a waiter at random gets one round right one time in six,
        // so the order is checked over many rounds.
        for round in 1...20 {
            let lock = AsyncLock()
            let log = LockEventLog()
            try await lock.acquire()
            for position in 1...3 {
                log.startCaller("\(position)", on: lock)
                try await lock.waitForWaiters(position)
            }
            #expect(log.events == [])

            await lock.release()

            try await BoundedWaitTimedOut.wait(for: "all three queued callers to acquire") {
                log.events.count == 3
            }
            try #require(
                log.events == ["1 acquired", "2 acquired", "3 acquired"], "Round \(round)")
        }
    }

    @Test("A cancelled queued caller throws CancellationError and a later caller acquires")
    func cancelledCallerStopsWaiting() async throws {
        let lock = AsyncLock()
        let log = LockEventLog()
        try await lock.acquire()
        let queued = log.startCaller("queued", on: lock)
        try await lock.waitForWaiters(1)

        queued.cancel()

        // The lock is still held, so only the cancellation can end this caller.
        try await log.wait(for: "queued cancelled")
        #expect(await lock.waiterCount == 0)

        await lock.release()
        log.startCaller("later", on: lock)
        try await log.wait(for: "later acquired")
        #expect(log.events == ["queued cancelled", "later acquired"])
    }

    @Test("Cancelling the first of two queued callers leaves the second next in line")
    func cancellingFirstOfTwoKeepsSecond() async throws {
        let lock = AsyncLock()
        let log = LockEventLog()
        try await lock.acquire()
        let first = log.startCaller("first", on: lock)
        try await lock.waitForWaiters(1)
        log.startCaller("second", on: lock)
        try await lock.waitForWaiters(2)

        first.cancel()

        try await log.wait(for: "first cancelled")
        #expect(await lock.waiterCount == 1)
        #expect(log.events == ["first cancelled"])

        await lock.release()
        try await log.wait(for: "second acquired")
        log.startCaller("later", on: lock)
        try await log.wait(for: "later acquired")
        #expect(log.events == ["first cancelled", "second acquired", "later acquired"])
    }

    @Test("A released lock with no waiters can be acquired again")
    func releasedLockIsAcquiredAgain() async throws {
        let lock = AsyncLock()
        let log = LockEventLog()
        log.startCaller("first", on: lock, keepsLock: true)
        try await log.wait(for: "first acquired")
        await lock.release()

        log.startCaller("second", on: lock)

        try await log.wait(for: "second acquired")
        #expect(log.events == ["first acquired", "second acquired"])
    }
}
