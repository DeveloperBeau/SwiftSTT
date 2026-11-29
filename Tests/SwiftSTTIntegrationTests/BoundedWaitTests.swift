import Testing

/// Checks the deadline that every lock wait in these tests relies on.
///
/// Runs in the default gate. It uses no file, no model and no network.
@Suite("Bounded wait", .timeLimit(.minutes(1)))
struct BoundedWaitTests {

    @Test("A wait whose condition never holds throws and names what it waited for")
    func waitThatNeverSucceedsThrows() async {
        let clock = ContinuousClock()
        let started = clock.now
        await #expect {
            try await BoundedWaitTimedOut.wait(
                for: "a thing that never happens", timeout: .milliseconds(50)
            ) { false }
        } throws: { error in
            (error as? BoundedWaitTimedOut)?.description
                == "Timed out waiting for a thing that never happens"
        }
        let elapsed = clock.now - started
        #expect(elapsed >= .milliseconds(50))
        #expect(elapsed < .seconds(5))
    }

    @Test("A wait whose condition already holds returns with a zero timeout in a cancelled task")
    func heldConditionReturnsBeforeAnyCheck() async throws {
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await BoundedWaitTimedOut.wait(
                for: "a thing that has happened", timeout: .zero
            ) { true }
        }
        try await BoundedWaitTimedOut.value(of: task, for: "the satisfied wait to end")
    }

    @Test("A wait in an already cancelled task throws a cancellation error before its deadline")
    func waitInCancelledTaskThrowsCancellation() async {
        let clock = ContinuousClock()
        let started = clock.now
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await BoundedWaitTimedOut.wait(for: "a thing that never happens") { false }
        }
        await #expect(throws: CancellationError.self) {
            try await BoundedWaitTimedOut.value(
                of: task, for: "the cancelled wait to end", timeout: .seconds(15))
        }
        #expect(clock.now - started < .seconds(5))
    }

    @Test("A cancelled wait whose deadline has already passed throws CancellationError")
    func cancelledWaitPastDeadlineThrowsCancellation() async {
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await BoundedWaitTimedOut.wait(
                for: "a thing that never happens", timeout: .zero
            ) { false }
        }
        await #expect(throws: CancellationError.self) {
            try await BoundedWaitTimedOut.value(of: task, for: "the cancelled wait to end")
        }
    }

    @Test("A wait cancelled after it has started throws CancellationError")
    func waitCancelledWhileWaitingThrowsCancellation() async {
        let task = Task {
            var checks = 0
            try await BoundedWaitTimedOut.wait(
                for: "a thing that never happens", timeout: .seconds(2)
            ) {
                checks += 1
                if checks == 3 { withUnsafeCurrentTask { $0?.cancel() } }
                return false
            }
        }
        await #expect(throws: CancellationError.self) {
            try await BoundedWaitTimedOut.value(of: task, for: "the cancelled wait to end")
        }
    }

    @Test("The value of a task that ends is returned")
    func endedTaskValueIsReturned() async throws {
        let task = Task<Int, any Error> { 7 }
        #expect(try await BoundedWaitTimedOut.value(of: task, for: "the number") == 7)
    }

    @Test("A failed task throws its own error from the bounded value")
    func failedTaskErrorIsThrown() async {
        struct ProbeFailure: Error {}
        let task = Task<Int, any Error> { throw ProbeFailure() }
        await #expect(throws: ProbeFailure.self) {
            _ = try await BoundedWaitTimedOut.value(
                of: task, for: "the failing task", timeout: .seconds(2))
        }
    }

    @Test("The bounded value of a task still running at its deadline throws and names it")
    func runningTaskTimesOutByName() async {
        // It outlasts the deadline and still ends, so a missing bound fails this test
        // and does not hang it.
        let task = Task<Int, any Error> {
            try await Task.sleep(for: .seconds(2))
            return 7
        }
        defer { task.cancel() }
        await #expect {
            _ = try await BoundedWaitTimedOut.value(
                of: task, for: "a slow task", timeout: .milliseconds(50))
        } throws: { error in
            (error as? BoundedWaitTimedOut)?.description == "Timed out waiting for a slow task"
        }
    }
}
