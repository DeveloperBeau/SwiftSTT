import Testing

/// Checks the deadline that every lock wait in these tests relies on.
///
/// Runs in the default gate. It uses no file, no model and no network.
@Suite("Bounded wait", .timeLimit(.minutes(1)))
struct BoundedWaitTests {

    @Test("A wait whose condition never holds throws and names what it waited for")
    func waitThatNeverSucceedsThrows() async {
        await #expect {
            try await BoundedWaitTimedOut.wait(
                for: "a thing that never happens", timeout: .milliseconds(50)
            ) { false }
        } throws: { error in
            (error as? BoundedWaitTimedOut)?.description
                == "Timed out waiting for a thing that never happens"
        }
    }

    @Test("A wait in an already cancelled task throws a cancellation error before its deadline")
    func waitInCancelledTaskThrowsCancellation() async {
        let clock = ContinuousClock()
        let started = clock.now
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await BoundedWaitTimedOut.wait(for: "a thing that never happens") { false }
        }
        let result = await task.result
        #expect(throws: CancellationError.self) { try result.get() }
        #expect(clock.now - started < .seconds(5))
    }
}
