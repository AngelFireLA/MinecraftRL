package com.minecraftrl.world;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

public final class IntegratedServerShutdownSelfTest {
    private static final Runnable NO_GATE = new Runnable() {
        @Override
        public void run() {
        }
    };

    public static void main(String[] args) throws Exception {
        checkStoppedServerIsLeftAlone();
        checkServerWithoutThreadStopsOnCaller();
        checkHookWaitsForServerThreadSave();
        checkGatedServerIsReleasedBeforeWaiting();
        checkStuckServerTimesOutWithoutSecondSave();
        System.out.println("IntegratedServerShutdown self-test passed");
    }

    private static void checkStoppedServerIsLeftAlone() {
        FakeServer server = new FakeServer(null);
        server.stopped = true;
        IntegratedServerShutdown.Outcome outcome =
                IntegratedServerShutdown.stopAndAwait(server, NO_GATE, 1000L);
        require(outcome == IntegratedServerShutdown.Outcome.ALREADY_STOPPED, "unexpected " + outcome);
        require(server.callerSaves.get() == 0, "a stopped server was saved again");
    }

    private static void checkServerWithoutThreadStopsOnCaller() {
        FakeServer server = new FakeServer(null);
        IntegratedServerShutdown.Outcome outcome =
                IntegratedServerShutdown.stopAndAwait(server, NO_GATE, 1000L);
        require(outcome == IntegratedServerShutdown.Outcome.STOPPED_ON_CALLING_THREAD,
                "unexpected " + outcome);
        require(server.callerSaves.get() == 1, "vanilla stop was not used without a server thread");
    }

    /**
     * The regression: the hook must return only after the server thread's own save
     * finished, and must never start a second, concurrent save.
     */
    private static void checkHookWaitsForServerThreadSave() throws Exception {
        final FakeServer server = new FakeServer(null);
        final AtomicBoolean saveFinished = new AtomicBoolean();
        Thread serverThread = serverLoop(server, new Runnable() {
            @Override
            public void run() {
                sleep(300L);
                saveFinished.set(true);
            }
        }, null);
        server.thread = serverThread;
        serverThread.start();

        IntegratedServerShutdown.Outcome outcome =
                IntegratedServerShutdown.stopAndAwait(server, NO_GATE, 5000L);
        require(outcome == IntegratedServerShutdown.Outcome.STOPPED_BY_SERVER_THREAD,
                "unexpected " + outcome);
        require(saveFinished.get(), "hook returned before the server thread finished saving");
        require(server.callerSaves.get() == 0, "hook saved concurrently with the server thread");
    }

    /** A server parked at an RL tick gate only reaches its loop condition once released. */
    private static void checkGatedServerIsReleasedBeforeWaiting() throws Exception {
        final FakeServer server = new FakeServer(null);
        final CountDownLatch gate = new CountDownLatch(1);
        Thread serverThread = serverLoop(server, NO_GATE, gate);
        server.thread = serverThread;
        serverThread.start();

        IntegratedServerShutdown.Outcome outcome = IntegratedServerShutdown.stopAndAwait(
                server, new Runnable() {
                    @Override
                    public void run() {
                        gate.countDown();
                    }
                }, 5000L);
        require(outcome == IntegratedServerShutdown.Outcome.STOPPED_BY_SERVER_THREAD,
                "gated server did not stop: " + outcome);
    }

    private static void checkStuckServerTimesOutWithoutSecondSave() throws Exception {
        final FakeServer server = new FakeServer(null);
        final CountDownLatch never = new CountDownLatch(1);
        Thread stuck = new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    never.await();
                } catch (InterruptedException ignored) {
                    Thread.currentThread().interrupt();
                }
            }
        }, "stuck server");
        stuck.setDaemon(true);
        server.thread = stuck;
        stuck.start();

        long started = System.nanoTime();
        IntegratedServerShutdown.Outcome outcome =
                IntegratedServerShutdown.stopAndAwait(server, NO_GATE, 200L);
        long elapsedMillis = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - started);
        require(outcome == IntegratedServerShutdown.Outcome.TIMED_OUT, "unexpected " + outcome);
        require(elapsedMillis < 2000L, "timeout was not honoured: " + elapsedMillis + " ms");
        require(server.callerSaves.get() == 0, "timed-out hook started a concurrent save");
        never.countDown();
    }

    /** Mimics MinecraftServer.run(): tick until asked to stop, then save, then mark stopped. */
    private static Thread serverLoop(final FakeServer server, final Runnable save,
                                     final CountDownLatch gate) {
        Thread thread = new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    if (gate != null) {
                        gate.await();
                    }
                    while (server.running) {
                        sleep(5L);
                    }
                    save.run();
                    server.stopped = true;
                } catch (InterruptedException interrupted) {
                    Thread.currentThread().interrupt();
                }
            }
        }, "fake server");
        thread.setDaemon(true);
        return thread;
    }

    private static final class FakeServer implements IntegratedServerShutdown.Server {
        volatile boolean running = true;
        volatile boolean stopped;
        volatile Thread thread;
        final AtomicInteger callerSaves = new AtomicInteger();

        FakeServer(Thread thread) {
            this.thread = thread;
        }

        @Override
        public boolean isStopped() {
            return stopped;
        }

        @Override
        public Thread thread() {
            return thread;
        }

        @Override
        public void requestStop() {
            running = false;
        }

        @Override
        public void stopOnCallingThread() {
            callerSaves.incrementAndGet();
            stopped = true;
        }
    }

    private static void sleep(long millis) {
        try {
            Thread.sleep(millis);
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
        }
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
