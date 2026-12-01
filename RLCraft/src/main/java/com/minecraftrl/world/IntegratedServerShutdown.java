package com.minecraftrl.world;

import com.minecraftrl.mixin.AccessorMinecraftServer;
import com.minecraftrl.tick.TickController;
import net.minecraft.server.integrated.IntegratedServer;

import java.io.FileDescriptor;
import java.io.FileOutputStream;
import java.io.PrintStream;

/**
 * Lets the JVM shutdown hook stop the integrated server without racing its own thread.
 *
 * <p>On {@code quit}, the client unloads its world, which asks the server thread to stop
 * and save. Forge would then wait for it, but the loading-screen update before that wait
 * throws {@code MinecraftError} once {@code Minecraft.running} is false, so the client
 * calls {@code System.exit} while the server thread is still saving. Vanilla's
 * "Client Shutdown Thread" then calls {@code stopServer()} a second time on its own
 * thread, two saves of {@code level.dat} interleave, and the JVM halts as soon as the
 * hook returns, possibly in the middle of the server thread's save. Here the hook asks
 * the server thread to stop, releases any RL tick gate, and joins that thread instead,
 * so exactly one thread saves and the JVM cannot exit before it finishes.
 */
public final class IntegratedServerShutdown {
    /**
     * Upper bound for the hook's wait. It stays below the 30 s that
     * {@code benchmark_matrix.py} allows after {@code quit}, so a server that never
     * finishes still lets the JVM exit on its own before the harness kills it.
     */
    public static final long SAVE_TIMEOUT_MILLIS = 20_000L;

    public enum Outcome {
        ALREADY_STOPPED,
        STOPPED_BY_SERVER_THREAD,
        STOPPED_ON_CALLING_THREAD,
        TIMED_OUT,
        INTERRUPTED
    }

    /** The parts of {@code MinecraftServer} the shutdown needs, so it can be tested alone. */
    public interface Server {
        boolean isStopped();

        /** The thread running {@code MinecraftServer.run()}, or null if none was started. */
        Thread thread();

        /** Makes the server loop exit and save on its own thread. */
        void requestStop();

        /** Vanilla's direct {@code stopServer()}, safe only when no server thread runs. */
        void stopOnCallingThread();
    }

    private IntegratedServerShutdown() {
    }

    /** Replaces vanilla's {@code Minecraft.stopIntegratedServer()} in the shutdown hook. */
    public static void runFromShutdownHook(final IntegratedServer server) {
        final AccessorMinecraftServer internals = (AccessorMinecraftServer) server;
        log("Waiting up to {} ms for the integrated server to finish saving",
                SAVE_TIMEOUT_MILLIS);
        Outcome outcome = stopAndAwait(new Server() {
            @Override
            public boolean isStopped() {
                return server.isServerStopped();
            }

            @Override
            public Thread thread() {
                return internals.minecraftRl$getServerThread();
            }

            @Override
            public void requestStop() {
                internals.minecraftRl$setServerRunning(false);
            }

            @Override
            public void stopOnCallingThread() {
                server.stopServer();
            }
        }, new Runnable() {
            @Override
            public void run() {
                TickController.INSTANCE.setMode(TickController.Mode.VANILLA);
            }
        }, SAVE_TIMEOUT_MILLIS);
        if (outcome == Outcome.TIMED_OUT || outcome == Outcome.INTERRUPTED) {
            log("Integrated server did not finish saving before exit: {}", outcome);
        } else {
            log("Integrated server stopped and saved before exit: {}", outcome);
        }
    }

    /**
     * Log4j's own shutdown hook can stop its appenders while this one still runs, and
     * FML routes System.out/err through log4j, so these lines go to the process's raw
     * stderr, which the launcher forwards to the harness logs.
     */
    private static void log(String message, Object argument) {
        String line = "[MinecraftRL shutdown] " + message.replace("{}", String.valueOf(argument));
        RAW_STDERR.println(line);
        RAW_STDERR.flush();
    }

    private static final PrintStream RAW_STDERR =
            new PrintStream(new FileOutputStream(FileDescriptor.err), true);

    public static Outcome stopAndAwait(Server server, Runnable releaseTickGates, long timeoutMillis) {
        if (server.isStopped()) {
            return Outcome.ALREADY_STOPPED;
        }
        Thread serverThread = server.thread();
        if (serverThread == null || !serverThread.isAlive()
                || serverThread == Thread.currentThread()) {
            // Nothing else can be saving, so vanilla's direct stop cannot interleave.
            server.stopOnCallingThread();
            return Outcome.STOPPED_ON_CALLING_THREAD;
        }

        // A server parked at an RL STEP/SYNC gate would never reach its loop condition.
        releaseTickGates.run();
        server.requestStop();
        try {
            serverThread.join(timeoutMillis);
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            return Outcome.INTERRUPTED;
        }
        return serverThread.isAlive() && !server.isStopped()
                ? Outcome.TIMED_OUT
                : Outcome.STOPPED_BY_SERVER_THREAD;
    }
}
