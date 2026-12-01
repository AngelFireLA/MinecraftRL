package com.minecraftrl.world;

import com.minecraftrl.MinecraftRLMod;
import com.minecraftrl.RuntimeConfig;
import com.minecraftrl.network.TcpBridgeClient;
import com.minecraftrl.network.WireMessage;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.GuiMainMenu;
import net.minecraft.server.integrated.IntegratedServer;
import net.minecraft.world.WorldServer;
import net.minecraft.world.storage.WorldInfo;

import java.io.File;

/**
 * Opens one configured existing single-player save when the main menu becomes ready,
 * after repairing or refusing a save that lost its level.dat (see WorldSaveGuard).
 */
public final class AutomaticWorldLoader {
    private enum State {
        DISABLED,
        WAITING_FOR_MENU,
        STARTED,
        VERIFIED,
        FAILED
    }

    private final RuntimeConfig config;
    private final TcpBridgeClient bridge;
    private State state;
    private String failure = "";
    private long failureReportedEpoch = -1L;

    public AutomaticWorldLoader(RuntimeConfig config, TcpBridgeClient bridge) {
        this.config = config;
        this.bridge = bridge;
        this.state = config.shouldAutoLoadWorld() ? State.WAITING_FOR_MENU : State.DISABLED;
    }

    /** False until an auto-loaded world is confirmed void; Python must not reset it before. */
    public boolean isWorldAccepted() {
        return state == State.DISABLED || state == State.VERIFIED;
    }

    public void onClientTick() {
        if (state == State.WAITING_FOR_MENU) {
            launchWhenMenuReady();
        } else if (state == State.STARTED) {
            verifyLoadedWorld();
        }
        if (state == State.FAILED) {
            reportFailure();
        }
    }

    private void launchWhenMenuReady() {
        Minecraft minecraft = Minecraft.getMinecraft();
        if (minecraft.theWorld != null || minecraft.isIntegratedServerRunning()) {
            state = State.STARTED;
            return;
        }
        if (!(minecraft.currentScreen instanceof GuiMainMenu)) return;

        String saveDirectory = config.getWorld();
        try {
            File worldDirectory = new File(new File(minecraft.mcDataDir, "saves"), saveDirectory);
            WorldSaveGuard.Result guard = WorldSaveGuard.prepare(worldDirectory);
            if (!guard.loadable) {
                fail(guard.message);
                return;
            }
            if (!guard.message.isEmpty()) {
                MinecraftRLMod.LOGGER.warn("Instance {}: {}", config.getInstanceId(), guard.message);
            }

            WorldInfo worldInfo = minecraft.getSaveLoader().getWorldInfo(saveDirectory);
            if (worldInfo == null || !minecraft.getSaveLoader().canLoadWorld(saveDirectory)) {
                fail("configured world save does not exist or cannot be loaded: " + saveDirectory);
                return;
            }

            state = State.STARTED;
            MinecraftRLMod.LOGGER.info("Instance {} auto-loading world {}",
                    config.getInstanceId(), saveDirectory);
            minecraft.launchIntegratedServer(saveDirectory, worldInfo.getWorldName(), null);
        } catch (RuntimeException error) {
            fail("failed to auto-load world " + saveDirectory + ": " + error.getMessage());
        }
    }

    /**
     * The server reads level.dat again on its own thread and, if that read fails, builds
     * a flat world without the configured air layers. Check what actually loaded.
     */
    private void verifyLoadedWorld() {
        Minecraft minecraft = Minecraft.getMinecraft();
        IntegratedServer server = minecraft.getIntegratedServer();
        if (server == null || minecraft.theWorld == null || server.worldServers == null
                || server.worldServers.length == 0 || server.worldServers[0] == null) {
            return;
        }
        WorldServer overworld = server.worldServers[0];
        WorldInfo loaded = overworld.getWorldInfo();
        String generatorName = loaded.getTerrainType().getWorldTypeName();
        String generatorOptions = loaded.getGeneratorOptions();
        if (WorldSaveGuard.isVoidGenerator(generatorName, generatorOptions)) {
            state = State.VERIFIED;
            return;
        }
        fail("refusing to use world " + config.getWorld() + ": the integrated server loaded"
                + " generator '" + generatorName + "' with options '" + generatorOptions
                + "', not a void superflat world");
    }

    private void fail(String message) {
        state = State.FAILED;
        failure = message;
        MinecraftRLMod.LOGGER.error("Instance {}: {}", config.getInstanceId(), message);
    }

    /** Once per TCP connection, so a Python session that connects later still fails fast. */
    private void reportFailure() {
        if (!bridge.isConnected()) return;
        long epoch = bridge.getConnectionEpoch();
        if (epoch != failureReportedEpoch && bridge.sendProtocol(WireMessage.clientError(failure))) {
            failureReportedEpoch = epoch;
        }
    }
}
