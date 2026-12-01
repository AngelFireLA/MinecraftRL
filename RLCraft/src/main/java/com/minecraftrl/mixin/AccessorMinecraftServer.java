package com.minecraftrl.mixin;

import net.minecraft.server.MinecraftServer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(MinecraftServer.class)
public interface AccessorMinecraftServer {
    @Accessor("serverThread")
    Thread minecraftRl$getServerThread();

    /**
     * MinecraftServer.initiateShutdown() without IntegratedServer's override, which
     * blocks until the server thread runs a scheduled task and would hang a shutdown
     * hook whose server thread has already left its loop.
     */
    @Accessor("serverRunning")
    void minecraftRl$setServerRunning(boolean running);
}
