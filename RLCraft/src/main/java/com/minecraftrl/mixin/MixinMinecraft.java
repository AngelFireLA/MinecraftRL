package com.minecraftrl.mixin;

import com.minecraftrl.tick.TickController;
import com.minecraftrl.world.IntegratedServerShutdown;
import net.minecraft.client.Minecraft;
import net.minecraft.server.integrated.IntegratedServer;
import org.lwjgl.opengl.Display;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(Minecraft.class)
public abstract class MixinMinecraft {
    @Redirect(
            method = "updateDisplay",
            at = @At(value = "INVOKE", target = "Lorg/lwjgl/opengl/Display;update()V"))
    private void minecraftRl$skipHeadlessDisplayYieldDuringTraining() {
        TickController controller = TickController.INSTANCE;
        if (controller.getMode() != TickController.Mode.SYNC
                || !controller.isRenderSuppressed()) {
            Display.update();
        }
    }

    /**
     * Vanilla's "Client Shutdown Thread" calls this and then lets the JVM halt. Stopping
     * the server here on the hook thread races the server thread's own save, so the
     * server thread is asked to stop and joined instead (see IntegratedServerShutdown).
     */
    @Inject(method = "stopIntegratedServer", at = @At("HEAD"), cancellable = true)
    private static void minecraftRl$stopIntegratedServerOnItsOwnThread(CallbackInfo callback) {
        Minecraft minecraft = Minecraft.getMinecraft();
        IntegratedServer server = minecraft == null ? null : minecraft.getIntegratedServer();
        if (server != null) {
            callback.cancel();
            IntegratedServerShutdown.runFromShutdownHook(server);
        }
    }

    @Inject(method = "sendClickBlockToController", at = @At("HEAD"), cancellable = true)
    private void minecraftRl$suppressAttackDuringIntegrationTick(
            boolean leftClick, CallbackInfo callback) {
        if (TickController.INSTANCE.shouldSuppressSynchronizedAttackHandling()) {
            callback.cancel();
        }
    }
}
