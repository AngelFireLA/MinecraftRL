package com.minecraftrl.world;

import net.minecraft.nbt.CompressedStreamTools;
import net.minecraft.nbt.NBTTagCompound;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.nio.file.Files;

public final class WorldSaveGuardSelfTest {
    private static final String VOID = "3;minecraft:air;1;";

    public static void main(String[] args) throws IOException {
        checkPresetParsing();

        File root = Files.createTempDirectory("minecraftrl-world-guard").toFile();
        try {
            checkHealthyWorldIsUntouched(new File(root, "healthy"));
            checkRestoresFromOldWhenOnlyOldSurvives(new File(root, "old-only"));
            checkPrefersCompleteNewOverOld(new File(root, "new-and-old"));
            checkSkipsTruncatedCopies(new File(root, "truncated"));
            checkRefusesWorldWithoutAnyLevelFile(new File(root, "incident"));
            checkRefusesNonVoidGenerator(new File(root, "terrain"));
            WorldSaveGuard.Result missing = WorldSaveGuard.prepare(new File(root, "missing"));
            require(!missing.loadable, "a missing save directory was accepted");
        } finally {
            deleteRecursively(root);
        }
        System.out.println("WorldSaveGuard self-test passed");
    }

    private static void checkPresetParsing() {
        String[] voidPresets = {
                VOID,
                "3;minecraft:air;1;village",
                "3;air;1;",
                "3;2*minecraft:air,minecraft:air:0;127;decoration",
                "2;0;1;",
                "2;3x0,0:0;1;",
                "0",
        };
        for (String preset : voidPresets) {
            require(WorldSaveGuard.isVoidGenerator("flat", preset), "rejected void preset " + preset);
        }
        require(WorldSaveGuard.isVoidGenerator("FLAT", VOID), "generator names are case-insensitive");

        String[] terrainPresets = {
                null,
                "",
                // WorldSettings(WorldInfo) drops the options, so a rebuilt world gets this default.
                "2;7,2x3,2;1;village",
                "3;minecraft:bedrock,2*minecraft:dirt,minecraft:grass;1;village",
                "3;minecraft:air,minecraft:stone;1;",
                "3;;1;",
                "3;x*minecraft:air;1;",
                "4;minecraft:air;1;",
                "minecraft:air",
                "3;minecraft:not_a_block;1;",
        };
        for (String preset : terrainPresets) {
            require(!WorldSaveGuard.isVoidGenerator("flat", preset), "accepted terrain preset " + preset);
        }
        require(!WorldSaveGuard.isVoidGenerator("default", VOID), "accepted a non-flat generator");
        require(!WorldSaveGuard.isVoidGenerator(null, VOID), "accepted a missing generator name");
    }

    private static void checkHealthyWorldIsUntouched(File world) throws IOException {
        writeLevel(new File(world, "level.dat"), VOID, 1);
        long modified = new File(world, "level.dat").lastModified();
        WorldSaveGuard.Result result = WorldSaveGuard.prepare(world);
        require(result.loadable && result.message.isEmpty(), "healthy world was not accepted as-is");
        require(new File(world, "level.dat").lastModified() == modified, "healthy level.dat was rewritten");
    }

    /** A kill after "rename level.dat to level.dat_old" whose level.dat_new was lost. */
    private static void checkRestoresFromOldWhenOnlyOldSurvives(File world) throws IOException {
        writeLevel(new File(world, "level.dat_old"), VOID, 2);
        WorldSaveGuard.Result result = WorldSaveGuard.prepare(world);
        require(result.loadable, "world with level.dat_old was refused: " + result.message);
        require(result.message.contains("level.dat_old"), "repair was not reported: " + result.message);
        require(spawnX(new File(world, "level.dat")) == 2, "level.dat was not restored from level.dat_old");
        require(new File(world, "level.dat_old").isFile(), "the backup itself was consumed");
        require(!new File(world, "level.dat_restore").exists(), "temporary restore file was left behind");
    }

    /** A kill between "rename level.dat to level.dat_old" and "rename level.dat_new". */
    private static void checkPrefersCompleteNewOverOld(File world) throws IOException {
        writeLevel(new File(world, "level.dat_new"), VOID, 3);
        writeLevel(new File(world, "level.dat_old"), VOID, 2);
        WorldSaveGuard.Result result = WorldSaveGuard.prepare(world);
        require(result.loadable && result.message.contains("level.dat_new"),
                "complete level.dat_new was not preferred: " + result.message);
        require(spawnX(new File(world, "level.dat")) == 3, "level.dat was not restored from level.dat_new");
    }

    /** Two interleaved writers, or a kill mid-write, can leave truncated gzip files. */
    private static void checkSkipsTruncatedCopies(File world) throws IOException {
        writeLevel(new File(world, "level.dat"), VOID, 4);
        writeLevel(new File(world, "level.dat_new"), VOID, 5);
        writeLevel(new File(world, "level.dat_old"), VOID, 6);
        // Only the gzip trailer is missing: the NBT prefix alone would still parse.
        truncate(new File(world, "level.dat"), 6);
        File partialNew = new File(world, "level.dat_new");
        truncate(partialNew, partialNew.length() / 2);
        WorldSaveGuard.Result result = WorldSaveGuard.prepare(world);
        require(result.loadable && result.message.contains("level.dat_old"),
                "truncated copies were not skipped: " + result.message);
        require(spawnX(new File(world, "level.dat")) == 6, "level.dat was not restored from level.dat_old");
        File[] kept = world.listFiles((directory, name) -> name.startsWith("level.dat_corrupt-"));
        require(kept != null && kept.length == 1, "the unreadable level.dat was not kept aside");
    }

    /** The 2026-12-01 layout: only level.dat_mcr, region and playerdata survived. */
    private static void checkRefusesWorldWithoutAnyLevelFile(File world) throws IOException {
        writeLevel(new File(world, "level.dat_mcr"), VOID, 7);
        require(new File(world, "region").mkdirs() && new File(world, "playerdata").mkdirs(),
                "could not create incident fixture");
        WorldSaveGuard.Result result = WorldSaveGuard.prepare(world);
        require(!result.loadable, "a world without level.dat was accepted");
        require(result.message.contains("create_void_world.py"),
                "refusal does not say how to regenerate: " + result.message);
        require(!new File(world, "level.dat").exists(), "refusal still created a level.dat");
    }

    private static void checkRefusesNonVoidGenerator(File world) throws IOException {
        writeLevel(new File(world, "level.dat"), "", 8);
        WorldSaveGuard.Result result = WorldSaveGuard.prepare(world);
        require(!result.loadable && result.message.contains("not a void"),
                "non-void world was accepted: " + result.message);
    }

    private static void writeLevel(File file, String generatorOptions, int spawnX) throws IOException {
        File directory = file.getParentFile();
        if (!directory.isDirectory() && !directory.mkdirs()) {
            throw new IOException("could not create " + directory);
        }
        NBTTagCompound data = new NBTTagCompound();
        data.setString("LevelName", "void");
        data.setString("generatorName", "flat");
        data.setString("generatorOptions", generatorOptions);
        data.setInteger("SpawnX", spawnX);
        NBTTagCompound root = new NBTTagCompound();
        root.setTag("Data", data);
        try (OutputStream output = new FileOutputStream(file)) {
            CompressedStreamTools.writeCompressed(root, output);
        }
    }

    private static int spawnX(File level) {
        NBTTagCompound data = WorldSaveGuard.readWorldData(level);
        require(data != null, "unreadable " + level);
        return data.getInteger("SpawnX");
    }

    private static void truncate(File file, long bytesToRemove) throws IOException {
        try (RandomAccessFile handle = new RandomAccessFile(file, "rw")) {
            handle.setLength(handle.length() - bytesToRemove);
        }
    }

    private static void deleteRecursively(File file) {
        File[] children = file.listFiles();
        if (children != null) {
            for (File child : children) {
                deleteRecursively(child);
            }
        }
        if (!file.delete() && file.exists()) {
            System.err.println("Could not delete " + file);
        }
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
