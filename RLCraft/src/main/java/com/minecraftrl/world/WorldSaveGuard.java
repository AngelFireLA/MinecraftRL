package com.minecraftrl.world;

import net.minecraft.nbt.CompressedStreamTools;
import net.minecraft.nbt.NBTTagCompound;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.Locale;
import java.util.zip.GZIPInputStream;

/**
 * Validates, and if needed repairs, the save the mod is about to auto-load.
 *
 * <p>Minecraft 1.8.9 writes {@code level.dat} as {@code level.dat_new}, then deletes
 * {@code level.dat_old}, renames {@code level.dat} to {@code level.dat_old} and renames
 * the new file into place. A process killed between those steps can leave the world
 * without {@code level.dat}. Vanilla then silently falls back to a world description
 * rebuilt from {@code WorldSettings}, which drops the superflat layers and generates
 * grass and dirt terrain. RL tasks assume an empty void, so this guard restores the
 * newest complete copy instead and refuses any world that is not a void superflat.
 */
public final class WorldSaveGuard {
    static final String LEVEL = "level.dat";
    static final String LEVEL_NEW = "level.dat_new";
    static final String LEVEL_OLD = "level.dat_old";
    private static final String RESTORE_TEMPORARY = "level.dat_restore";

    /** Newest first: level.dat_new is complete once the rename sequence has started. */
    private static final String[] BACKUPS = {LEVEL_NEW, LEVEL_OLD};

    private WorldSaveGuard() {
    }

    public static final class Result {
        public final boolean loadable;
        /** Failure reason, or a note describing a repair; empty when nothing happened. */
        public final String message;

        private Result(boolean loadable, String message) {
            this.loadable = loadable;
            this.message = message;
        }

        static Result ok(String note) {
            return new Result(true, note);
        }

        static Result refuse(String reason) {
            return new Result(false, reason);
        }
    }

    /** Ensures {@code worldDirectory/level.dat} is readable and describes a void world. */
    public static Result prepare(File worldDirectory) {
        if (!worldDirectory.isDirectory()) {
            return Result.refuse("world save directory does not exist: " + worldDirectory);
        }

        String note = "";
        File level = new File(worldDirectory, LEVEL);
        NBTTagCompound data = readWorldData(level);
        if (data == null) {
            boolean unreadableLevelPresent = level.exists();
            String restoredFrom = null;
            for (String backup : BACKUPS) {
                File candidate = new File(worldDirectory, backup);
                data = readWorldData(candidate);
                if (data != null) {
                    try {
                        install(candidate, level);
                    } catch (IOException error) {
                        return Result.refuse("could not restore " + level + " from " + backup
                                + ": " + error.getMessage());
                    }
                    restoredFrom = backup;
                    break;
                }
            }
            if (restoredFrom == null) {
                return Result.refuse("world " + worldDirectory.getName()
                        + " has no readable level.dat, level.dat_new or level.dat_old in "
                        + worldDirectory + "; regenerate it with"
                        + " HeadlessMC/template/create_void_world.py");
            }
            note = "restored level.dat from " + restoredFrom + " in " + worldDirectory
                    + (unreadableLevelPresent ? " (the unreadable level.dat was kept as "
                    + LEVEL + "_corrupt-*)" : "");
        }

        String generatorName = data.getString("generatorName");
        String generatorOptions = data.getString("generatorOptions");
        if (!isVoidGenerator(generatorName, generatorOptions)) {
            return Result.refuse("refusing to load world " + worldDirectory.getName()
                    + ": generator " + describe(generatorName, generatorOptions)
                    + " is not a void superflat world");
        }
        return Result.ok(note);
    }

    /** Matches what FlatGeneratorInfo.createFlatGeneratorFromString accepts as all-air layers. */
    public static boolean isVoidGenerator(String generatorName, String generatorOptions) {
        return "flat".equalsIgnoreCase(generatorName == null ? "" : generatorName.trim())
                && isVoidFlatPreset(generatorOptions);
    }

    static boolean isVoidFlatPreset(String options) {
        if (options == null) {
            return false;
        }
        String[] parts = options.split(";", -1);
        // Minecraft treats an unversioned preset as version 0 and anything it cannot
        // parse as the default grass world, so every rejection here mirrors that.
        int version;
        try {
            version = parts.length == 1 ? 0 : Integer.parseInt(parts[0].trim());
        } catch (NumberFormatException notVersioned) {
            return false;
        }
        if (version < 0 || version > 3) {
            return false;
        }
        String layers = parts[parts.length == 1 ? 0 : 1];
        if (layers.trim().isEmpty()) {
            return false;
        }
        for (String layer : layers.split(",", -1)) {
            if (!isAirLayer(version, layer.trim())) {
                return false;
            }
        }
        return true;
    }

    private static boolean isAirLayer(int version, String layer) {
        String[] countAndBlock = version >= 3 ? layer.split("\\*", 2) : layer.split("x", 2);
        if (countAndBlock.length == 2 && !isInteger(countAndBlock[0])) {
            return false;
        }
        String block = countAndBlock[countAndBlock.length - 1];
        if (version < 3) {
            String[] idAndMeta = block.split(":", 2);
            return isInteger(idAndMeta[0]) && Integer.parseInt(idAndMeta[0]) == 0
                    && (idAndMeta.length == 1 || isInteger(idAndMeta[1]));
        }
        String[] name = block.toLowerCase(Locale.ROOT).split(":", 3);
        if (name.length >= 2 && "minecraft".equals(name[0]) && "air".equals(name[1])) {
            return name.length == 2 || isInteger(name[2]);
        }
        return "air".equals(name[0]) && (name.length == 1
                || (name.length == 2 && isInteger(name[1])));
    }

    private static boolean isInteger(String value) {
        try {
            Integer.parseInt(value.trim());
            return true;
        } catch (NumberFormatException error) {
            return false;
        }
    }

    /** The {@code Data} compound of a complete level file, or null if missing or unreadable. */
    static NBTTagCompound readWorldData(File file) {
        if (!file.isFile()) {
            return null;
        }
        try {
            // Inflate to the end first: that verifies the gzip CRC and length trailer, so
            // a file cut off by a killed writer is rejected even if its NBT prefix parses.
            byte[] nbt = inflate(file);
            NBTTagCompound root = CompressedStreamTools.read(
                    new DataInputStream(new ByteArrayInputStream(nbt)));
            return root != null && root.hasKey("Data", 10) ? root.getCompoundTag("Data") : null;
        } catch (IOException | RuntimeException unreadable) {
            return null;
        }
    }

    private static byte[] inflate(File file) throws IOException {
        try (InputStream input = new GZIPInputStream(new FileInputStream(file))) {
            ByteArrayOutputStream output = new ByteArrayOutputStream();
            byte[] buffer = new byte[8192];
            int read;
            while ((read = input.read(buffer)) != -1) {
                output.write(buffer, 0, read);
            }
            return output.toByteArray();
        }
    }

    /** Copies a verified backup over level.dat, keeping the backup and any corrupt file. */
    private static void install(File source, File level) throws IOException {
        File directory = level.getParentFile();
        File temporary = new File(directory, RESTORE_TEMPORARY);
        Files.copy(source.toPath(), temporary.toPath(), StandardCopyOption.REPLACE_EXISTING);
        if (level.exists()) {
            File corrupt = new File(directory, LEVEL + "_corrupt-" + System.currentTimeMillis());
            Files.move(level.toPath(), corrupt.toPath());
        }
        Files.move(temporary.toPath(), level.toPath());
    }

    private static String describe(String name, String options) {
        return "'" + (name == null || name.isEmpty() ? "default" : name) + "' with options '"
                + (options == null ? "" : options) + "'";
    }
}
