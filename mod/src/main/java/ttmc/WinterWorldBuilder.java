package ttmc;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.minecraft.commands.arguments.blocks.BlockStateParser;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.Identifier;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.CampfireBlock;
import net.minecraft.world.level.block.LanternBlock;
import net.minecraft.world.level.block.Rotation;
import net.minecraft.world.level.block.SnowLayerBlock;
import net.minecraft.world.level.block.state.BlockState;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Native Minecraft 26.2 world builder for TTMC Winter Wonderland HD (Walkable 1/3 Scale).
 * Triggered ONLY when -Dttmc.buildWinterWorld=true or TTMC_BUILD_WINTER_WORLD=1 is set on runServer.
 *
 * Places all 123 supersampled 1/3-scale HD QBIN builds (112/112 unique models: 30-38b Nordic cabins,
 * 32-48b glowing Christmas trees, 58b Crystal Ice Palace, 42-46b Carousel & Ferris Wheel, 3-car Polar Express
 * train, crystal Ice Swan & Ice Stag) with native BlockState rotation + Pass 2 stair corner auto-connecting!
 */
public final class WinterWorldBuilder {
    private static final Logger LOG = LoggerFactory.getLogger("ttmc-winter");
    private static final int FLAGS = Block.UPDATE_CLIENTS | Block.UPDATE_KNOWN_SHAPE;

    private WinterWorldBuilder() {}

    public static void buildAndShutdown(MinecraftServer server) {
        long t0 = System.currentTimeMillis();
        try {
            Path configDir = TtmcMod.modelDir();
            Path planFile = configDir.resolve("winter_wonderland_playable_plan.json");
            if (!Files.exists(planFile)) {
                throw new IllegalStateException("Missing plan file: " + planFile.toAbsolutePath());
            }
            JsonObject plan = JsonParser.parseString(Files.readString(planFile)).getAsJsonObject();
            int groundY = plan.get("ground_y").getAsInt();
            ServerLevel level = server.getLevel(Level.OVERWORLD);
            if (level == null) throw new IllegalStateException("Overworld is null");

            LOG.info("[WinterWorld] Starting Walkable 1/3-Scale HD Winter Wonderland build (groundY={})...", groundY);
            Random rng = new Random(20261225L);

            // 1. Pave cozy avenues, Town Square, Royal Blue-Ice Avenue, 3-car Railway & Frozen Skating Lake
            buildTerrainAndRoadsPlayable(level, groundY, rng);
            LOG.info("[WinterWorld] Terrain, frozen lake, avenues, railway & terraces built ({} s)",
                    String.format("%.1f", (System.currentTimeMillis() - t0) / 1000.0));
            level.getChunkSource().save(false);

            // 2. Place all 123 supersampled HD QBIN builds with native directional rotation + stair auto-connect!
            Path buildsDir = configDir.resolve("builds");
            JsonArray placements = plan.getAsJsonArray("placements");
            int placedBuilds = 0;
            long totalBlocks = 0;
            long totalStairs = 0;

            for (JsonElement el : placements) {
                JsonObject p = el.getAsJsonObject();
                String id = p.get("id").getAsString();
                int cx = p.get("cx").getAsInt();
                int cz = p.get("cz").getAsInt();
                int y0 = p.get("y").getAsInt();
                int rot = p.get("rot").getAsInt();

                Path qfile = buildsDir.resolve(id + ".qbin");
                long[] res = placeRotatedQbin(level, qfile, cx, y0, cz, rot);
                totalBlocks += res[0];
                totalStairs += res[1];
                placedBuilds++;
                if (placedBuilds % 25 == 0 || placedBuilds == placements.size()) {
                    LOG.info("[WinterWorld] Placed {}/{} HD QBIN builds ({} blocks, {} stairs connected, {} s)...",
                            placedBuilds, placements.size(), totalBlocks, totalStairs,
                            String.format("%.1f", (System.currentTimeMillis() - t0) / 1000.0));
                }
            }

            // 3. Add cozy spruce lantern streetlamps, soul-lantern ice avenue, campfires, gifts & snow drifts
            addDetailsAndLightingPlayable(level, groundY, rng);
            LOG.info("[WinterWorld] Streetlamps, campfires, gifts & snow details added ({} s)",
                    String.format("%.1f", (System.currentTimeMillis() - t0) / 1000.0));

            // 4. Configure continuous snowfall, peaceful/creative defaults, golden twilight & scenic spawn!
            JsonObject sp = plan.getAsJsonObject("spawn");
            int sx = sp.get("x").getAsInt();
            int sy = sp.get("y").getAsInt();
            int sz = sp.get("z").getAsInt();

            runCmd(server, "gamerule minecraft:advance_weather false");
            runCmd(server, "gamerule minecraft:spawn_mobs false");
            runCmd(server, "gamerule minecraft:fire_spread_radius_around_player 0");
            runCmd(server, "gamerule minecraft:max_snow_accumulation_height 1");
            runCmd(server, "gamerule minecraft:respawn_radius 0");
            runCmd(server, "difficulty peaceful");
            runCmd(server, "defaultgamemode creative");
            runCmd(server, "weather rain 1000000");
            runCmd(server, "time set 11800");
            runCmd(server, String.format("setworldspawn %d %d %d", sx, sy, sz));

            LOG.info("[WinterWorld] Saving playable HD world to disk...");
            server.saveEverything(false, true, true);
            LOG.info("[WinterWorld] SUCCESS! Placed {} HD QBIN builds ({} blocks, {} stairs) in {} s. Halting cleanly.",
                    placedBuilds, totalBlocks, totalStairs, String.format("%.1f", (System.currentTimeMillis() - t0) / 1000.0));
        } catch (Throwable e) {
            LOG.error("[WinterWorld] BUILD FAILED!", e);
        } finally {
            server.halt(false);
        }
    }

    private static BlockState blockByName(String id) {
        return BuiltInRegistries.BLOCK.getValue(Identifier.parse(id)).defaultBlockState();
    }

    private static BlockState parseState(ServerLevel level, String spec) {
        try {
            return BlockStateParser.parseForBlock(level.holderLookup(Registries.BLOCK), spec, false).blockState();
        } catch (Exception e) {
            String base = spec.contains("[") ? spec.substring(0, spec.indexOf('[')) : spec;
            try {
                return BuiltInRegistries.BLOCK.getValue(Identifier.parse(base)).defaultBlockState();
            } catch (Exception ignored) {
                return Blocks.AIR.defaultBlockState();
            }
        }
    }

    private static Rotation toMcRotation(int rot) {
        return switch (Math.floorMod(rot, 360)) {
            case 90 -> Rotation.CLOCKWISE_90;
            case 180 -> Rotation.CLOCKWISE_180;
            case 270 -> Rotation.COUNTERCLOCKWISE_90;
            default -> Rotation.NONE;
        };
    }

    private static long[] placeRotatedQbin(
            ServerLevel level, Path file, int cx, int y0, int cz, int rot
    ) throws Exception {
        int sy, sz, sx;
        BlockState[] states;
        boolean[] autoConnect;
        int[] grid;
        Rotation mcRot = toMcRotation(rot);

        try (DataInputStream in = new DataInputStream(new BufferedInputStream(Files.newInputStream(file)))) {
            byte[] magic = in.readNBytes(4);
            if (magic.length != 4 || magic[0] != 'Q' || magic[1] != 'B' || magic[2] != 'I' || magic[3] != 'N') {
                throw new IllegalStateException("Invalid QBIN header in " + file.getFileName());
            }
            sy = in.readUnsignedShort();
            sz = in.readUnsignedShort();
            sx = in.readUnsignedShort();
            int nPal = in.readUnsignedShort();
            states = new BlockState[nPal];
            autoConnect = new boolean[nPal];
            for (int i = 0; i < nPal; i++) {
                String spec = in.readUTF();
                if (i == 0) {
                    states[i] = Blocks.AIR.defaultBlockState();
                } else {
                    BlockState st = parseState(level, spec);
                    states[i] = (mcRot == Rotation.NONE) ? st : st.rotate(mcRot);
                    autoConnect[i] = (spec.contains("_stairs") && !spec.contains("shape=")) || spec.contains("_fence")
                            || spec.contains("_wall") || spec.contains("_pane");
                }
            }
            grid = new int[sy * sz * sx];
            for (int i = 0; i < grid.length; i++) {
                grid[i] = in.readUnsignedShort();
            }
        }

        int rMod = Math.floorMod(rot, 360);
        int wx = (rMod == 90 || rMod == 270) ? sz : sx;
        int wz = (rMod == 90 || rMod == 270) ? sx : sz;
        int x0 = cx - wx / 2;
        int z0 = cz - wz / 2;

        List<BlockPos> connectPositions = new ArrayList<>();
        BlockPos.MutableBlockPos mp = new BlockPos.MutableBlockPos();
        long count = 0;

        for (int y = 0; y < sy; y++) {
            int wy = y0 + y;
            for (int z = 0; z < sz; z++) {
                for (int x = 0; x < sx; x++) {
                    int tok = grid[(y * sz + z) * sx + x];
                    if (tok <= 0 || tok >= states.length) continue;
                    int rx, rz;
                    switch (rMod) {
                        case 90 -> { rx = sz - 1 - z; rz = x; }
                        case 180 -> { rx = sx - 1 - x; rz = sz - 1 - z; }
                        case 270 -> { rx = z; rz = sx - 1 - x; }
                        default -> { rx = x; rz = z; }
                    }
                    int px = x0 + rx, pz = z0 + rz;
                    level.setBlock(mp.set(px, wy, pz), states[tok], FLAGS);
                    if (autoConnect[tok]) {
                        connectPositions.add(new BlockPos(px, wy, pz));
                    }
                    count++;
                }
            }
        }

        for (BlockPos pos : connectPositions) {
            BlockState updated = Block.updateFromNeighbourShapes(level.getBlockState(pos), level, pos);
            level.setBlock(pos, updated, FLAGS);
        }
        return new long[]{count, connectPositions.size()};
    }

    private static void runCmd(MinecraftServer server, String cmd) {
        try {
            server.getCommands().performPrefixedCommand(server.createCommandSourceStack(), cmd);
            LOG.info("[WinterWorld] cmd OK: /{}", cmd);
        } catch (Throwable e) {
            LOG.warn("[WinterWorld] cmd failed '/{}': {}", cmd, e.getMessage());
        }
    }

    // ---- Exact geometry matching scripts/plan_winter_world_playable.py ----
    private static boolean inLake(int x, int z) {
        double dx1 = (x - 114) / 42.0, dz1 = (z + 6) / 48.0;
        double dx2 = (x - 134) / 32.0, dz2 = (z - 26) / 34.0;
        return (dx1 * dx1 + dz1 * dz1) <= 1.0 || (dx2 * dx2 + dz2 * dz2) <= 1.0;
    }

    private static boolean inDeepLake(int x, int z) {
        double dx1 = (x - 114) / 30.0, dz1 = (z + 6) / 35.0;
        double dx2 = (x - 134) / 22.0, dz2 = (z - 26) / 24.0;
        return (dx1 * dx1 + dz1 * dz1) <= 1.0 || (dx2 * dx2 + dz2 * dz2) <= 1.0;
    }

    private static boolean onPlaza(int x, int z) {
        return x * x + z * z <= 58 * 58;
    }

    private static boolean onRoyalIceAvenue(int x, int z) {
        return x >= -5 && x <= 5 && z >= -106 && z <= -55;
    }

    private static boolean onCobbleRoad(int x, int z) {
        if (x >= -4 && x <= 4 && z >= 55 && z <= 196) return true;
        if (x >= -205 && x <= -55 && z >= -3 && z <= 3) return true;
        if (x >= -116 && x <= -110 && z >= -175 && z <= 165) return true;
        if (x >= -168 && x <= -162 && z >= -155 && z <= 150) return true;
        if (x >= -205 && x <= -5 && z >= -92 && z <= -86) return true;
        if (x >= -205 && x <= -4 && z >= 86 && z <= 92) return true;
        if (x >= 55 && x <= 76 && z >= -3 && z <= 3) return true;
        if (x >= 4 && x <= 195 && z >= 86 && z <= 92) return true;
        if (x >= 5 && x <= 195 && z >= -92 && z <= -86) return true;
        return false;
    }

    private static void buildTerrainAndRoadsPlayable(ServerLevel level, int groundY, Random rng) {
        int surfY = groundY - 1;
        BlockState cobble = Blocks.COBBLESTONE.defaultBlockState();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState crackedBricks = Blocks.CRACKED_STONE_BRICKS.defaultBlockState();
        BlockState andesite = Blocks.ANDESITE.defaultBlockState();
        BlockState chiseled = Blocks.CHISELED_STONE_BRICKS.defaultBlockState();
        BlockState gravel = Blocks.GRAVEL.defaultBlockState();
        BlockState snowBlock = Blocks.SNOW_BLOCK.defaultBlockState();
        BlockState packedIce = Blocks.PACKED_ICE.defaultBlockState();
        BlockState blueIce = Blocks.BLUE_ICE.defaultBlockState();
        BlockState ice = Blocks.ICE.defaultBlockState();
        BlockState quartz = Blocks.QUARTZ_BLOCK.defaultBlockState();
        BlockState seaLantern = Blocks.SEA_LANTERN.defaultBlockState();
        BlockState sprucePlanks = Blocks.SPRUCE_PLANKS.defaultBlockState();
        BlockState darkOakPlanks = Blocks.DARK_OAK_PLANKS.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();

        BlockPos.MutableBlockPos mp = new BlockPos.MutableBlockPos();

        for (int z = -220; z <= 220; z++) {
            for (int x = -220; x <= 220; x++) {
                if (inLake(x, z)) {
                    level.setBlock(mp.set(x, surfY - 2, z), packedIce, FLAGS);
                    BlockState lakeIce = inDeepLake(x, z)
                            ? (rng.nextInt(3) == 0 ? blueIce : packedIce)
                            : (rng.nextInt(4) == 0 ? ice : packedIce);
                    level.setBlock(mp.set(x, surfY - 1, z), lakeIce, FLAGS);
                    level.setBlock(mp.set(x, surfY, z), air, FLAGS);
                    continue;
                }

                if (onRoyalIceAvenue(x, z)) {
                    int ax = Math.abs(x);
                    BlockState st = (ax == 5)
                            ? ((Math.floorMod(z, 6) == 0) ? seaLantern : quartz)
                            : (ax <= 2 ? (rng.nextInt(3) == 0 ? blueIce : packedIce) : packedIce);
                    level.setBlock(mp.set(x, surfY, z), st, FLAGS);
                    continue;
                }

                int r2 = x * x + z * z;
                if (r2 <= 58 * 58) {
                    double r = Math.sqrt(r2);
                    BlockState st;
                    if (r >= 56.5 || Math.abs(r - 24.0) < 0.9 || Math.abs(r - 41.0) < 0.9) {
                        st = (Math.floorMod(x + z, 8) == 0) ? seaLantern : chiseled;
                    } else if (Math.abs(x) <= 2 || Math.abs(z) <= 2) {
                        st = (Math.floorMod(x + z, 6) == 0) ? chiseled : stoneBricks;
                    } else {
                        int pick = rng.nextInt(10);
                        st = pick < 5 ? stoneBricks : (pick < 8 ? cobble : (pick == 8 ? crackedBricks : andesite));
                    }
                    level.setBlock(mp.set(x, surfY, z), st, FLAGS);
                    continue;
                }

                if (onCobbleRoad(x, z)) {
                    int pick = rng.nextInt(10);
                    BlockState st = pick < 4 ? cobble : (pick < 7 ? stoneBricks : (pick < 9 ? andesite : gravel));
                    level.setBlock(mp.set(x, surfY, z), st, FLAGS);
                }
            }
        }

        // 2-tier Grand Tree Dais at (0, 0) for the 48-block Grand Christmas Tree (1,895 glowing lights!)
        for (int z = -18; z <= 18; z++) {
            for (int x = -18; x <= 18; x++) {
                double r = Math.sqrt(x * x + z * z);
                if (r <= 17.5) {
                    level.setBlock(mp.set(x, groundY, z), (r >= 16.2) ? chiseled : sprucePlanks, FLAGS);
                }
                if (r <= 15.2) {
                    BlockState top = (r >= 14.0) ? ((Math.floorMod(x + z, 3) == 0) ? seaLantern : chiseled) : snowBlock;
                    level.setBlock(mp.set(x, groundY + 1, z), top, FLAGS);
                }
            }
        }

        // 3-tier Quartz & Blue-Ice Citadel Terrace at (0, -138) for the 58-block Crystal Ice Palace!
        for (int z = -170; z <= -106; z++) {
            for (int x = -33; x <= 33; x++) {
                for (int tier = 0; tier < 3; tier++) {
                    int pad = tier * 2;
                    if (Math.abs(x) <= 33 - pad && z >= -170 + pad && z <= -106 - pad) {
                        boolean edge = Math.abs(x) == 33 - pad || z == -170 + pad || z == -106 - pad;
                        BlockState st = edge
                                ? ((tier == 2 && Math.floorMod(x + z, 5) == 0) ? seaLantern : quartz)
                                : (tier == 2 ? (rng.nextInt(4) == 0 ? packedIce : snowBlock)
                                : (tier == 0 ? packedIce : blueIce));
                        level.setBlock(mp.set(x, groundY + tier, z), st, FLAGS);
                    }
                }
            }
        }
        // Royal Front Steps onto the Ice Palace Terrace
        for (int x = -5; x <= 5; x++) {
            level.setBlock(mp.set(x, groundY, -105), quartz, FLAGS);
            level.setBlock(mp.set(x, groundY, -106), packedIce, FLAGS);
            level.setBlock(mp.set(x, groundY + 1, -107), quartz, FLAGS);
            level.setBlock(mp.set(x, groundY + 1, -108), packedIce, FLAGS);
            level.setBlock(mp.set(x, groundY + 2, -109), quartz, FLAGS);
        }

        // Polar Express 3-Car Railway Corridor (x = 14..186, z = 155..165)
        BlockState rail = Blocks.RAIL.defaultBlockState();
        for (int x = 14; x <= 186; x++) {
            for (int z = 155; z <= 165; z++) {
                level.setBlock(mp.set(x, surfY, z), (z == 155 || z == 165) ? cobble : gravel, FLAGS);
                if (z >= 157 && z <= 163) {
                    level.setBlock(mp.set(x, groundY, z), (x % 2 == 0) ? darkOakPlanks : gravel, FLAGS);
                }
            }
            level.setBlock(mp.set(x, groundY + 1, 158), rail, Block.UPDATE_CLIENTS);
            level.setBlock(mp.set(x, groundY + 1, 162), rail, Block.UPDATE_CLIENTS);
        }
    }

    private static void addDetailsAndLightingPlayable(ServerLevel level, int groundY, Random rng) {
        List<int[]> warmLamps = new ArrayList<>();
        List<int[]> iceLamps = new ArrayList<>();

        // South Grand Arrival Boulevard warm hanging lantern posts
        for (int z = 62; z <= 190; z += 14) {
            warmLamps.add(new int[]{-5, z, 1});
            warmLamps.add(new int[]{5, z, -1});
        }
        // Town Square Ring (18 warm lantern posts around r = 56!)
        for (int i = 0; i < 18; i++) {
            double ang = i * (Math.PI * 2.0 / 18.0) + Math.PI / 18.0;
            int lx = (int) Math.round(56.0 * Math.cos(ang));
            int lz = (int) Math.round(56.0 * Math.sin(ang));
            warmLamps.add(new int[]{lx, lz, lx >= 0 ? -1 : 1});
        }
        // Village Avenues
        for (int x = -196; x <= -64; x += 16) {
            warmLamps.add(new int[]{x, -4, 0});
            warmLamps.add(new int[]{x, 4, 0});
        }
        for (int z = -164; z <= 156; z += 18) {
            if (Math.abs(z) <= 6 || Math.abs(z - 89) <= 6 || Math.abs(z + 89) <= 6) continue;
            warmLamps.add(new int[]{-117, z, 1});
            warmLamps.add(new int[]{-109, z, -1});
            if (z >= -146 && z <= 142) {
                warmLamps.add(new int[]{-169, z, 1});
            }
        }
        for (int x = -196; x <= 186; x += 20) {
            if (Math.abs(x) <= 8 || Math.abs(x + 113) <= 6 || Math.abs(x + 165) <= 6) continue;
            warmLamps.add(new int[]{x, 85, 0});
            warmLamps.add(new int[]{x, -85, 0});
        }
        // Royal Ice Avenue Soul-Lantern Colonnade to Crystal Ice Palace
        for (int z = -100; z <= -62; z += 10) {
            iceLamps.add(new int[]{-6, z, 1});
            iceLamps.add(new int[]{6, z, -1});
        }

        for (int[] l : warmLamps) {
            placeLamppost(level, l[0], groundY, l[1], l[2], false);
        }
        for (int[] l : iceLamps) {
            placeLamppost(level, l[0], groundY, l[1], l[2], true);
        }

        // Cozy Crackling Bonfires around Town Square & Village Intersections
        int[][] fireSpots = {
                {-22, 0}, {22, 0}, {0, 26}, {0, -26}, {66, 0}, {-113, 0}, {-113, 89}, {-113, -89}, {0, 128}
        };
        for (int[] f : fireSpots) {
            placeFirepit(level, f[0], groundY, f[1]);
        }

        // Festive wrapped gift blocks around the Grand Tree dais
        BlockState[] giftColors = {
                blockByName("minecraft:red_wool"),
                blockByName("minecraft:green_wool"),
                Blocks.GOLD_BLOCK.defaultBlockState(),
                blockByName("minecraft:light_blue_wool"),
                blockByName("minecraft:lime_wool")
        };
        for (int i = 0; i < 18; i++) {
            double ang = i * (Math.PI * 2.0 / 18.0);
            int gx = (int) Math.round(16.0 * Math.cos(ang));
            int gz = (int) Math.round(16.0 * Math.sin(ang));
            BlockPos gp = new BlockPos(gx, groundY + 1, gz);
            if (level.getBlockState(gp).isAir()) {
                level.setBlock(gp, giftColors[i % giftColors.length], FLAGS);
            }
        }

        // Gentle snow-layer drifts on open snow plains
        BlockPos.MutableBlockPos mp = new BlockPos.MutableBlockPos();
        BlockState snow1 = Blocks.SNOW.defaultBlockState().setValue(SnowLayerBlock.LAYERS, 1);
        BlockState snow2 = Blocks.SNOW.defaultBlockState().setValue(SnowLayerBlock.LAYERS, 2);
        for (int z = -260; z <= 260; z++) {
            for (int x = -260; x <= 260; x++) {
                if (inLake(x, z) || onPlaza(x, z) || onCobbleRoad(x, z) || onRoyalIceAvenue(x, z)) continue;
                if (x >= 12 && x <= 188 && z >= 153 && z <= 167) continue;
                if (x >= -34 && x <= 34 && z >= -172 && z <= -104) continue;
                double wave = Math.sin(x * 0.06) * Math.cos(z * 0.06) + 0.35 * Math.sin((x + z) * 0.13);
                if (wave <= 0.38 && rng.nextInt(6) != 0) continue;
                if (level.getBlockState(mp.set(x, groundY, z)).isAir()
                        && level.getBlockState(mp.set(x, groundY - 1, z)).is(Blocks.SNOW_BLOCK)) {
                    level.setBlock(mp.set(x, groundY, z), wave > 0.88 ? snow2 : snow1, FLAGS);
                }
            }
        }
    }

    private static void placeLamppost(ServerLevel level, int x, int y0, int z, int armDx, boolean soulIce) {
        for (int dy = 0; dy <= 5; dy++) {
            if (!level.getBlockState(new BlockPos(x, y0 + dy, z)).isAir()) return;
        }
        int dx = (armDx == 0) ? 0 : (armDx > 0 ? 1 : -1);
        int dz = (armDx == 0) ? (z < 0 ? 1 : -1) : 0;
        if (!level.getBlockState(new BlockPos(x + dx, y0 + 4, z + dz)).isAir()) return;
        if (!level.getBlockState(new BlockPos(x + dx, y0 + 3, z + dz)).isAir()) return;

        BlockState base = soulIce ? Blocks.QUARTZ_PILLAR.defaultBlockState() : Blocks.COBBLESTONE_WALL.defaultBlockState();
        BlockState post = soulIce ? Blocks.BIRCH_FENCE.defaultBlockState() : Blocks.SPRUCE_FENCE.defaultBlockState();
        BlockState cap = soulIce ? Blocks.QUARTZ_SLAB.defaultBlockState() : Blocks.SPRUCE_SLAB.defaultBlockState();
        BlockState lantern = (soulIce ? Blocks.SOUL_LANTERN : Blocks.LANTERN)
                .defaultBlockState().setValue(LanternBlock.HANGING, true);

        level.setBlock(new BlockPos(x, y0, z), base, FLAGS);
        for (int dy = 1; dy <= 4; dy++) {
            level.setBlock(new BlockPos(x, y0 + dy, z), post, FLAGS);
        }
        level.setBlock(new BlockPos(x, y0 + 5, z), cap, FLAGS);

        BlockPos armPos = new BlockPos(x + dx, y0 + 4, z + dz);
        level.setBlock(armPos, post, FLAGS);
        level.setBlock(new BlockPos(x + dx, y0 + 3, z + dz), lantern, FLAGS);

        BlockPos topPost = new BlockPos(x, y0 + 4, z);
        level.setBlock(topPost, Block.updateFromNeighbourShapes(level.getBlockState(topPost), level, topPost), FLAGS);
        level.setBlock(armPos, Block.updateFromNeighbourShapes(level.getBlockState(armPos), level, armPos), FLAGS);
    }

    private static void placeFirepit(ServerLevel level, int cx, int y0, int cz) {
        for (int dz = -1; dz <= 1; dz++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (!level.getBlockState(new BlockPos(cx + dx, y0, cz + dz)).isAir()) return;
            }
        }
        BlockState cobbleSlab = Blocks.COBBLESTONE_SLAB.defaultBlockState();
        BlockState campfire = Blocks.CAMPFIRE.defaultBlockState()
                .setValue(CampfireBlock.LIT, true)
                .setValue(CampfireBlock.FACING, Direction.NORTH);
        for (int dz = -1; dz <= 1; dz++) {
            for (int dx = -1; dx <= 1; dx++) {
                level.setBlock(new BlockPos(cx + dx, y0, cz + dz), (dx == 0 && dz == 0) ? campfire : cobbleSlab, FLAGS);
            }
        }
    }
}
