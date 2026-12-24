package ttmc;

import com.google.gson.JsonObject;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.exceptions.CommandSyntaxException;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.ChatFormatting;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.commands.arguments.blocks.BlockStateParser;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.core.registries.Registries;
import net.minecraft.network.chat.ClickEvent;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.block.state.BlockState;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.BufferedInputStream;
import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.net.ConnectException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * /ttmc <prompt>   generate a build and place it in front of you
 * /ttmc undo       remove your last build (restores what was there)
 * /ttmc obsidian <prompt>  the same with the Obsidian model (NVIDIA cards, see ObsidianRuntime)
 * /ttmc setup obsidian     one-time download for Obsidian
 * /ttmc load <id>  place a saved build from config/ttmc/builds/<id>.bin
 *
 * Models live in config/ttmc/ (the files from scripts/export_onnx.py). Generation runs on its
 * own thread, one build at a time; blocks are placed on the server thread.
 */
public class TtmcMod implements ModInitializer {
    public static final Logger LOG = LoggerFactory.getLogger("ttmc");
    private static final ExecutorService WORKER = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "ttmc-generator");
        t.setDaemon(true);
        t.setPriority(Thread.MIN_PRIORITY);
        return t;
    });
    private static final int UNDO_DEPTH = 10;
    private static final Map<UUID, Deque<List<Placed>>> UNDO = new ConcurrentHashMap<>();
    private static volatile Generator generator;
    private static volatile QuartzGenerator quartzGenerator;
    private static final Map<String, BlockState[]> PALETTES = new ConcurrentHashMap<>();
    private static final ObsidianRuntime OBSIDIAN = new ObsidianRuntime();
    private static final AtomicBoolean OBSIDIAN_SETUP = new AtomicBoolean();
    private static final HttpClient HTTP = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(3))
            .build();

    private record Placed(BlockPos pos, BlockState old) {}

    @Override
    public void onInitialize() {
        CommandRegistrationCallback.EVENT.register((dispatcher, registryAccess, environment) ->
                dispatcher.register(Commands.literal("ttmc")
                        .requires(Commands.hasPermission(Commands.LEVEL_GAMEMASTERS))
                        .then(Commands.literal("undo").executes(ctx -> undo(ctx.getSource())))
                        .then(Commands.literal("load").then(Commands.argument("build", StringArgumentType.greedyString())
                                .executes(ctx -> load(ctx.getSource(), StringArgumentType.getString(ctx, "build")))))
                        .then(Commands.literal("setup").then(Commands.literal("obsidian")
                                .executes(ctx -> setupObsidian(ctx.getSource()))))
                        .then(Commands.literal("obsidian").then(Commands.argument("prompt", StringArgumentType.greedyString())
                                .executes(ctx -> buildObsidian(ctx.getSource(), StringArgumentType.getString(ctx, "prompt")))))
                        .then(Commands.literal("quartz").then(Commands.argument("prompt", StringArgumentType.greedyString())
                                .executes(ctx -> buildQuartz(ctx.getSource(), StringArgumentType.getString(ctx, "prompt")))))
                        .then(Commands.literal("cobble").then(Commands.argument("prompt", StringArgumentType.greedyString())
                                .executes(ctx -> build(ctx.getSource(), StringArgumentType.getString(ctx, "prompt")))))
                        .then(Commands.argument("prompt", StringArgumentType.greedyString())
                                .executes(ctx -> build(ctx.getSource(), StringArgumentType.getString(ctx, "prompt"))))));

        // Leaving the world frees the graphics memory; closing the game stops Obsidian in any case.
        ServerLifecycleEvents.SERVER_STOPPING.register(server -> OBSIDIAN.stop());

        if (Boolean.getBoolean("ttmc.buildWinterWorld") || "1".equals(System.getenv("TTMC_BUILD_WINTER_WORLD"))) {
            ServerLifecycleEvents.SERVER_STARTED.register(WinterWorldBuilder::buildAndShutdown);
        }
    }

    /** Address of an Obsidian server the player runs themselves, or null to let the mod run it. */
    static String externalObsidianUrl() {
        String url = System.getProperty("ttmc.obsidian.url");
        if (url == null || url.isBlank()) url = System.getenv("TTMC_OBSIDIAN_URL");
        return url == null || url.isBlank() ? null : url.replaceAll("/+$", "");
    }

    static Path modelDir() {
        return FabricLoader.getInstance().getConfigDir().resolve("ttmc");
    }

    static Path quartzModelDir() {
        Path sub = modelDir().resolve("quartz");
        if (Files.exists(sub.resolve("quartz.json"))) return sub;
        return modelDir();
    }

    private static synchronized Generator generator() throws Exception {
        if (generator == null) {
            Path dir = modelDir();
            if (!Files.exists(dir.resolve("ttmc.json"))) {
                throw new IllegalStateException("Cobble model files not found in " + dir.toAbsolutePath());
            }
            long t = System.currentTimeMillis();
            int threads = Math.max(1, Runtime.getRuntime().availableProcessors() / 2);
            generator = new Generator(dir, threads);
            LOG.info("CraftGVT Cobble models loaded in {} ms ({} threads)", System.currentTimeMillis() - t, threads);
        }
        return generator;
    }

    private static synchronized QuartzGenerator quartzGenerator() throws Exception {
        if (quartzGenerator == null) {
            Path dir = quartzModelDir();
            if (!Files.exists(dir.resolve("quartz.json"))) {
                throw new IllegalStateException("Quartz 1.0 bundle not found in " + modelDir().resolve("quartz").toAbsolutePath());
            }
            long t = System.currentTimeMillis();
            int threads = Math.max(1, Runtime.getRuntime().availableProcessors() / 2);
            quartzGenerator = new QuartzGenerator(dir, threads);
            LOG.info("CraftGVT Quartz 1.0 models loaded in {} ms (provider={}, cpuThreads={})",
                    System.currentTimeMillis() - t, quartzGenerator.provider, threads);
        }
        return quartzGenerator;
    }

    private static int build(CommandSourceStack source, String text) throws CommandSyntaxException {
        ServerPlayer player = source.getPlayerOrException();
        MinecraftServer server = source.getServer();
        Sizing.Parsed parsed = Sizing.parse(text);
        // where to build is decided now, from where the player stands when they ask
        BlockPos feet = player.blockPosition();
        Direction facing = player.getDirection();
        ServerLevel level = (ServerLevel) player.level();
        UUID id = player.getUUID();
        source.sendSuccess(() -> Component.literal("Building \"" + parsed.prompt() + "\" (Cobble)..."), false);

        WORKER.submit(() -> {
            try {
                long t = System.currentTimeMillis();
                Generator g = generator();
                byte[] grid = g.generate(parsed.prompt(), ThreadLocalRandom.current().nextLong());
                Sizing.Build b = Sizing.resize(grid, g.res, parsed.size(), 0.1, g.blockNames.length);
                double secs = (System.currentTimeMillis() - t) / 1000.0;
                server.execute(() -> {
                    int n = place(level, feet, facing, b, "cobble", g.blockNames, id);
                    source.sendSuccess(() -> Component.literal(String.format(
                            "Placed %d blocks (%dx%dx%d) in %.1f s [Cobble]. /ttmc undo removes it.", n, b.sx(), b.sy(), b.sz(), secs)), false);
                });
            } catch (Throwable e) {
                LOG.error("CraftGVT Cobble build failed", e);
                server.execute(() -> source.sendFailure(Component.literal("CraftGVT: " + e.getMessage())));
            }
        });
        return 1;
    }

    private static int buildQuartz(CommandSourceStack source, String text) throws CommandSyntaxException {
        ServerPlayer player = source.getPlayerOrException();
        MinecraftServer server = source.getServer();
        Sizing.Parsed parsed = Sizing.parse(text, 64, false);
        BlockPos feet = player.blockPosition();
        Direction facing = player.getDirection();
        ServerLevel level = (ServerLevel) player.level();
        UUID id = player.getUUID();
        boolean firstLoad = (quartzGenerator == null);
        source.sendSuccess(() -> Component.literal(firstLoad
                ? "Loading Quartz 1.0 & building \"" + parsed.prompt() + "\"..."
                : "Building \"" + parsed.prompt() + "\" with Quartz 1.0 (" + quartzGenerator.provider + ")..."), false);

        WORKER.submit(() -> {
            try {
                long tLoad0 = System.currentTimeMillis();
                QuartzGenerator q = quartzGenerator();
                if (firstLoad) {
                    double loadSec = (System.currentTimeMillis() - tLoad0) / 1000.0;
                    server.execute(() -> source.sendSuccess(() -> Component.literal(String.format(
                            "Quartz 1.0 loaded in %.1f s (%s) — generating...", loadSec, q.provider)), false));
                }
                long t = System.currentTimeMillis();
                byte[] grid = q.generate(parsed.prompt(), ThreadLocalRandom.current().nextLong());
                Sizing.Build b = Sizing.resize(grid, q.res, parsed.size(), 0.1, q.blockNames.length);
                double secs = (System.currentTimeMillis() - t) / 1000.0;
                server.execute(() -> {
                    int n = place(level, feet, facing, b, "quartz", q.blockNames, id);
                    source.sendSuccess(() -> Component.literal(String.format(
                            "Placed %d blocks (%dx%dx%d) in %.1f s [Quartz 1.0 | %s]. /ttmc undo removes it.",
                            n, b.sx(), b.sy(), b.sz(), secs, q.provider)), false);
                });
            } catch (Throwable e) {
                LOG.error("CraftGVT Quartz 1.0 build failed", e);
                server.execute(() -> source.sendFailure(Component.literal("CraftGVT Quartz: " + e.getMessage())));
            }
        });
        return 1;
    }

    /** The player asked for the download, by command or by clicking the offer from {@link #buildObsidian}. */
    private static int setupObsidian(CommandSourceStack source) {
        MinecraftServer server = source.getServer();
        if (OBSIDIAN.installed()) {
            source.sendSuccess(() -> Component.literal("Obsidian is already set up. Try /ttmc obsidian a castle"), false);
            return 1;
        }
        if (!OBSIDIAN_SETUP.compareAndSet(false, true)) {
            source.sendFailure(Component.literal("Obsidian is already being set up."));
            return 0;
        }
        Thread t = new Thread(() -> {
            try {
                String problem = ObsidianRuntime.unsupportedReason();
                if (problem != null) throw new IllegalStateException(problem);
                OBSIDIAN.install(msg -> server.execute(() ->
                        source.sendSuccess(() -> Component.literal("Obsidian setup: " + msg), false)));
                server.execute(() -> source.sendSuccess(() -> Component.literal(
                        "Obsidian is ready. Try /ttmc obsidian a castle"), false));
            } catch (Throwable e) {
                LOG.error("CraftGVT Obsidian setup failed", e);
                server.execute(() -> source.sendFailure(Component.literal("Obsidian setup stopped: " + e.getMessage()
                        + " Run /ttmc setup obsidian to continue where it left off.")));
            } finally {
                OBSIDIAN_SETUP.set(false);
            }
        }, "ttmc-obsidian-setup");
        t.setDaemon(true);
        t.start();
        source.sendSuccess(() -> Component.literal(
                "Setting up Obsidian. You can keep playing; if you quit, the setup continues next time you run it."), false);
        return 1;
    }

    private static int buildObsidian(CommandSourceStack source, String text) throws CommandSyntaxException {
        ServerPlayer player = source.getPlayerOrException();
        MinecraftServer server = source.getServer();
        Sizing.Parsed parsed = Sizing.parse(text, 64, false);
        int reqSize = Math.max(16, Math.min(128, parsed.size().blocks()));
        BlockPos feet = player.blockPosition();
        Direction facing = player.getDirection();
        ServerLevel level = (ServerLevel) player.level();
        UUID id = player.getUUID();
        String externalUrl = externalObsidianUrl();
        if (externalUrl == null && !OBSIDIAN.installed()) {
            if (OBSIDIAN_SETUP.get()) {
                source.sendFailure(Component.literal("Obsidian is still being set up."));
                return 0;
            }
            source.sendSuccess(() -> Component.literal("Obsidian needs a one-time download of "
                    + ObsidianRuntime.DOWNLOAD_SIZE + ". After that it runs offline on your graphics card, for free. ")
                    .append(Component.literal("[Download]").withStyle(style -> style.withColor(ChatFormatting.GREEN)
                            .withClickEvent(new ClickEvent.RunCommand("/ttmc setup obsidian")))), false);
            return 0;
        }
        source.sendSuccess(() -> Component.literal(String.format(
                "Building \"%s\" with Obsidian 1.0 HD (%d blocks, stairs/slabs/glow)...",
                parsed.prompt(), reqSize)), false);

        WORKER.submit(() -> {
            try {
                long t = System.currentTimeMillis();
                String baseUrl = externalUrl != null ? externalUrl : OBSIDIAN.start();
                JsonObject payload = new JsonObject();
                payload.addProperty("prompt", parsed.prompt());
                payload.addProperty("size", reqSize);
                payload.addProperty("seed", ThreadLocalRandom.current().nextInt(Integer.MAX_VALUE));
                payload.addProperty("format", "qbin");
                payload.addProperty("emissive", true);
                payload.addProperty("smoothing", true);

                HttpRequest req = HttpRequest.newBuilder(URI.create(baseUrl + "/generate"))
                        .timeout(Duration.ofMinutes(5))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(payload.toString()))
                        .build();
                HttpResponse<byte[]> resp = HTTP.send(req, HttpResponse.BodyHandlers.ofByteArray());
                if (resp.statusCode() != 200) {
                    String err = new String(resp.body());
                    throw new IllegalStateException("Obsidian server HTTP " + resp.statusCode() + ": " + err);
                }
                byte[] body = resp.body();
                double secs = (System.currentTimeMillis() - t) / 1000.0;

                if (body.length >= 12 && body[0] == 'Q' && body[1] == 'B' && body[2] == 'I' && body[3] == 'N') {
                    String stairs = resp.headers().firstValue("X-TTMC-Stairs").orElse("0");
                    String slabs = resp.headers().firstValue("X-TTMC-Slabs").orElse("0");
                    String lights = resp.headers().firstValue("X-TTMC-Lights").orElse("0");
                    String mats = resp.headers().firstValue("X-TTMC-Materials").orElse("?");
                    server.execute(() -> {
                        try {
                            int[] dims = new int[3];
                            int n = placeQbinBytes(level, feet, facing, body, id, dims);
                            source.sendSuccess(() -> Component.literal(String.format(
                                    "Placed %d blocks (%dx%dx%d | %s stairs, %s slabs, %s lights, %s mats) in %.1f s [Obsidian HD]. /ttmc undo removes it.",
                                    n, dims[2], dims[0], dims[1], stairs, slabs, lights, mats, secs)), false);
                        } catch (Throwable e) {
                            LOG.error("CraftGVT Obsidian HD QBIN placement failed", e);
                            source.sendFailure(Component.literal("CraftGVT Obsidian HD: " + e.getMessage()));
                        }
                    });
                } else {
                    // Legacy raw uint8 cube fallback
                    String[] names = Generator.blockNames(modelDir());
                    int res = (int) Math.round(Math.cbrt(body.length));
                    if (res * res * res != body.length) {
                        throw new IllegalStateException("Obsidian server returned invalid grid size (" + body.length + " bytes)");
                    }
                    Sizing.Build b = Sizing.resize(body, res, parsed.size(), 0.1, names.length);
                    server.execute(() -> {
                        int n = place(level, feet, facing, b, "cobble", names, id);
                        source.sendSuccess(() -> Component.literal(String.format(
                                "Placed %d blocks (%dx%dx%d) in %.1f s [Obsidian 1.0]. /ttmc undo removes it.",
                                n, b.sx(), b.sy(), b.sz(), secs)), false);
                    });
                }
            } catch (Throwable e) {
                LOG.error("CraftGVT Obsidian build failed", e);
                String msg = externalUrl != null && (e instanceof ConnectException || e.getCause() instanceof ConnectException)
                        ? "No Obsidian server is running at " + externalUrl + "."
                        : "CraftGVT Obsidian: " + e.getMessage();
                server.execute(() -> source.sendFailure(Component.literal(msg)));
            }
        });
        return 1;
    }

    /**
     * /ttmc load <id> [size]: places a saved build from config/ttmc/builds/:
     *   - <id>.qbin  full Minecraft block-state build (stairs, slabs, doors, glass panes, logs;
     *                as written by the Obsidian converter)
     *   - <id>.bin   raw res^3 uint8 cube grid (defaults to native res unless [size] is specified!)
     */
    private static int load(CommandSourceStack source, String args) throws CommandSyntaxException {
        ServerPlayer player = source.getPlayerOrException();
        String stripped = args.strip();
        String id = stripped.split("\\s+")[0];
        String sizeSpec = stripped.substring(id.length()).strip();
        try {
            Path buildsDir = modelDir().resolve("builds").normalize();
            Path qbin = buildsDir.resolve(id.endsWith(".qbin") ? id : id + ".qbin").normalize();
            if (qbin.startsWith(buildsDir) && Files.exists(qbin)) {
                int[] dims = new int[3];
                int n = placeQbin((ServerLevel) player.level(), player.blockPosition(),
                        player.getDirection(), qbin, player.getUUID(), dims);
                source.sendSuccess(() -> Component.literal(String.format(
                        "Placed %s (full block states): %d blocks (%dx%dx%d). /ttmc undo removes it.",
                        id, n, dims[2], dims[0], dims[1])), false);
                return 1;
            }
            Path file = buildsDir.resolve(id.endsWith(".bin") ? id : id + ".bin").normalize();
            if (!file.startsWith(buildsDir) || !Files.exists(file)) {
                source.sendFailure(Component.literal("No saved build " + id + " (.qbin or .bin) in " + buildsDir));
                return 0;
            }
            byte[] grid = Files.readAllBytes(file);
            int res = (int) Math.round(Math.cbrt(grid.length));
            if (res * res * res != grid.length) throw new IllegalStateException(id + " is not a cube grid");
            String[] names = Generator.blockNames(modelDir());
            Sizing.Size targetSize = sizeSpec.isEmpty()
                    ? new Sizing.Size(Math.min(res, Sizing.MAX), "longest")
                    : Sizing.parse(sizeSpec).size();
            Sizing.Build b = Sizing.resize(grid, res, targetSize, 0.1, names.length);
            int n = place((ServerLevel) player.level(), player.blockPosition(), player.getDirection(), b, "cobble", names, player.getUUID());
            source.sendSuccess(() -> Component.literal(String.format(
                    "Placed %s: %d blocks (%dx%dx%d). /ttmc undo removes it.", id, n, b.sx(), b.sy(), b.sz())), false);
            return 1;
        } catch (Exception e) {
            LOG.error("CraftGVT load failed", e);
            source.sendFailure(Component.literal("CraftGVT: " + e.getMessage()));
            return 0;
        }
    }

    /** Parses a full Minecraft block-state string like 'minecraft:oak_stairs[facing=north,half=bottom]'. */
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

    /**
     * Places a .qbin full-block-state build (magic 'QBIN', sy/sz/sx u16, n_pal u16, UTF-8 palette,
     * sy*sz*sx u16 indices). Uses two passes so fences/walls/panes/stair-corners auto-connect cleanly
     * without popping off torches, lanterns, or doors.
     */
    private static int placeQbin(ServerLevel level, BlockPos feet, Direction facing, Path file, UUID id, int[] dimsOut)
            throws Exception {
        return placeQbinBytes(level, feet, facing, Files.readAllBytes(file), id, dimsOut);
    }

    private static int placeQbinBytes(ServerLevel level, BlockPos feet, Direction facing, byte[] data, UUID id, int[] dimsOut)
            throws Exception {
        int sy, sz, sx;
        BlockState[] states;
        boolean[] autoConnect;
        int[] grid;
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new ByteArrayInputStream(data)))) {
            byte[] magic = in.readNBytes(4);
            if (magic.length != 4 || magic[0] != 'Q' || magic[1] != 'B' || magic[2] != 'I' || magic[3] != 'N') {
                throw new IllegalStateException("Invalid QBIN header");
            }
            sy = in.readUnsignedShort();
            sz = in.readUnsignedShort();
            sx = in.readUnsignedShort();
            int nPal = in.readUnsignedShort();
            states = new BlockState[nPal];
            autoConnect = new boolean[nPal];
            for (int i = 0; i < nPal; i++) {
                String spec = in.readUTF();
                states[i] = i == 0 ? Blocks.AIR.defaultBlockState() : parseState(level, spec);
                autoConnect[i] = spec.contains("_fence") || spec.contains("_wall") || spec.contains("_pane")
                        || spec.contains("iron_bars")
                        || (spec.contains("_stairs") && !spec.contains("shape="));  // an explicit corner shape is kept
            }
            grid = new int[sy * sz * sx];
            for (int i = 0; i < grid.length; i++) {
                grid[i] = in.readUnsignedShort();
            }
        }
        dimsOut[0] = sy;
        dimsOut[1] = sz;
        dimsOut[2] = sx;

        int dist = 2 + Math.max(sx, sz) / 2;
        int cx = feet.getX() + facing.getStepX() * dist, cz = feet.getZ() + facing.getStepZ() * dist;
        int x0 = cx - sx / 2, z0 = cz - sz / 2, y0 = groundY(level, cx, cz, feet.getY());

        List<Placed> placed = new ArrayList<>();
        List<BlockPos> connectPositions = new ArrayList<>();
        for (int y = 0; y < sy; y++) {
            for (int z = 0; z < sz; z++) {
                for (int x = 0; x < sx; x++) {
                    int tok = grid[(y * sz + z) * sx + x];
                    if (tok <= 0 || tok >= states.length) continue;
                    BlockPos pos = new BlockPos(x0 + x, y0 + y, z0 + z);
                    placed.add(new Placed(pos, level.getBlockState(pos)));
                    level.setBlock(pos, states[tok], Block.UPDATE_CLIENTS | Block.UPDATE_KNOWN_SHAPE);
                    if (autoConnect[tok]) connectPositions.add(pos);
                }
            }
        }
        // Pass 2: connect fences, walls, glass panes, iron bars & plain stairs to placed neighbors
        for (BlockPos pos : connectPositions) {
            BlockState updated = Block.updateFromNeighbourShapes(level.getBlockState(pos), level, pos);
            level.setBlock(pos, updated, Block.UPDATE_CLIENTS | Block.UPDATE_KNOWN_SHAPE);
        }
        Deque<List<Placed>> history = UNDO.computeIfAbsent(id, k -> new ArrayDeque<>());
        history.push(placed);
        while (history.size() > UNDO_DEPTH) history.removeLast();
        return placed.size();
    }

    /**
     * Height to build on: the ground surface at the build's center, so it neither floats nor
     * sinks into a slope. Underground or indoors the surface is far from the player (the roof,
     * the sky), so then it stays at the player's feet.
     */
    private static int groundY(ServerLevel level, int x, int z, int feetY) {
        int surface = level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, x, z);
        return Math.abs(surface - feetY) <= 8 ? surface : feetY;
    }

    /** Places a build 2 blocks in front of the player, centered on their line of sight, on the ground. */
    private static int place(ServerLevel level, BlockPos feet, Direction facing, Sizing.Build b, String paletteKey, String[] names, UUID id) {
        BlockState[] pal = PALETTES.computeIfAbsent(paletteKey, k -> {
            BlockState[] arr = new BlockState[names.length];
            for (int i = 0; i < names.length; i++) {
                arr[i] = BuiltInRegistries.BLOCK.getValue(Identifier.parse(names[i])).defaultBlockState();
            }
            return arr;
        });
        int dist = 2 + Math.max(b.sx(), b.sz()) / 2;
        int cx = feet.getX() + facing.getStepX() * dist, cz = feet.getZ() + facing.getStepZ() * dist;
        int x0 = cx - b.sx() / 2, z0 = cz - b.sz() / 2, y0 = groundY(level, cx, cz, feet.getY());
        List<Placed> placed = new ArrayList<>();
        for (int y = 0; y < b.sy(); y++)
            for (int z = 0; z < b.sz(); z++)
                for (int x = 0; x < b.sx(); x++) {
                    int token = b.at(y, z, x);
                    if (token == 0 || token >= pal.length) continue;
                    BlockPos pos = new BlockPos(x0 + x, y0 + y, z0 + z);
                    placed.add(new Placed(pos, level.getBlockState(pos)));
                    level.setBlock(pos, pal[token], Block.UPDATE_CLIENTS);
                }
        Deque<List<Placed>> history = UNDO.computeIfAbsent(id, k -> new ArrayDeque<>());
        history.push(placed);
        while (history.size() > UNDO_DEPTH) history.removeLast();
        return placed.size();
    }

    private static int undo(CommandSourceStack source) throws CommandSyntaxException {
        ServerPlayer player = source.getPlayerOrException();
        Deque<List<Placed>> history = UNDO.get(player.getUUID());
        if (history == null || history.isEmpty()) {
            source.sendFailure(Component.literal("Nothing to undo."));
            return 0;
        }
        ServerLevel level = (ServerLevel) player.level();
        List<Placed> last = history.pop();
        for (int i = last.size() - 1; i >= 0; i--) {
            level.setBlock(last.get(i).pos(), last.get(i).old(), Block.UPDATE_CLIENTS);
        }
        source.sendSuccess(() -> Component.literal("Removed " + last.size() + " blocks."), false);
        return 1;
    }
}
