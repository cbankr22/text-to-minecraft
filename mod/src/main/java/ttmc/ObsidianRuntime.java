package ttmc;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.Deque;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * Runs Obsidian for the player, on their own computer. TRELLIS needs sparse 3D CUDA operations that ONNX
 * Runtime does not have, so unlike Cobble and Quartz it cannot run inside Java. Instead the mod keeps a
 * private Python next to it: {@link #install} sets it up once, {@link #start} launches it on the first
 * build, and it exits with the game because it watches the input pipe that only the game holds open.
 *
 * Everything lives in %LOCALAPPDATA%\TTMC\obsidian (short path, shared by all game folders). Model files go
 * to the normal Hugging Face, torch and u2net caches, so files already there are not downloaded again.
 */
final class ObsidianRuntime {
    static final String DOWNLOAD_SIZE = "about 14 GB";

    // uv (https://github.com/astral-sh/uv, MIT or Apache 2.0) downloads Python and the packages.
    private static final String UV_URL = "https://files.pythonhosted.org/packages/bf/58/"
            + "06a44d31faa6c149eb8ff52b5f8788a1a7ab49a99600d648c49c96d0f53d/uv-0.14.0-py3-none-win_amd64.whl";
    private static final String UV_SHA256 = "bf2aa77b0798ddc74520593c4a89f37deca603761eec08a792587a934f42ecb3";
    private static final String PYTHON_VERSION = "3.11";
    private static final int MIN_VRAM_MIB = 7500; // cards sold as 8 GB report a little less
    private static final double MIN_DRIVER = 528.33; // first Windows driver that runs CUDA 12 builds
    private static final long MIN_FREE_BYTES = 25L << 30;
    private static final int START_TIMEOUT_SECONDS = 180;
    private static final Pattern LISTENING = Pattern.compile("listening on (http://127\\.0\\.0\\.1:\\d+)");

    private final Path root, venv, marker, log;
    private Process server;
    private String serverUrl;
    private volatile Process installing;
    private volatile boolean closed;

    ObsidianRuntime() {
        this(defaultRoot());
    }

    ObsidianRuntime(Path root) {
        this.root = root;
        venv = root.resolve("venv");
        marker = root.resolve("installed.txt");
        log = root.resolve("obsidian.log");
        Runtime.getRuntime().addShutdownHook(new Thread(this::close, "ttmc-obsidian-stop"));
    }

    private static Path defaultRoot() {
        String prop = System.getProperty("ttmc.obsidian.home");
        if (prop != null && !prop.isBlank()) return Path.of(prop);
        String local = System.getenv("LOCALAPPDATA");
        Path base = local != null ? Path.of(local) : Path.of(System.getProperty("user.home"), ".local", "share");
        return base.resolve("TTMC").resolve("obsidian");
    }

    Path root() {
        return root;
    }

    boolean installed() {
        try {
            return Files.exists(python()) && Files.readString(marker).equals(requirementsHash());
        } catch (IOException e) {
            return false;
        }
    }

    /** Why this computer cannot run Obsidian, or null when it can. */
    static String unsupportedReason() {
        String os = System.getProperty("os.name", ""), arch = System.getProperty("os.arch", "");
        if (!os.startsWith("Windows") || !arch.equals("amd64")) {
            return "Obsidian needs 64-bit Windows. Cobble and Quartz work here.";
        }
        String gpu;
        try {
            Process p = new ProcessBuilder("nvidia-smi", "--query-gpu=memory.total,driver_version,name",
                    "--format=csv,noheader,nounits").redirectErrorStream(true).start();
            p.getOutputStream().close();
            gpu = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8).strip();
            if (p.waitFor() != 0) return "Obsidian needs an NVIDIA graphics card. Cobble and Quartz work without one.";
        } catch (IOException e) {
            return "Obsidian needs an NVIDIA graphics card. Cobble and Quartz work without one.";
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return "Interrupted.";
        }
        return gpuProblem(gpu);
    }

    /** Checks the first line of nvidia-smi's "memory, driver, name" output. */
    static String gpuProblem(String csv) {
        String[] f = csv.lines().findFirst().orElse("").split(",", 3);
        try {
            int mib = Integer.parseInt(f[0].strip());
            String[] v = f[1].strip().split("\\.");
            double driver = Double.parseDouble(v.length > 1 ? v[0] + "." + v[1] : v[0]);
            if (mib < MIN_VRAM_MIB) {
                return "Obsidian needs 8 GB of graphics memory; your " + f[2].strip() + " has "
                        + Math.round(mib / 1024.0) + " GB. Cobble and Quartz work with less.";
            }
            if (driver < MIN_DRIVER) return "Obsidian needs a newer NVIDIA driver. Update it, then try again.";
            return null;
        } catch (RuntimeException e) {
            return "Could not read your graphics card details: " + csv;
        }
    }

    /** Downloads everything Obsidian needs. Safe to run again after a failure: finished parts are kept. */
    void install(Consumer<String> progress) throws IOException, InterruptedException {
        Files.createDirectories(root);
        try (FileChannel ch = FileChannel.open(root.resolve("install.lock"),
                StandardOpenOption.CREATE, StandardOpenOption.WRITE);
             FileLock lock = ch.tryLock()) {
            if (lock == null) throw new IOException("Another Minecraft window is already setting up Obsidian.");
            long free = Files.getFileStore(root).getUsableSpace();
            if (!Files.exists(python()) && free < MIN_FREE_BYTES) {
                throw new IOException("Obsidian needs 25 GB of free disk space; there are " + (free >> 30) + " GB.");
            }
            Files.deleteIfExists(log);
            Files.deleteIfExists(marker);
            Path engine = extractEngine();

            progress.accept("Step 1 of 3: getting Python...");
            Path uv = root.resolve("uv.exe");
            if (!Files.exists(uv)) downloadUv(uv);
            if (!Files.exists(python())) {
                run(List.of(uv.toString(), "venv", "--clear", "--python", PYTHON_VERSION, "--managed-python",
                        venv.toString()), false, line -> {});
            }

            progress.accept("Step 2 of 3: getting PyTorch and the other packages (about 3 GB)...");
            run(List.of(uv.toString(), "pip", "install", "--python", python().toString(), "--require-hashes",
                    "--only-binary", ":all:", "-r", engine.resolve("requirements.txt").toString()), false, line -> {});
            // Fail here, before the big model download, if the packages do not work on this computer.
            run(List.of(python().toString(), "-I", "-c", "import torch, spconv.pytorch, xformers.ops, onnxruntime, sys; "
                    + "sys.exit(0 if torch.cuda.is_available() else 'PyTorch cannot use the graphics card')"),
                    false, line -> {});

            progress.accept("Step 3 of 3: getting the models (about 11 GB)...");
            run(serverCommand(engine, "--download-only"), false, line -> {
                if (line.startsWith("[obsidian] model file")) progress.accept(line.substring("[obsidian] ".length()));
            });
            deleteTree(root.resolve("uv-cache"));
            Files.writeString(marker, requirementsHash());
        } finally {
            installing = null;
        }
    }

    /** Starts Obsidian if it is not running, waits until it is ready, and returns its address. */
    synchronized String start() throws IOException, InterruptedException {
        if (server != null && server.isAlive()) return serverUrl;
        if (closed) throw new IOException("The game is closing.");
        Files.deleteIfExists(log);
        Process p = launch(serverCommand(extractEngine(), "--port", "0", "--no-precache", "--parent-stdin"), true);
        server = p;
        CountDownLatch ready = new CountDownLatch(1);
        String[] url = new String[1];
        Deque<String> tail = new ArrayDeque<>();
        Thread reader = new Thread(() -> {
            try {
                pump(p, tail, line -> {
                    Matcher m = LISTENING.matcher(line);
                    if (m.find()) {
                        url[0] = m.group(1);
                        ready.countDown();
                    }
                });
            } catch (IOException | UncheckedIOException e) {
                // The pipe closes when the process is stopped.
            } finally {
                ready.countDown();
            }
        }, "ttmc-obsidian-log");
        reader.setDaemon(true);
        reader.start();
        if (!ready.await(START_TIMEOUT_SECONDS, TimeUnit.SECONDS) || url[0] == null) {
            stop(p);
            throw new IOException("Obsidian did not start. " + lastLines(tail) + " Full log: " + log);
        }
        serverUrl = url[0];
        return serverUrl;
    }

    /** Stops Obsidian and frees its memory; the next build starts it again. */
    void stop() {
        Process p = server; // not synchronized: must work while start() is still waiting
        if (p != null) stop(p);
    }

    private void close() {
        closed = true;
        stop();
        Process p = installing;
        if (p != null) {
            p.descendants().forEach(ProcessHandle::destroyForcibly);
            p.destroyForcibly();
        }
    }

    private static void stop(Process p) {
        try {
            p.getOutputStream().close();
        } catch (IOException e) {
            // Already gone.
        }
        try {
            if (p.waitFor(3, TimeUnit.SECONDS)) return;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        p.descendants().forEach(ProcessHandle::destroyForcibly);
        p.destroyForcibly();
    }

    private Path python() {
        return venv.resolve("Scripts").resolve("python.exe");
    }

    private List<String> serverCommand(Path engine, String... args) {
        List<String> cmd = new ArrayList<>(List.of(python().toString(), "-I", "-u", "-X", "utf8",
                engine.resolve("scripts").resolve("obsidian_server.py").toString()));
        cmd.addAll(List.of(args));
        return cmd;
    }

    /** Runs one install step to the end. */
    private void run(List<String> cmd, boolean offline, Consumer<String> onLine)
            throws IOException, InterruptedException {
        if (closed) throw new IOException("The game is closing.");
        Process p = launch(cmd, offline);
        installing = p;
        p.getOutputStream().close();
        Deque<String> tail = new ArrayDeque<>();
        pump(p, tail, onLine);
        if (p.waitFor() != 0) throw new IOException(lastLines(tail) + " Full log: " + log);
    }

    private Process launch(List<String> cmd, boolean offline) throws IOException {
        ProcessBuilder pb = new ProcessBuilder(cmd).directory(root.toFile()).redirectErrorStream(true);
        Map<String, String> env = pb.environment();
        env.keySet().removeIf(k -> k.toUpperCase().matches("(PYTHON|UV_|PIP_).*|VIRTUAL_ENV|CONDA_PREFIX"));
        env.put("UV_NO_CONFIG", "1");
        env.put("UV_CACHE_DIR", root.resolve("uv-cache").toString());
        env.put("UV_PYTHON_INSTALL_DIR", root.resolve("python").toString());
        env.put("UV_HTTP_TIMEOUT", "300");
        env.put("UV_CONCURRENT_DOWNLOADS", "2"); // keep the game playable during setup
        env.put("UV_CONCURRENT_INSTALLS", "1");
        env.put("HF_HUB_DISABLE_TELEMETRY", "1");
        env.put("HF_HUB_DISABLE_SYMLINKS_WARNING", "1");
        env.put("HF_HUB_DISABLE_PROGRESS_BARS", "1");
        env.put("NO_ALBUMENTATIONS_UPDATE", "1");
        if (offline) {
            env.put("HF_HUB_OFFLINE", "1");
            env.put("TRANSFORMERS_OFFLINE", "1");
        }
        return pb.start();
    }

    private void pump(Process p, Deque<String> tail, Consumer<String> onLine) throws IOException {
        try (BufferedReader in = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8));
             OutputStream out = Files.newOutputStream(log, StandardOpenOption.CREATE, StandardOpenOption.APPEND)) {
            for (String line; (line = in.readLine()) != null; ) {
                out.write((line + System.lineSeparator()).getBytes(StandardCharsets.UTF_8));
                if (!line.isBlank()) {
                    synchronized (tail) {
                        tail.addLast(line.strip());
                        if (tail.size() > 3) tail.removeFirst();
                    }
                }
                onLine.accept(line);
            }
        }
    }

    private static String lastLines(Deque<String> tail) {
        synchronized (tail) {
            return String.join(" ", tail);
        }
    }

    private void downloadUv(Path target) throws IOException, InterruptedException {
        HttpClient http = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL)
                .connectTimeout(Duration.ofSeconds(30)).build();
        HttpResponse<byte[]> r = http.send(HttpRequest.newBuilder(URI.create(UV_URL))
                .timeout(Duration.ofMinutes(10)).build(), HttpResponse.BodyHandlers.ofByteArray());
        if (r.statusCode() != 200) throw new IOException("Downloading uv failed: HTTP " + r.statusCode());
        if (!sha256(r.body()).equals(UV_SHA256)) throw new IOException("The uv download is damaged. Try again.");
        try (ZipInputStream zip = new ZipInputStream(new java.io.ByteArrayInputStream(r.body()))) {
            for (ZipEntry e; (e = zip.getNextEntry()) != null; ) {
                if (!e.getName().endsWith("/scripts/uv.exe")) continue;
                Path tmp = root.resolve("uv.exe.part");
                Files.copy(zip, tmp, StandardCopyOption.REPLACE_EXISTING);
                Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING);
                return;
            }
        }
        throw new IOException("uv.exe is missing from the download.");
    }

    /** Unpacks this mod version's Python files; an update of the mod gets its own folder. */
    private Path extractEngine() throws IOException {
        byte[] zipBytes = resource("/ttmc-engine.zip");
        Path dir = root.resolve("engine").resolve(sha256(zipBytes).substring(0, 12));
        Path done = dir.resolve(".done");
        if (Files.exists(done)) return dir;
        try (ZipInputStream zip = new ZipInputStream(new java.io.ByteArrayInputStream(zipBytes))) {
            for (ZipEntry e; (e = zip.getNextEntry()) != null; ) {
                Path to = dir.resolve(e.getName()).normalize();
                if (!to.startsWith(dir)) throw new IOException("Bad path in engine files: " + e.getName());
                if (e.isDirectory()) continue;
                Files.createDirectories(to.getParent());
                Files.copy(zip, to, StandardCopyOption.REPLACE_EXISTING);
            }
        }
        Files.writeString(done, "");
        return dir;
    }

    private static String requirementsHash() throws IOException {
        try (ZipInputStream zip = new ZipInputStream(new java.io.ByteArrayInputStream(resource("/ttmc-engine.zip")))) {
            for (ZipEntry e; (e = zip.getNextEntry()) != null; ) {
                if (e.getName().equals("requirements.txt")) return sha256(zip.readAllBytes());
            }
        }
        throw new IOException("requirements.txt is missing from the mod.");
    }

    private static byte[] resource(String name) throws IOException {
        try (InputStream in = ObsidianRuntime.class.getResourceAsStream(name)) {
            if (in == null) throw new IOException(name + " is missing from the mod.");
            return in.readAllBytes();
        }
    }

    private static String sha256(byte[] data) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(data));
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private static void deleteTree(Path dir) throws IOException {
        if (!Files.exists(dir)) return;
        try (Stream<Path> files = Files.walk(dir)) {
            for (Path p : files.sorted(Comparator.reverseOrder()).toList()) Files.deleteIfExists(p);
        }
    }

    /**
     * Tries the whole path without Minecraft:
     *   java -cp (classes + resources) ttmc.ObsidianRuntime check|install|"a prompt" [out.qbin]
     */
    public static void main(String[] args) throws Exception {
        ObsidianRuntime rt = new ObsidianRuntime();
        System.out.println("folder " + rt.root + ", installed " + rt.installed() + ", problem " + unsupportedReason());
        if (args[0].equals("check")) return;
        if (args[0].equals("install")) {
            rt.install(System.out::println);
            return;
        }
        long t = System.currentTimeMillis();
        String url = rt.start();
        System.out.printf("ready at %s in %.1f s%n", url, (System.currentTimeMillis() - t) / 1000.0);
        String body = "{\"prompt\": \"" + args[0].replace("\"", "") + "\", \"size\": 64, \"seed\": 1, \"format\": \"qbin\"}";
        HttpResponse<byte[]> r = HttpClient.newHttpClient().send(HttpRequest.newBuilder(URI.create(url + "/generate"))
                .POST(HttpRequest.BodyPublishers.ofString(body)).build(), HttpResponse.BodyHandlers.ofByteArray());
        System.out.printf("HTTP %d, %d bytes, %s blocks, %.1f s in total%n", r.statusCode(), r.body().length,
                r.headers().firstValue("X-TTMC-Blocks").orElse("?"), (System.currentTimeMillis() - t) / 1000.0);
        if (r.statusCode() != 200) System.out.println(new String(r.body(), StandardCharsets.UTF_8));
        else if (args.length > 1) Files.write(Path.of(args[1]), r.body());
    }
}
