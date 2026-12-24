package ttmc;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/**
 * Checks the Java pipeline outside Minecraft (auto-detects Quartz 1.0 quartz.json vs Cobble ttmc.json):
 *   java -cp <classes + onnxruntime + gson> ttmc.Cli <model dir> <out.bin|.raw64> "prompt" [seed] [zNoise.f32] [xNoise.f32]
 */
public final class Cli {
    private static float[] readF32(Path p) throws Exception {
        byte[] raw = Files.readAllBytes(p);
        float[] out = new float[raw.length / 4];
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out);
        return out;
    }

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args[0]);
        Path outPath = Path.of(args[1]);
        String prompt = args[2];
        long seed = args.length > 3 ? Long.parseLong(args[3]) : 0;
        boolean isQuartz = Files.exists(dir.resolve("quartz.json"));

        Sizing.Parsed parsed = isQuartz ? Sizing.parse(prompt, 64, false) : Sizing.parse(prompt);
        ClipTokenizer tok = new ClipTokenizer(Files.exists(dir.resolve("vocab.json")) ? dir : dir.getParent(), 77);
        long[] ids = tok.encode(parsed.prompt())[0];
        int n = 0;
        while (n < ids.length && !(ids[n] == 49407 && n > 0)) n++;
        System.out.println("ids " + Arrays.toString(Arrays.copyOf(ids, n + 1)));

        int threads = Math.max(1, Runtime.getRuntime().availableProcessors() / 2);
        if (isQuartz) {
            long tLoad = System.currentTimeMillis();
            try (QuartzGenerator q = new QuartzGenerator(dir, threads)) {
                System.out.printf("loaded Quartz 1.0 in %.1f s (provider=%s)%n",
                        (System.currentTimeMillis() - tLoad) / 1000.0, q.provider);
                long t = System.currentTimeMillis();
                byte[] grid;
                if (args.length >= 6) {
                    grid = q.generateWithNoise(parsed.prompt(), readF32(Path.of(args[4])), readF32(Path.of(args[5])), seed);
                } else {
                    grid = q.generate(parsed.prompt(), seed);
                }
                double genSec = (System.currentTimeMillis() - t) / 1000.0;
                int nVox = 0;
                for (byte b : grid) if (b != 0) nVox++;
                if (outPath.toString().endsWith(".raw64")) {
                    Files.write(outPath, grid);
                    System.out.printf("generated raw 64^3 in %.2f s (%d solid blocks) -> %s%n", genSec, nVox, outPath);
                } else {
                    Sizing.Build b = Sizing.resize(grid, q.res, parsed.size(), 0.1, q.blockNames.length);
                    System.out.printf("generated in %.2f s (%s), %d blocks, size %dx%dx%d (y,z,x %d %d %d)%n",
                            genSec, q.provider, nVox, b.sx(), b.sy(), b.sz(), b.sy(), b.sz(), b.sx());
                    byte[] out = new byte[12 + b.blocks().length];
                    ByteBuffer.wrap(out).putInt(b.sy()).putInt(b.sz()).putInt(b.sx()).put(b.blocks());
                    Files.write(outPath, out);
                }
            }
            return;
        }

        try (Generator g = new Generator(dir, threads)) {
            long t = System.currentTimeMillis();
            byte[] grid = g.generate(parsed.prompt(), seed);
            Sizing.Build b = Sizing.resize(grid, g.res, parsed.size(), 0.1, g.blockNames.length);
            System.out.printf("generated in %.1f s, size %dx%dx%d (y,z,x %d %d %d)%n",
                    (System.currentTimeMillis() - t) / 1000.0, b.sx(), b.sy(), b.sz(), b.sy(), b.sz(), b.sx());
            byte[] out = new byte[12 + b.blocks().length];
            ByteBuffer.wrap(out).putInt(b.sy()).putInt(b.sz()).putInt(b.sx()).put(b.blocks());
            Files.write(outPath, out);
        }
    }
}
