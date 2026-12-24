package ttmc;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.providers.OrtCUDAProviderOptions;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Map;
import java.util.SplittableRandom;

/**
 * Quartz 1.0 (64^3) cascaded discrete-block text-to-Minecraft generator on ONNX Runtime:
 *   1. CLIP-B/32 text encoder (CPU, ~15 ms — shared with Cobble if not duplicated in quartz/)
 *   2. Stage 1 FlowT2V (211M): shifted Euler flow matching from noise -> 512x5 FSQ latent
 *   3. Stage 1 Decoder (vqvae32b): rounds latent to FSQ grid -> 32^3 uint8 Minecraft block IDs
 *   4. Stage 2 QuartzRefiner64 (42.4M): single-pass 32^3 -> 64^3 native uint8 Minecraft block IDs
 *
 * Uses CUDA GPU when available (auto-falls back to multi-threaded CPU). Zero OKLab snapping or
 * post-hoc color quantization — both stages operate directly in native Minecraft (Y, Z, X) block IDs.
 */
public final class QuartzGenerator implements AutoCloseable {
    public final String[] blockNames;
    public final int res;
    public final String provider;

    private final OrtEnvironment env = OrtEnvironment.getEnvironment();
    private final OrtSession clip, flowNet, decoder32, refiner64;
    private final ClipTokenizer tokenizer;

    private final int context, seq, latentDim, coarseRes, flowSteps;
    private final float flowCfg, flowShift;
    private Text empty;

    private record Text(float[] hidden, boolean[] pad) {}

    public QuartzGenerator(Path folder, int cpuThreads) throws IOException, OrtException {
        JsonObject meta = JsonParser.parseString(Files.readString(folder.resolve("quartz.json"))).getAsJsonObject();
        res = meta.has("res") ? meta.get("res").getAsInt() : 64;
        coarseRes = meta.has("coarse_res") ? meta.get("coarse_res").getAsInt() : 32;
        seq = meta.has("seq") ? meta.get("seq").getAsInt() : 512;
        latentDim = meta.has("latent_dim") ? meta.get("latent_dim").getAsInt() : 5;
        context = meta.has("context") ? meta.get("context").getAsInt() : 77;
        flowSteps = meta.has("steps") ? meta.get("steps").getAsInt() : 24;
        flowCfg = meta.has("cfg") ? meta.get("cfg").getAsFloat() : 6.8f;
        flowShift = meta.has("shift") ? meta.get("shift").getAsFloat() : 3.0f;

        JsonArray names = meta.has("blocks") ? meta.getAsJsonArray("blocks") : meta.getAsJsonArray("block_names");
        blockNames = new String[names.size()];
        for (int i = 0; i < blockNames.length; i++) blockNames[i] = names.get(i).getAsString();

        Path clipFile = resolveShared(folder, "clip_text.onnx");
        Path decFile = resolveShared(folder, "decoder.onnx");
        Path tokDir = Files.exists(folder.resolve("vocab.json")) ? folder : folder.getParent();
        tokenizer = new ClipTokenizer(tokDir, context);

        // Keep CLIP-B/32 on CPU (~15 ms, saves ~250 MB VRAM alongside Minecraft)
        try (OrtSession.SessionOptions cpuOpts = makeCpuOpts(cpuThreads)) {
            clip = env.createSession(clipFile.toString(), cpuOpts);
        }

        // Try CUDA GPU first, otherwise fall back cleanly to multi-threaded CPU
        String chosen = "CPU";
        OrtSession flowSess = null, decSess = null, refSess = null;
        boolean forceCpu = Boolean.parseBoolean(System.getProperty("ttmc.quartz.cpu", "false"));

        if (!forceCpu) {
            try {
                try (OrtSession.SessionOptions gpuOpts = makeCudaOpts(cpuThreads)) {
                    flowSess = env.createSession(folder.resolve("flow.onnx").toString(), gpuOpts);
                    decSess = env.createSession(decFile.toString(), gpuOpts);
                    refSess = env.createSession(folder.resolve("refiner64.onnx").toString(), gpuOpts);
                    chosen = "CUDA";
                }
            } catch (Throwable cudaErr) {
                closeQuietly(flowSess);
                closeQuietly(decSess);
                closeQuietly(refSess);
                flowSess = decSess = refSess = null;
                System.err.println("[CraftGVT Quartz] CUDA EP unavailable (" + cudaErr.getMessage() + "); falling back to CPU.");
            }
        }

        if (flowSess == null) {
            try (OrtSession.SessionOptions cpuOpts = makeCpuOpts(cpuThreads)) {
                flowSess = env.createSession(folder.resolve("flow.onnx").toString(), cpuOpts);
                decSess = env.createSession(decFile.toString(), cpuOpts);
                refSess = env.createSession(folder.resolve("refiner64.onnx").toString(), cpuOpts);
                chosen = "CPU";
            }
        }

        flowNet = flowSess;
        decoder32 = decSess;
        refiner64 = refSess;
        provider = chosen;
    }

    private static Path resolveShared(Path folder, String filename) throws IOException {
        Path local = folder.resolve(filename);
        if (Files.exists(local)) return local;
        Path parent = folder.getParent() != null ? folder.getParent().resolve(filename) : null;
        if (parent != null && Files.exists(parent)) return parent;
        throw new IOException("Required ONNX file not found: " + local + " (or parent " + parent + ")");
    }

    private static OrtSession.SessionOptions makeCpuOpts(int threads) throws OrtException {
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(Math.max(1, threads));
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        return opts;
    }

    private static OrtSession.SessionOptions makeCudaOpts(int threads) throws OrtException {
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(Math.max(1, threads));
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        OrtCUDAProviderOptions cuda = new OrtCUDAProviderOptions(0);
        cuda.add("cudnn_conv_algo_search", "HEURISTIC");
        cuda.add("cudnn_conv_use_max_workspace", "0");
        cuda.add("arena_extend_strategy", "kSameAsRequested");
        cuda.add("use_tf32", "1");
        opts.addCUDA(cuda);
        return opts;
    }

    private static void closeQuietly(OrtSession s) {
        if (s != null) {
            try { s.close(); } catch (Throwable ignored) {}
        }
    }

    /** Block names from quartz.json without loading ONNX sessions. */
    public static String[] blockNames(Path folder) throws IOException {
        JsonObject meta = JsonParser.parseString(Files.readString(folder.resolve("quartz.json"))).getAsJsonObject();
        JsonArray names = meta.has("blocks") ? meta.getAsJsonArray("blocks") : meta.getAsJsonArray("block_names");
        String[] out = new String[names.size()];
        for (int i = 0; i < out.length; i++) out[i] = names.get(i).getAsString();
        return out;
    }

    private Text encodeText(String prompt) throws OrtException {
        long[][] enc = tokenizer.encode(prompt);
        long[] shape = {1, context};
        try (OnnxTensor ids = OnnxTensor.createTensor(env, LongBuffer.wrap(enc[0]), shape);
             OnnxTensor mask = OnnxTensor.createTensor(env, LongBuffer.wrap(enc[1]), shape);
             OrtSession.Result r = clip.run(Map.of("input_ids", ids, "attention_mask", mask))) {
            FloatBuffer fb = ((OnnxTensor) r.get(0)).getFloatBuffer();
            float[] hidden = new float[fb.remaining()];
            fb.get(hidden);
            boolean[] pad = new boolean[context];
            for (int i = 0; i < context; i++) pad[i] = enc[1][i] == 0;
            return new Text(hidden, pad);
        }
    }

    /** End-to-end Text -> 64^3 uint8 Minecraft block IDs in (Y, Z, X) order (0 = air). */
    public byte[] generate(String prompt, long seed) throws OrtException {
        SplittableRandom rng = new SplittableRandom(seed);
        float[] zInit = new float[seq * latentDim];
        for (int i = 0; i < zInit.length; i++) zInit[i] = (float) rng.nextGaussian();
        return generateWithNoise(prompt, zInit, null, seed);
    }

    /** Same as generate(), accepting explicit Stage 1 initial noise for parity tests. */
    public byte[] generateWithNoise(String prompt, float[] zInit, float[] unused, long seed) throws OrtException {
        if (empty == null) empty = encodeText("");
        Text cond = encodeText(prompt);
        Text uncond = empty;

        int n = seq * latentDim;
        float[] z = Arrays.copyOf(zInit, n);
        float[] ts = new float[flowSteps + 1];
        for (int i = 0; i <= flowSteps; i++) {
            double s = 1.0 - i / (double) flowSteps;
            ts[i] = (float) (flowShift * s / (1.0 + (flowShift - 1.0) * s));
        }

        int dim = cond.hidden().length / context;
        float[] hBoth = new float[2 * context * dim];
        System.arraycopy(cond.hidden(), 0, hBoth, 0, context * dim);
        System.arraycopy(uncond.hidden(), 0, hBoth, context * dim, context * dim);
        boolean[][] padBoth = {cond.pad(), uncond.pad()};

        // Stage 1A: FlowT2V shifted Euler integration (CFG batch=2)
        try (OnnxTensor h2T = OnnxTensor.createTensor(env, FloatBuffer.wrap(hBoth), new long[]{2, context, dim});
             OnnxTensor p2T = OnnxTensor.createTensor(env, padBoth)) {
            float[] zBoth = new float[2 * n];
            float[] tBoth = new float[2];
            for (int i = 0; i < flowSteps; i++) {
                System.arraycopy(z, 0, zBoth, 0, n);
                System.arraycopy(z, 0, zBoth, n, n);
                tBoth[0] = ts[i];
                tBoth[1] = ts[i];
                float dt = ts[i + 1] - ts[i];
                try (OnnxTensor zT = OnnxTensor.createTensor(env, FloatBuffer.wrap(zBoth), new long[]{2, seq, latentDim});
                     OnnxTensor tT = OnnxTensor.createTensor(env, FloatBuffer.wrap(tBoth), new long[]{2});
                     OrtSession.Result r = flowNet.run(Map.of(
                             "latent", zT, "t", tT, "text_h", h2T, "text_pad", p2T))) {
                    FloatBuffer v = ((OnnxTensor) r.get(0)).getFloatBuffer();
                    for (int k = 0; k < n; k++) {
                        float vc = v.get(k);
                        float vu = v.get(n + k);
                        z[k] += dt * (vu + flowCfg * (vc - vu));
                    }
                }
            }
        }

        // Stage 1B: Decode FSQ latent -> 32^3 uint8 Minecraft block IDs
        byte[] blocks32 = new byte[coarseRes * coarseRes * coarseRes];
        try (OnnxTensor latT = OnnxTensor.createTensor(env, FloatBuffer.wrap(z), new long[]{1, seq, latentDim});
             OrtSession.Result r = decoder32.run(Map.of("latent", latT))) {
            ((OnnxTensor) r.get(0)).getByteBuffer().get(blocks32);
        }

        // Stage 2: Single-pass QuartzRefiner64 (32^3 uint8 -> 64^3 uint8 Minecraft block IDs)
        byte[] blocks64 = new byte[res * res * res];
        boolean[][] padOne = {cond.pad()};
        try (OnnxTensor b32T = OnnxTensor.createTensor(env, ByteBuffer.wrap(blocks32),
                new long[]{1, coarseRes, coarseRes, coarseRes}, ai.onnxruntime.OnnxJavaType.UINT8);
             OnnxTensor h1T = OnnxTensor.createTensor(env, FloatBuffer.wrap(cond.hidden()), new long[]{1, context, dim});
             OnnxTensor p1T = OnnxTensor.createTensor(env, padOne);
             OrtSession.Result r = refiner64.run(Map.of("blocks32", b32T, "text_h", h1T, "text_pad", p1T))) {
            ((OnnxTensor) r.get(0)).getByteBuffer().get(blocks64);
        }

        return blocks64;
    }

    @Override
    public void close() throws OrtException {
        clip.close();
        flowNet.close();
        decoder32.close();
        refiner64.close();
    }
}
