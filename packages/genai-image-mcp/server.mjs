#!/usr/bin/env node
// genai-image MCP server — vetted in-house, zero-dependency.
// Transport: MCP stdio (newline-delimited JSON-RPC 2.0).
//
// Surface: two tools, `generate_image` and `generate_video`.
//
// AUDIT SURFACE (the whole thing):
//   * THREE API hosts — GEMINI_HOST, OPENAI_HOST and FAL_QUEUE_HOST — plus
//     fal's public media CDN (*.fal.media, fetched WITHOUT any key).
//     grep for `fetch(`: Gemini image generateContent, video interactions and
//     the video Files API target GEMINI_HOST; the OpenAI Images API
//     (/v1/images/generations, /v1/images/edits) targets OPENAI_HOST; fal's
//     queue API (Seedream images, Seedance video) targets FAL_QUEUE_HOST, and
//     the status/result/cancel URLs fal hands back are re-checked against that
//     host before the key is sent to them.
//   * Writes ONLY under the CALLER's own workspace output/genai-images and
//     output/genai-videos (server-derived from a validated `agent_name` param).
//     The caller never supplies a path — only its name, sanitized to ^[a-z0-9_-]+$.
//   * API keys read from env GEMINI_API_KEY / OPENAI_API_KEY / FALAI_API_KEY,
//     never a param, never logged, never returned.
//   * n capped at 4; aspect_ratio allowlisted; reference_image size-capped.
//   * generate_video is a PAID call gated behind a required confirmed:true arg
//     (deliberation speed-bump; low API balance is the real cost backstop).
//   * Errors are typed strings, never silent empty files.
//
// Zero deps: Node >=18 globals only (fetch, Buffer, fs, path, process).

import { readFileSync, mkdirSync, writeFileSync, existsSync, realpathSync } from "node:fs";
import { resolve, join, extname } from "node:path";
import { fileURLToPath } from "node:url";

// ---- constants ------------------------------------------------------------
const GEMINI_HOST = "https://generativelanguage.googleapis.com";
const OPENAI_HOST = "https://api.openai.com";
const FAL_QUEUE_HOST = "https://queue.fal.run";
// fal result media lives on a public CDN. Downloads are limited to these hosts
// and never carry the key.
const FAL_MEDIA_HOST_RE = /^(?:[a-z0-9-]+\.)*fal\.media$/;
const FAL_POLL_INTERVAL_MS = 3000;
// Whole fal call (submit + poll) must leave room for the download inside the
// 120s MCP ceiling.
const FAL_DEADLINE_MS = 95000;
const FAL_MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024;
// Image models the caller may pick. Keys are the accepted `model` values; the
// full model ID is also accepted. Anything else is a hard error — never a
// silent fallback to the default. IDs doc-verified 2026-09-23 (ai.google.dev).
// Prices are approximate per-image at 1K, for the schema description only.
// OpenAI IDs doc-verified 2026-12-11 (developers.openai.com model pages): both
// are Images-API-only (no Responses / Chat Completions) and token-billed.
const IMAGE_MODELS = {
  nb3: { provider: "gemini", id: "gemini-nano-banana-3" },
  nbpro: { provider: "gemini", id: "gemini-3-pro-image" },
  "nb2.1": { provider: "gemini", id: "gemini-nano-banana-2.1" },
  "flash-lite": { provider: "gemini", id: "gemini-3.1-flash-lite-image" },
  sunburst: { provider: "openai", id: "gpt-image-2.6-sunburst" },
  flare: { provider: "openai", id: "gpt-image-2.6-flare" },
  // fal endpoint family; /text-to-image or /edit is appended per call.
  // List price doc-checked 2026-12-11: flat per image, no usage block returned.
  seedream: { provider: "fal", id: "bytedance/seedream/v5.5", usdPerImage: 0.0525 },
};
// Gemini lineup and nb3 default ported from the deployed copy, which was
// edited in place after 2026-09-23. The default must not change silently.
const DEFAULT_IMAGE_MODEL = "nb3";
function resolveImageModel(arg) {
  if (arg === undefined || arg === null || arg === "") return IMAGE_MODELS[DEFAULT_IMAGE_MODEL];
  if (typeof arg === "string") {
    if (Object.hasOwn(IMAGE_MODELS, arg)) return IMAGE_MODELS[arg];
    const byId = Object.values(IMAGE_MODELS).find((m) => m.id === arg);
    if (byId) return byId;
  }
  throw new Error(
    `invalid model: ${JSON.stringify(arg)} (allowed: ${Object.keys(IMAGE_MODELS).join(", ")})`
  );
}
// OpenAI-only knobs. `complexity` is planning effort, separate from rendering
// quality; the API default is "high", which is slow and can make unrequested
// changes, so agents editing an image should pass "low". Omitted = API default.
const OPENAI_COMPLEXITY = new Set(["low", "medium", "high"]);
const OPENAI_QUALITY = new Set(["low", "medium", "high", "auto"]);
// 2.6 models document only the three standard sizes, so only their aspects
// are accepted. Any other aspect is refused rather than silently reshaped.
const OPENAI_SIZE_BY_ASPECT = { "1:1": "1024x1024", "3:2": "1536x1024", "2:3": "1024x1536" };
// The edits endpoint caps an image_url (data URL included) at this length.
const OPENAI_MAX_DATA_URL = 20971520;
// USD per 1M tokens, identical for sunburst and flare (doc-verified 2026-12-11).
// Image output text tokens have no published rate; they are reported, not priced.
const OPENAI_USD_PER_M = { text_in: 5, image_in: 8, image_out: 30 };
const MAX_N = 4;
const MAX_REF_BYTES = 20 * 1024 * 1024; // 20 MB
// Video (Gemini Omni Flash, Interactions API) — doc-pinned 2026-07-06.
const VIDEO_MODEL = "gemini-omni-flash-preview";
const ALLOWED_VIDEO_ASPECT = new Set(["16:9", "9:16"]);
const VIDEO_TASKS = new Set(["text_to_video", "image_to_video", "reference_to_video"]);
// Video models the caller may pick. omni stays the default. Seedance IDs and
// 720p prices doc-checked 2026-12-11 (fal.ai/docs, Seedance 2.0 page);
// /text-to-video or /image-to-video is appended per call.
const VIDEO_MODELS = {
  omni: { provider: "gemini", id: VIDEO_MODEL, usdPerClip: 0.8 },
  "seedance-fast": { provider: "fal", id: "bytedance/seedance-2.0/fast", usdPerSec: 0.2419 },
  seedance: { provider: "fal", id: "bytedance/seedance-2.0", usdPerSec: 0.3034 },
};
const DEFAULT_VIDEO_MODEL = "omni";
const SEEDANCE_ASPECT = new Set(["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"]);
// fal allows 4-15s; capped at 10 so a clip fits the poll budget.
const SEEDANCE_MIN_SECS = 4;
const SEEDANCE_MAX_SECS = 10;
const SEEDANCE_DEFAULT_SECS = 5;
const VIDEO_POLL_INTERVAL_MS = 5000;
const VIDEO_POLL_MAX_TRIES = 20; // 20 * 5s = 100s, under the 120s MCP ceiling
const ALLOWED_ASPECT = new Set([
  "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9",
]);
const MIME_BY_EXT = {
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
};
const AGENT_NAME_RE = /^[a-z0-9_-]+$/;

// The daemon connects MCP servers ONCE, globally — this process is shared by
// every agent, spawned with env_clear() + a fixed env whitelist and NO per-agent
// cwd. So the server is identity-blind: it cannot infer which agent called it.
//
// Delivery model (option X): each image lands in the CALLER's OWN workspace
// output dir — `~/.openfang/workspaces/<agent_name>/output/genai-images/` —
// because that is exactly the one path the attach gate already trusts for that
// agent (allow-root = the caller's real, unspoofable workspace). So the calling
// agent can `channel_send`-attach straight from there with NO `cp` hop and NO
// core rebuild, mirroring the pdf-attach pattern.
//
// The caller supplies only its NAME (validated ^[a-z0-9_-]+$), never a path —
// the anti-exfil guardrail survives intact. A spoofed name can at worst write
// nuisance bytes into a sibling's output/, but CANNOT attach them (the liar's
// own attach allow-root is its real workspace). Absent name → _unattributed/.
//
// OPENFANG_OUTPUT_ROOT still overrides everything (single-tenant escape hatch).
const WORKSPACES_BASE = process.env.HOME
  ? join(process.env.HOME, ".openfang", "workspaces")
  : null;
const OUTPUT_ROOT_OVERRIDE = process.env.OPENFANG_OUTPUT_ROOT || null;
const API_KEY = process.env.GEMINI_API_KEY;
const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
const FAL_API_KEY = process.env.FALAI_API_KEY;

// ---- stdio JSON-RPC plumbing ----------------------------------------------
// MCP stdio: one JSON message per line on stdin; one JSON response per line on
// stdout. stderr is free for logging (never the key).
function send(msg) {
  process.stdout.write(JSON.stringify(msg) + "\n");
}
function result(id, res) {
  send({ jsonrpc: "2.0", id, result: res });
}
function error(id, code, message) {
  send({ jsonrpc: "2.0", id, error: { code, message } });
}
function log(...args) {
  process.stderr.write("[genai-image] " + args.join(" ") + "\n");
}

// ---- the tool -------------------------------------------------------------
const TOOL = {
  name: "generate_image",
  description:
    "Generate one or more images from a text prompt (optionally editing a " +
    "local reference image) via Google Gemini, OpenAI GPT Image or ByteDance Seedream " +
    "models. Writes PNG files " +
    "under the CALLING agent's own output/genai-images directory and returns " +
    "their paths, so the agent can attach them directly (no copy step). Pass " +
    "your own agent name as `agent_name`. Does NOT post to any channel — the " +
    "calling agent handles delivery.",
  inputSchema: {
    type: "object",
    properties: {
      prompt: { type: "string", description: "Text description of the image." },
      agent_name: {
        type: "string",
        description:
          "Your own agent name (^[a-z0-9_-]+$). Determines the output dir: " +
          "~/.openfang/workspaces/<agent_name>/output/genai-images/. Omit and " +
          "images land in a shared _unattributed/ dir you may not be able to attach from.",
      },
      aspect_ratio: {
        type: "string",
        description:
          "One of 1:1, 2:3, 3:2, 3:4, 4:3, 4:5, 5:4, 9:16, 16:9, 21:9. Default 1:1. " +
          "OpenAI models (sunburst, flare) accept only 1:1, 3:2 and 2:3.",
      },
      n: { type: "integer", description: "How many images (1-4). Default 1." },
      model: {
        type: "string",
        enum: Object.keys(IMAGE_MODELS),
        description:
          "Image model. 'nb3' (gemini-nano-banana-3, ~3.4¢ at 1K) is the DEFAULT; " +
          "supports transparent backgrounds and masked edits. 'nbpro' (gemini-3-pro-image, " +
          "~13¢) for detailed photo prompts nb3 gets wrong. 'nb2.1' " +
          "(gemini-nano-banana-2.1, ~3.4¢) is a fallback if nb3 fails. 'flash-lite' " +
          "(gemini-3.1-flash-lite-image, ~3.4¢, 1K only) for rough drafts. " +
          "Gemini prices are per image at 1K; n multiplies cost. " +
          "'sunburst' (gpt-image-2.6-sunburst) is OpenAI's model for detailed finals " +
          "and edits that stay consistent across rounds. 'flare' (gpt-image-2.6-flare) " +
          "is OpenAI's speed model for throwaway drafts (fastest with quality 'low'). " +
          "OpenAI bills per token ($8/M image input, $30/M image output); the " +
          "result reports usage and an estimated cost. " +
          "'seedream' (ByteDance Seedream 5.5 via fal, ~5¢ per image, ~2K output, " +
          "any listed aspect) is a strong all-rounder for photoreal images and " +
          "readable text; with a reference_image it edits that image.",
      },
      complexity: {
        type: "string",
        enum: [...OPENAI_COMPLEXITY],
        description:
          "OpenAI models only. Planning effort, separate from quality. The API " +
          "default is 'high', which is slow and can change things you did not ask " +
          "for; pass 'low' for edits of a reference_image. Omit for the API default.",
      },
      quality: {
        type: "string",
        enum: [...OPENAI_QUALITY],
        description:
          "OpenAI models only. Rendering quality: low, medium, high or auto " +
          "(API default). 'low' with flare is the fastest draft path.",
      },
      filename_slug: {
        type: "string",
        description: "Optional slug for the output filename (sanitized server-side).",
      },
      reference_image: {
        type: "string",
        description:
          "Optional path to a local image to edit/vary (png/jpg/webp, <=20MB; " +
          "about 15MB for OpenAI models). With an OpenAI or seedream model this uses " +
          "the model's edit endpoint.",
      },
    },
    required: ["prompt"],
  },
};

const VIDEO_TOOL = {
  name: "generate_video",
  description:
    "Generate a short video (3-10s, 720p) from a text prompt, optionally " +
    "animating a local reference image (image-to-video), via Google's Gemini " +
    "Omni Flash (default) or ByteDance Seedance 2.0. Writes an .mp4 under the CALLING agent's own " +
    "output/genai-videos directory and returns its path, so the agent can " +
    "attach it directly (no copy step). Pass your own agent name as " +
    "`agent_name`. PAID CALL (~$0.80/clip on omni, ~$1.20-$3.00 on seedance): " +
    "you MUST pass `confirmed: true` to " +
    "proceed — the tool refuses otherwise. Does NOT post to any channel — the " +
    "calling agent handles delivery.",
  inputSchema: {
    type: "object",
    properties: {
      prompt: { type: "string", description: "Text description / motion of the video." },
      model: {
        type: "string",
        enum: Object.keys(VIDEO_MODELS),
        description:
          "Video model. 'omni' (gemini-omni-flash-preview, ~$0.80/clip) is the DEFAULT. " +
          "'seedance-fast' (Seedance 2.0 Fast via fal, ~$0.24/s at 720p) for quicker, " +
          "cheaper clips. 'seedance' (Seedance 2.0 via fal, ~$0.30/s) for finals. Both " +
          "Seedance models generate synchronized audio and accept every listed aspect.",
      },
      duration: {
        type: "integer",
        description:
          "Seedance models only. Clip length in seconds, 4-10. Default 5. " +
          "Cost scales with length.",
      },
      confirmed: {
        type: "boolean",
        description:
          "REQUIRED gate. Must be true. This is a paid generation; " +
          "passing true is your explicit go-ahead. Any other value refuses the call.",
      },
      agent_name: {
        type: "string",
        description:
          "Your own agent name (^[a-z0-9_-]+$). Determines the output dir: " +
          "~/.openfang/workspaces/<agent_name>/output/genai-videos/. Omit and " +
          "videos land in a shared _unattributed/ dir you may not be able to attach from.",
      },
      aspect_ratio: {
        type: "string",
        description:
          "omni: 16:9 or 9:16. Seedance models: 21:9, 16:9, 4:3, 1:1, 3:4 or 9:16. " +
          "Default 16:9.",
      },
      reference_image: {
        type: "string",
        description:
          "Optional path to a local image to animate (png/jpg/webp, <=20MB). " +
          "Triggers image-to-video.",
      },
      task: {
        type: "string",
        description:
          "Optional generation task: text_to_video, image_to_video, " +
          "reference_to_video. Defaults to image_to_video when a reference_image " +
          "is given, else text_to_video. Seedance models accept only " +
          "text_to_video and image_to_video.",
      },
      delivery: {
        type: "string",
        description:
          "omni only. How the result is returned: 'inline' (default, best for clips <=4MB) " +
          "or 'uri' (Google-hosted; poll-until-ACTIVE then download — use for " +
          "clips >4MB).",
      },
      filename_slug: {
        type: "string",
        description: "Optional slug for the output filename (sanitized server-side).",
      },
    },
    required: ["prompt", "confirmed"],
  },
};

function sanitizeSlug(slug) {
  if (!slug || typeof slug !== "string") return "";
  return slug
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
}

// Resolve the server-derived output root for this call.
//   1. OPENFANG_OUTPUT_ROOT wins if set (single-tenant escape hatch).
//   2. Otherwise: caller's own workspace output, keyed by validated agent_name.
//      - absent/empty  -> _unattributed/  (safe shared fallback)
//      - present+valid -> <agent_name>/   (matches ^[a-z0-9_-]+$; no traversal)
//      - present+bad   -> hard error (surfaces the mistake to the caller)
function resolveOutputRoot(agentNameArg) {
  if (OUTPUT_ROOT_OVERRIDE) return OUTPUT_ROOT_OVERRIDE;
  if (!WORKSPACES_BASE)
    throw new Error("no output root: set OPENFANG_OUTPUT_ROOT or HOME in environment");

  let name;
  if (agentNameArg === undefined || agentNameArg === null || agentNameArg === "") {
    name = "_unattributed";
  } else if (typeof agentNameArg === "string" && AGENT_NAME_RE.test(agentNameArg)) {
    name = agentNameArg;
  } else {
    throw new Error(
      `invalid agent_name: must match ^[a-z0-9_-]+$ (got ${JSON.stringify(agentNameArg)})`
    );
  }
  return join(WORKSPACES_BASE, name, "output");
}

function today() {
  const d = new Date();
  const p = (x) => String(x).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

function loadReference(refPath) {
  const abs = resolve(refPath);
  if (!existsSync(abs)) throw new Error(`reference_image not found: ${refPath}`);
  const ext = extname(abs).toLowerCase();
  const mime = MIME_BY_EXT[ext];
  if (!mime) throw new Error(`unsupported reference_image type: ${ext} (png/jpg/webp only)`);
  const buf = readFileSync(abs);
  if (buf.length > MAX_REF_BYTES)
    throw new Error(`reference_image too large: ${buf.length} bytes (max ${MAX_REF_BYTES})`);
  return { mime, data: buf.toString("base64") };
}

async function callGemini(model, prompt, aspect, ref) {
  const parts = [];
  if (ref) parts.push({ inline_data: { mime_type: ref.mime, data: ref.data } });
  parts.push({ text: prompt });
  const body = {
    contents: [{ parts }],
    generationConfig: {
      responseModalities: ["IMAGE"],
      imageConfig: { aspectRatio: aspect },
    },
  };
  const url = `${GEMINI_HOST}/v1beta/models/${model}:generateContent`;
  const resp = await fetch(url, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-goog-api-key": API_KEY, // key in header, not the URL — stays out of logs
    },
    body: JSON.stringify(body),
  });
  const text = await resp.text();
  if (!resp.ok) {
    let detail = text;
    try {
      detail = JSON.parse(text)?.error?.message || text;
    } catch {}
    throw new Error(`gemini ${resp.status}: ${detail.slice(0, 400)}`);
  }
  let json;
  try {
    json = JSON.parse(text);
  } catch {
    throw new Error("gemini returned non-JSON body");
  }
  // Surface safety/quota blocks explicitly instead of writing an empty file.
  const cand = json?.candidates?.[0];
  if (!cand) {
    const reason = json?.promptFeedback?.blockReason || "no candidate returned";
    throw new Error(`gemini produced no image: ${reason}`);
  }
  const imgPart = (cand.content?.parts || []).find((p) => p.inlineData || p.inline_data);
  const inline = imgPart?.inlineData || imgPart?.inline_data;
  if (!inline?.data) {
    const fr = cand.finishReason || "unknown";
    throw new Error(`gemini candidate had no image data (finishReason=${fr})`);
  }
  return Buffer.from(inline.data, "base64");
}

async function generateImage(args) {
  const prompt = args?.prompt;
  if (!prompt || typeof prompt !== "string" || !prompt.trim())
    throw new Error("prompt is required");

  const outputRoot = resolveOutputRoot(args?.agent_name);

  const model = resolveImageModel(args?.model);

  const aspect = args?.aspect_ratio || "1:1";
  if (!ALLOWED_ASPECT.has(aspect))
    throw new Error(`invalid aspect_ratio: ${aspect}`);

  let n = Number.isInteger(args?.n) ? args.n : 1;
  if (n < 1) n = 1;
  if (n > MAX_N) n = MAX_N;

  const opts = validateOpenAIOptions(model, aspect, args);
  if (model.provider === "openai" && !OPENAI_API_KEY)
    throw new Error("OPENAI_API_KEY not set in environment");
  if (model.provider === "gemini" && !API_KEY)
    throw new Error("GEMINI_API_KEY not set in environment");
  if (model.provider === "fal" && !FAL_API_KEY)
    throw new Error("FALAI_API_KEY not set in environment");

  const ref = args?.reference_image ? loadReference(args.reference_image) : null;

  const slug = sanitizeSlug(args?.filename_slug) || "image";
  const dir = join(outputRoot, "genai-images");
  mkdirSync(dir, { recursive: true });

  const date = today();
  if (model.provider === "fal") {
    const endpoint = `${model.id}/${ref ? "edit" : "text-to-image"}`;
    const size = seedreamSize(aspect);
    const input = {
      prompt,
      image_size: size,
      num_images: n,
      output_format: "png",
      // Images come back inline as data URIs: no CDN download, and fal keeps
      // no copy in request history.
      sync_mode: true,
    };
    if (ref) input.image_urls = [`data:${ref.mime};base64,${ref.data}`];
    const out = await callFal(endpoint, input);
    const imgs = Array.isArray(out.output?.images) ? out.output.images : [];
    if (!imgs.length) throw new Error("fal produced no images");
    const paths = [];
    for (let i = 0; i < imgs.length; i++) {
      const bytes = await fetchFalMedia(imgs[i]?.url);
      const suffix = imgs.length > 1 ? `-${i + 1}` : "";
      const outPath = join(dir, `${date}-${slug}${suffix}.png`);
      writeFileSync(outPath, bytes);
      log(`wrote ${outPath} (${bytes.length} bytes)`);
      paths.push({ path: outPath, bytes: bytes.length });
    }
    const est = Math.round(paths.length * model.usdPerImage * 1e4) / 1e4;
    logFalUsage({ model: model.id, endpoint, n: paths.length, size, out, est_usd: est });
    return {
      model: model.id,
      endpoint,
      prompt,
      aspect_ratio: aspect,
      size,
      n: paths.length,
      images: paths,
      est_usd: est,
    };
  }
  if (model.provider === "openai") {
    const out = await callOpenAI(model.id, prompt, opts, n, ref);
    const paths = out.images.map((bytes, i) => {
      const suffix = out.images.length > 1 ? `-${i + 1}` : "";
      const outPath = join(dir, `${date}-${slug}${suffix}.png`);
      writeFileSync(outPath, bytes);
      log(`wrote ${outPath} (${bytes.length} bytes)`);
      return { path: outPath, bytes: bytes.length };
    });
    const est = estimateOpenAICostUSD(out.usage);
    // One line per API call, grep-able as "openai-usage", so real cost per
    // image can be worked out from the daemon log later.
    log(
      "openai-usage " +
        JSON.stringify({
          model: model.id,
          endpoint: out.endpoint,
          n: paths.length,
          size: opts.size,
          complexity: opts.complexity ?? "default",
          quality: opts.quality ?? "default",
          usage: out.usage,
          est_usd: est,
        })
    );
    return {
      model: model.id,
      endpoint: out.endpoint,
      prompt,
      aspect_ratio: aspect,
      size: opts.size,
      complexity: opts.complexity ?? "default",
      quality: opts.quality ?? "default",
      n: paths.length,
      images: paths,
      usage: out.usage,
      est_usd: est,
    };
  }

  const paths = [];
  for (let i = 0; i < n; i++) {
    const bytes = await callGemini(model.id, prompt, aspect, ref);
    const suffix = n > 1 ? `-${i + 1}` : "";
    const name = `${date}-${slug}${suffix}.png`;
    const outPath = join(dir, name);
    writeFileSync(outPath, bytes);
    paths.push({ path: outPath, bytes: bytes.length });
    log(`wrote ${outPath} (${bytes.length} bytes)`);
  }

  return {
    model: model.id,
    prompt,
    aspect_ratio: aspect,
    n: paths.length,
    images: paths,
  };
}

// complexity/quality are refused on Gemini models rather than ignored, so an
// agent never believes a setting took effect when it did not.
function validateOpenAIOptions(model, aspect, args) {
  const complexity = args?.complexity ?? undefined;
  const quality = args?.quality ?? undefined;
  if (model.provider !== "openai") {
    if (complexity !== undefined || quality !== undefined)
      throw new Error(
        `complexity and quality apply only to OpenAI models (sunburst, flare), not ${model.id}`
      );
    return {};
  }
  if (complexity !== undefined && !OPENAI_COMPLEXITY.has(complexity))
    throw new Error(`invalid complexity: ${JSON.stringify(complexity)} (low|medium|high)`);
  if (quality !== undefined && !OPENAI_QUALITY.has(quality))
    throw new Error(`invalid quality: ${JSON.stringify(quality)} (low|medium|high|auto)`);
  const size = OPENAI_SIZE_BY_ASPECT[aspect];
  if (!size)
    throw new Error(
      `aspect_ratio ${aspect} is not supported by ${model.id} (1:1, 3:2 or 2:3 only)`
    );
  return { size, complexity, quality };
}

// Estimated USD for one OpenAI Images call. When the per-modality breakdown is
// missing, every input token is priced as an image token (the dearer input
// rate) and every output token as an image token: an upper-bound estimate,
// never an undercount. Returns null when the response carried no usage.
function estimateOpenAICostUSD(usage) {
  if (!usage || typeof usage !== "object") return null;
  const num = (v) => (Number.isFinite(v) && v > 0 ? v : 0);
  const inD = usage.input_tokens_details;
  const outD = usage.output_tokens_details;
  const textIn = inD ? num(inD.text_tokens) : 0;
  const imageIn = inD ? num(inD.image_tokens) : num(usage.input_tokens);
  const imageOut = outD ? num(outD.image_tokens) : num(usage.output_tokens);
  const usd =
    (textIn * OPENAI_USD_PER_M.text_in +
      imageIn * OPENAI_USD_PER_M.image_in +
      imageOut * OPENAI_USD_PER_M.image_out) /
    1e6;
  return Math.round(usd * 1e6) / 1e6;
}

// OpenAI Images API. GPT Image models always return base64 (no response_format).
// A reference image switches to /v1/images/edits with a JSON data-URL body.
async function callOpenAI(model, prompt, opts, n, ref) {
  const body = { model, prompt, n, size: opts.size };
  if (opts.complexity) body.complexity = opts.complexity;
  if (opts.quality) body.quality = opts.quality;
  let endpoint = "/v1/images/generations";
  if (ref) {
    const dataUrl = `data:${ref.mime};base64,${ref.data}`;
    if (dataUrl.length > OPENAI_MAX_DATA_URL)
      throw new Error(
        `reference_image too large for OpenAI: ${dataUrl.length} chars as a data URL (max ${OPENAI_MAX_DATA_URL})`
      );
    endpoint = "/v1/images/edits";
    body.images = [{ image_url: dataUrl }];
  }
  const resp = await fetch(`${OPENAI_HOST}${endpoint}`, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: `Bearer ${OPENAI_API_KEY}`,
    },
    body: JSON.stringify(body),
  });
  const text = await resp.text();
  if (!resp.ok) {
    let detail = text;
    try {
      detail = JSON.parse(text)?.error?.message || text;
    } catch {}
    throw new Error(`openai ${resp.status}: ${detail.slice(0, 400)}`);
  }
  let json;
  try {
    json = JSON.parse(text);
  } catch {
    throw new Error("openai returned non-JSON body");
  }
  const b64s = (Array.isArray(json?.data) ? json.data : [])
    .map((d) => d?.b64_json)
    .filter((s) => typeof s === "string" && s.length > 0);
  if (!b64s.length) throw new Error("openai produced no image data");
  return {
    images: b64s.map((s) => Buffer.from(s, "base64")),
    usage: json?.usage ?? null,
    endpoint,
  };
}

// ---- fal (Seedream images, Seedance video) --------------------------------
// Explicit ~4MP size for any allowlisted aspect. fal's named presets fall
// below Seedream's 921,600-pixel floor for some aspects, so none are used.
function seedreamSize(aspect) {
  const [w, h] = aspect.split(":").map(Number);
  const area = 2048 * 2048;
  const r16 = (x) => Math.max(16, Math.round(x / 16) * 16);
  return { width: r16(Math.sqrt((area * w) / h)), height: r16(Math.sqrt((area * h) / w)) };
}

// The key is only ever sent to FAL_QUEUE_HOST. URLs fal returns for status,
// result and cancel are checked against it before use.
function falQueueUrl(u, what) {
  if (typeof u !== "string" || !u.startsWith(FAL_QUEUE_HOST + "/"))
    throw new Error(`fal returned an unexpected ${what} url`);
  return u;
}

async function falFetchJSON(url, init, what) {
  const resp = await fetch(url, {
    ...init,
    headers: { ...(init?.headers || {}), authorization: `Key ${FAL_API_KEY}` },
  });
  const text = await resp.text();
  if (!resp.ok) {
    let detail = text;
    try {
      const j = JSON.parse(text);
      detail = j?.detail ? JSON.stringify(j.detail) : j?.error || text;
    } catch {}
    throw new Error(`fal ${what} ${resp.status}: ${String(detail).slice(0, 400)}`);
  }
  try {
    return JSON.parse(text);
  } catch {
    throw new Error(`fal ${what} returned non-JSON body`);
  }
}

// Queue API: submit, poll status until COMPLETED, fetch the result. On
// deadline, a best-effort cancel (only stops a job still queued) and an error
// carrying the request id, since fal may still bill a job already running.
async function callFal(endpoint, input) {
  const started = Date.now();
  const sub = await falFetchJSON(
    `${FAL_QUEUE_HOST}/${endpoint}`,
    { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(input) },
    "submit"
  );
  const requestId = sub?.request_id;
  const statusUrl = falQueueUrl(sub?.status_url, "status");
  const responseUrl = falQueueUrl(sub?.response_url, "response");
  let status;
  for (;;) {
    status = await falFetchJSON(statusUrl, { method: "GET" }, "status");
    if (status?.status === "COMPLETED") break;
    if (Date.now() - started + FAL_POLL_INTERVAL_MS > FAL_DEADLINE_MS) {
      try {
        if (sub?.cancel_url)
          await falFetchJSON(falQueueUrl(sub.cancel_url, "cancel"), { method: "PUT" }, "cancel");
      } catch {}
      throw new Error(
        `fal request ${requestId} still ${status?.status || "unknown"} after ` +
          `${Math.round((Date.now() - started) / 1000)}s; cancel requested (a running job may still bill)`
      );
    }
    await new Promise((r) => setTimeout(r, FAL_POLL_INTERVAL_MS));
  }
  if (status.error)
    throw new Error(
      `fal request ${requestId} failed: ${String(status.error).slice(0, 400)}` +
        (status.error_type ? ` (${status.error_type})` : "")
    );
  const output = await falFetchJSON(responseUrl, { method: "GET" }, "result");
  return {
    output,
    requestId,
    inferenceSecs: status?.metrics?.inference_time ?? null,
    wallSecs: Math.round((Date.now() - started) / 100) / 10,
  };
}

// A fal media reference is either an inline data URI (sync_mode) or a public
// CDN URL. CDN fetches are host-allowlisted, keyless and size-capped.
async function fetchFalMedia(u) {
  if (typeof u !== "string" || !u) throw new Error("fal result had no media url");
  if (u.startsWith("data:")) {
    const comma = u.indexOf(",");
    if (comma < 0 || !u.slice(0, comma).endsWith(";base64"))
      throw new Error("fal returned a malformed data URI");
    return Buffer.from(u.slice(comma + 1), "base64");
  }
  let parsed;
  try {
    parsed = new URL(u);
  } catch {
    throw new Error("fal returned an unparseable media url");
  }
  if (parsed.protocol !== "https:" || !FAL_MEDIA_HOST_RE.test(parsed.hostname))
    throw new Error(`fal media host not allowlisted: ${parsed.hostname}`);
  const resp = await fetch(parsed.href);
  if (!resp.ok) throw new Error(`fal media download ${resp.status}`);
  const len = Number(resp.headers.get("content-length"));
  if (len > FAL_MAX_DOWNLOAD_BYTES) throw new Error(`fal media too large: ${len} bytes`);
  const buf = Buffer.from(await resp.arrayBuffer());
  if (buf.length > FAL_MAX_DOWNLOAD_BYTES) throw new Error(`fal media too large: ${buf.length} bytes`);
  return buf;
}

// fal returns no token usage; one grep-able "fal-usage" line per call records
// the list-price estimate and timings so real cost can be reconciled later.
function logFalUsage({ out, ...rest }) {
  log(
    "fal-usage " +
      JSON.stringify({
        ...rest,
        request_id: out.requestId,
        inference_secs: out.inferenceSecs,
        wall_secs: out.wallSecs,
      })
  );
}

function resolveVideoModel(arg) {
  if (arg === undefined || arg === null || arg === "") return VIDEO_MODELS[DEFAULT_VIDEO_MODEL];
  if (typeof arg === "string" && Object.hasOwn(VIDEO_MODELS, arg)) return VIDEO_MODELS[arg];
  throw new Error(
    `invalid model: ${JSON.stringify(arg)} (allowed: ${Object.keys(VIDEO_MODELS).join(", ")})`
  );
}

// ---- video (Gemini Omni Flash, Interactions API) --------------------------
// Pull the single video content item out of an Interactions response's steps.
function extractVideoContent(json) {
  const steps = Array.isArray(json?.steps) ? json.steps : [];
  for (const step of steps) {
    if (step?.type !== "model_output") continue;
    const content = Array.isArray(step.content) ? step.content : [];
    const vid = content.find((c) => c?.type === "video");
    if (vid) return vid;
  }
  return null;
}

// Poll the Files API until the generated file is ACTIVE, then download bytes.
// Each GET returns in seconds; capped at VIDEO_POLL_MAX_TRIES to stay under the
// 120s MCP tool ceiling. `downloadUri` is the full ...:download?alt=media URL
// carried in the CREATION response (re-fetching the interaction won't return it).
async function pollAndDownloadVideo(downloadUri) {
  const m = /\/files\/([^:/?]+)/.exec(downloadUri);
  if (!m) throw new Error(`could not parse file id from uri: ${downloadUri.slice(0, 120)}`);
  const fileId = m[1];
  const statusUrl = `${GEMINI_HOST}/v1beta/files/${fileId}`;
  for (let tries = 0; tries < VIDEO_POLL_MAX_TRIES; tries++) {
    const resp = await fetch(statusUrl, { headers: { "x-goog-api-key": API_KEY } });
    const text = await resp.text();
    if (!resp.ok) throw new Error(`files.get ${resp.status}: ${text.slice(0, 300)}`);
    let state;
    try {
      state = JSON.parse(text)?.state;
    } catch {
      throw new Error("files.get returned non-JSON body");
    }
    if (state === "ACTIVE") break;
    if (state === "FAILED") throw new Error("video generation failed (file state FAILED)");
    if (tries === VIDEO_POLL_MAX_TRIES - 1)
      throw new Error(
        `video still ${state} after ${VIDEO_POLL_MAX_TRIES} polls (~${
          (VIDEO_POLL_MAX_TRIES * VIDEO_POLL_INTERVAL_MS) / 1000
        }s); retry or raise the MCP timeout for this call`
      );
    await new Promise((r) => setTimeout(r, VIDEO_POLL_INTERVAL_MS));
  }
  // downloadUri already carries :download?alt=media — fetch it with the key.
  const dl = await fetch(downloadUri, { headers: { "x-goog-api-key": API_KEY } });
  if (!dl.ok) throw new Error(`file download ${dl.status}`);
  return Buffer.from(await dl.arrayBuffer());
}

async function callGeminiVideo(prompt, aspect, ref, task, delivery) {
  // Interactions `input`: an array when animating an image, else a bare string.
  let input;
  if (ref) {
    input = [
      { type: "image", data: ref.data, mime_type: ref.mime },
      { type: "text", text: prompt },
    ];
  } else {
    input = prompt;
  }
  const responseFormat = { type: "video", aspect_ratio: aspect };
  if (delivery === "uri") responseFormat.delivery = "uri";

  const body = {
    model: VIDEO_MODEL,
    input,
    // synchronous unary generation — fastest path, keeps no editable state.
    // store MUST be true for URI delivery: the clip is persisted to the Files
    // API so pollAndDownloadVideo can fetch it. Inline delivery keeps store:false
    // (no persisted state — bytes come back in the response body).
    background: false,
    store: delivery === "uri",
    stream: false,
    response_format: responseFormat,
  };
  if (ref || task) body.generation_config = { video_config: { task } };

  const url = `${GEMINI_HOST}/v1beta/interactions`;
  const resp = await fetch(url, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-goog-api-key": API_KEY, // key in header, not the URL — stays out of logs
    },
    body: JSON.stringify(body),
  });
  const text = await resp.text();
  if (!resp.ok) {
    let detail = text;
    try {
      detail = JSON.parse(text)?.error?.message || text;
    } catch {}
    throw new Error(`omni ${resp.status}: ${detail.slice(0, 400)}`);
  }
  let json;
  try {
    json = JSON.parse(text);
  } catch {
    throw new Error("omni returned non-JSON body");
  }
  const vid = extractVideoContent(json);
  if (!vid) {
    const status = json?.status || "unknown";
    throw new Error(`omni produced no video (status=${status})`);
  }
  if (delivery === "uri") {
    if (!vid.uri) throw new Error("omni delivery:uri returned no uri");
    return await pollAndDownloadVideo(vid.uri);
  }
  if (!vid.data) throw new Error("omni inline delivery returned no data");
  return Buffer.from(vid.data, "base64");
}

async function generateVideo(args) {
  // Confirm-gate: paid call. The server is identity-blind, so this is a
  // deliberation speed-bump, not a human-in-loop — the real cost backstop is a
  // low API balance. Still forces the caller to opt in explicitly, per call.
  if (args?.confirmed !== true)
    throw new Error(
      "generate_video is a PAID call (~$0.80/clip on omni, ~$0.24-$0.30/s on seedance) " +
        "and requires confirmed:true — " +
        "re-invoke with confirmed:true to proceed"
    );

  const model = resolveVideoModel(args?.model);
  if (model.provider === "gemini" && !API_KEY)
    throw new Error("GEMINI_API_KEY not set in environment");
  if (model.provider === "fal" && !FAL_API_KEY)
    throw new Error("FALAI_API_KEY not set in environment");

  const prompt = args?.prompt;
  if (!prompt || typeof prompt !== "string" || !prompt.trim())
    throw new Error("prompt is required");

  const outputRoot = resolveOutputRoot(args?.agent_name);

  if (model.provider === "fal") return await generateSeedance(model, prompt, outputRoot, args);

  if (args?.duration !== undefined && args?.duration !== null)
    throw new Error("duration applies only to seedance models, not omni");

  const aspect = args?.aspect_ratio || "16:9";
  if (!ALLOWED_VIDEO_ASPECT.has(aspect))
    throw new Error(`invalid aspect_ratio: ${aspect} (16:9 or 9:16 only)`);

  const ref = args?.reference_image ? loadReference(args.reference_image) : null;

  let task = args?.task;
  if (task && !VIDEO_TASKS.has(task))
    throw new Error(`invalid task: ${task} (text_to_video|image_to_video|reference_to_video)`);
  if (!task) task = ref ? "image_to_video" : "text_to_video";

  const delivery = args?.delivery === "uri" ? "uri" : "inline";

  const slug = sanitizeSlug(args?.filename_slug) || "video";
  const dir = join(outputRoot, "genai-videos");
  mkdirSync(dir, { recursive: true });

  const bytes = await callGeminiVideo(prompt, aspect, ref, task, delivery);
  const name = `${today()}-${slug}.mp4`;
  const outPath = join(dir, name);
  writeFileSync(outPath, bytes);
  log(`wrote ${outPath} (${bytes.length} bytes)`);

  return {
    model: VIDEO_MODEL,
    prompt,
    aspect_ratio: aspect,
    task,
    delivery,
    video: { path: outPath, bytes: bytes.length },
  };
}

// Seedance via fal. omni-only options are refused rather than ignored.
async function generateSeedance(model, prompt, outputRoot, args) {
  if (args?.delivery !== undefined && args?.delivery !== null)
    throw new Error("delivery applies only to omni, not seedance models");

  const aspect = args?.aspect_ratio || "16:9";
  if (!SEEDANCE_ASPECT.has(aspect))
    throw new Error(`invalid aspect_ratio: ${aspect} (${[...SEEDANCE_ASPECT].join(", ")} only)`);

  const duration = args?.duration ?? SEEDANCE_DEFAULT_SECS;
  if (!Number.isInteger(duration) || duration < SEEDANCE_MIN_SECS || duration > SEEDANCE_MAX_SECS)
    throw new Error(
      `invalid duration: ${JSON.stringify(duration)} (integer ${SEEDANCE_MIN_SECS}-${SEEDANCE_MAX_SECS})`
    );

  const ref = args?.reference_image ? loadReference(args.reference_image) : null;
  let task = args?.task;
  if (task && task !== "text_to_video" && task !== "image_to_video")
    throw new Error(`invalid task for seedance: ${task} (text_to_video|image_to_video)`);
  if (!task) task = ref ? "image_to_video" : "text_to_video";
  if (task === "image_to_video" && !ref)
    throw new Error("task image_to_video needs a reference_image");
  if (task === "text_to_video" && ref)
    throw new Error("reference_image given with task text_to_video; use image_to_video");

  const slug = sanitizeSlug(args?.filename_slug) || "video";
  const dir = join(outputRoot, "genai-videos");
  mkdirSync(dir, { recursive: true });

  const endpoint = `${model.id}/${task === "image_to_video" ? "image-to-video" : "text-to-video"}`;
  const input = { prompt, resolution: "720p", duration: String(duration), aspect_ratio: aspect };
  if (ref) input.image_url = `data:${ref.mime};base64,${ref.data}`;

  const out = await callFal(endpoint, input);
  const bytes = await fetchFalMedia(out.output?.video?.url);
  const outPath = join(dir, `${today()}-${slug}.mp4`);
  writeFileSync(outPath, bytes);
  log(`wrote ${outPath} (${bytes.length} bytes)`);

  const est = Math.round(duration * model.usdPerSec * 1e4) / 1e4;
  logFalUsage({ model: model.id, endpoint, duration_secs: duration, aspect_ratio: aspect, out, est_usd: est });
  return {
    model: model.id,
    endpoint,
    prompt,
    aspect_ratio: aspect,
    task,
    duration_secs: duration,
    video: { path: outPath, bytes: bytes.length },
    est_usd: est,
  };
}

// ---- dispatch -------------------------------------------------------------
async function handle(msg) {
  const { id, method, params } = msg;

  if (method === "initialize") {
    result(id, {
      protocolVersion: params?.protocolVersion || "2024-11-05",
      capabilities: { tools: {} },
      serverInfo: { name: "genai-image", version: "1.5.0" },
    });
    return;
  }
  if (method === "notifications/initialized" || method?.startsWith("notifications/")) {
    return; // notifications get no response
  }
  if (method === "ping") {
    result(id, {});
    return;
  }
  if (method === "tools/list") {
    result(id, { tools: [TOOL, VIDEO_TOOL] });
    return;
  }
  if (method === "tools/call") {
    const name = params?.name;
    const handlers = { generate_image: generateImage, generate_video: generateVideo };
    const fn = handlers[name];
    if (!fn) {
      error(id, -32602, `unknown tool: ${name}`);
      return;
    }
    try {
      const res = await fn(params?.arguments || {});
      result(id, {
        content: [{ type: "text", text: JSON.stringify(res, null, 2) }],
      });
    } catch (e) {
      // Typed tool error — visible to the caller, not a protocol crash.
      result(id, {
        isError: true,
        content: [{ type: "text", text: `${name} failed: ${e.message}` }],
      });
    }
    return;
  }
  if (id !== undefined && id !== null) {
    error(id, -32601, `method not found: ${method}`);
  }
}

// ---- stdin line reader ----------------------------------------------------
// Only when run as the server; importing the module (smoke tests) stays inert.
// realpath both sides so a symlinked deploy path still starts the server.
export { estimateOpenAICostUSD, seedreamSize, falQueueUrl, fetchFalMedia };
function isMain() {
  try {
    return realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
}
if (process.argv[1] && isMain()) {
  let buf = "";
  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (chunk) => {
    buf += chunk;
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line) continue;
      let msg;
      try {
        msg = JSON.parse(line);
      } catch {
        log("skipped non-JSON line");
        continue;
      }
      handle(msg).catch((e) => log("handler error:", e.message));
    }
  });
  process.stdin.on("end", () => process.exit(0));
  log(
    `ready (image default=${IMAGE_MODELS[DEFAULT_IMAGE_MODEL].id}, video=${VIDEO_MODEL}, mode=${
      OUTPUT_ROOT_OVERRIDE ? "override:" + OUTPUT_ROOT_OVERRIDE : "per-caller-workspace"
    })`
  );
}
