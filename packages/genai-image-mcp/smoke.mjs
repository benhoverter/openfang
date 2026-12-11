// Offline smoke harness — no network. Spawns server.mjs, drives its stdio,
// and asserts that every refusal fires before any egress:
//   * tools/list advertises both tools and the full model allowlist
//   * generate_video without confirmed:true is refused
//   * an unknown or non-string model is refused (never a silent fallback)
//   * complexity/quality on a Gemini model are refused, not ignored
//   * bad complexity/quality values and unsupported aspects on OpenAI models are refused
//   * an OpenAI model with no OPENAI_API_KEY is refused (second spawn, key unset)
// Also unit-tests the OpenAI cost estimator by importing the module.
// Run: node smoke.mjs   (dummy keys so the gates — not the key checks — are what fire)
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const serverPath = join(here, "server.mjs");

function runServer(env, reqs) {
  return new Promise((done) => {
    const child = spawn("node", [serverPath], { env, stdio: ["pipe", "pipe", "inherit"] });
    let out = "";
    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (c) => (out += c));
    child.stdout.on("end", () => {
      const msgs = out.trim().split("\n").filter(Boolean).map((l) => JSON.parse(l));
      done((id) => msgs.find((m) => m.id === id));
    });
    for (const r of reqs) child.stdin.write(JSON.stringify(r) + "\n");
    child.stdin.end();
  });
}

const imageCall = (id, extra) => ({
  jsonrpc: "2.0",
  id,
  method: "tools/call",
  params: { name: "generate_image", arguments: { prompt: "a cat", agent_name: "smoke-test", ...extra } },
});
const refusedWith = (r, re) => {
  const text = r?.result?.content?.[0]?.text || r?.error?.message || "";
  return (r?.result?.isError === true || r?.error !== undefined) && re.test(text);
};

const checks = [];

// ---- spawn 1: both keys set to dummies ----
const byId = await runServer(
  { ...process.env, GEMINI_API_KEY: "dummy", OPENAI_API_KEY: "dummy" },
  [
    { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
    { jsonrpc: "2.0", id: 2, method: "tools/list" },
    { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "generate_video", arguments: { prompt: "a cat" } } },
    imageCall(4, { model: "ultra" }),
    imageCall(5, { model: 42 }),
    imageCall(6, { model: "gpt-image-2" }), // skipped generations are not allowlisted
    imageCall(7, { model: "nbpro", complexity: "low" }),
    imageCall(8, { complexity: "low" }), // default model is Gemini
    imageCall(9, { model: "nb2.1", quality: "low" }),
    imageCall(10, { model: "sunburst", complexity: "extreme" }),
    imageCall(11, { model: "flare", quality: "max" }),
    imageCall(12, { model: "flare", aspect_ratio: "16:9" }),
    imageCall(13, { model: "gpt-image-2.6-sunburst", aspect_ratio: "4:5" }),
  ]
);
const tools = byId(2)?.result?.tools || [];
const names = tools.map((t) => t.name).sort();
checks.push(["tools/list has both tools", JSON.stringify(names) === JSON.stringify(["generate_image", "generate_video"])]);
const videoTool = tools.find((t) => t.name === "generate_video");
checks.push(["generate_video requires prompt+confirmed", JSON.stringify(videoTool?.inputSchema?.required?.slice().sort()) === JSON.stringify(["confirmed", "prompt"])]);
checks.push(["confirm-gate refuses w/o confirmed", refusedWith(byId(3), /confirmed:true/)]);

const props = tools.find((t) => t.name === "generate_image")?.inputSchema?.properties || {};
checks.push([
  "generate_image advertises model allowlist",
  JSON.stringify((props.model?.enum || []).slice().sort()) ===
    JSON.stringify(["flare", "flash-lite", "nb2.1", "nb3", "nbpro", "sunburst"]),
]);
checks.push(["complexity enum is low|medium|high", JSON.stringify(props.complexity?.enum) === JSON.stringify(["low", "medium", "high"])]);
checks.push(["quality enum is low|medium|high|auto", JSON.stringify(props.quality?.enum) === JSON.stringify(["low", "medium", "high", "auto"])]);

checks.push(['model "ultra" refused', refusedWith(byId(4), /invalid model/)]);
checks.push(["model 42 refused", refusedWith(byId(5), /invalid model/)]);
checks.push(['model "gpt-image-2" refused', refusedWith(byId(6), /invalid model/)]);
checks.push(["complexity on nbpro refused", refusedWith(byId(7), /only to OpenAI models/)]);
checks.push(["complexity on default model refused", refusedWith(byId(8), /only to OpenAI models/)]);
checks.push(["quality on nb2.1 refused", refusedWith(byId(9), /only to OpenAI models/)]);
checks.push(['complexity "extreme" refused', refusedWith(byId(10), /invalid complexity/)]);
checks.push(['quality "max" refused', refusedWith(byId(11), /invalid quality/)]);
checks.push(["flare 16:9 refused", refusedWith(byId(12), /not supported by gpt-image-2\.6-flare/)]);
checks.push(["sunburst by full id 4:5 refused", refusedWith(byId(13), /not supported by gpt-image-2\.6-sunburst/)]);

// ---- spawn 2: OPENAI_API_KEY unset (fail closed before egress) ----
const noKeyEnv = { ...process.env, GEMINI_API_KEY: "dummy" };
delete noKeyEnv.OPENAI_API_KEY;
const byId2 = await runServer(noKeyEnv, [imageCall(1, { model: "flare", quality: "low" })]);
checks.push(["openai model without key refused", refusedWith(byId2(1), /OPENAI_API_KEY not set/)]);

// ---- cost estimator (imported; module stays inert when not main) ----
const { estimateOpenAICostUSD: est } = await import(serverPath);
checks.push(["no usage -> null", est(undefined) === null && est(null) === null]);
checks.push([
  "full breakdown priced per modality",
  // 100 text in @5 + 1000 image in @8 + 4000 image out @30 = 0.0005+0.008+0.12
  est({
    input_tokens: 1100,
    output_tokens: 4000,
    input_tokens_details: { text_tokens: 100, image_tokens: 1000 },
    output_tokens_details: { image_tokens: 4000, text_tokens: 0 },
  }) === 0.1285,
]);
checks.push([
  "missing breakdown priced as image tokens (upper bound)",
  // 50 in @8 + 50 out @30 = 0.0004 + 0.0015
  est({ input_tokens: 50, output_tokens: 50, total_tokens: 100 }) === 0.0019,
]);
checks.push(["garbage counts price as zero", est({ input_tokens: -5, output_tokens: "x" }) === 0]);

let ok = true;
for (const [label, pass] of checks) {
  console.log(`${pass ? "PASS" : "FAIL"}  ${label}`);
  if (!pass) ok = false;
}
console.log(ok ? "\nALL PASS" : "\nFAILURES PRESENT");
process.exit(ok ? 0 : 1);
