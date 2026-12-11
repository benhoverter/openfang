# genai-image-mcp

Zero-dependency Node (>=18) MCP stdio server exposing `generate_image` and
`generate_video` against the Gemini API, plus OpenAI's Images API for
`generate_image`. Agents see it as
`mcp_genai_image_generate_image` / `mcp_genai_image_generate_video`.

This directory is the **source of truth**. The daemon runs a deployed copy at
`~/.openfang/mcp/genai-image/server.mjs`, registered in `config.toml`.

## Deploy

1. Edit here, run `node smoke.mjs` (offline, no API calls) — must print `ALL PASS`.
2. Copy `server.mjs` over `~/.openfang/mcp/genai-image/server.mjs`
   (keep a `server.mjs.bak.pre-<change>-<date>` backup).
3. Bounce the daemon — MCP servers are spawned once at startup. No rebuild needed.

Never edit the deployed copy directly; it drifts from this one silently.

## Environment

- `GEMINI_API_KEY` — required; read from env only, never a parameter, never logged.
- `OPENAI_API_KEY` — required for the `sunburst` and `flare` models; same rules.
  The daemon clears the MCP child's env, so the var must be in this server's
  `env` list in `config.toml`.
- `HOME` (or `OPENFANG_OUTPUT_ROOT`) — output lands under
  `~/.openfang/workspaces/<agent_name>/output/genai-{images,videos}/`.

## Image models

`model` is optional; an unknown value is a hard error, never a fallback.

| `model` | Model ID | ~Price / image |
|---|---|---|
| `nb3` (default) | `gemini-nano-banana-3` | 3.4¢ |
| `nbpro` | `gemini-3-pro-image` | 13¢ |
| `nb2.1` | `gemini-nano-banana-2.1` | 3.4¢ |
| `flash-lite` | `gemini-3.1-flash-lite-image` | 3.4¢ (1K only) |
| `sunburst` | `gpt-image-2.6-sunburst` | token-billed |
| `flare` | `gpt-image-2.6-flare` | token-billed |

For Gemini, `n` (1–4) makes one API call per image, so it multiplies the price.

OpenAI models use only `/v1/images/generations`, or `/v1/images/edits` when a
`reference_image` is given; neither model works on Responses or Chat
Completions. One call returns all `n` images. They accept only aspects 1:1,
3:2 and 2:3 (the three documented sizes), and two extra fields that Gemini
models refuse:

- `complexity` (`low`/`medium`/`high`) — planning effort. The API default is
  `high`, which is slow and can make unrequested changes; pass `low` for edits.
- `quality` (`low`/`medium`/`high`/`auto`) — `low` with `flare` is the fast draft path.

Pricing is per token, the same for both: $8/M image input, $30/M image output,
$5/M text input. Each call logs one stderr line starting `openai-usage` with
the response's `usage` block and an estimated cost (`est_usd`); the tool result
carries the same fields.
