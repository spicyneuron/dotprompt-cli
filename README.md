# dotprompt-cli

A lightweight [dotprompt](https://github.com/google/dotprompt) runner.

```sh
dotprompt-cli path/to/file.prompt
```

This implements a practical subset of the Dotprompt spec ([frontmatter](https://google.github.io/dotprompt/reference/frontmatter/), [templates](https://google.github.io/dotprompt/reference/template/)):

- YAML frontmatter: `model`, `config`, `input.default`, `input.schema`, `output.format` (`text` or `json`), `output.schema`
- Handlebars templates with common control flow (`#if`, `#each`, ...) and no HTML escaping of substituted text
- `{{role "system"}}` / `{{role "user"}}` / `{{role "model"}}` message markers
- `{{history}}` to insert prior messages in a multi-file chat
- `{{json value}}` helper
- `{{media url=...}}` media parts

Deviations from the spec:

- Not supported: tool calling, prompt variants, partials, named schema references, and prompt registries.
- `model` must be `provider/model` and routes via the config file rather than a Genkit plugin registry.
- Raw (non-JSON) stdin is exposed as `{{stdin}}` — a CLI convenience, not part of Dotprompt.
- `--frontmatter` is a CLI option that overlays frontmatter without editing prompt files.
- The CLI requires an explicit `{{history}}` in each follow-up prompt instead of automatically placing history.
- The Anthropic Messages API requires `config.max_tokens` and does not support schema-free JSON output.

## Install

```sh
go install github.com/spicyneuron/dotprompt-cli@latest
```

## Quickstart

**1. Configure a provider**

Set an API key for OpenAI or Anthropic, or [configure another provider](#global-config):

```sh
export OPENAI_API_KEY=your-api-key
# or
export ANTHROPIC_API_KEY=your-api-key
```

**2. Create a prompt**

`greet.prompt`:

```handlebars
---
model: provider/model
config:
  temperature: 0.3
input:
  default:
    language: English
---
{{role "system"}}
You are a terse assistant. Reply in {{language}}.
{{role "user"}}
Say hello to {{name}}.
```

Replace `provider/model` with the provider and model you configured, such as `openai/<model>` or `anthropic/<model>`.
If you choose `anthropic/<model>`, add `max_tokens: 256` under `config:` alongside `temperature`.

**3. Run the prompt**

```sh
echo '{"name": "Ada", "language": "French"}' | dotprompt-cli greet.prompt
# Bonjour Ada.
```

## Multi-turn chat

```sh
dotprompt-cli first.prompt follow-up.prompt < input.txt
```

The first file can set the system instruction and use piped input. Each subsequent
file places the conversation so far with `{{history}}` and adds the next message:

```handlebars
{{history}}
{{role "user"}}
Make Sunday cheaper.
```

Each file produces one model request. The transcript stays in memory for the run
and includes visible assistant replies. The CLI automatically replays Chat
Completions assistant messages, Anthropic Messages content blocks, and Responses
output items, including any reasoning, to the same provider, API, base URL, and
model. If any of those differ or reusable output is unavailable, it sends only
the visible text. Replay needs no setting and does not add reasoning to CLI
output. The CLI still shows backend error details. Responses options such as
`store`, `include`, and `reasoning.context` come from each prompt's effective `config` block, after any `--frontmatter` overlay.

For [stateless OpenAI Responses replay](https://developers.openai.com/api/docs/guides/reasoning#preserve-reasoning-without-stored-responses)
with `store: false`, the backend must return `encrypted_content` on reasoning
items. OpenAI documents this for stateless requests. A compatible backend may
require `config.include: [reasoning.encrypted_content]` on the prompt that
produces those items. Without encrypted content, a backend may reject replay of
an unstored reasoning item. The CLI does not add `include` or drop those items.

Stdin is only read for the first file, while `--data` applies to every file. Only the
final reply goes to stdout by default. `--stream` streams the final reply.
Use `--json` to see every completed turn and its metrics. A failed turn stops the run.
`--dry-run` is limited to one file because follow-ups depend on live replies.

## Configuration

Settings come from three places:

| Location | Scope | What it controls |
| --- | --- | --- |
| `config.yaml` and environment | User or machine | Provider connections, credentials, and the default model |
| `.prompt` file | Reusable prompt | Model, provider request settings, input defaults and schemas, and the rendered messages |
| Command line | One run | Frontmatter overlay, model override, template input, response output, streaming, and the dry-run preview |

`--config` selects `config.yaml`, which configures how the CLI reaches providers. The `config:` block in a prompt sets options for the provider request instead.

Use `--frontmatter` once to merge a YAML mapping over every prompt's frontmatter, including follow-ups. A value starting with `{` is inline YAML. Any other value is a path to a YAML file. Mappings merge recursively by key. Other values, including lists and `null`, replace the prompt value.

```sh
dotprompt-cli --frontmatter '{model: local/qwen3, config: {temperature: 0.6}}' 01.prompt 02.prompt
```

Model selection uses `--model`, then `model` from the merged frontmatter, then `default_model` from `config.yaml`. Template input uses stdin, then `--data`, then `input.default` from the merged frontmatter, from highest to lowest precedence.

## Global config

The default path is `~/.config/dotprompt-cli/config.yaml`; select another file with `--config`.

Models use `provider/model` references. `openai` and `anthropic` are built in and need only `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. Other providers are defined in the config file:

```yaml
default_model: local/<model>
providers:
  local:
    api: chat_completions       # default; or responses or messages
    base_url: http://localhost:8080/v1
    api_key: unused             # or api_key_env: MY_KEY_VAR
    headers:                    # optional extra request headers
      X-Custom: value
    insecure_skip_verify: true  # optional; allow self-signed certs (TLS otherwise verified)
```

The built-in `openai` provider uses `POST /v1/responses`, and the built-in `anthropic` provider uses the [Anthropic Messages API](https://platform.claude.com/docs/en/api/messages/create) at `POST /v1/messages`. Custom providers default to `POST /v1/chat/completions`. An `openai` or `anthropic` provider override keeps its built-in API unless `api` is set explicitly.

The CLI does not follow redirects for any provider API. If the error shows a redirect target, check that `base_url` points directly to the API.

### Anthropic Messages API

Messages requests authenticate with `x-api-key` and send `anthropic-version: 2023-06-01`. Each prompt must set a token limit in its frontmatter:

```yaml
config:
  max_tokens: 1024
```

The CLI sends all `system` messages as top-level text blocks in prompt order, and only `user` and `assistant` messages go into the conversation. It supports buffered and streaming text replies with token usage, and reports a refusal, truncated response, or interrupted stream as a failed turn. Tool calling is not supported.

To reach Claude through Anthropic's [OpenAI-compatible endpoint](https://docs.anthropic.com/en/api/openai-sdk) instead, override the provider:

```yaml
providers:
  anthropic:
    api: chat_completions
    base_url: https://api.anthropic.com/v1
    api_key_env: ANTHROPIC_API_KEY
```

## Prompt files

A prompt file combines YAML frontmatter with a Handlebars template. Frontmatter controls the model request and template data contract; the template produces the messages sent to the model.

### Model and provider request config

```yaml
# Pin a model
model: provider/model

# `config` fields are copied directly into the request body, so use the names
# expected by the configured provider. This example uses Responses, Chat
# Completions uses `max_tokens`, and a Google GenAI-compatible proxy may need
# `topP` and `maxOutputTokens`.
config:
  temperature: 0.7
  top_p: 0.9
  max_output_tokens: 500
```

The CLI rejects `config.model`, `config.messages`, `config.input`, and `config.stream` because it manages those fields. For Messages it also manages `config.system`. When `output.format` or `output.schema` is set, it rejects `config.response_format` for Chat Completions, `config.text.format` for Responses, and `config.output_config.format` for Messages because `output` controls structured-output formatting.

### Input and output schemas

`input.schema` validates merged input variables before rendering. A mismatch fails with a non-zero exit.

For JSON output with a schema, set `output.schema` and either omit `output.format` or set it to `json`. The CLI rejects `output.format: text` with a schema and rejects invalid schemas before previewing or sending the request. The schema is sent as the protocol's JSON Schema response format. Whether and how strictly it constrains generation depends on the server. The CLI also validates the reply locally.

For Chat Completions and Responses, `output.format: json` without `output.schema` requests a JSON object. The CLI checks locally that the reply is exactly one JSON object.

In both cases, a reply that fails validation stops the run with a non-zero exit. The CLI does not print a failed buffered reply or emit a `completed` record for a failed turn. Any streamed output already written to stdout stays there.

Messages requires `output.schema` when using `output.format: json`. The CLI sends the schema as `output_config.format` without rewriting it. The selected model must support [Anthropic structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs), and the schema must meet Anthropic's restrictions.

Schemas are written in [Picoschema](https://google.github.io/dotprompt/reference/picoschema/), Dotprompt's compact schema notation:

```yaml
output:
  schema:
    language: string, the detected language
    greeting: string
    formality?(enum): [FORMAL, INFORMAL]   # "?" marks optional fields
    tags?(array): string
```

As in upstream Dotprompt, a schema whose top level contains `type` or `properties` is treated as raw JSON Schema instead — useful for constraints picoschema can't express (`minLength`, `pattern`, numeric ranges, ...).

### Images and attachments

`{{media url=...}}` inserts a file into the surrounding message:

```handlebars
{{role "user"}}
What is in this image? {{media url=photo}}
```

```sh
echo '{"photo": "vacation.jpg"}' | dotprompt-cli describe.prompt
```

Only the template helpers can switch roles or insert media. Marker-like text rendered from input stays text, even in an unescaped substitution.

Local file paths (relative to the working directory, `~/` expands to your home directory) are embedded as base64 and shaped by MIME type. For the OpenAI-compatible APIs, the CLI sends image, audio, and file parts. Responses sends local WAV and MP3 audio as inline data URLs without a separate upload. For Messages, the CLI sends JPEG, PNG, GIF, and WebP as image blocks and PDFs as document blocks. It rejects other MIME types and media in system messages. For all APIs the CLI passes `http(s)://` URLs as images for the server to fetch. Whether a given type works depends on the server and model. `--dry-run` truncates embedded base64 payloads for readability while preserving text and remote URLs.

## Command line

### Flags

```txt
--dry-run        Print the resolved model request without calling a model
--stream         Stream response text as it is generated
--json           Emit JSONL conversations with metrics, and deltas with --stream
--data <file>    JSON file with template input variables
--model <ref>    Override the model, as provider/model
--frontmatter <value>  Merge inline YAML or a YAML file over every prompt
--config <file>  Config file (default ~/.config/dotprompt-cli/config.yaml)
--version        Print version
```

### Runtime input

Template variables are merged in precedence order (lowest to highest):

1. `input.default` in the merged frontmatter
2. `--data file.json`
3. stdin

`--data` requires a JSON object. Piped stdin that is a JSON object is merged as variables. Any other piped text, including `null`, is available to the template as `{{stdin}}`:

```sh
cat notes.txt | dotprompt-cli summarize.prompt
```

### JSON output and streaming

Use `--json` to write one `completed` JSON object per successful turn to stdout,
in order, one object per line. Each object includes the 1-based turn number,
the prompt path as supplied, the full reply as a string in `text`, and normalized
request metrics. This is independent of the model's `output.format`.

`messages` contains the conversation actually sent for that turn, including
replayed history, followed by the provider's reply in its native format:

- Chat Completions: request `messages` followed by the choice `0` reply message.
- Anthropic Messages: request `messages` followed by the assistant message with
  its reply content blocks. The request's top-level `system` is copied separately
  when present.
- Responses: request `input` items followed by the reply's `output` items.

Streamed replies are assembled into the same provider-native format. If the
provider returns no native reply, such as a Responses stream without final
output, `messages` holds only what was sent and `text` still has the reply. Returned
reasoning is included as-is, including encrypted or redacted content. JSONL can
also contain private prompt text and embedded media, so treat it like the full
conversation rather than just the visible reply.

```sh
dotprompt-cli --json --stream first.prompt follow-up.prompt >turns.jsonl
```

With `--stream`, the final turn also emits `delta` objects as text arrives.
Read only `completed` records if you don't need live text. Example record
sequence (metrics abbreviated):

```jsonl
{"type":"completed","turn":1,"prompt":"first.prompt","text":"Try the train.","metrics":{"total_tokens":82},"messages":[{"role":"user","content":"How should I get there?"},{"role":"assistant","content":"Try the train."}]}
{"type":"delta","turn":2,"text":"The off-peak "}
{"type":"delta","turn":2,"text":"fare is cheaper."}
{"type":"completed","turn":2,"prompt":"follow-up.prompt","text":"The off-peak fare is cheaper.","metrics":{"total_tokens":96},"messages":[{"role":"user","content":"How should I get there?"},{"role":"assistant","content":"Try the train."},{"role":"user","content":"How can I save money?"},{"role":"assistant","content":"The off-peak fare is cheaper."}]}
```

`--json` replaces `--metrics`. The `metrics` object contains timing, token usage,
and any available model, request ID, or cost information. `ttft_ms` is only
measured when streaming.
`cached_prompt_tokens` and `reasoning_tokens` are subsets of their parent totals. `tokens_per_second` is completion tokens divided by total request time, and `cost_usd` is provider-reported; provider-dependent values may be `null`.

If a turn fails, any records already emitted stay on stdout. The CLI does not
emit a `completed` record for that turn, reports the error on stderr, and exits
nonzero. `--dry-run` still prints the request preview instead of turn records.

Responses streams use the final response output when supplied. A refusal or
final text that contradicts already emitted text fails the turn. Otherwise,
only text not already streamed is emitted at completion.

Chat Completions uses choice index `0` for both buffered and streamed replies.
If a Chat Completions stream ends without `[DONE]` or a finish reason for that
choice, the turn fails and any deltas already emitted remain on stdout.

For Chat Completions, `--json --stream` defaults `stream_options.include_usage`
to `true`. Set `config.stream_options.include_usage` to `false` in the prompt
for endpoints that do not support streaming usage.
