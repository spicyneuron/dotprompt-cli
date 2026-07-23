# dotprompt-cli

A lightweight [dotprompt](https://github.com/google/dotprompt) runner.

```sh
dotprompt-cli path/to/file.prompt
```

This implements a practical subset of the Dotprompt spec ([frontmatter](https://google.github.io/dotprompt/reference/frontmatter/), [templates](https://google.github.io/dotprompt/reference/template/)):

- YAML frontmatter: `model`, `config`, `input.default`, `input.schema`, `output.format` (`text` or `json`), `output.schema`
- Handlebars templates with common control flow (`#if`, `#each`, ...)
- `{{role "system"}}` / `{{role "user"}}` / `{{role "model"}}` message markers
- `{{json value}}` helper
- `{{media url=...}}` media parts

Not supported: tool calling, prompt variants, partials, named schema references, and prompt registries.

Deviations from the spec:

- `model` must be `provider/model` and routes via the config file rather than a Genkit plugin registry.
- Raw (non-JSON) stdin is exposed as `{{stdin}}` — a CLI convenience, not part of Dotprompt.

## Install

```sh
go install github.com/spicyneuron/dotprompt-cli@latest
```

## Quickstart

**1. Configure a provider**

Set an API key for OpenAI or Anthropic, or [configure another provider](#providers):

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

**3. Run the prompt**

```sh
echo '{"name": "Ada", "language": "French"}' | dotprompt-cli greet.prompt
# Bonjour Ada.
```

## Flags

```txt
--dry-run        Print the resolved model request without calling a model
--stream         Stream response text as it is generated
--metrics        Print request metrics as JSON to stderr
--data <file>    JSON file with template input variables
--model <ref>    Override the model, as provider/model
--config <file>  Config file (default ~/.config/dotprompt-cli/config.yaml)
--version        Print version
```

## Input

Template variables are merged in precedence order (lowest to highest):

1. `input.default` in the prompt frontmatter
2. `--data file.json`
3. stdin

Piped stdin that is a JSON object is merged as variables. Any other piped text is available to the template as `{{stdin}}`:

```sh
cat notes.txt | dotprompt-cli summarize.prompt
```

## Providers

The `model` field is `provider/model`. `openai` and `anthropic` are built in and need only `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`. Other providers are defined in `~/.config/dotprompt-cli/config.yaml`:

```yaml
default_model: local/<model>
providers:
  local:
    api: chat_completions       # default; or responses
    base_url: http://localhost:8080/v1
    api_key: unused             # or api_key_env: MY_KEY_VAR
    headers:                    # optional extra request headers
      X-Custom: value
    insecure_skip_verify: true  # optional; allow self-signed certs (TLS otherwise verified)
```

The built-in `openai` provider uses `POST /v1/responses`. The built-in `anthropic` provider and custom providers default to `POST /v1/chat/completions`; Anthropic is reached through its [OpenAI-compatible endpoint](https://docs.anthropic.com/en/api/openai-sdk). Set `api: responses` on a custom provider to use a Responses-compatible proxy. An `openai` provider override keeps the Responses default unless `api` is set explicitly.

## Config passthrough

The Dotprompt names `topP`, `topK`, `maxOutputTokens`, and `stopSequences` are translated to protocol-specific wire names. In particular, `maxOutputTokens` becomes `max_output_tokens` for the Responses API and `max_tokens` for Chat Completions. Every other `config` field is sent to the provider verbatim, so provider-specific samplers just work:

```yaml
config:
  temperature: 0.7
  min_p: 0.05      # sent as-is
  seed: 42         # sent as-is
```

Use `--dry-run` to see the exact request body.

## Schemas

`input.schema` validates merged input variables before rendering; a mismatch fails with a non-zero exit. `output.schema` implies JSON output and is sent as the protocol's JSON Schema response format so capable servers enforce it during generation. The response is validated locally after the fact (printed either way; validation failure sets a non-zero exit).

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

## Images and attachments

`{{media url=...}}` inserts a file into the surrounding message:

```handlebars
{{role "user"}}
What is in this image? {{media url=photo}}
```

```sh
echo '{"photo": "vacation.jpg"}' | dotprompt-cli describe.prompt
```

Local file paths (relative to the working directory, `~/` expands to your home directory) are embedded as base64 and shaped by MIME type: images as `image_url` parts, audio as `input_audio`, and everything else (e.g. PDFs) as `file` attachments. `http(s)://` URLs are passed through as `image_url` for the server to fetch. Whether a given type actually works depends on the server and model — vision-only backends will reject audio and file parts. `--dry-run` truncates embedded data for readability.

## Metrics

Add `--metrics` to write request metadata as one JSON object to stderr while keeping stdout clean. Combine it with `--stream` to print response text as it is generated and report `ttft_ms`:

```sh
dotprompt-cli --stream --metrics greet.prompt >answer.txt 2>metrics.json
```

For example:

```json
{
  "request_id": "request-abc123",
  "model": "model-name",
  "prompt_tokens": 124,
  "cached_prompt_tokens": 20,
  "completion_tokens": 86,
  "reasoning_tokens": 32,
  "total_tokens": 210,
  "ttft_ms": 241.397,
  "total_time_ms": 1842.125,
  "tokens_per_second": 46.685,
  "cost_usd": 0.00123
}
```

- `total_time_ms` measures the complete HTTP request locally and is always present. `tokens_per_second` is completion tokens divided by that end-to-end time.
- `ttft_ms` measures the first non-empty content delta and is therefore available only with `--stream`.
- `prompt_tokens` is the full logical prompt; `cached_prompt_tokens` is a subset and is not added again. Likewise, `reasoning_tokens` is a subset of `completion_tokens`, so `total_tokens` is always `prompt_tokens + completion_tokens`.
- `cost_usd` is reported by the provider rather than estimated locally. Unavailable numeric metrics are `null`; request IDs and model names are omitted when absent.
- With both flags set, Chat Completions requests ask compatible servers to include final usage; Responses streams read usage from the terminal response event.
