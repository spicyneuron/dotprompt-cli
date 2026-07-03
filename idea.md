# dotprompt-cli idea

## References

- Dotprompt: <https://github.com/google/dotprompt>
- Dotprompt frontmatter: <https://google.github.io/dotprompt/reference/frontmatter/>
- Dotprompt templates: <https://google.github.io/dotprompt/reference/template/>
- Dotprompt model reference: <https://google.github.io/dotprompt/reference/model/>
- Genkit Go package: <https://pkg.go.dev/github.com/firebase/genkit/go/genkit>
- Related CLI inspiration: <https://github.com/chr15m/runprompt>

## Goal

`dotprompt-cli` is a small Go command-line runner for local Dotprompt files. It should make `.prompt` files executable from the shell while preserving the useful parts of Dotprompt's authoring model: YAML frontmatter, template variables, message roles, model request configuration, and optional output shaping.

The project should not be coupled to Google's hosted infrastructure. Dotprompt is the prompt format; model execution should be generic enough to target different providers, including OpenAI-compatible endpoints and local/self-hosted systems where practical.

This document describes a general v1 product/spec direction, not a detailed implementation plan.

## Basic UX

The default behavior should be to run a prompt file:

```sh
dotprompt-cli path/to/prompt.prompt
```

A single non-executing mode should show the resolved model request without calling a model:

```sh
dotprompt-cli path/to/prompt.prompt --dry-run
```

`--dry-run` should cover the use cases sometimes called preview, render, or inspect: parse the prompt, resolve frontmatter and input data, render the template, and print the request that would be sent to the model.

Avoid introducing multiple subcommands unless implementation experience shows that they materially improve the developer experience.

## V1 scope

V1 should support a practical subset of Dotprompt:

- YAML frontmatter for request configuration and template data.
- Template variables and common Handlebars-style control flow.
- Message roles in templates, especially `system`, `user`, and `model`.
- Basic model request settings such as temperature, max tokens, top-p, stop sequences, or similar provider-supported fields.
- Optional output intent, especially text vs. JSON and schema hints where straightforward.
- A dry-run mode that displays the rendered messages and resolved request.

Tool definitions may be parsed and preserved in the request shape, but automatic tool-calling loops can be deferred.

Multimodal support may be included in v1 if it is natural with the selected Dotprompt parser and provider SDKs. It should not drive the initial design unless it remains simple.

## Frontmatter priorities

The most important frontmatter categories are:

1. **Model request configuration**
   - `model`
   - `config`
   - provider-relevant generation options

2. **Template data**
   - defaults or static values available to the template
   - optional schema hints

3. **Output intent**
   - text or JSON output
   - optional output schema or format hints

Strict schema validation, prompt registries, variant management, and full Dotprompt feature parity are not required for v1.

## Input ergonomics

The CLI should keep input paths obvious and shell-friendly. Reasonable v1 mechanisms include:

```sh
dotprompt-cli prompt.prompt < input.json
```

```sh
dotprompt-cli prompt.prompt --data input.json
```

```sh
echo "raw text" | dotprompt-cli summarize.prompt
```

The design should avoid ambiguous flags such as a generic `--json` if stdin and files can already carry JSON. If both frontmatter defaults and external input are provided, precedence should be simple, documented, and unsurprising.

One possible precedence order, from lowest to highest:

1. defaults in the prompt file
2. configuration files
3. stdin or `--data`
4. explicit CLI overrides, if supported

## Provider and configuration model

The `model` frontmatter field should be treated as a routing hint rather than a hardcoded vendor identifier. Example forms might include:

```yaml
model: openai/gpt-4.1
```

```yaml
model: anthropic/claude-sonnet
```

```yaml
model: openai-compatible/local-model
```

Provider configuration likely belongs in a user-level config directory such as:

```txt
~/.config/dotprompt-cli/
```

That configuration layer may define provider aliases, API keys, base URLs, default models, headers, TLS behavior, and other transport options. The exact file format is open, but it should be easy to inspect, easy to edit, and suitable for local development workflows.

Where practical, `dotprompt-cli` should reuse existing provider SDKs or stable OpenAI-compatible clients instead of inventing and maintaining custom model request implementations. The internal design should still leave room for provider-specific differences in request fields, streaming, output formats, multimodal content, and authentication.

Custom OpenAI-compatible endpoints should be a first-class design consideration. Support for self-signed certificates or disabled TLS verification, if included, should be explicit and visibly unsafe rather than accidental or default behavior.

## Non-goals for v1

- Full Dotprompt feature parity.
- Automatic tool-calling loops.
- Hosted prompt registry support.
- Tight coupling to Genkit or Google services.
- A large validation framework.
- A bespoke universal model API if existing SDKs can be reused.

## Design principle

`dotprompt-cli` should feel like:

> Run this local Dotprompt file against the model backend configured on this machine.

The implementation should optimize for a small, reviewable v1 that establishes the file format, CLI ergonomics, and provider configuration shape without overcommitting to advanced runtime behavior.
