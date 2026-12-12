# dotprompt-cli

A small Go CLI that renders a [Dotprompt](https://github.com/google/dotprompt) `.prompt` file and sends it to an OpenAI-compatible model API. It implements a practical subset of the spec. `README.md` is the user-facing reference for supported features, deviations, flags, and config.

## Code layout

One flat `main` package, with a test file beside each source file.

- `main.go`: flag parsing, input merging (`input.default`, `--data`, stdin), dry run, and output.
- `prompt.go`: frontmatter parsing and Handlebars rendering into messages, including the `role`, `json`, and `media` helpers.
- `picoschema.go`: Picoschema to JSON Schema conversion.
- `config.go`: `config.yaml` loading and `provider/model` resolution. `openai` and `anthropic` are built in.
- `client.go`: Chat Completions, Responses, and Anthropic Messages requests, streaming, media parts, and metrics.

## Working here

- Run `go vet ./...` and `go test ./...`. Tests are offline and need no credentials: provider calls go to `httptest` servers, the CLI test uses `--dry-run` with a temporary config, and API keys are fake values set with `t.Setenv`.
- To check a prompt by hand without calling a model, use `--dry-run` with `--config` pointing at a temporary file.
- Never call real providers or use real API keys. Don't read or change the user's `~/.config/dotprompt-cli/config.yaml`.
- When a change adds, removes, or changes supported spec features, flags, or config, update `README.md` to match, including its list of deviations from the spec.
