package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"runtime/debug"
	"strconv"
	"strings"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

const usage = `Usage: dotprompt-cli [flags] <file.prompt> [follow-up.prompt ...]

Run local Dotprompt files as successive turns of one conversation.
Each follow-up must place prior messages with {{history}}.

Flags:
  --dry-run        Print the resolved model request without calling a model
  --stream         Stream response text as it is generated
  --json           Emit JSONL conversations with metrics, and deltas with --stream
  --data <file>    JSON file with template input variables
  --model <ref>    Override the model, as provider/model
  --frontmatter <value>  Merge inline YAML or a YAML file over every prompt
  --config <file>  Config file (default ~/.config/dotprompt-cli/config.yaml)
  --version        Print version
  -h, --help       Show this help

Input variables are merged in precedence order (lowest to highest):
frontmatter input.default, --data file, stdin. Piped stdin that is a JSON
object is merged as variables; any other piped text is available to the
template as {{stdin}}.

Examples:
  echo '{"name":"Ada"}' | dotprompt-cli greet.prompt
  echo '{"image":"photo.jpg"}' | dotprompt-cli vision.prompt
  cat notes.txt | dotprompt-cli summarize.prompt
  dotprompt-cli --json --stream greet.prompt
  dotprompt-cli --dry-run --model provider/model greet.prompt

Simple prompt:
  ---
  model: provider/model
  ---
  Say hello to {{name}}.

Full prompt:
  ---
  model: provider/model
  config:
    temperature: 0.2
    top_p: 0.9
  input:
    default:
      question: Describe this image.
    schema:
      image: string, local path or URL
      question?: string, question about the image
  output:
    schema:
      description: string, concise description of the image
      objects(array, visible objects):
        label: string, object name
        location: string, position in the image
      visible_text?(array, text found in the image): string
  ---
  {{role "system"}}
  Analyze the image and return structured JSON.
  {{role "user"}}
  {{question}} {{media url=image}}`

type options struct {
	promptPaths []string
	dataPath    string
	configPath  string
	frontmatter string
	model       string
	dryRun      bool
	stream      bool
	jsonOutput  bool
}

func parseArgs(args []string) (*options, error) {
	opts := &options{}
	needValue := func(i int, name string) (string, error) {
		if i+1 >= len(args) {
			return "", fmt.Errorf("%s requires a value", name)
		}
		return args[i+1], nil
	}
	for i := 0; i < len(args); i++ {
		arg := args[i]
		var err error
		switch arg {
		case "--dry-run":
			opts.dryRun = true
		case "--stream":
			opts.stream = true
		case "--json":
			opts.jsonOutput = true
		case "--data":
			opts.dataPath, err = needValue(i, arg)
			i++
		case "--model":
			opts.model, err = needValue(i, arg)
			i++
		case "--frontmatter":
			if opts.frontmatter != "" {
				return nil, fmt.Errorf("--frontmatter may only be specified once")
			}
			opts.frontmatter, err = needValue(i, arg)
			if err == nil && opts.frontmatter == "" {
				err = fmt.Errorf("--frontmatter requires a value")
			}
			i++
		case "--config":
			opts.configPath, err = needValue(i, arg)
			i++
		case "--version":
			version := "unknown"
			if bi, ok := debug.ReadBuildInfo(); ok {
				version = bi.Main.Version
			}
			fmt.Println(version)
			os.Exit(0)
		case "-h", "--help":
			fmt.Println(usage)
			os.Exit(0)
		default:
			if strings.HasPrefix(arg, "-") {
				return nil, fmt.Errorf("unknown flag %s", arg)
			}
			opts.promptPaths = append(opts.promptPaths, arg)
		}
		if err != nil {
			return nil, err
		}
	}
	if len(opts.promptPaths) == 0 {
		return nil, fmt.Errorf("missing prompt file argument")
	}
	if opts.dryRun && len(opts.promptPaths) > 1 {
		return nil, fmt.Errorf("--dry-run requires a single prompt file; follow-ups depend on live replies")
	}
	return opts, nil
}

func mergeInputObject(data map[string]any, r io.Reader) error {
	value, err := jsonschema.UnmarshalJSON(r)
	if err != nil {
		return fmt.Errorf("expected a JSON object: %w", err)
	}
	obj, ok := value.(map[string]any)
	if !ok {
		return fmt.Errorf("expected a JSON object")
	}
	for key, item := range obj {
		data[key] = preserveZero(item)
	}
	return nil
}

// Raymond treats json.Number as a string, so keep exact zeros numeric for truth tests.
func preserveZero(value any) any {
	switch v := value.(type) {
	case map[string]any:
		for key, item := range v {
			v[key] = preserveZero(item)
		}
	case []any:
		for i, item := range v {
			v[i] = preserveZero(item)
		}
	case json.Number:
		mantissa := string(v)
		if i := strings.IndexAny(mantissa, "eE"); i >= 0 {
			mantissa = mantissa[:i]
		}
		if !strings.ContainsAny(mantissa, "123456789") {
			zero, _ := strconv.ParseFloat(mantissa, 64)
			return zero
		}
	}
	return value
}

// collectInput merges template variables from frontmatter defaults, the
// --data file, and stdin (nil when not piped), in that precedence order.
func collectInput(p *Prompt, dataPath string, stdin io.Reader) (map[string]any, error) {
	data := map[string]any{}
	for k, v := range p.Frontmatter.Input.Default {
		data[k] = v
	}
	if dataPath != "" {
		raw, err := os.ReadFile(dataPath)
		if err != nil {
			return nil, err
		}
		if err := mergeInputObject(data, bytes.NewReader(raw)); err != nil {
			return nil, fmt.Errorf("%s: %w", dataPath, err)
		}
	}
	if stdin != nil {
		raw, err := io.ReadAll(stdin)
		if err != nil {
			return nil, fmt.Errorf("reading stdin: %w", err)
		}
		if text := strings.TrimSpace(string(raw)); text != "" {
			if err := mergeInputObject(data, strings.NewReader(text)); err != nil {
				data["stdin"] = text
			}
		}
	}
	return data, nil
}

func run() error {
	opts, err := parseArgs(os.Args[1:])
	if err != nil {
		return fmt.Errorf("%w\n\n%s", err, usage)
	}

	configPath := opts.configPath
	if configPath == "" {
		configPath = DefaultConfigPath()
	}
	cfg, err := LoadConfig(configPath, opts.configPath != "")
	if err != nil {
		return err
	}

	var stdin io.Reader
	if stat, err := os.Stdin.Stat(); err == nil && stat.Mode()&os.ModeCharDevice == 0 {
		stdin = os.Stdin
	}
	return runChat(opts, cfg, configPath, stdin, os.Stdout)
}

type turnEvent struct {
	Type string `json:"type"`
	Turn int    `json:"turn"`
	Text string `json:"text"`
}

type completedTurn struct {
	turnEvent
	Prompt   string  `json:"prompt"`
	Metrics  Metrics `json:"metrics"`
	Messages []any   `json:"messages"`
	System   any     `json:"system,omitempty"`
}

type deltaWriter struct {
	encoder *json.Encoder
	turn    int
}

func (w deltaWriter) Write(p []byte) (int, error) {
	if err := w.encoder.Encode(turnEvent{Type: "delta", Turn: w.turn, Text: string(p)}); err != nil {
		return 0, err
	}
	return len(p), nil
}

func runChat(opts *options, cfg *Config, configPath string, stdin io.Reader, out io.Writer) error {
	overlay, err := loadFrontmatterOverlay(opts.frontmatter)
	if err != nil {
		return fmt.Errorf("--frontmatter: %w", err)
	}
	var history []Message
	for i, path := range opts.promptPaths {
		if err := runTurn(opts, cfg, configPath, i, overlay, stdin, &history, out); err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		stdin = nil
	}
	return nil
}

func runTurn(opts *options, cfg *Config, configPath string, index int, overlay map[any]any, stdin io.Reader, history *[]Message, out io.Writer) error {
	path := opts.promptPaths[index]
	final := index == len(opts.promptPaths)-1
	prompt, err := parsePromptFile(path, overlay)
	if err != nil {
		return err
	}
	var outputSchema *jsonschema.Schema
	if schema := prompt.Frontmatter.Output.Schema; schema != nil {
		outputSchema, err = compileSchema(schema, "output")
		if err != nil {
			return err
		}
	}
	modelRef := opts.model
	if modelRef == "" {
		modelRef = prompt.Frontmatter.Model
	}
	if modelRef == "" {
		modelRef = cfg.DefaultModel
	}
	if modelRef == "" {
		return fmt.Errorf("no model specified: set model in frontmatter, pass --model, or set default_model in %s", configPath)
	}
	endpoint, err := cfg.ResolveEndpoint(modelRef, configPath)
	if err != nil {
		return err
	}

	input, err := collectInput(prompt, opts.dataPath, stdin)
	if err != nil {
		return err
	}
	if schema := prompt.Frontmatter.Input.Schema; schema != nil {
		if err := ValidateSchema(schema, input, "input"); err != nil {
			return err
		}
	}
	messages, err := prompt.render(input, *history)
	if err != nil {
		return err
	}
	req, err := BuildRequest(prompt, endpoint, messages)
	if err != nil {
		return err
	}

	if opts.dryRun {
		if opts.stream {
			req = enableStreaming(endpoint, req, opts.jsonOutput)
		}
		truncate := func(payload map[string]any) {
			for key, raw := range payload {
				value, ok := raw.(string)
				if !ok || len(value) <= 120 {
					continue
				}
				encoded := key == "data" || key == "file_data"
				dataURL := (key == "url" || key == "image_url" || key == "audio_url") && strings.HasPrefix(value, "data:")
				if encoded || dataURL {
					payload[key] = fmt.Sprintf("%s... (%d bytes)", value[:80], len(value))
				}
			}
		}
		for _, field := range []string{"messages", "input"} {
			msgs, _ := req[field].([]any)
			for _, messageValue := range msgs {
				message, ok := messageValue.(map[string]any)
				if !ok {
					continue
				}
				parts, _ := message["content"].([]any)
				for _, partValue := range parts {
					part, ok := partValue.(map[string]any)
					if !ok {
						continue
					}
					truncate(part)
					for _, value := range part {
						payload, ok := value.(map[string]any)
						if ok {
							truncate(payload)
						}
					}
				}
			}
		}
		preview := map[string]any{
			"provider": endpoint.Provider,
			"base_url": endpoint.BaseURL,
			"request":  req,
		}
		body, err := json.MarshalIndent(preview, "", "  ")
		if err != nil {
			return err
		}
		_, err = fmt.Fprintln(out, string(body))
		return err
	}

	var encoder *json.Encoder
	if opts.jsonOutput {
		encoder = json.NewEncoder(out)
	}
	var result ExecutionResult
	if opts.stream && final {
		streamOut := out
		if encoder != nil {
			streamOut = deltaWriter{encoder: encoder, turn: index + 1}
		}
		result, err = ExecuteStream(context.Background(), endpoint, req, streamOut, opts.jsonOutput)
		if err == nil && encoder == nil {
			_, err = fmt.Fprintln(out)
		}
	} else {
		result, err = Execute(context.Background(), endpoint, req)
	}
	if err != nil {
		return err
	}
	if outputSchema != nil || prompt.Frontmatter.Output.Format == "json" {
		parsed, err := jsonschema.UnmarshalJSON(strings.NewReader(result.Text))
		if err != nil {
			return fmt.Errorf("output is not valid JSON: %w", err)
		}
		if outputSchema != nil {
			if err := validateInstance(outputSchema, parsed, "output"); err != nil {
				return err
			}
		} else if _, ok := parsed.(map[string]any); !ok {
			return fmt.Errorf("output must be a JSON object")
		}
	}
	if !final {
		*history = append(messages, result.historyMessage())
	}
	if encoder != nil {
		reply := result.replyItems()
		if len(reply) == 0 {
			return fmt.Errorf("%s: response did not provide a complete provider-native reply for --json", endpoint.Provider)
		}
		api := endpoint.api()
		sent := req[requestMessagesField(api)].([]any)
		event := completedTurn{
			turnEvent: turnEvent{Type: "completed", Turn: index + 1, Text: result.Text},
			Prompt:    path,
			Metrics:   result.Metrics,
			Messages:  make([]any, 0, len(sent)+len(reply)),
		}
		event.Messages = append(event.Messages, sent...)
		for _, item := range reply {
			event.Messages = append(event.Messages, item)
		}
		if api == apiMessages {
			event.System = req["system"]
		}
		return encoder.Encode(event)
	}
	if final && !opts.stream {
		_, err = fmt.Fprintln(out, result.Text)
		return err
	}
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "dotprompt-cli:", err)
		os.Exit(1)
	}
}
