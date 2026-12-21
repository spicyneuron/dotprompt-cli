package main

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"regexp"
	"strconv"
	"strings"

	"github.com/mbleigh/raymond"
	"github.com/santhosh-tekuri/jsonschema/v6"
	"gopkg.in/yaml.v3"
)

// Frontmatter is the supported subset of Dotprompt frontmatter.
type Frontmatter struct {
	Model  string         `yaml:"model"`
	Config map[string]any `yaml:"config"`
	Input  struct {
		Default map[string]any `yaml:"default"`
		Schema  any            `yaml:"schema"`
	} `yaml:"input"`
	Output struct {
		Format string `yaml:"format"`
		Schema any    `yaml:"schema"`
	} `yaml:"output"`
}

// Prompt is a parsed .prompt file: frontmatter plus template body.
type Prompt struct {
	Frontmatter Frontmatter
	Template    string
}

// Message is a single rendered chat message. BuildRequest converts it to
// the wire shape (content may become a parts array).
type Message struct {
	Role    string
	Content string
	parts   []messagePart // Used instead of Content for messages with media.
	replay  *replyReplay
}

type messagePart struct {
	text  string
	media string
}

type renderControl struct {
	role  string
	media string
}

var (
	frontmatterEnd = regexp.MustCompile(`(?m)^---[ \t]*$`)
)

func init() {
	raymond.RegisterHelper("json", func(value interface{}) raymond.SafeString {
		b, err := json.Marshal(value)
		if err != nil {
			return raymond.SafeString("null")
		}
		return raymond.SafeString(b)
	})
}

// ParsePromptFile reads path and splits YAML frontmatter from the template body.
func ParsePromptFile(path string) (*Prompt, error) {
	return parsePromptFile(path, nil)
}

func parsePromptFile(path string, overlay map[any]any) (*Prompt, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	text := strings.ReplaceAll(string(raw), "\r\n", "\n")
	p := &Prompt{Template: text}
	var frontmatter []byte
	if strings.HasPrefix(text, "---\n") {
		rest := text[len("---\n"):]
		loc := frontmatterEnd.FindStringIndex(rest)
		if loc == nil {
			return nil, fmt.Errorf("%s: unterminated frontmatter (missing closing ---)", path)
		}
		frontmatter = []byte(rest[:loc[0]])
		p.Template = strings.TrimPrefix(rest[loc[1]:], "\n")
	}
	if len(overlay) > 0 {
		base := map[any]any{}
		if err := yaml.Unmarshal(frontmatter, &base); err != nil {
			return nil, fmt.Errorf("%s: invalid frontmatter: %w", path, err)
		}
		frontmatter, err = yaml.Marshal(mergeYAML(base, overlay))
		if err != nil {
			return nil, fmt.Errorf("%s: merging --frontmatter: %w", path, err)
		}
	}
	if err := yaml.Unmarshal(frontmatter, &p.Frontmatter); err != nil {
		return nil, fmt.Errorf("%s: invalid frontmatter: %w", path, err)
	}
	if s := p.Frontmatter.Input.Schema; s != nil {
		if p.Frontmatter.Input.Schema, err = normalizeSchema(s); err != nil {
			return nil, fmt.Errorf("%s: input schema: %w", path, err)
		}
	}
	if s := p.Frontmatter.Output.Schema; s != nil {
		if p.Frontmatter.Output.Schema, err = normalizeSchema(s); err != nil {
			return nil, fmt.Errorf("%s: output schema: %w", path, err)
		}
	}
	return p, nil
}

func loadFrontmatterOverlay(value string) (map[any]any, error) {
	if value == "" {
		return nil, nil
	}
	var source io.Reader = strings.NewReader(value)
	if !strings.HasPrefix(value, "{") {
		file, err := os.Open(value)
		if err != nil {
			return nil, err
		}
		defer file.Close()
		source = file
	}
	decoder := yaml.NewDecoder(source)
	var overlay map[any]any
	if err := decoder.Decode(&overlay); err != nil && err != io.EOF {
		return nil, err
	}
	if overlay == nil {
		return nil, fmt.Errorf("expected a YAML mapping")
	}
	if err := decoder.Decode(new(any)); err != io.EOF {
		return nil, fmt.Errorf("expected a single YAML document")
	}
	return overlay, nil
}

// YAML decodes nested mappings to different Go map types depending on their keys.
func yamlMap(value any) map[any]any {
	switch value := value.(type) {
	case map[string]any:
		result := make(map[any]any, len(value))
		for key, item := range value {
			result[key] = item
		}
		return result
	case map[any]any:
		return value
	default:
		return nil
	}
}

func mergeYAML(base, overlay any) any {
	left, right := yamlMap(base), yamlMap(overlay)
	if left == nil || right == nil {
		return overlay
	}
	for key, value := range right {
		left[key] = mergeYAML(left[key], value)
	}
	return left
}

// Render evaluates the Handlebars template with data and splits the result
// into role-tagged messages. Text before the first {{role ...}} marker is a
// user message; without any markers the whole output is one user message.
func (p *Prompt) Render(data map[string]any) ([]Message, error) {
	return p.render(data, nil)
}

// render requires an explicit history slot when continuing a chat.
func (p *Prompt) render(data map[string]any, history []Message) ([]Message, error) {
	tpl, err := raymond.Parse(p.Template)
	if err != nil {
		return nil, fmt.Errorf("template error: %w", err)
	}
	// Only this render's helpers know the prefix. Their arguments stay out of the tokens.
	prefix := "<<<dotprompt:" + rand.Text() + ":"
	controls := map[string]renderControl{}
	emit := func(control renderControl) raymond.SafeString {
		token := prefix + strconv.Itoa(len(controls)) + ">>>"
		controls[token] = control
		return raymond.SafeString(token)
	}
	tpl.RegisterHelper("role", func(name string) raymond.SafeString {
		if name == "" {
			panic(errors.New("{{role}} requires a name")) // raymond returns it from ExecWith
		}
		return emit(renderControl{role: name})
	})
	tpl.RegisterHelper("media", func(options *raymond.Options) raymond.SafeString {
		ref := options.HashStr("url")
		if ref == "" {
			panic(errors.New("{{media}} requires a url"))
		}
		return emit(renderControl{media: ref})
	})
	marker := prefix + "history>>>"
	tpl.RegisterHelper("history", func() raymond.SafeString {
		return raymond.SafeString(marker)
	})
	rendered, err := tpl.ExecWith(data, nil, &raymond.ExecOptions{NoEscape: true})
	if err != nil {
		return nil, fmt.Errorf("template error: %w", err)
	}

	before, after, found := strings.Cut(rendered, marker)
	if history != nil && !found {
		return nil, fmt.Errorf("follow-up prompt requires {{history}}")
	}
	if found && strings.Contains(after, marker) {
		return nil, fmt.Errorf("prompt may render {{history}} only once")
	}
	tokens := regexp.MustCompile(prefix + `[0-9]+>>>`)
	messages := splitMessages(before, tokens, controls)
	var next []Message
	if found {
		next = splitMessages(after, tokens, controls)
	}
	if len(messages)+len(next) == 0 {
		return nil, fmt.Errorf("prompt rendered to no content")
	}
	messages = append(messages, history...)
	return append(messages, next...), nil
}

func splitMessages(rendered string, tokens *regexp.Regexp, controls map[string]renderControl) []Message {
	var messages []Message
	msg := Message{Role: "user"}
	addText := func(text string) {
		if text = strings.TrimSpace(text); text != "" {
			msg.parts = append(msg.parts, messagePart{text: text})
		}
	}
	finish := func(text string) {
		if len(msg.parts) == 0 {
			msg.Content = strings.TrimSpace(text)
		} else {
			addText(text)
		}
		if msg.Content != "" || len(msg.parts) != 0 {
			if msg.Role == "model" { // Dotprompt's name for the assistant role
				msg.Role = "assistant"
			}
			messages = append(messages, msg)
		}
	}
	pos := 0
	for _, loc := range tokens.FindAllStringIndex(rendered, -1) {
		control, ok := controls[rendered[loc[0]:loc[1]]]
		if !ok {
			continue
		}
		text := rendered[pos:loc[0]]
		if control.role != "" {
			finish(text)
			msg = Message{Role: control.role}
		} else {
			addText(text)
			msg.parts = append(msg.parts, messagePart{media: control.media})
		}
		pos = loc[1]
	}
	finish(rendered[pos:])
	return messages
}

// schemaJSON converts YAML-decoded types to the validator's JSON types.
func schemaJSON(v any) (any, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	return jsonschema.UnmarshalJSON(bytes.NewReader(b))
}

func compileSchema(schema any, subject string) (*jsonschema.Schema, error) {
	schemaDoc, err := schemaJSON(schema)
	if err != nil {
		return nil, fmt.Errorf("%s schema: %w", subject, err)
	}
	compiler := jsonschema.NewCompiler()
	if err := compiler.AddResource("inline:///schema.json", schemaDoc); err != nil {
		return nil, fmt.Errorf("%s schema: %w", subject, err)
	}
	compiled, err := compiler.Compile("inline:///schema.json")
	if err != nil {
		return nil, fmt.Errorf("%s schema: %w", subject, err)
	}
	return compiled, nil
}

// ValidateSchema checks value against a JSON Schema from frontmatter.
func ValidateSchema(schema, value any, subject string) error {
	compiled, err := compileSchema(schema, subject)
	if err != nil {
		return err
	}
	instance, err := schemaJSON(value)
	if err != nil {
		return fmt.Errorf("%s: %w", subject, err)
	}
	return validateInstance(compiled, instance, subject)
}

func validateInstance(schema *jsonschema.Schema, value any, subject string) error {
	if err := schema.Validate(value); err != nil {
		return fmt.Errorf("%s does not match schema: %w", subject, err)
	}
	return nil
}
