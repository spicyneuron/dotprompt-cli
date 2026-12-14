package main

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strings"

	"github.com/mailgun/raymond/v2"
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
	literal bool
}

var (
	roleMarkerRe   = regexp.MustCompile(`<<<dotprompt:role:([a-z]+)>>>`)
	mediaMarkerRe  = regexp.MustCompile(`<<<dotprompt:media:([^>]+)>>>`)
	frontmatterEnd = regexp.MustCompile(`(?m)^---[ \t]*$`)
)

func init() {
	raymond.RegisterHelper("role", func(name string) raymond.SafeString {
		return raymond.SafeString("<<<dotprompt:role:" + name + ">>>")
	})
	raymond.RegisterHelper("media", func(options *raymond.Options) raymond.SafeString {
		return raymond.SafeString("<<<dotprompt:media:" + options.HashStr("url") + ">>>")
	})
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
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	text := strings.ReplaceAll(string(raw), "\r\n", "\n")
	p := &Prompt{Template: text}
	if strings.HasPrefix(text, "---\n") {
		rest := text[len("---\n"):]
		loc := frontmatterEnd.FindStringIndex(rest)
		if loc == nil {
			return nil, fmt.Errorf("%s: unterminated frontmatter (missing closing ---)", path)
		}
		if err := yaml.Unmarshal([]byte(rest[:loc[0]]), &p.Frontmatter); err != nil {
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
		p.Template = strings.TrimPrefix(rest[loc[1]:], "\n")
	}
	return p, nil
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
	marker := "<<<dotprompt:history:" + rand.Text() + ">>>"
	tpl.RegisterHelper("history", func() raymond.SafeString {
		return raymond.SafeString(marker)
	})
	rendered, err := tpl.Exec(data)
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
	messages := splitMessages(before)
	var next []Message
	if found {
		next = splitMessages(after)
	}
	if len(messages)+len(next) == 0 {
		return nil, fmt.Errorf("prompt rendered to no content")
	}
	messages = append(messages, history...)
	return append(messages, next...), nil
}

func splitMessages(rendered string) []Message {
	var messages []Message
	role := "user"
	locs := roleMarkerRe.FindAllStringSubmatchIndex(rendered, -1)
	pos := 0
	appendMsg := func(role, content string) {
		if role == "model" { // Dotprompt's name for the assistant role
			role = "assistant"
		}
		content = strings.TrimSpace(content)
		if content != "" {
			messages = append(messages, Message{Role: role, Content: content})
		}
	}
	for _, loc := range locs {
		appendMsg(role, rendered[pos:loc[0]])
		role = rendered[loc[2]:loc[3]]
		pos = loc[1]
	}
	appendMsg(role, rendered[pos:])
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
