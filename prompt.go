package main

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strconv"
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
	parts   []messagePart // Used instead of Content for messages with media.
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
	roleName       = regexp.MustCompile(`^[a-z]+$`)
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
	// Only this render's helpers know the prefix. Their arguments stay out of the tokens.
	prefix := "<<<dotprompt:" + rand.Text() + ":"
	controls := map[string]renderControl{}
	emit := func(control renderControl) raymond.SafeString {
		token := prefix + strconv.Itoa(len(controls)) + ">>>"
		controls[token] = control
		return raymond.SafeString(token)
	}
	tpl.RegisterHelper("role", func(name string) raymond.SafeString {
		if !roleName.MatchString(name) {
			return raymond.SafeString("<<<dotprompt:role:" + name + ">>>")
		}
		return emit(renderControl{role: name})
	})
	tpl.RegisterHelper("media", func(options *raymond.Options) raymond.SafeString {
		ref := options.HashStr("url")
		if ref == "" || strings.Contains(ref, ">") {
			return raymond.SafeString("<<<dotprompt:media:" + ref + ">>>")
		}
		return emit(renderControl{media: ref})
	})
	marker := prefix + "history>>>"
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

// ValidateSchema checks value against a JSON Schema from frontmatter.
// Both are round-tripped through JSON so YAML-decoded types satisfy the
// validator's decoding expectations.
func ValidateSchema(schema, value any, subject string) error {
	norm := func(v any) (any, error) {
		b, err := json.Marshal(v)
		if err != nil {
			return nil, err
		}
		return jsonschema.UnmarshalJSON(bytes.NewReader(b))
	}
	schemaDoc, err := norm(schema)
	if err != nil {
		return fmt.Errorf("%s schema: %w", subject, err)
	}
	compiler := jsonschema.NewCompiler()
	if err := compiler.AddResource("inline:///schema.json", schemaDoc); err != nil {
		return fmt.Errorf("%s schema: %w", subject, err)
	}
	compiled, err := compiler.Compile("inline:///schema.json")
	if err != nil {
		return fmt.Errorf("%s schema: %w", subject, err)
	}
	instance, err := norm(value)
	if err != nil {
		return fmt.Errorf("%s: %w", subject, err)
	}
	if err := compiled.Validate(instance); err != nil {
		return fmt.Errorf("%s does not match schema: %w", subject, err)
	}
	return nil
}
