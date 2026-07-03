package main

import (
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strings"

	"github.com/mailgun/raymond/v2"
	"gopkg.in/yaml.v3"
)

// Frontmatter is the supported subset of Dotprompt frontmatter.
type Frontmatter struct {
	Model  string         `yaml:"model"`
	Config map[string]any `yaml:"config"`
	Input  struct {
		Default map[string]any `yaml:"default"`
	} `yaml:"input"`
	Output struct {
		Format string `yaml:"format" json:"format,omitempty"`
		Schema any    `yaml:"schema" json:"schema,omitempty"`
	} `yaml:"output"`
}

// Prompt is a parsed .prompt file: frontmatter plus template body.
type Prompt struct {
	Frontmatter Frontmatter
	Template    string
}

// Message is a single rendered chat message.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

var (
	roleMarkerRe   = regexp.MustCompile(`<<<dotprompt:role:([a-z]+)>>>`)
	frontmatterEnd = regexp.MustCompile(`(?m)^---[ \t]*$`)
)

func init() {
	raymond.RegisterHelper("role", func(name string) raymond.SafeString {
		return raymond.SafeString("<<<dotprompt:role:" + name + ">>>")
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
		p.Template = strings.TrimPrefix(rest[loc[1]:], "\n")
	}
	return p, nil
}

// Render evaluates the Handlebars template with data and splits the result
// into role-tagged messages. Text before the first {{role ...}} marker is a
// user message; without any markers the whole output is one user message.
func (p *Prompt) Render(data map[string]any) ([]Message, error) {
	rendered, err := raymond.Render(p.Template, data)
	if err != nil {
		return nil, fmt.Errorf("template error: %w", err)
	}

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
	if len(messages) == 0 {
		return nil, fmt.Errorf("prompt rendered to no content")
	}
	return messages, nil
}
