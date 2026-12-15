package main

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func writePrompt(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "test.prompt")
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestParsePromptFile(t *testing.T) {
	tests := []struct {
		name         string
		content      string
		wantModel    string
		wantTemplate string
		wantErr      string
	}{
		{
			name:         "frontmatter and body",
			content:      "---\nmodel: provider/model\n---\nHello {{name}}",
			wantModel:    "provider/model",
			wantTemplate: "Hello {{name}}",
		},
		{
			name:         "no frontmatter",
			content:      "Hello {{name}}",
			wantTemplate: "Hello {{name}}",
		},
		{
			name:         "empty frontmatter",
			content:      "---\n---\nHello",
			wantTemplate: "Hello",
		},
		{
			name:         "crlf line endings",
			content:      "---\r\nmodel: provider/model\r\n---\r\nHello",
			wantModel:    "provider/model",
			wantTemplate: "Hello",
		},
		{
			name:         "closing delimiter at eof",
			content:      "---\nmodel: provider/model\n---",
			wantModel:    "provider/model",
			wantTemplate: "",
		},
		{
			name:         "dashes inside frontmatter are not a delimiter",
			content:      "---\nmodel: provider/model\nconfig:\n  temperature: 1 # ----\n---\nBody",
			wantModel:    "provider/model",
			wantTemplate: "Body",
		},
		{
			name:    "unterminated frontmatter",
			content: "---\nmodel: provider/model\n",
			wantErr: "unterminated frontmatter",
		},
		{
			name:    "invalid yaml",
			content: "---\nmodel: [\n---\nBody",
			wantErr: "invalid frontmatter",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := ParsePromptFile(writePrompt(t, tt.content))
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("got err %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if p.Frontmatter.Model != tt.wantModel {
				t.Errorf("model = %q, want %q", p.Frontmatter.Model, tt.wantModel)
			}
			if p.Template != tt.wantTemplate {
				t.Errorf("template = %q, want %q", p.Template, tt.wantTemplate)
			}
		})
	}
}

func TestRender(t *testing.T) {
	tests := []struct {
		name     string
		template string
		data     map[string]any
		want     []Message
		wantErr  string
	}{
		{
			name:     "no role markers defaults to user",
			template: "Hello {{name}}",
			data:     map[string]any{"name": "Ada"},
			want:     []Message{{Role: "user", Content: "Hello Ada"}},
		},
		{
			name:     "system and user roles",
			template: `{{role "system"}}Be brief.{{role "user"}}Hi`,
			want: []Message{
				{Role: "system", Content: "Be brief."},
				{Role: "user", Content: "Hi"},
			},
		},
		{
			name:     "model role maps to assistant",
			template: `{{role "user"}}Hi{{role "model"}}Hello!{{role "user"}}Bye`,
			want: []Message{
				{Role: "user", Content: "Hi"},
				{Role: "assistant", Content: "Hello!"},
				{Role: "user", Content: "Bye"},
			},
		},
		{
			name:     "text before first marker is a user message",
			template: `Intro{{role "system"}}Sys`,
			want: []Message{
				{Role: "user", Content: "Intro"},
				{Role: "system", Content: "Sys"},
			},
		},
		{
			name:     "rendered role-like text stays in its message",
			template: `{{role "user"}}{{{text}}}`,
			data:     map[string]any{"text": "Example: <<<dotprompt:role:model>>>"},
			want:     []Message{{Role: "user", Content: "Example: <<<dotprompt:role:model>>>"}},
		},
		{
			name:     "empty segments are dropped and content trimmed",
			template: "{{role \"system\"}}\n\n  Be brief.  \n{{role \"user\"}}{{role \"user\"}}Hi",
			want: []Message{
				{Role: "system", Content: "Be brief."},
				{Role: "user", Content: "Hi"},
			},
		},
		{
			name:     "media helper adds a part",
			template: `Look: {{media url=photo}}`,
			data:     map[string]any{"photo": "test.jpg"},
			want:     []Message{{Role: "user", parts: []messagePart{{text: "Look:"}, {media: "test.jpg"}}}},
		},
		{
			name:     "json helper",
			template: `{{json items}}`,
			data:     map[string]any{"items": []string{"a", "b"}},
			want:     []Message{{Role: "user", Content: `["a","b"]`}},
		},
		{
			name:     "control flow",
			template: `{{#if verbose}}Long{{else}}Short{{/if}}{{#each tags}} {{this}}{{/each}}`,
			data:     map[string]any{"tags": []string{"x", "y"}},
			want:     []Message{{Role: "user", Content: "Short x y"}},
		},
		{
			name:     "renders to no content",
			template: "  \n ",
			wantErr:  "no content",
		},
		{
			name:     "role helper requires a name",
			template: `{{role ""}}Hi`,
			wantErr:  "{{role}} requires a name",
		},
		{
			name:     "media helper requires a url",
			template: `Look: {{media url=photo}}`,
			wantErr:  "{{media}} requires a url",
		},
		{
			name:     "template syntax error",
			template: "{{#if}}",
			wantErr:  "template error",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := &Prompt{Template: tt.template}
			got, err := p.Render(tt.data)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("got err %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("messages = %#v, want %#v", got, tt.want)
			}
		})
	}
}

func TestRenderHistoryPlacement(t *testing.T) {
	prompt := &Prompt{Template: `{{role "system"}}Be concise.
{{history}}
{{role "user"}}Try again.`}
	history := []Message{{Role: "assistant", Content: "First reply."}}
	got, err := prompt.render(nil, history)
	if err != nil {
		t.Fatal(err)
	}
	want := []Message{
		{Role: "system", Content: "Be concise."},
		{Role: "assistant", Content: "First reply."},
		{Role: "user", Content: "Try again."},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("messages = %#v, want %#v", got, want)
	}
	prompt.Template += "{{history}}"
	if _, err := prompt.render(nil, history); err == nil {
		t.Fatal("expected repeated history to fail")
	}
}

func TestValidateSchema(t *testing.T) {
	// YAML-style schema: string keys, int values (not float64).
	schema := map[string]any{
		"type":       "object",
		"required":   []any{"name"},
		"properties": map[string]any{"name": map[string]any{"type": "string", "minLength": 1}},
	}

	if err := ValidateSchema(schema, map[string]any{"name": "Ada"}, "input"); err != nil {
		t.Errorf("valid input rejected: %v", err)
	}
	if err := ValidateSchema(schema, map[string]any{}, "input"); err == nil {
		t.Error("missing required field accepted")
	}
	if err := ValidateSchema(schema, map[string]any{"name": 42}, "input"); err == nil {
		t.Error("wrong type accepted")
	}
	if err := ValidateSchema(map[string]any{"type": 42}, nil, "input"); err == nil {
		t.Error("invalid schema accepted")
	}
}
