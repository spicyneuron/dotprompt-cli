package main

import (
	"reflect"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// yamlSchema parses a YAML schema snippet the way frontmatter would.
func yamlSchema(t *testing.T, src string) any {
	t.Helper()
	var v any
	if err := yaml.Unmarshal([]byte(src), &v); err != nil {
		t.Fatal(err)
	}
	return v
}

func TestNormalizeSchema(t *testing.T) {
	tests := []struct {
		name    string
		schema  string
		want    any
		wantErr string
	}{
		{
			name:   "scalar type",
			schema: `string`,
			want:   map[string]any{"type": "string"},
		},
		{
			name:   "scalar with description",
			schema: `string, the user's name`,
			want:   map[string]any{"type": "string", "description": "the user's name"},
		},
		{
			name:   "any type",
			schema: `any, anything goes`,
			want:   map[string]any{"description": "anything goes"},
		},
		{
			name: "object with required and optional fields",
			schema: `
name: string
age?: integer
`,
			want: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"name"},
				"properties": map[string]any{
					"name": map[string]any{"type": "string"},
					"age":  map[string]any{"type": []any{"integer", "null"}},
				},
			},
		},
		{
			name:   "array annotation",
			schema: `tags(array, list of tags): string`,
			want: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"tags"},
				"properties": map[string]any{
					"tags": map[string]any{
						"type":        "array",
						"items":       map[string]any{"type": "string"},
						"description": "list of tags",
					},
				},
			},
		},
		{
			name: "enum annotation with optional null",
			schema: `
status?(enum, current status): [ACTIVE, INACTIVE]
`,
			want: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"properties": map[string]any{
					"status": map[string]any{
						"enum":        []any{"ACTIVE", "INACTIVE", nil},
						"description": "current status",
					},
				},
			},
		},
		{
			name: "nested object",
			schema: `
address(object):
  street: string
  zip?: string
`,
			want: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"address"},
				"properties": map[string]any{
					"address": map[string]any{
						"type":                 "object",
						"additionalProperties": false,
						"required":             []string{"street"},
						"properties": map[string]any{
							"street": map[string]any{"type": "string"},
							"zip":    map[string]any{"type": []any{"string", "null"}},
						},
					},
				},
			},
		},
		{
			name: "nested object without annotation",
			schema: `
address:
  street: string
`,
			want: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"address"},
				"properties": map[string]any{
					"address": map[string]any{
						"type":                 "object",
						"additionalProperties": false,
						"required":             []string{"street"},
						"properties": map[string]any{
							"street": map[string]any{"type": "string"},
						},
					},
				},
			},
		},
		{
			name: "wildcard additional properties",
			schema: `
name: string
(*): string
`,
			want: map[string]any{
				"type":                 "object",
				"additionalProperties": map[string]any{"type": "string"},
				"required":             []string{"name"},
				"properties": map[string]any{
					"name": map[string]any{"type": "string"},
				},
			},
		},
		{
			name: "json schema passes through",
			schema: `
type: object
properties:
  name: {type: string, minLength: 1}
`,
			want: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"name": map[string]any{"type": "string", "minLength": 1},
				},
			},
		},
		{name: "unsupported scalar type", schema: `text`, wantErr: "unsupported type"},
		{name: "unsupported annotation", schema: `field(map): string`, wantErr: "unsupported annotation"},
		{name: "enum without list", schema: `status(enum): string`, wantErr: "needs a list"},
		{name: "duplicate normalized field", schema: `{tag: string, "tag?": number}`, wantErr: `duplicate field "tag"`},
		{name: "duplicate annotated field", schema: `{tag: string, tag(array): string}`, wantErr: `duplicate field "tag"`},
		{name: "non-string non-map value", schema: `42`, wantErr: "expected type name or field map"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := normalizeSchema(yamlSchema(t, tt.schema))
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
				t.Errorf("schema = %#v, want %#v", got, tt.want)
			}
		})
	}
}

func TestPicoschemaEndToEnd(t *testing.T) {
	content := `---
input:
  schema:
    name: string
    age?: integer
---
Hello {{name}}`
	p, err := ParsePromptFile(writePrompt(t, content))
	if err != nil {
		t.Fatal(err)
	}
	if err := ValidateSchema(p.Frontmatter.Input.Schema, map[string]any{"name": "Ada"}, "input"); err != nil {
		t.Errorf("valid input rejected: %v", err)
	}
	if err := ValidateSchema(p.Frontmatter.Input.Schema, map[string]any{"age": 3}, "input"); err == nil {
		t.Error("missing required field accepted")
	}
	if err := ValidateSchema(p.Frontmatter.Input.Schema, map[string]any{"name": "Ada", "extra": 1}, "input"); err == nil {
		t.Error("additional property accepted")
	}
}
