package main

import (
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestParseArgs(t *testing.T) {
	tests := []struct {
		name    string
		args    []string
		want    options
		wantErr string
	}{
		{
			name: "flags after positional",
			args: []string{"p.prompt", "--dry-run", "--stream", "--metrics", "--data", "d.json"},
			want: options{promptPath: "p.prompt", dryRun: true, stream: true, metrics: true, dataPath: "d.json"},
		},
		{
			name: "flags before positional",
			args: []string{"--model", "provider/model", "--config", "c.yaml", "p.prompt"},
			want: options{promptPath: "p.prompt", model: "provider/model", configPath: "c.yaml"},
		},
		{name: "missing prompt file", args: []string{"--dry-run"}, wantErr: "missing prompt file"},
		{name: "missing flag value", args: []string{"p.prompt", "--data"}, wantErr: "requires a value"},
		{name: "unknown flag", args: []string{"p.prompt", "--json"}, wantErr: "unknown flag"},
		{name: "extra argument", args: []string{"a.prompt", "b.prompt"}, wantErr: "unexpected extra"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseArgs(tt.args)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("got err %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(*got, tt.want) {
				t.Errorf("options = %+v, want %+v", *got, tt.want)
			}
		})
	}
}

func TestUsageIncludesExamples(t *testing.T) {
	for _, example := range []string{
		`echo '{"name":"Ada"}' | dotprompt-cli greet.prompt`,
		"dotprompt-cli --stream --metrics greet.prompt 2>metrics.json",
		"Example greet.prompt:",
		`{{role "system"}}`,
	} {
		if !strings.Contains(usage, example) {
			t.Errorf("help is missing %q", example)
		}
	}
}

func TestCollectInput(t *testing.T) {
	prompt := &Prompt{}
	prompt.Frontmatter.Input.Default = map[string]any{"style": "concise", "lang": "en"}

	dataPath := filepath.Join(t.TempDir(), "data.json")
	if err := os.WriteFile(dataPath, []byte(`{"style": "detailed", "tags": ["a"]}`), 0o644); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name     string
		dataPath string
		stdin    string
		want     map[string]any
	}{
		{
			name: "defaults only",
			want: map[string]any{"style": "concise", "lang": "en"},
		},
		{
			name:     "data file overrides defaults",
			dataPath: dataPath,
			want:     map[string]any{"style": "detailed", "lang": "en", "tags": []any{"a"}},
		},
		{
			name:     "stdin json overrides data file",
			dataPath: dataPath,
			stdin:    `{"style": "playful"}`,
			want:     map[string]any{"style": "playful", "lang": "en", "tags": []any{"a"}},
		},
		{
			name:  "raw stdin becomes stdin variable",
			stdin: "some raw text\n",
			want:  map[string]any{"style": "concise", "lang": "en", "stdin": "some raw text"},
		},
		{
			name:  "empty stdin is ignored",
			stdin: "  \n",
			want:  map[string]any{"style": "concise", "lang": "en"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var stdin io.Reader
			if tt.stdin != "" {
				stdin = strings.NewReader(tt.stdin)
			}
			got, err := collectInput(prompt, tt.dataPath, stdin)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("input = %#v, want %#v", got, tt.want)
			}
		})
	}

	t.Run("data file must be a json object", func(t *testing.T) {
		badPath := filepath.Join(t.TempDir(), "bad.json")
		if err := os.WriteFile(badPath, []byte(`[1, 2]`), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := collectInput(prompt, badPath, nil); err == nil {
			t.Error("expected error for non-object data file")
		}
	})
}
