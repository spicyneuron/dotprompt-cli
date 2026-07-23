package main

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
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

func TestDryRunTruncatesOnlyEmbeddedMedia(t *testing.T) {
	dir := t.TempDir()
	imagePath := filepath.Join(dir, "image.png")
	if err := os.WriteFile(imagePath, []byte(strings.Repeat("image", 50)), 0o644); err != nil {
		t.Fatal(err)
	}
	longText := strings.Repeat("text", 40)
	remoteURL := "https://example.test/" + strings.Repeat("path", 40)
	promptPath := filepath.Join(dir, "test.prompt")
	promptText := "---\n" +
		"model: local/test\n" +
		"input:\n" +
		"  default:\n" +
		"    image: " + strconv.Quote(imagePath) + "\n" +
		"    remote: " + strconv.Quote(remoteURL) + "\n" +
		"---\n" +
		longText + ` {{media url=image}} {{media url=remote}}`
	if err := os.WriteFile(promptPath, []byte(promptText), 0o644); err != nil {
		t.Fatal(err)
	}
	configPath := filepath.Join(dir, "config.yaml")
	if err := os.WriteFile(configPath, []byte("providers:\n  local:\n    base_url: http://localhost/v1\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	stdin, err := os.Open(os.DevNull)
	if err != nil {
		t.Fatal(err)
	}
	defer stdin.Close()
	output, err := os.Create(filepath.Join(dir, "stdout"))
	if err != nil {
		t.Fatal(err)
	}
	defer output.Close()
	oldArgs, oldStdin, oldStdout := os.Args, os.Stdin, os.Stdout
	os.Args = []string{"dotprompt-cli", "--dry-run", "--config", configPath, promptPath}
	os.Stdin, os.Stdout = stdin, output
	defer func() {
		os.Args, os.Stdin, os.Stdout = oldArgs, oldStdin, oldStdout
	}()

	if err := run(); err != nil {
		t.Fatal(err)
	}
	if _, err := output.Seek(0, io.SeekStart); err != nil {
		t.Fatal(err)
	}
	var preview struct {
		Request struct {
			Messages []struct {
				Content []map[string]any `json:"content"`
			} `json:"messages"`
		} `json:"request"`
	}
	if err := json.NewDecoder(output).Decode(&preview); err != nil {
		t.Fatal(err)
	}

	if len(preview.Request.Messages) != 1 {
		t.Fatalf("messages = %#v, want one message", preview.Request.Messages)
	}
	parts := preview.Request.Messages[0].Content
	if len(parts) != 3 {
		t.Fatalf("content parts = %#v, want text, local image, and remote image", parts)
	}
	if got := parts[0]["text"]; got != longText {
		t.Errorf("text = %q, want unmodified text", got)
	}
	localImage, ok := parts[1]["image_url"].(map[string]any)
	if !ok {
		t.Fatalf("local image part = %#v", parts[1])
	}
	localURL, ok := localImage["url"].(string)
	if !ok {
		t.Fatalf("local image URL = %#v", localImage["url"])
	}
	if !strings.Contains(localURL, "... (") {
		t.Errorf("embedded image was not truncated: %q", localURL)
	}
	remoteImage, ok := parts[2]["image_url"].(map[string]any)
	if !ok {
		t.Fatalf("remote image part = %#v", parts[2])
	}
	gotRemote := remoteImage["url"]
	if gotRemote != remoteURL {
		t.Errorf("remote URL = %q, want unmodified URL", gotRemote)
	}
}
