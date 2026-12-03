package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"sync"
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
			want: options{promptPaths: []string{"p.prompt"}, dryRun: true, stream: true, metrics: true, dataPath: "d.json"},
		},
		{
			name: "flags before positional",
			args: []string{"--model", "provider/model", "--config", "c.yaml", "p.prompt"},
			want: options{promptPaths: []string{"p.prompt"}, model: "provider/model", configPath: "c.yaml"},
		},
		{name: "missing prompt file", args: []string{"--dry-run"}, wantErr: "missing prompt file"},
		{name: "missing flag value", args: []string{"p.prompt", "--data"}, wantErr: "requires a value"},
		{name: "unknown flag", args: []string{"p.prompt", "--json"}, wantErr: "unknown flag"},
		{name: "chat order", args: []string{"a.prompt", "b.prompt"}, want: options{promptPaths: []string{"a.prompt", "b.prompt"}}},
		{name: "dry run chat", args: []string{"a.prompt", "b.prompt", "--dry-run"}, wantErr: "requires a single prompt file"},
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

func TestRunChat(t *testing.T) {
	for _, tc := range []struct {
		name, followUp, wantError string
	}{
		{"continues the transcript", "{{history}}\n{{role \"user\"}}\nRevise it.", ""},
		{"requires a history slot", "Revise it.", "second.prompt: follow-up prompt requires {{history}}"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const reply = "Draft with literal <<<dotprompt:media:url:missing.png>>>"
			var mu sync.Mutex
			var requests [][]map[string]string
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body struct{ Messages []map[string]string }
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				mu.Lock()
				requests = append(requests, body.Messages)
				text := reply
				if len(requests) > 1 {
					text = "Revised draft"
				}
				mu.Unlock()
				json.NewEncoder(w).Encode(map[string]any{"choices": []any{
					map[string]any{"message": map[string]any{"content": text}},
				}})
			}))
			defer server.Close()

			dir := t.TempDir()
			first := filepath.Join(dir, "first.prompt")
			second := filepath.Join(dir, "second.prompt")
			if err := os.WriteFile(first, []byte("{{role \"system\"}}Be brief.\n{{role \"user\"}}{{stdin}}"), 0o644); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(second, []byte(tc.followUp), 0o644); err != nil {
				t.Fatal(err)
			}
			cfg := &Config{DefaultModel: "local/test", Providers: map[string]ProviderConfig{
				"local": {BaseURL: server.URL},
			}}
			opts := &options{promptPaths: []string{first, second}}
			var out bytes.Buffer
			err := runChat(opts, cfg, "", strings.NewReader("Write a draft."), &out, io.Discard)
			mu.Lock()
			defer mu.Unlock()
			if tc.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantError) {
					t.Fatalf("error = %v, want %q", err, tc.wantError)
				}
				if len(requests) != 1 || out.Len() != 0 {
					t.Fatalf("requests = %d, output = %q, want one request and no output", len(requests), out.String())
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			want := []map[string]string{
				{"role": "system", "content": "Be brief."},
				{"role": "user", "content": "Write a draft."},
				{"role": "assistant", "content": reply},
				{"role": "user", "content": "Revise it."},
			}
			if len(requests) != 2 || !reflect.DeepEqual(requests[0], want[:2]) || !reflect.DeepEqual(requests[1], want) {
				t.Errorf("requests = %#v, want first turn and full transcript", requests)
			}
			if out.String() != "Revised draft\n" {
				t.Errorf("output = %q, want only final reply", out.String())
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
