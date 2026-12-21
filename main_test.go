package main

import (
	"bufio"
	"bytes"
	"encoding/base64"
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
			args: []string{"p.prompt", "--dry-run", "--stream", "--json", "--data", "d.json"},
			want: options{promptPaths: []string{"p.prompt"}, dryRun: true, stream: true, jsonOutput: true, dataPath: "d.json"},
		},
		{
			name: "flags before positional",
			args: []string{"--model", "provider/model", "--config", "c.yaml", "p.prompt"},
			want: options{promptPaths: []string{"p.prompt"}, model: "provider/model", configPath: "c.yaml"},
		},
		{name: "missing prompt file", args: []string{"--dry-run"}, wantErr: "missing prompt file"},
		{name: "missing flag value", args: []string{"p.prompt", "--data"}, wantErr: "requires a value"},
		{name: "missing frontmatter value", args: []string{"p.prompt", "--frontmatter"}, wantErr: "--frontmatter requires a value"},
		{name: "repeated frontmatter", args: []string{"--frontmatter", "{}", "p.prompt", "--frontmatter", "{}"}, wantErr: "--frontmatter may only be specified once"},
		{name: "removed metrics flag", args: []string{"p.prompt", "--metrics"}, wantErr: "unknown flag"},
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
			const input = "Review https://example.test/?name=A&lang=en\n> Compare <draft> with the final."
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
			err := runChat(opts, cfg, "", strings.NewReader(input), &out)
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
				{"role": "user", "content": input},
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

func TestFrontmatterOverlayChat(t *testing.T) {
	var mu sync.Mutex
	var requests []map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		mu.Lock()
		requests = append(requests, body)
		mu.Unlock()
		io.WriteString(w, `{"choices":[{"message":{"content":"reply"}}]}`)
	}))
	defer server.Close()
	first := writePrompt(t, `---
model: local/first
config:
  temperature: 0.2
  extra: {keep: first, change: original}
  stop: [old, other]
  nullable: old
  first_only: true
---
First`)
	second := writePrompt(t, `---
model: local/second
config:
  extra: {keep: second}
  nullable: {key: value}
---
{{history}}
{{role "user"}}Second`)
	opts, err := parseArgs([]string{"--frontmatter",
		`{model: local/overlay, config: {temperature: 0.6, extra: {change: new}, stop: [new], nullable: null}}`, first, second})
	if err != nil {
		t.Fatal(err)
	}
	cfg := &Config{DefaultModel: "local/default", Providers: map[string]ProviderConfig{
		"local": {BaseURL: server.URL},
	}}
	if err := runChat(opts, cfg, "", nil, io.Discard); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(requests) != 2 {
		t.Fatalf("got %d requests, want 2", len(requests))
	}
	for i, keep := range []string{"first", "second"} {
		req := requests[i]
		if req["model"] != "overlay" || req["temperature"] != 0.6 ||
			!reflect.DeepEqual(req["extra"], map[string]any{"keep": keep, "change": "new"}) ||
			!reflect.DeepEqual(req["stop"], []any{"new"}) {
			t.Errorf("turn %d: unexpected request %#v", i+1, req)
		}
		if value, ok := req["nullable"]; !ok || value != nil {
			t.Errorf("turn %d: nullable = %#v, want explicit null", i+1, value)
		}
	}
	if requests[0]["first_only"] != true || requests[1]["first_only"] != nil {
		t.Errorf("first_only should not carry to the next turn: %#v", requests)
	}
}

func TestFrontmatterOverlayDryRun(t *testing.T) {
	overlay := filepath.Join(t.TempDir(), "overlay.yaml")
	if err := os.WriteFile(overlay, []byte("model: local/overlay\ninput:\n  default:\n    name: Ada\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	prompt := writePrompt(t, "Hello {{name}}")
	opts, err := parseArgs([]string{"--dry-run", "--frontmatter", overlay, "--model", "local/override", prompt})
	if err != nil {
		t.Fatal(err)
	}
	cfg := &Config{Providers: map[string]ProviderConfig{"local": {BaseURL: "http://localhost/v1"}}}
	var out bytes.Buffer
	if err := runChat(opts, cfg, "", nil, &out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), `"model": "override"`) || !strings.Contains(out.String(), `"content": "Hello Ada"`) {
		t.Errorf("unexpected preview: %s", &out)
	}
}

func TestFrontmatterOverlayRejectsInvalidSources(t *testing.T) {
	notMap := filepath.Join(t.TempDir(), "list.yaml")
	if err := os.WriteFile(notMap, []byte("- not a mapping\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, value := range []string{"{model:", "{}\n---\n{}", notMap, filepath.Join(t.TempDir(), "missing.yaml")} {
		opts, err := parseArgs([]string{"--dry-run", "--frontmatter", value, "unused.prompt"})
		if err != nil {
			t.Fatal(err)
		}
		if err := runChat(opts, &Config{}, "", nil, io.Discard); err == nil || !strings.Contains(err.Error(), "--frontmatter") {
			t.Errorf("value %q: expected --frontmatter error, got %v", value, err)
		}
	}
}

func TestRunChatJSON(t *testing.T) {
	const firstText = `{"draft":true}`
	type record struct {
		Type, Prompt, Text string
		Turn               int
		Metrics            map[string]any
	}
	for _, tc := range []struct {
		name        string
		single      bool
		stream      bool
		invalid     bool
		interrupted bool
		want        []record
	}{
		{name: "single turn", single: true, want: []record{{Type: "completed", Turn: 1, Text: firstText}}},
		{name: "multiple turns", want: []record{
			{Type: "completed", Turn: 1, Text: firstText},
			{Type: "completed", Turn: 2, Text: "Line one\nLine two"},
		}},
		{name: "stream final turn", stream: true, want: []record{
			{Type: "completed", Turn: 1, Text: firstText},
			{Type: "delta", Turn: 2, Text: "Line one\n"},
			{Type: "delta", Turn: 2, Text: "Line two"},
			{Type: "completed", Turn: 2, Text: "Line one\nLine two"},
		}},
		{name: "invalid final response", stream: true, invalid: true, want: []record{
			{Type: "completed", Turn: 1, Text: firstText},
			{Type: "delta", Turn: 2, Text: "Line one\n"},
			{Type: "delta", Turn: 2, Text: "Line two"},
		}},
		{name: "interrupted final stream", stream: true, interrupted: true, want: []record{
			{Type: "completed", Turn: 1, Text: firstText},
			{Type: "delta", Turn: 2, Text: "Line one\n"},
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body struct {
					Messages []struct{ Content string }
					Stream   bool
					Options  struct {
						IncludeUsage bool `json:"include_usage"`
					} `json:"stream_options"`
				}
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				followUp := len(body.Messages) > 1
				if body.Stream != (followUp && tc.stream) {
					t.Errorf("stream = %t on follow-up = %t", body.Stream, followUp)
				}
				if body.Stream {
					if !body.Options.IncludeUsage {
						t.Error("JSON stream did not request usage")
					}
					w.Header().Set("Content-Type", "text/event-stream")
					io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"Line one\\n\"},\"finish_reason\":null}]}\n\n")
					if tc.interrupted {
						io.WriteString(w, "data: {\"choices\":[{\"index\":1,\"finish_reason\":\"stop\"}]}\n\n")
						return
					}
					io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"Line two\"}}]}\n\n")
					io.WriteString(w, "data: {\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n")
					return
				}
				text := firstText
				if followUp {
					text = "Line one\nLine two"
				}
				json.NewEncoder(w).Encode(map[string]any{
					"choices": []any{map[string]any{"message": map[string]any{"content": text}}},
					"usage":   map[string]int{"prompt_tokens": 4, "completion_tokens": 1},
				})
			}))
			defer server.Close()

			paths := []string{writePrompt(t, "Write a draft.")}
			if !tc.single {
				followUp := "{{history}}\nRevise it."
				if tc.invalid {
					followUp = "---\noutput:\n  schema: {draft: boolean}\n---\n" + followUp
				}
				paths = append(paths, writePrompt(t, followUp))
			}
			cfg := &Config{DefaultModel: "local/test", Providers: map[string]ProviderConfig{
				"local": {BaseURL: server.URL},
			}}
			var out bytes.Buffer
			opts := &options{promptPaths: paths, jsonOutput: true, stream: tc.stream}
			err := runChat(opts, cfg, "", nil, &out)
			var wantErr string
			switch {
			case tc.invalid:
				wantErr = "output is not valid JSON"
			case tc.interrupted:
				wantErr = "stream ended before [DONE] or a finish reason"
			}
			if wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), wantErr) {
					t.Fatalf("error = %v, want it to contain %q", err, wantErr)
				}
			} else if err != nil {
				t.Fatal(err)
			}
			scanner := bufio.NewScanner(&out)
			for _, want := range tc.want {
				if !scanner.Scan() {
					t.Fatalf("missing record %+v", want)
				}
				var got record
				if err := json.Unmarshal(scanner.Bytes(), &got); err != nil {
					t.Fatal(err)
				}
				if want.Type == "completed" {
					want.Prompt = paths[want.Turn-1]
					tokens := 5.0
					streamed := want.Turn == 2 && tc.stream
					if streamed {
						tokens = 7
					}
					if cost, ok := got.Metrics["cost_usd"]; !ok || cost != nil {
						t.Errorf("missing or non-null cost in %+v", got.Metrics)
					}
					if got.Metrics["total_tokens"] != tokens || (got.Metrics["ttft_ms"] != nil) != streamed {
						t.Errorf("unexpected metrics: %+v", got.Metrics)
					}
					got.Metrics = nil
				}
				if !reflect.DeepEqual(got, want) {
					t.Errorf("record = %+v, want %+v", got, want)
				}
			}
			if scanner.Scan() {
				t.Errorf("extra record: %s", scanner.Text())
			}
			if err := scanner.Err(); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestRunChatJSONFailedReplies(t *testing.T) {
	for _, tc := range []struct {
		name, buffered, streamed, wantErr string
	}{
		{
			name:     "length",
			buffered: `{"choices":[{"message":{"content":"partial"},"finish_reason":"length"}]}`,
			streamed: `{"choices":[{"finish_reason":"length"}]}`,
			wantErr:  "response incomplete: length",
		},
		{
			name:     "content filter",
			buffered: `{"choices":[{"message":{"content":"partial"},"finish_reason":"content_filter"}]}`,
			streamed: `{"choices":[{"finish_reason":"content_filter"}]}`,
			wantErr:  "content_filter",
		},
		{
			name:     "tool_calls",
			buffered: `{"choices":[{"message":{"content":null},"finish_reason":"tool_calls"}]}`,
			streamed: `{"choices":[{"finish_reason":"tool_calls"}]}`,
			wantErr:  "tool calling is not supported",
		},
		{
			name:     "function_call",
			buffered: `{"choices":[{"message":{"content":null},"finish_reason":"function_call"}]}`,
			streamed: `{"choices":[{"finish_reason":"function_call"}]}`,
			wantErr:  "tool calling is not supported",
		},
		{
			name:     "refusal",
			buffered: `{"choices":[{"message":{"refusal":"I cannot help."},"finish_reason":"stop"}]}`,
			streamed: `{"choices":[{"delta":{"refusal":"I cannot help."}}]}`,
			wantErr:  "model refused",
		},
		{
			name:     "invalid buffered reply",
			buffered: `{"choices":[{"message":{"content":42}}]}`,
			wantErr:  "invalid response",
		},
		{
			name:     "provider error in buffered reply",
			buffered: `{"error":{"message":"fixture backend rejected the request"}}`,
			wantErr:  "fixture backend rejected the request",
		},
	} {
		for _, stream := range []bool{false, true} {
			if stream && tc.streamed == "" {
				continue
			}
			mode := "buffered"
			if stream {
				mode = "streamed"
			}
			t.Run(tc.name+"/"+mode, func(t *testing.T) {
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					if stream {
						w.Header().Set("Content-Type", "text/event-stream")
						io.WriteString(w, `data: {"choices":[{"delta":{"content":"partial"}}]}`+"\n\n")
						io.WriteString(w, "data: "+tc.streamed+"\n\ndata: [DONE]\n\n")
					} else {
						io.WriteString(w, tc.buffered)
					}
				}))
				defer server.Close()

				cfg := &Config{DefaultModel: "local/test", Providers: map[string]ProviderConfig{
					"local": {BaseURL: server.URL},
				}}
				opts := &options{promptPaths: []string{writePrompt(t, "Reply.")}, jsonOutput: true, stream: stream}
				var out bytes.Buffer
				err := runChat(opts, cfg, "", nil, &out)
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Errorf("error = %v, want it to contain %q", err, tc.wantErr)
				}
				want := ""
				if stream {
					want = `{"type":"delta","turn":1,"text":"partial"}` + "\n"
				}
				if out.String() != want {
					t.Errorf("output = %q, want %q", out.String(), want)
				}
			})
		}
	}
}

func TestRunChatSchemaFreeJSON(t *testing.T) {
	path := writePrompt(t, "---\noutput:\n  format: json\n---\nReply as JSON.")
	for _, tc := range []struct {
		name, reply, wantErr string
	}{
		{name: "object", reply: ` {"answer":42} `},
		{name: "plain text", reply: "Here is the answer: 42", wantErr: "output is not valid JSON"},
		{name: "trailing value", reply: `{"answer":42} {}`, wantErr: "output is not valid JSON"},
		{name: "array", reply: "[42]", wantErr: "output must be a JSON object"},
		{name: "null", reply: "null", wantErr: "output must be a JSON object"},
	} {
		for _, mode := range []string{"buffered", "streamed"} {
			t.Run(tc.name+"/"+mode, func(t *testing.T) {
				stream := mode == "streamed"
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					field := "message"
					if stream {
						field = "delta"
						w.Header().Set("Content-Type", "text/event-stream")
						io.WriteString(w, "data: ")
					}
					json.NewEncoder(w).Encode(map[string]any{
						"choices": []any{map[string]any{field: map[string]any{"content": tc.reply}}},
					})
					if stream {
						io.WriteString(w, "\ndata: [DONE]\n\n")
					}
				}))
				defer server.Close()
				cfg := &Config{DefaultModel: "local/test", Providers: map[string]ProviderConfig{
					"local": {BaseURL: server.URL},
				}}
				opts := &options{promptPaths: []string{path}, jsonOutput: true, stream: stream}
				var out bytes.Buffer
				err := runChat(opts, cfg, "", nil, &out)
				var wantEvents []string
				if stream {
					wantEvents = append(wantEvents, "delta")
				}
				if tc.wantErr == "" {
					if err != nil {
						t.Fatal(err)
					}
					wantEvents = append(wantEvents, "completed")
				} else if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Errorf("error = %v, want it to contain %q", err, tc.wantErr)
				}
				decoder := json.NewDecoder(&out)
				for _, kind := range wantEvents {
					var event turnEvent
					if err := decoder.Decode(&event); err != nil {
						t.Fatalf("reading %s event: %v", kind, err)
					}
					if event.Type != kind || event.Text != tc.reply {
						t.Errorf("event = %+v, want %s with text %q", event, kind, tc.reply)
					}
				}
				if err := decoder.Decode(new(turnEvent)); err != io.EOF {
					t.Errorf("after expected events, got %v, want EOF", err)
				}
			})
		}
	}
}

func TestRunChatRejectsInvalidOutputSchema(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("invalid output schema reached the provider")
		w.WriteHeader(http.StatusBadRequest)
	}))
	defer server.Close()
	cfg := &Config{DefaultModel: "local/test", Providers: map[string]ProviderConfig{
		"local": {BaseURL: server.URL},
	}}
	path := writePrompt(t, "---\noutput:\n  schema: {type: object, required: true}\n---\nReply as JSON.")
	for _, mode := range []string{"dry run", "live"} {
		t.Run(mode, func(t *testing.T) {
			var out bytes.Buffer
			opts := &options{promptPaths: []string{path}, dryRun: mode == "dry run"}
			err := runChat(opts, cfg, "", nil, &out)
			if err == nil || !strings.Contains(err.Error(), "output schema:") {
				t.Errorf("error = %v, want an output schema error", err)
			}
			if out.Len() != 0 {
				t.Errorf("unexpected output: %s", &out)
			}
		})
	}
}

func TestRunChatPreservesJSONNumbers(t *testing.T) {
	const number = "9007199254740993"
	path := writePrompt(t, `---
output:
  schema: {type: integer, const: 9007199254740993}
---
File: {{fromFile}}. Stdin: {{json nested}}. {{#if zero}}nonzero{{else}}zero{{/if}}`)
	dataPath := filepath.Join(t.TempDir(), "data.json")
	if err := os.WriteFile(dataPath, []byte(`{"fromFile":`+number+`}`), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, reply, wantErr string
	}{
		{name: "exact integer", reply: number},
		{name: "different integer", reply: "9007199254740992", wantErr: "output does not match schema"},
		{name: "trailing JSON", reply: number + " 0", wantErr: "output is not valid JSON"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body struct{ Messages []struct{ Content string } }
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				want := "File: " + number + ". Stdin: [" + number + "]. zero"
				if len(body.Messages) != 1 || body.Messages[0].Content != want {
					t.Errorf("messages = %v, want one message with %q", body.Messages, want)
				}
				json.NewEncoder(w).Encode(map[string]any{
					"choices": []any{map[string]any{"message": map[string]any{"content": tc.reply}}},
				})
			}))
			defer server.Close()
			cfg := &Config{DefaultModel: "local/test", Providers: map[string]ProviderConfig{
				"local": {BaseURL: server.URL},
			}}
			opts := &options{promptPaths: []string{path}, dataPath: dataPath}
			stdin := strings.NewReader(`{"nested":[` + number + `],"zero":0.0e2}`)
			var out bytes.Buffer
			err := runChat(opts, cfg, "", stdin, &out)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Errorf("error = %v, want %q", err, tc.wantErr)
				}
				if out.Len() != 0 {
					t.Errorf("unexpected output: %s", &out)
				}
			} else if err != nil || out.String() != number+"\n" {
				t.Errorf("output = %q, error = %v, want %s", &out, err, number)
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
			name:  "null stdin becomes stdin variable",
			stdin: "null\n",
			want:  map[string]any{"style": "concise", "lang": "en", "stdin": "null"},
		},
		{
			name:  "stdin with trailing JSON stays raw text",
			stdin: `{} null`,
			want:  map[string]any{"style": "concise", "lang": "en", "stdin": "{} null"},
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

	for _, bad := range []string{`[1, 2]`, `null`, `{} null`} {
		t.Run("invalid data file: "+bad, func(t *testing.T) {
			badPath := filepath.Join(t.TempDir(), "bad.json")
			if err := os.WriteFile(badPath, []byte(bad), 0o644); err != nil {
				t.Fatal(err)
			}
			if _, err := collectInput(prompt, badPath, nil); err == nil || !strings.Contains(err.Error(), "expected a JSON object") {
				t.Errorf("error = %v, want a JSON object error", err)
			}
		})
	}
}

func TestUnknownProviderNamesSelectedConfig(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(dir, "default-config"))
	configPath := filepath.Join(dir, "project-config.yaml")
	if err := os.WriteFile(configPath, []byte("providers: {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	promptPath := filepath.Join(dir, "test.prompt")
	if err := os.WriteFile(promptPath, []byte("---\nmodel: local/test\n---\nHello"), 0o644); err != nil {
		t.Fatal(err)
	}

	oldArgs := os.Args
	t.Cleanup(func() { os.Args = oldArgs })
	os.Args = []string{"dotprompt-cli", "--dry-run", "--config", configPath, promptPath}

	want := promptPath + ": unknown provider \"local\": define it under providers in " + configPath
	if err := run(); err == nil || err.Error() != want {
		t.Fatalf("error = %v, want %q", err, want)
	}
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

	t.Run("Responses audio", func(t *testing.T) {
		audioPath := filepath.Join(dir, "clip.wav")
		audio := []byte("RIFFfakeWAVE" + strings.Repeat("audio", 50))
		if err := os.WriteFile(audioPath, audio, 0o644); err != nil {
			t.Fatal(err)
		}
		audioPrompt := filepath.Join(dir, "audio.prompt")
		if err := os.WriteFile(audioPrompt, []byte("---\nmodel: openai/test\ninput:\n  default:\n    clip: "+
			strconv.Quote(audioPath)+"\n---\nTranscribe this. {{media url=clip}}"), 0o644); err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		opts := &options{promptPaths: []string{audioPrompt}, dryRun: true}
		if err := runChat(opts, &Config{}, "", nil, &out); err != nil {
			t.Fatal(err)
		}
		var preview struct {
			Request struct {
				Input []struct {
					Content []map[string]any `json:"content"`
				} `json:"input"`
			} `json:"request"`
		}
		if err := json.Unmarshal(out.Bytes(), &preview); err != nil {
			t.Fatal(err)
		}
		if len(preview.Request.Input) != 1 || len(preview.Request.Input[0].Content) != 2 {
			t.Fatalf("unexpected preview: %s", out.String())
		}
		url := "data:audio/wav;base64," + base64.StdEncoding.EncodeToString(audio)
		want := url[:80] + "... (" + strconv.Itoa(len(url)) + " bytes)"
		if got := preview.Request.Input[0].Content[1]["audio_url"]; got != want {
			t.Errorf("audio_url = %#v, want %q", got, want)
		}
	})
}
