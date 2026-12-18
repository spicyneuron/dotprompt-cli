package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestBuildRequest(t *testing.T) {
	p := &Prompt{}
	p.Frontmatter.Config = map[string]any{
		"temperature":     0.5,
		"topP":            0.9,
		"topK":            40,
		"maxOutputTokens": 100,
		"stopSequences":   []any{"END"},
		"min_p":           0.05, // provider-specific fields pass through verbatim
		"seed":            42,
	}
	p.Frontmatter.Output.Format = "json"

	body, err := BuildRequest(p, &Endpoint{Model: "utility"}, []Message{{Role: "user", Content: "hi"}})
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"model":           "utility",
		"messages":        []any{map[string]any{"role": "user", "content": "hi"}},
		"temperature":     0.5,
		"topP":            0.9,
		"topK":            40,
		"maxOutputTokens": 100,
		"stopSequences":   []any{"END"},
		"min_p":           0.05,
		"seed":            42,
		"response_format": map[string]any{"type": "json_object"},
	}
	if !reflect.DeepEqual(body, want) {
		t.Errorf("body = %#v, want %#v", body, want)
	}
}

func TestBuildRequestTemperatureZero(t *testing.T) {
	p := &Prompt{}
	p.Frontmatter.Config = map[string]any{"temperature": 0}
	body, err := BuildRequest(p, &Endpoint{Model: "m"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	payload, _ := json.Marshal(body)
	if !strings.Contains(string(payload), `"temperature":0`) {
		t.Errorf("explicit temperature 0 missing from wire payload: %s", payload)
	}
}

func TestBuildRequestTreatsRenderedDataAsText(t *testing.T) {
	const text = "Example: <<<dotprompt:media:https://x.test/literal.png>>>"
	const image = "https://x.test/selected.png"
	p := &Prompt{Template: `{{role "system"}}{{{text}}}{{role "user"}}{{{text}}}{{media url=image}} {{{text}}}`}
	p.Frontmatter.Config = map[string]any{"max_tokens": 200}
	messages, err := p.Render(map[string]any{"text": text, "image": image})
	if err != nil {
		t.Fatal(err)
	}
	ep := &Endpoint{Model: "m", ProviderConfig: ProviderConfig{API: apiMessages}}
	body, err := BuildRequest(p, ep, messages)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"model":      "m",
		"max_tokens": 200,
		"system":     []any{map[string]any{"type": "text", "text": text}},
		"messages": []any{
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "text", "text": text},
				map[string]any{"type": "image", "source": map[string]any{"type": "url", "url": image}},
				map[string]any{"type": "text", "text": text},
			}},
		},
	}
	if !reflect.DeepEqual(body, want) {
		t.Errorf("body = %#v, want %#v", body, want)
	}
}

func TestBuildMessagesRequest(t *testing.T) {
	p := &Prompt{}
	options := map[string]any{"effort": "low"}
	p.Frontmatter.Config = map[string]any{"max_tokens": 200, "temperature": 0, "output_config": options}
	schema := map[string]any{"type": "object", "additionalProperties": false}
	p.Frontmatter.Output.Schema = schema
	ep := &Endpoint{Model: "claude", ProviderConfig: ProviderConfig{API: "messages"}}
	body, err := BuildRequest(p, ep, []Message{
		{Role: "system", Content: "Be concise."},
		{Role: "user", parts: []messagePart{{text: "What is this?"}, {media: "https://x.test/image.png"}}},
		{Role: "assistant", Content: "A photo."},
		{Role: "system", Content: "Use plain language."},
		{Role: "user", parts: []messagePart{{text: "And this?"}, {media: "data:application/pdf;base64,AAAA"}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"model":       "claude",
		"max_tokens":  200,
		"temperature": 0,
		"system": []any{
			map[string]any{"type": "text", "text": "Be concise."},
			map[string]any{"type": "text", "text": "Use plain language."},
		},
		"messages": []any{
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "text", "text": "What is this?"},
				map[string]any{"type": "image", "source": map[string]any{"type": "url", "url": "https://x.test/image.png"}},
			}},
			map[string]any{"role": "assistant", "content": "A photo."},
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "text", "text": "And this?"},
				map[string]any{"type": "document", "source": map[string]any{"type": "base64", "media_type": "application/pdf", "data": "AAAA"}},
			}},
		},
		"output_config": map[string]any{"effort": "low", "format": map[string]any{"type": "json_schema", "schema": schema}},
	}
	if !reflect.DeepEqual(body, want) {
		t.Errorf("body = %#v, want %#v", body, want)
	}
	if _, exists := options["format"]; exists {
		t.Error("BuildRequest mutated frontmatter config")
	}
}

func TestBuildMessagesRequestErrors(t *testing.T) {
	tests := []struct {
		name    string
		config  map[string]any
		message Message
		format  string
		want    string
	}{
		{name: "missing token limit", want: "config.max_tokens"},
		{name: "unsupported role", message: Message{Role: "tool"}, want: "unsupported Messages role"},
		{name: "system media", message: Message{Role: "system", parts: []messagePart{{media: "https://x.test/image.png"}}}, want: "system messages must contain only text"},
		{name: "system override", config: map[string]any{"system": "override"}, want: "managed by dotprompt-cli"},
		{name: "unsupported media", message: Message{Role: "user", parts: []messagePart{{media: "data:audio/wav;base64,AAAA"}}}, want: "audio/wav"},
		{name: "schema required", format: "json", want: "output.schema"},
		{name: "format collision", config: map[string]any{"output_config": map[string]any{"format": true}}, format: "text", want: "output_config.format"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := &Prompt{}
			messages := []Message{{Role: "user", Content: "Hello"}}
			if tt.name != "missing token limit" {
				p.Frontmatter.Config = map[string]any{"max_tokens": 200}
			}
			for key, value := range tt.config {
				p.Frontmatter.Config[key] = value
			}
			if tt.message.Role != "" {
				messages = append(messages, tt.message)
			}
			p.Frontmatter.Output.Format = tt.format
			ep := &Endpoint{Model: "claude", ProviderConfig: ProviderConfig{API: "messages"}}
			if _, err := BuildRequest(p, ep, messages); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestExecuteMessages(t *testing.T) {
	const id = "msg-test"
	for _, stream := range []bool{false, true} {
		name := "buffered"
		if stream {
			name = "streaming"
		}
		t.Run(name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodPost || r.URL.Path != "/v1/messages" {
					t.Errorf("request = %s %s", r.Method, r.URL.Path)
				}
				if r.Header.Get("x-api-key") != "fake-key" || r.Header.Get("anthropic-version") != "2023-06-01" || r.Header.Get("Authorization") != "" {
					t.Errorf("unexpected request headers: %v", r.Header)
				}
				var body map[string]any
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				_, streamSet := body["stream"]
				_, streamOptions := body["stream_options"]
				if streamSet != stream || (stream && body["stream"] != true) || streamOptions {
					t.Errorf("unexpected stream settings: %#v", body)
				}
				if body["model"] != "claude" || body["max_tokens"] != float64(200) {
					t.Errorf("unexpected request body: %#v", body)
				}
				if stream {
					w.Header().Set("Content-Type", "text/event-stream")
					io.WriteString(w, "event: message_start\n"+`data: {"type":"message_start","message":{"id":"msg-test","model":"claude","usage":{"input_tokens":4,"cache_creation_input_tokens":2,"cache_read_input_tokens":3,"output_tokens":1}}}`+"\n\n"+
						`data: {"type":"content_block_start","content_block":{"type":"text","text":""}}`+"\n\n"+
						`data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"ignored"}}`+"\n\n"+
						`data: {"type":"ping"}`+"\n\n"+
						`data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hel"}}`+"\n\n"+
						`data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"lo"}}`+"\n\n"+
						`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}`+"\n\n"+
						`data: {"type":"message_stop"}`+"\n\n")
				} else {
					w.Header().Set("Content-Type", "application/json")
					io.WriteString(w, `{"id":"msg-test","model":"claude","stop_reason":"end_turn",
						"content":[{"type":"text","text":"hel"},{"type":"thinking","thinking":"ignored"},{"type":"text","text":"lo"}],
						"usage":{"input_tokens":4,"cache_creation_input_tokens":2,"cache_read_input_tokens":3,"output_tokens":5}}`)
				}
			}))
			defer server.Close()

			ep := &Endpoint{Provider: "anthropic", Model: "claude", ProviderConfig: ProviderConfig{
				API: "messages", BaseURL: server.URL + "/v1/", APIKey: "fake-key",
			}}
			p := &Prompt{}
			p.Frontmatter.Config = map[string]any{"max_tokens": 200}
			body, err := BuildRequest(p, ep, []Message{{Role: "user", Content: "Hello"}})
			if err != nil {
				t.Fatal(err)
			}
			var result ExecutionResult
			if stream {
				var out strings.Builder
				result, err = ExecuteStream(context.Background(), ep, body, &out, true)
				if out.String() != "hello" {
					t.Errorf("streamed text = %q", out.String())
				}
			} else {
				result, err = Execute(context.Background(), ep, body)
			}
			if err != nil {
				t.Fatal(err)
			}
			m := result.Metrics
			if result.Text != "hello" || m.RequestID != id || m.Model != "claude" ||
				m.PromptTokens == nil || *m.PromptTokens != 9 || m.CachedPromptTokens == nil || *m.CachedPromptTokens != 3 ||
				m.CompletionTokens == nil || *m.CompletionTokens != 5 || m.TotalTokens == nil || *m.TotalTokens != 14 ||
				(m.TTFTMilliseconds != nil) != stream {
				t.Errorf("result = %+v", result)
			}
		})
	}
}

func TestExecuteMessagesErrors(t *testing.T) {
	tests := []struct {
		name    string
		stream  bool
		status  int
		payload string
		want    string
	}{
		{name: "HTTP error", status: 429, payload: `{"type":"error","error":{"message":"try later"}}`, want: "429 Too Many Requests: try later"},
		{name: "stream HTTP error", stream: true, status: 429, payload: `{"type":"error","error":{"message":"try later"}}`, want: "429 Too Many Requests: try later"},
		{name: "malformed response", payload: `{`, want: "invalid response"},
		{name: "refusal", payload: `{"stop_reason":"refusal"}`, want: "model refused"},
		{name: "missing text", payload: `{"content":[{"type":"thinking","thinking":"ignored"}]}`, want: "no output text"},
		{name: "stream error", stream: true, payload: `data: {"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}` + "\n\n", want: "overloaded"},
		{name: "malformed event", stream: true, payload: "data: {\n\n", want: "invalid stream event"},
		{name: "interrupted stream", stream: true, payload: `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"partial"}}` + "\n\n", want: "stream ended before message_stop"},
		{name: "truncated response", stream: true, payload: `data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"}}` + "\n\n" + `data: {"type":"message_stop"}` + "\n\n", want: "response incomplete: max_tokens"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tt.status != 0 {
					w.WriteHeader(tt.status)
				}
				io.WriteString(w, tt.payload)
			}))
			defer server.Close()
			ep := &Endpoint{Provider: "anthropic", ProviderConfig: ProviderConfig{API: "messages", BaseURL: server.URL}}
			var err error
			if tt.stream {
				_, err = ExecuteStream(context.Background(), ep, nil, io.Discard, true)
			} else {
				_, err = Execute(context.Background(), ep, nil)
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestDoesNotFollowRedirects(t *testing.T) {
	target := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Error("provider request followed redirect")
	}))
	defer target.Close()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Location", target.URL)
		w.WriteHeader(http.StatusTemporaryRedirect)
	}))
	defer server.Close()

	for _, api := range []string{apiChatCompletions, apiResponses, apiMessages} {
		ep := &Endpoint{Provider: "test", ProviderConfig: ProviderConfig{
			API: api, BaseURL: server.URL, APIKey: "fake-key",
		}}
		for _, stream := range []bool{false, true} {
			mode := "buffered"
			if stream {
				mode = "streaming"
			}
			t.Run(api+"/"+mode, func(t *testing.T) {
				var err error
				if stream {
					_, err = ExecuteStream(context.Background(), ep, nil, io.Discard, true)
				} else {
					_, err = Execute(context.Background(), ep, nil)
				}
				if err == nil || !strings.Contains(err.Error(), "307 Temporary Redirect") || !strings.Contains(err.Error(), target.URL) {
					t.Errorf("error = %v, want 307 Temporary Redirect with target %s", err, target.URL)
				}
			})
		}
	}
}

func TestBuildRequestRejectsManagedConfigFields(t *testing.T) {
	for _, field := range []string{"model", "messages", "input", "stream"} {
		t.Run(field, func(t *testing.T) {
			p := &Prompt{}
			p.Frontmatter.Config = map[string]any{field: true}
			_, err := BuildRequest(p, &Endpoint{Model: "m"}, nil)
			if err == nil || !strings.Contains(err.Error(), `config field "`+field+`"`) {
				t.Fatalf("got err %v", err)
			}
		})
	}
}

func TestBuildRequestOutputSchema(t *testing.T) {
	schema := map[string]any{"type": "object"}
	p := &Prompt{}
	p.Frontmatter.Output.Schema = schema // format unset: schema implies json

	body, err := BuildRequest(p, &Endpoint{Model: "m"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"type":        "json_schema",
		"json_schema": map[string]any{"name": "output", "schema": schema},
	}
	if !reflect.DeepEqual(body["response_format"], want) {
		t.Errorf("response_format = %#v, want %#v", body["response_format"], want)
	}
}

func TestBuildRequestOutputConfig(t *testing.T) {
	schema := map[string]any{"type": "object"}

	t.Run("rejects text with a schema", func(t *testing.T) {
		p := &Prompt{}
		p.Frontmatter.Output.Format = "text"
		p.Frontmatter.Output.Schema = schema
		_, err := BuildRequest(p, &Endpoint{Model: "m"}, nil)
		if err == nil || !strings.Contains(err.Error(), "output.format: text cannot be used with output.schema") {
			t.Fatalf("got err %v", err)
		}
	})

	t.Run("rejects native format collisions", func(t *testing.T) {
		tests := []struct {
			name   string
			api    string
			config map[string]any
			field  string
		}{
			{
				name:   "chat completions",
				config: map[string]any{"response_format": map[string]any{"type": "json_object"}},
				field:  "response_format",
			},
			{
				name:   "responses",
				api:    apiResponses,
				config: map[string]any{"text": map[string]any{"format": map[string]any{"type": "json_object"}}},
				field:  "text.format",
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				p := &Prompt{}
				p.Frontmatter.Config = tt.config
				p.Frontmatter.Output.Schema = schema
				ep := &Endpoint{Model: "m", ProviderConfig: ProviderConfig{API: tt.api}}
				_, err := BuildRequest(p, ep, nil)
				if err == nil || !strings.Contains(err.Error(), `config field "`+tt.field+`" conflicts with output`) {
					t.Fatalf("got err %v", err)
				}
			})
		}
	})

	t.Run("merges responses text options", func(t *testing.T) {
		configuredText := map[string]any{"verbosity": "low"}
		p := &Prompt{}
		p.Frontmatter.Config = map[string]any{"text": configuredText}
		p.Frontmatter.Output.Schema = schema
		ep := &Endpoint{Model: "m", ProviderConfig: ProviderConfig{API: apiResponses}}
		body, err := BuildRequest(p, ep, nil)
		if err != nil {
			t.Fatal(err)
		}
		text, ok := body["text"].(map[string]any)
		if !ok {
			t.Fatalf("text = %#v", body["text"])
		}
		if text["verbosity"] != "low" || text["format"] == nil {
			t.Errorf("text = %#v", text)
		}
		if _, mutated := configuredText["format"]; mutated {
			t.Error("BuildRequest mutated frontmatter config")
		}
	})

	t.Run("allows native formats without output", func(t *testing.T) {
		p := &Prompt{}
		responseFormat := map[string]any{"type": "json_object"}
		p.Frontmatter.Config = map[string]any{"response_format": responseFormat}
		body, err := BuildRequest(p, &Endpoint{Model: "m"}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(body["response_format"], responseFormat) {
			t.Errorf("response_format = %#v", body["response_format"])
		}

		p = &Prompt{}
		text := map[string]any{"format": map[string]any{"type": "json_object"}}
		p.Frontmatter.Config = map[string]any{"text": text}
		ep := &Endpoint{Model: "m", ProviderConfig: ProviderConfig{API: apiResponses}}
		body, err = BuildRequest(p, ep, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(body["text"], text) {
			t.Errorf("text = %#v", body["text"])
		}
	})
}

func TestBuildResponsesRequest(t *testing.T) {
	schema := map[string]any{"type": "object"}
	p := &Prompt{}
	p.Frontmatter.Config = map[string]any{
		"temperature":       0.2,
		"top_p":             0.8,
		"max_output_tokens": 250,
	}
	p.Frontmatter.Output.Schema = schema
	ep := &Endpoint{Model: "gpt-5", ProviderConfig: ProviderConfig{API: apiResponses}}

	body, err := BuildRequest(p, ep, []Message{
		{Role: "system", Content: "Be concise."},
		{Role: "user", parts: []messagePart{{text: "Describe"}, {media: "https://x.test/image.png"}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"model": "gpt-5",
		"input": []any{
			map[string]any{"role": "system", "content": "Be concise."},
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "input_text", "text": "Describe"},
				map[string]any{"type": "input_image", "image_url": "https://x.test/image.png"},
			}},
		},
		"temperature":       0.2,
		"top_p":             0.8,
		"max_output_tokens": 250,
		"text": map[string]any{"format": map[string]any{
			"type": "json_schema", "name": "output", "schema": schema,
		}},
	}
	if !reflect.DeepEqual(body, want) {
		t.Errorf("body = %#v, want %#v", body, want)
	}
}

func TestMessageContent(t *testing.T) {
	imgPath := filepath.Join(t.TempDir(), "pic.jpg")
	// The .jpg extension resolves the MIME type; magic bytes guard the
	// sniffing fallback in case the extension table ever misses.
	if err := os.WriteFile(imgPath, []byte("\xff\xd8\xff\xe0fake"), 0o644); err != nil {
		t.Fatal(err)
	}
	wantDataURL := "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString([]byte("\xff\xd8\xff\xe0fake"))

	t.Run("plain text stays a string", func(t *testing.T) {
		got, err := messageContent(Message{Content: "just text"}, apiChatCompletions)
		if err != nil {
			t.Fatal(err)
		}
		if got != "just text" {
			t.Errorf("content = %#v", got)
		}
	})

	t.Run("local file embeds as data url", func(t *testing.T) {
		got, err := messageContent(Message{parts: []messagePart{{text: "Describe this:"}, {media: imgPath}, {text: "briefly"}}}, apiChatCompletions)
		if err != nil {
			t.Fatal(err)
		}
		want := []any{
			map[string]any{"type": "text", "text": "Describe this:"},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": wantDataURL}},
			map[string]any{"type": "text", "text": "briefly"},
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("parts = %#v, want %#v", got, want)
		}
	})

	t.Run("remote and data urls pass through", func(t *testing.T) {
		got, err := messageContent(Message{parts: []messagePart{{media: "https://x.test/a.png"}}}, apiChatCompletions)
		if err != nil {
			t.Fatal(err)
		}
		parts := got.([]any)
		url := parts[0].(map[string]any)["image_url"].(map[string]any)["url"]
		if url != "https://x.test/a.png" {
			t.Errorf("url = %v", url)
		}
	})

	t.Run("tilde expands to home", func(t *testing.T) {
		home, err := os.UserHomeDir()
		if err != nil {
			t.Skip("no home dir")
		}
		// The error names the path actually tried, proving expansion.
		_, err = mediaPart("~/dotprompt-cli-missing.jpg", apiChatCompletions)
		want := filepath.Join(home, "dotprompt-cli-missing.jpg")
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("got err %v, want it to reference %q", err, want)
		}
	})

	t.Run("missing file errors", func(t *testing.T) {
		_, err := messageContent(Message{parts: []messagePart{{media: "nope.jpg"}}}, apiChatCompletions)
		if err == nil || !strings.Contains(err.Error(), "nope.jpg") {
			t.Fatalf("got err %v", err)
		}
	})

	t.Run("pdf becomes a file part", func(t *testing.T) {
		pdfPath := filepath.Join(t.TempDir(), "doc.pdf")
		if err := os.WriteFile(pdfPath, []byte("%PDF-1.4 fake"), 0o644); err != nil {
			t.Fatal(err)
		}
		got, err := mediaPart(pdfPath, apiChatCompletions)
		if err != nil {
			t.Fatal(err)
		}
		want := map[string]any{
			"type": "file",
			"file": map[string]any{
				"filename":  "doc.pdf",
				"file_data": "data:application/pdf;base64," + base64.StdEncoding.EncodeToString([]byte("%PDF-1.4 fake")),
			},
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("part = %#v, want %#v", got, want)
		}
	})

	t.Run("audio becomes an API-specific input_audio part", func(t *testing.T) {
		for _, clip := range []struct{ ext, mime, data string }{
			{"wav", "audio/wav", "RIFFfakeWAVE"},
			{"mp3", "audio/mpeg", "ID3fake"},
		} {
			t.Run(clip.ext, func(t *testing.T) {
				path := filepath.Join(t.TempDir(), "clip."+clip.ext)
				if err := os.WriteFile(path, []byte(clip.data), 0o644); err != nil {
					t.Fatal(err)
				}
				data := base64.StdEncoding.EncodeToString([]byte(clip.data))
				for _, tc := range []struct {
					api  string
					want map[string]any
				}{
					{apiChatCompletions, map[string]any{
						"type":        "input_audio",
						"input_audio": map[string]any{"data": data, "format": clip.ext},
					}},
					{apiResponses, map[string]any{
						"type":      "input_audio",
						"audio_url": "data:" + clip.mime + ";base64," + data,
					}},
				} {
					got, err := mediaPart(path, tc.api)
					if err != nil {
						t.Fatal(err)
					}
					if !reflect.DeepEqual(got, tc.want) {
						t.Errorf("%s part = %#v, want %#v", tc.api, got, tc.want)
					}
				}
			})
		}
	})

	t.Run("non-base64 data url errors", func(t *testing.T) {
		_, err := mediaPart("data:text/plain,hello", apiChatCompletions)
		if err == nil || !strings.Contains(err.Error(), "base64") {
			t.Fatalf("got err %v", err)
		}
	})

	t.Run("data url is shaped by its mime type", func(t *testing.T) {
		got, err := mediaPart("data:application/pdf;base64,Zm9v", apiChatCompletions)
		if err != nil {
			t.Fatal(err)
		}
		file := got["file"].(map[string]any)
		if got["type"] != "file" || file["file_data"] != "data:application/pdf;base64,Zm9v" {
			t.Errorf("part = %#v", got)
		}
	})
}

func TestResponsesFileContent(t *testing.T) {
	pdfPath := filepath.Join(t.TempDir(), "doc.pdf")
	if err := os.WriteFile(pdfPath, []byte("%PDF-1.4 fake"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := messageContent(Message{parts: []messagePart{{text: "Read"}, {media: pdfPath}}}, apiResponses)
	if err != nil {
		t.Fatal(err)
	}
	want := []any{
		map[string]any{"type": "input_text", "text": "Read"},
		map[string]any{
			"type":      "input_file",
			"filename":  "doc.pdf",
			"file_data": "data:application/pdf;base64," + base64.StdEncoding.EncodeToString([]byte("%PDF-1.4 fake")),
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("parts = %#v, want %#v", got, want)
	}
}

func TestBuildRequestInvalidOutputFormat(t *testing.T) {
	p := &Prompt{}
	p.Frontmatter.Output.Format = "xml"
	_, err := BuildRequest(p, &Endpoint{Model: "m"}, nil)
	if err == nil || !strings.Contains(err.Error(), "unsupported output format") {
		t.Fatalf("got err %v", err)
	}
}

func TestExecute(t *testing.T) {
	var gotAuth, gotHeader, gotURI string
	var gotBody map[string]any
	// TLS server with a self-signed cert exercises InsecureSkipVerify too.
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		gotHeader = r.Header.Get("X-Test")
		gotURI = r.RequestURI
		json.NewDecoder(r.Body).Decode(&gotBody)
		w.Header().Set("Content-Type", "application/json")
		// The inconsistent reported total proves that metrics normalize it
		// from prompt plus completion tokens.
		w.Write([]byte(`{
			"id":"chatcmpl-test",
			"model":"utility",
			"choices":[
				{"index":1,"message":{"role":"assistant","content":"other"},"finish_reason":"length"},
				{"index":0,"message":{"role":"assistant","content":"pong","refusal":null}}
			],
			"usage":{
				"prompt_tokens":2,
				"completion_tokens":1,
				"total_tokens":99,
				"prompt_tokens_details":{"cached_tokens":0},
				"completion_tokens_details":{"reasoning_tokens":0},
				"cost":0.001
			}
		}`))
	}))
	defer server.Close()

	ep := &Endpoint{
		Provider: "test",
		Model:    "utility",
		ProviderConfig: ProviderConfig{
			BaseURL:            server.URL + "/proxy%2Froute/v1/?api-version=fixture&tag=a%2fb",
			APIKey:             "sk-test",
			Headers:            map[string]string{"X-Test": "yes"},
			InsecureSkipVerify: true,
		},
	}
	body := map[string]any{"model": "utility", "messages": []any{map[string]any{"role": "user", "content": "ping"}}}

	result, err := Execute(context.Background(), ep, body)
	if err != nil {
		t.Fatal(err)
	}
	if result.Text != "pong" {
		t.Errorf("text = %q", result.Text)
	}
	if want := "/proxy%2Froute/v1/chat/completions?api-version=fixture&tag=a%2fb"; gotURI != want {
		t.Errorf("request URI = %q, want %q", gotURI, want)
	}
	if gotAuth != "Bearer sk-test" {
		t.Errorf("auth = %q", gotAuth)
	}
	if gotHeader != "yes" {
		t.Errorf("X-Test = %q", gotHeader)
	}
	if gotBody["model"] != "utility" {
		t.Errorf("body model = %v", gotBody["model"])
	}
	metrics := result.Metrics
	if metrics.RequestID != "chatcmpl-test" || metrics.Model != "utility" {
		t.Errorf("response identifiers = %q, %q", metrics.RequestID, metrics.Model)
	}
	if metrics.PromptTokens == nil || *metrics.PromptTokens != 2 ||
		metrics.CompletionTokens == nil || *metrics.CompletionTokens != 1 ||
		metrics.TotalTokens == nil || *metrics.TotalTokens != 3 {
		t.Errorf("token metrics = %+v", metrics)
	}
	if metrics.ReasoningTokens == nil || *metrics.ReasoningTokens != 0 {
		t.Errorf("reasoning tokens = %v, want supported zero", metrics.ReasoningTokens)
	}
	if metrics.CachedPromptTokens == nil || *metrics.CachedPromptTokens != 0 {
		t.Errorf("cached prompt tokens = %v, want supported zero", metrics.CachedPromptTokens)
	}
	if metrics.CostUSD == nil || *metrics.CostUSD != 0.001 {
		t.Errorf("cost = %v", metrics.CostUSD)
	}
	if metrics.TotalMilliseconds < 0 || metrics.TokensPerSecond == nil {
		t.Errorf("timing metrics = %+v", metrics)
	}
}

func TestExecuteResponses(t *testing.T) {
	var gotPath string
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{
			"id":"resp-test",
			"model":"gpt-5",
			"status":"completed",
			"output":[
				{"type":"reasoning"},
				{"type":"message","content":[
					{"type":"output_text","text":"hel"},
					{"type":"output_text","text":"lo"}
				]}
			],
			"usage":{
				"input_tokens":4,
				"input_tokens_details":{"cached_tokens":2},
				"output_tokens":3,
				"output_tokens_details":{"reasoning_tokens":1}
			}
		}`)
	}))
	defer server.Close()

	ep := &Endpoint{
		Provider: "openai",
		Model:    "gpt-5",
		ProviderConfig: ProviderConfig{
			API:     apiResponses,
			BaseURL: server.URL + "/v1/",
		},
	}
	result, err := Execute(context.Background(), ep, map[string]any{
		"model": "gpt-5", "input": "ping",
	})
	if err != nil {
		t.Fatal(err)
	}
	if gotPath != "/v1/responses" {
		t.Errorf("path = %q", gotPath)
	}
	if gotBody["input"] != "ping" {
		t.Errorf("input = %#v", gotBody["input"])
	}
	if result.Text != "hello" {
		t.Errorf("text = %q", result.Text)
	}
	metrics := result.Metrics
	if metrics.RequestID != "resp-test" || metrics.Model != "gpt-5" ||
		metrics.PromptTokens == nil || *metrics.PromptTokens != 4 ||
		metrics.CachedPromptTokens == nil || *metrics.CachedPromptTokens != 2 ||
		metrics.CompletionTokens == nil || *metrics.CompletionTokens != 3 ||
		metrics.ReasoningTokens == nil || *metrics.ReasoningTokens != 1 ||
		metrics.TotalTokens == nil || *metrics.TotalTokens != 7 {
		t.Errorf("metrics = %+v", metrics)
	}
}

func TestExecuteResponsesOutcomes(t *testing.T) {
	tests := []struct {
		name     string
		response string
		wantErr  string
	}{
		{
			name: "incomplete",
			response: `{
				"status":"incomplete",
				"incomplete_details":{"reason":"max_output_tokens"},
				"output":[{"type":"message","content":[{"type":"output_text","text":"partial"}]}]
			}`,
			wantErr: "response incomplete: max_output_tokens",
		},
		{
			name: "refusal",
			response: `{
				"status":"completed",
				"output":[{"type":"message","content":[{"type":"refusal","refusal":"I cannot help with that."}]}]
			}`,
			wantErr: "model refused: I cannot help with that.",
		},
		{
			name:     "failed without error details",
			response: `{"status":"failed"}`,
			wantErr:  "response failed",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				io.WriteString(w, tt.response)
			}))
			defer server.Close()

			ep := &Endpoint{
				Provider:       "openai",
				ProviderConfig: ProviderConfig{API: apiResponses, BaseURL: server.URL},
			}
			_, err := Execute(context.Background(), ep, map[string]any{})
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("error = %v, want it to contain %q", err, tt.wantErr)
			}
		})
	}
}

func TestExecuteStream(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: {\"id\":\"chatcmpl-stream\",\"model\":\"utility\",\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n")
		io.WriteString(w, `data: {"choices":[{"index":1,"delta":{"content":"ot"},"finish_reason":"content_filter"},{"index":0,"delta":{"content":"hel","refusal":null}}]}`+"\n\n")
		io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"}},{\"index\":1,\"delta\":{\"content\":\"her\"}}]}\n\n")
		io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"finish_reason\":\"stop\"}]}\n\n")
		io.WriteString(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2,\"total_tokens\":6,\"prompt_tokens_details\":{\"cached_tokens\":2},\"completion_tokens_details\":{\"reasoning_tokens\":1},\"cost\":0}}\n\n")
	}))
	defer server.Close()

	ep := &Endpoint{Provider: "test", ProviderConfig: ProviderConfig{BaseURL: server.URL}}
	var output strings.Builder
	result, err := ExecuteStream(context.Background(), ep, map[string]any{"model": "utility"}, &output, true)
	if err != nil {
		t.Fatal(err)
	}
	if result.Text != "hello" || output.String() != "hello" {
		t.Errorf("result text = %q, streamed output = %q", result.Text, output.String())
	}
	if gotBody["stream"] != true {
		t.Errorf("stream = %v", gotBody["stream"])
	}
	streamOptions, _ := gotBody["stream_options"].(map[string]any)
	if streamOptions["include_usage"] != true {
		t.Errorf("stream_options = %#v", streamOptions)
	}
	metrics := result.Metrics
	if metrics.RequestID != "chatcmpl-stream" || metrics.Model != "utility" {
		t.Errorf("response identifiers = %q, %q", metrics.RequestID, metrics.Model)
	}
	if metrics.TTFTMilliseconds == nil || *metrics.TTFTMilliseconds > metrics.TotalMilliseconds {
		t.Errorf("timing metrics = %+v", metrics)
	}
	if metrics.ReasoningTokens == nil || *metrics.ReasoningTokens != 1 ||
		metrics.TotalTokens == nil || *metrics.TotalTokens != 6 {
		t.Errorf("token metrics = %+v", metrics)
	}
	if metrics.CachedPromptTokens == nil || *metrics.CachedPromptTokens != 2 ||
		metrics.CostUSD == nil || *metrics.CostUSD != 0 {
		t.Errorf("cache/cost metrics = %+v", metrics)
	}
}

func TestExecuteStreamEventFraming(t *testing.T) {
	for _, tc := range []struct {
		name, end, wantErr string
	}{
		{name: "blank line dispatches DONE", end: "\r\n\r\n"},
		{name: "EOF discards DONE with newline", end: "\n", wantErr: "stream ended before [DONE] or a finish reason"},
		{name: "EOF discards DONE without newline", wantErr: "stream ended before [DONE] or a finish reason"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				io.WriteString(w, "data: {\"choices\":[\r\n: keepalive\r\ndata: {\"delta\":{\"content\":\"hello\"}}]}\r\n\r\n")
				io.WriteString(w, "data: [DONE]"+tc.end)
			}))
			defer server.Close()

			ep := &Endpoint{Provider: "test", ProviderConfig: ProviderConfig{BaseURL: server.URL}}
			var output strings.Builder
			result, err := ExecuteStream(context.Background(), ep, map[string]any{}, &output, false)
			if tc.wantErr == "" {
				if err != nil || result.Text != "hello" {
					t.Fatalf("result = %q, error = %v", result.Text, err)
				}
			} else if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error = %v, want it to contain %q", err, tc.wantErr)
			}
			if output.String() != "hello" {
				t.Errorf("streamed output = %q, want hello", output.String())
			}
		})
	}
}

func TestExecuteResponsesStream(t *testing.T) {
	var gotPath string
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "event: response.created\n")
		io.WriteString(w, `data: {"type":"response.created","response":{"id":"resp-stream","model":"gpt-5"}}`+"\n\n")
		io.WriteString(w, `data: {"type":"response.output_text.delta","delta":"hel"}`+"\n\n")
		io.WriteString(w, `data: {"type":"response.output_text.delta","delta":"lo"}`+"\n\n")
		io.WriteString(w, `data: {"type":"response.completed","response":{"id":"resp-stream","model":"gpt-5","usage":{"input_tokens":4,"input_tokens_details":{"cached_tokens":2},"output_tokens":2,"output_tokens_details":{"reasoning_tokens":1}}}}`+"\n\n")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	defer server.Close()

	ep := &Endpoint{
		Provider:       "openai",
		ProviderConfig: ProviderConfig{API: apiResponses, BaseURL: server.URL + "/v1"},
	}
	var output strings.Builder
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	result, err := ExecuteStream(ctx, ep, map[string]any{"model": "gpt-5"}, &output, true)
	if err != nil {
		t.Fatal(err)
	}
	if gotPath != "/v1/responses" {
		t.Errorf("path = %q", gotPath)
	}
	if gotBody["stream"] != true {
		t.Errorf("stream = %#v", gotBody["stream"])
	}
	if _, exists := gotBody["stream_options"]; exists {
		t.Errorf("Responses request must not contain Chat Completions stream_options: %#v", gotBody)
	}
	if result.Text != "hello" || output.String() != "hello" {
		t.Errorf("result text = %q, streamed output = %q", result.Text, output.String())
	}
	metrics := result.Metrics
	if metrics.RequestID != "resp-stream" || metrics.Model != "gpt-5" ||
		metrics.CachedPromptTokens == nil || *metrics.CachedPromptTokens != 2 ||
		metrics.ReasoningTokens == nil || *metrics.ReasoningTokens != 1 ||
		metrics.TotalTokens == nil || *metrics.TotalTokens != 6 ||
		metrics.TTFTMilliseconds == nil {
		t.Errorf("metrics = %+v", metrics)
	}
}

func TestExecuteResponsesStreamOutcomes(t *testing.T) {
	tests := []struct {
		name       string
		events     string
		wantOutput string
		wantErr    string
	}{
		{
			name: "text only in final response",
			events: `data: {"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"output_text","text":"answer"}]}]}}

`,
			wantOutput: "answer",
		},
		{
			name: "final response repeats deltas",
			events: `data: {"type":"response.output_text.delta","delta":"answer"}

data: {"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"output_text","text":"answer"}]}]}}

`,
			wantOutput: "answer",
		},
		{
			name: "empty final output preserves deltas",
			events: `data: {"type":"response.output_text.delta","delta":"answer"}

data: {"type":"response.completed","response":{"output":[]}}

`,
			wantOutput: "answer",
		},
		{
			name: "final response adds missing text",
			events: `data: {"type":"response.output_text.delta","delta":"an"}

data: {"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"output_text","text":"answer"}]}]}}

`,
			wantOutput: "answer",
		},
		{
			name: "final response contradicts deltas",
			events: `data: {"type":"response.output_text.delta","delta":"partial"}

data: {"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"output_text","text":"answer"}]}]}}

`,
			wantOutput: "partial",
			wantErr:    "final response text does not match streamed text",
		},
		{
			name: "refusal only in final response",
			events: `data: {"type":"response.output_text.delta","delta":"partial"}

data: {"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"output_text","text":"partial answer"},{"type":"refusal","refusal":"I cannot help."}]}]}}

`,
			wantOutput: "partial",
			wantErr:    "model refused: I cannot help.",
		},
		{
			name: "completed without output text",
			events: `data: {"type":"response.completed","response":{"status":"completed","output":[{"type":"reasoning"}]}}

`,
			wantErr: "response contained no output text",
		},
		{
			name: "completed with empty output text in response",
			events: `data: {"type":"response.completed","response":{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":""}]}]}}

`,
		},
		{
			name: "completed with empty output text event",
			events: `data: {"type":"response.output_text.done","text":""}

data: {"type":"response.completed"}

`,
		},
		{
			name: "completed with empty content part event",
			events: `data: {"type":"response.content_part.added","part":{"type":"output_text","text":""}}

data: {"type":"response.completed"}

`,
		},
		{
			name: "incomplete",
			events: `data: {"type":"response.output_text.delta","delta":"partial"}

data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}

`,
			wantOutput: "partial",
			wantErr:    "response incomplete: max_output_tokens",
		},
		{
			name: "refusal",
			events: `data: {"type":"response.refusal.delta","delta":"I cannot "}

data: {"type":"response.refusal.delta","delta":"help."}

data: {"type":"response.refusal.done","refusal":"I cannot help with that."}

data: {"type":"response.completed","response":{"status":"completed"}}

`,
			wantErr: "model refused: I cannot help with that.",
		},
		{
			name: "eof before terminal event",
			events: `data: {"type":"response.output_text.delta","delta":"partial"}

`,
			wantOutput: "partial",
			wantErr:    "stream ended before terminal response event",
		},
		{
			name: "failed without error details",
			events: `data: {"type":"response.failed","response":{"status":"failed"}}

`,
			wantErr: "response failed",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				io.WriteString(w, tt.events)
			}))
			defer server.Close()

			ep := &Endpoint{
				Provider:       "openai",
				ProviderConfig: ProviderConfig{API: apiResponses, BaseURL: server.URL},
			}
			var output strings.Builder
			result, err := ExecuteStream(context.Background(), ep, map[string]any{}, &output, true)
			if tt.wantErr == "" {
				if err != nil || result.Text != tt.wantOutput {
					t.Fatalf("result = %+v, error = %v", result, err)
				}
				if (result.Metrics.TTFTMilliseconds != nil) != (tt.wantOutput != "") {
					t.Errorf("TTFT presence does not match streamed text: %+v", result.Metrics)
				}
			} else if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("error = %v, want it to contain %q", err, tt.wantErr)
			}
			if output.String() != tt.wantOutput {
				t.Errorf("streamed output = %q, want %q", output.String(), tt.wantOutput)
			}
		})
	}
}

func TestEnableStreamingPreservesOptions(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts map[string]any
		want bool
	}{
		{name: "default", opts: map[string]any{"continuous_usage_stats": true}, want: true},
		{name: "explicit false", opts: map[string]any{"continuous_usage_stats": true, "include_usage": false}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := map[string]any{"stream_options": tc.opts}
			before, set := tc.opts["include_usage"]
			streamBody := enableStreaming(&Endpoint{}, body, true)
			got := streamBody["stream_options"].(map[string]any)
			if got["continuous_usage_stats"] != true || got["include_usage"] != tc.want {
				t.Errorf("stream_options = %#v", got)
			}
			if after, ok := tc.opts["include_usage"]; after != before || ok != set {
				t.Error("enableStreaming mutated the original request")
			}
		})
	}
}

func TestMetricsNullUnsupportedFields(t *testing.T) {
	metrics := executionMetrics("", "", nil, 10, nil)
	raw, err := json.Marshal(metrics)
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{
		"prompt_tokens", "cached_prompt_tokens", "completion_tokens",
		"reasoning_tokens", "total_tokens", "ttft_ms", "tokens_per_second", "cost_usd",
	} {
		if value, exists := got[field]; !exists || value != nil {
			t.Errorf("unsupported field %q = %#v, want null in %s", field, value, raw)
		}
	}
	if _, exists := got["total_time_ms"]; !exists {
		t.Errorf("local total time missing from %s", raw)
	}
}

func TestExecuteErrorResponse(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		w.Write([]byte(`{"error":{"message":"bad key"}}`))
	}))
	defer server.Close()

	ep := &Endpoint{Provider: "test", ProviderConfig: ProviderConfig{BaseURL: server.URL}}
	_, err := Execute(context.Background(), ep, map[string]any{})
	if err == nil || !strings.Contains(err.Error(), "bad key") {
		t.Fatalf("got err %v, want provider error message", err)
	}
}
