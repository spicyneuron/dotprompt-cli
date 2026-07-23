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
		{Role: "user", Content: "Describe <<<dotprompt:media:https://x.test/image.png>>>"},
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
		got, err := messageContent("just text", apiChatCompletions)
		if err != nil {
			t.Fatal(err)
		}
		if got != "just text" {
			t.Errorf("content = %#v", got)
		}
	})

	t.Run("local file embeds as data url", func(t *testing.T) {
		got, err := messageContent("Describe this: <<<dotprompt:media:"+imgPath+">>> briefly", apiChatCompletions)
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
		got, err := messageContent("<<<dotprompt:media:https://x.test/a.png>>>", apiChatCompletions)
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
		_, err := messageContent("<<<dotprompt:media:nope.jpg>>>", apiChatCompletions)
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

	t.Run("audio becomes an input_audio part", func(t *testing.T) {
		mp3Path := filepath.Join(t.TempDir(), "clip.mp3")
		if err := os.WriteFile(mp3Path, []byte("ID3fake"), 0o644); err != nil {
			t.Fatal(err)
		}
		got, err := mediaPart(mp3Path, apiChatCompletions)
		if err != nil {
			t.Fatal(err)
		}
		want := map[string]any{
			"type": "input_audio",
			"input_audio": map[string]any{
				"data":   base64.StdEncoding.EncodeToString([]byte("ID3fake")),
				"format": "mp3",
			},
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("part = %#v, want %#v", got, want)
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
	got, err := messageContent("Read <<<dotprompt:media:"+pdfPath+">>>", apiResponses)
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
	var gotAuth, gotHeader, gotPath string
	var gotBody map[string]any
	// TLS server with a self-signed cert exercises InsecureSkipVerify too.
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		gotHeader = r.Header.Get("X-Test")
		gotPath = r.URL.Path
		json.NewDecoder(r.Body).Decode(&gotBody)
		w.Header().Set("Content-Type", "application/json")
		// The inconsistent reported total proves that metrics normalize it
		// from prompt plus completion tokens.
		w.Write([]byte(`{
			"id":"chatcmpl-test",
			"model":"utility",
			"choices":[{"message":{"role":"assistant","content":"pong"}}],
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
			BaseURL:            server.URL + "/v1/", // trailing slash is tolerated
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
	if gotPath != "/v1/chat/completions" {
		t.Errorf("path = %q", gotPath)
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
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\n\n")
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n")
		io.WriteString(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2,\"total_tokens\":6,\"prompt_tokens_details\":{\"cached_tokens\":2},\"completion_tokens_details\":{\"reasoning_tokens\":1},\"cost\":0}}\n\n")
		io.WriteString(w, "data: [DONE]\n\n")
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
	}))
	defer server.Close()

	ep := &Endpoint{
		Provider:       "openai",
		ProviderConfig: ProviderConfig{API: apiResponses, BaseURL: server.URL + "/v1"},
	}
	var output strings.Builder
	result, err := ExecuteStream(context.Background(), ep, map[string]any{"model": "gpt-5"}, &output, true)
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
			_, err := ExecuteStream(context.Background(), ep, map[string]any{}, &output, true)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("error = %v, want it to contain %q", err, tt.wantErr)
			}
			if output.String() != tt.wantOutput {
				t.Errorf("streamed output = %q, want %q", output.String(), tt.wantOutput)
			}
		})
	}
}

func TestEnableStreamingPreservesOptions(t *testing.T) {
	originalOptions := map[string]any{"continuous_usage_stats": true}
	body := map[string]any{"stream_options": originalOptions}
	streamBody := enableStreaming(&Endpoint{}, body, true)
	got := streamBody["stream_options"].(map[string]any)
	if got["continuous_usage_stats"] != true || got["include_usage"] != true {
		t.Errorf("stream_options = %#v", got)
	}
	if _, changed := originalOptions["include_usage"]; changed {
		t.Error("enableStreaming mutated the original request")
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
