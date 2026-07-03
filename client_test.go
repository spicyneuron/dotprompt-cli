package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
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

	body, err := BuildRequest(p, "utility", []Message{{Role: "user", Content: "hi"}})
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"model":           "utility",
		"messages":        []any{map[string]any{"role": "user", "content": "hi"}},
		"temperature":     0.5,
		"top_p":           0.9,
		"top_k":           40,
		"max_tokens":      100,
		"stop":            []any{"END"},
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
	body, err := BuildRequest(p, "m", nil)
	if err != nil {
		t.Fatal(err)
	}
	payload, _ := json.Marshal(body)
	if !strings.Contains(string(payload), `"temperature":0`) {
		t.Errorf("explicit temperature 0 missing from wire payload: %s", payload)
	}
}

func TestBuildRequestOutputSchema(t *testing.T) {
	schema := map[string]any{"type": "object"}
	p := &Prompt{}
	p.Frontmatter.Output.Schema = schema // format unset: schema implies json

	body, err := BuildRequest(p, "m", nil)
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

func TestMessageContent(t *testing.T) {
	imgPath := filepath.Join(t.TempDir(), "pic.jpg")
	// The .jpg extension resolves the MIME type; magic bytes guard the
	// sniffing fallback in case the extension table ever misses.
	if err := os.WriteFile(imgPath, []byte("\xff\xd8\xff\xe0fake"), 0o644); err != nil {
		t.Fatal(err)
	}
	wantDataURL := "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString([]byte("\xff\xd8\xff\xe0fake"))

	t.Run("plain text stays a string", func(t *testing.T) {
		got, err := messageContent("just text")
		if err != nil {
			t.Fatal(err)
		}
		if got != "just text" {
			t.Errorf("content = %#v", got)
		}
	})

	t.Run("local file embeds as data url", func(t *testing.T) {
		got, err := messageContent("Describe this: <<<dotprompt:media:" + imgPath + ">>> briefly")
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
		got, err := messageContent("<<<dotprompt:media:https://x.test/a.png>>>")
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
		_, err = mediaPart("~/dotprompt-cli-missing.jpg")
		want := filepath.Join(home, "dotprompt-cli-missing.jpg")
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("got err %v, want it to reference %q", err, want)
		}
	})

	t.Run("missing file errors", func(t *testing.T) {
		_, err := messageContent("<<<dotprompt:media:nope.jpg>>>")
		if err == nil || !strings.Contains(err.Error(), "nope.jpg") {
			t.Fatalf("got err %v", err)
		}
	})

	t.Run("pdf becomes a file part", func(t *testing.T) {
		pdfPath := filepath.Join(t.TempDir(), "doc.pdf")
		if err := os.WriteFile(pdfPath, []byte("%PDF-1.4 fake"), 0o644); err != nil {
			t.Fatal(err)
		}
		got, err := mediaPart(pdfPath)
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
		got, err := mediaPart(mp3Path)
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
		_, err := mediaPart("data:text/plain,hello")
		if err == nil || !strings.Contains(err.Error(), "base64") {
			t.Fatalf("got err %v", err)
		}
	})

	t.Run("data url is shaped by its mime type", func(t *testing.T) {
		got, err := mediaPart("data:application/pdf;base64,Zm9v")
		if err != nil {
			t.Fatal(err)
		}
		file := got["file"].(map[string]any)
		if got["type"] != "file" || file["file_data"] != "data:application/pdf;base64,Zm9v" {
			t.Errorf("part = %#v", got)
		}
	})
}

func TestBuildRequestInvalidOutputFormat(t *testing.T) {
	p := &Prompt{}
	p.Frontmatter.Output.Format = "xml"
	_, err := BuildRequest(p, "m", nil)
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
		w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"pong"}}]}`))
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

	text, err := Execute(context.Background(), ep, body)
	if err != nil {
		t.Fatal(err)
	}
	if text != "pong" {
		t.Errorf("text = %q", text)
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
