package main

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestBuildRequest(t *testing.T) {
	p := &Prompt{}
	p.Frontmatter.Config = map[string]any{
		"temperature":     0.5,
		"topP":            0.9,
		"maxOutputTokens": 100,
		"stopSequences":   []any{"END", "STOP"},
	}
	p.Frontmatter.Output.Format = "json"
	messages := []Message{{Role: "user", Content: "hi"}}

	req, err := BuildRequest(p, "utility", messages)
	if err != nil {
		t.Fatal(err)
	}
	if req.Model != "utility" {
		t.Errorf("model = %q", req.Model)
	}
	if req.Temperature != 0.5 || req.TopP != 0.9 || req.MaxTokens != 100 {
		t.Errorf("config mapping: temp=%v topP=%v max=%v", req.Temperature, req.TopP, req.MaxTokens)
	}
	if len(req.Stop) != 2 || req.Stop[0] != "END" {
		t.Errorf("stop = %v", req.Stop)
	}
	if req.ResponseFormat == nil || req.ResponseFormat.Type != "json_object" {
		t.Errorf("response_format = %v", req.ResponseFormat)
	}
	if len(req.Messages) != 1 || req.Messages[0].Content != "hi" {
		t.Errorf("messages = %v", req.Messages)
	}
}

func TestBuildRequestTemperatureZero(t *testing.T) {
	p := &Prompt{}
	p.Frontmatter.Config = map[string]any{"temperature": 0}
	req, err := BuildRequest(p, "m", []Message{{Role: "user", Content: "hi"}})
	if err != nil {
		t.Fatal(err)
	}
	if req.Temperature != math.SmallestNonzeroFloat32 {
		t.Errorf("temperature = %v, want sentinel for explicit zero", req.Temperature)
	}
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
	var gotAuth, gotHeader string
	var gotBody map[string]any
	// TLS server with a self-signed cert exercises InsecureSkipVerify too.
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		gotHeader = r.Header.Get("X-Test")
		json.NewDecoder(r.Body).Decode(&gotBody)
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"pong"}}]}`))
	}))
	defer server.Close()

	ep := &Endpoint{
		Provider: "test",
		Model:    "utility",
		ProviderConfig: ProviderConfig{
			BaseURL:            server.URL + "/v1",
			APIKey:             "sk-test",
			Headers:            map[string]string{"X-Test": "yes"},
			InsecureSkipVerify: true,
		},
	}
	p := &Prompt{}
	req, err := BuildRequest(p, ep.Model, []Message{{Role: "user", Content: "ping"}})
	if err != nil {
		t.Fatal(err)
	}

	text, err := Execute(context.Background(), ep, req)
	if err != nil {
		t.Fatal(err)
	}
	if text != "pong" {
		t.Errorf("text = %q", text)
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
