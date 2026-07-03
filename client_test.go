package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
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
		"messages":        []Message{{Role: "user", Content: "hi"}},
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
	body := map[string]any{"model": "utility", "messages": []Message{{Role: "user", Content: "ping"}}}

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
