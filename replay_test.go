package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
)

func TestRunChatReplay(t *testing.T) {
	for _, tc := range []struct {
		name, model, wantAssistant string
	}{
		{"same endpoint", "origin/first", `{"role":"assistant","content":"Draft","reasoning_content":"hidden","reasoning_details":[{"id":9007199254740993},null,{"id":2}],"extension":"private"}`},
		{"different provider", "other/first", `{"role":"assistant","content":"Draft"}`},
		{"different model", "origin/next", `{"role":"assistant","content":"Draft"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			requests := make(chan []json.RawMessage, 2)
			handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body struct{ Messages []json.RawMessage }
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				requests <- body.Messages
				if len(body.Messages) == 1 {
					io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":"Draft","reasoning_content":"hidden","reasoning_details":[{"id":9007199254740993},null,{"id":2}],"extension":"private"}}]}`)
					return
				}
				io.WriteString(w, `{"choices":[{"message":{"content":"Revised"}}]}`)
			})
			origin := httptest.NewServer(handler)
			defer origin.Close()
			cfg := &Config{DefaultModel: "origin/first", Providers: map[string]ProviderConfig{
				"origin": {BaseURL: origin.URL},
				"other":  {BaseURL: origin.URL},
			}}
			opts := &options{jsonOutput: true, promptPaths: []string{
				writePrompt(t, "Write a draft."),
				writePrompt(t, "---\nmodel: "+tc.model+"\n---\n{{history}}\nRevise it."),
			}}
			var out bytes.Buffer
			if err := runChat(opts, cfg, "", nil, &out); err != nil {
				t.Fatal(err)
			}
			if len(requests) != 2 {
				t.Fatalf("got %d requests, want 2", len(requests))
			}
			<-requests
			got, err := json.Marshal(<-requests)
			if err != nil {
				t.Fatal(err)
			}
			checkReplayJSON(t, got, `[{"role":"user","content":"Write a draft."},`+
				tc.wantAssistant+`,{"role":"user","content":"Revise it."}]`)
			for _, hidden := range []string{"hidden", "reasoning_details", "private"} {
				if strings.Contains(out.String(), hidden) {
					t.Errorf("JSONL leaked %q", hidden)
				}
			}
		})
	}
}

func TestStreamReplay(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, `data: {"choices":[{"index":1,"delta":{"reasoning_content":"wrong"}},{"index":0,"delta":{"reasoning_content":"hid","reasoning_details":[{"id":1},{"id":2}],"opaque":{"id":3},"empty":null}}]}

data: {"choices":[{"index":0,"delta":{"reasoning_content":"den","reasoning_details":[{"id":4}],"content":"Draft"}}]}

data: {"choices":[{"index":0,"delta":{"reasoning_content":null},"finish_reason":"stop"}]}

data: [DONE]

`)
	}))
	defer server.Close()
	ep := &Endpoint{Provider: "test", ProviderConfig: ProviderConfig{BaseURL: server.URL}}
	var out bytes.Buffer
	result, err := ExecuteStream(context.Background(), ep, nil, &out, false)
	if err != nil {
		t.Fatal(err)
	}
	if out.String() != "Draft" || result.Text != "Draft" {
		t.Fatalf("stream output = %q, result text = %q", out.String(), result.Text)
	}
	body, err := BuildRequest(&Prompt{}, ep, []Message{result.historyMessage()})
	if err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(body["messages"])
	if err != nil {
		t.Fatal(err)
	}
	checkReplayJSON(t, raw, `[{"role":"assistant","content":"Draft","reasoning_content":"hidden","reasoning_details":[{"id":1},{"id":2},{"id":4}],"opaque":{"id":3},"empty":null}]`)
	other := *ep
	other.BaseURL += "/other"
	checkHistoryReplay(t, &Prompt{}, &other, result, "messages", `[{"role":"assistant","content":"Draft"}]`)
}

func TestReplayDoesNotFollowRedirects(t *testing.T) {
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("followed redirect to a different endpoint")
	}))
	defer target.Close()
	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		payload, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
		}
		if !bytes.Contains(payload, []byte(`"reasoning":"private"`)) {
			io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":"Draft","reasoning":"private"}}]}`)
			return
		}
		http.Redirect(w, r, target.URL, http.StatusTemporaryRedirect)
	}))
	defer origin.Close()
	ep := &Endpoint{ProviderConfig: ProviderConfig{BaseURL: origin.URL}}
	reply, err := Execute(context.Background(), ep, nil)
	if err != nil {
		t.Fatal(err)
	}
	body, err := BuildRequest(&Prompt{}, ep, []Message{reply.historyMessage()})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Execute(context.Background(), ep, body); err == nil || !strings.Contains(err.Error(), "307") {
		t.Fatalf("expected redirect error, got %v", err)
	}
}

func checkHistoryReplay(t *testing.T, prompt *Prompt, ep *Endpoint, result ExecutionResult, key, want string) {
	t.Helper()
	body, err := BuildRequest(prompt, ep, []Message{result.historyMessage()})
	if err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(body[key])
	if err != nil {
		t.Fatal(err)
	}
	checkReplayJSON(t, raw, want)
}

func checkReplayJSON(t *testing.T, got []byte, want string) {
	t.Helper()
	decode := func(s string) any {
		d := json.NewDecoder(strings.NewReader(s))
		d.UseNumber()
		var v any
		if err := d.Decode(&v); err != nil {
			t.Fatal(err)
		}
		return v
	}
	if !reflect.DeepEqual(decode(string(got)), decode(want)) {
		t.Errorf("messages = %s, want %s", got, want)
	}
}
