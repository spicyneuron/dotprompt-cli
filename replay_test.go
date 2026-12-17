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
		io.WriteString(w, `data: {"choices":[{"index":1,"delta":{"reasoning_content":"wrong"}},
: comment inside a multiline event
data: {"index":0,"delta":{"reasoning_content":"hid","reasoning_details":[{"id":1},{"id":2}],"opaque":{"id":3},"empty":null}}]}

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

func TestMessagesReplay(t *testing.T) {
	const blocks = `[{"type":"thinking","thinking":"private thought","signature":"signed"},{"type":"redacted_thinking","data":"opaque"},{"type":"text","text":"Draft","citations":[{"type":"fixture","id":9007199254740993}]}]`
	events := []string{
		`{"type":"message_start","message":{"content":[]}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"private "}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"thought"}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"signed"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"opaque"}}`,
		`{"type":"content_block_stop","index":1}`,
		`{"type":"content_block_start","index":2,"content_block":{"type":"text","text":"Dra"}}`,
		`{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"ft"}}`,
		`{"type":"content_block_delta","index":2,"delta":{"type":"citations_delta","citation":{"type":"fixture","id":9007199254740993}}}`,
		`{"type":"content_block_stop","index":2}`,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn"}}`,
		`{"type":"message_stop"}`,
	}
	prompt := &Prompt{}
	prompt.Frontmatter.Config = map[string]any{"max_tokens": 1024}
	for _, mode := range []string{"buffered", "streamed", "unfinished block"} {
		t.Run(mode, func(t *testing.T) {
			stream := mode != "buffered"
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				if !stream {
					io.WriteString(w, `{"stop_reason":"end_turn","content":`+blocks+`}`)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				for _, event := range events {
					if mode == "unfinished block" && event == `{"type":"content_block_stop","index":0}` {
						continue
					}
					io.WriteString(w, "data: "+event+"\n\n")
				}
			}))
			defer server.Close()
			ep := &Endpoint{Provider: "test", Model: "one", ProviderConfig: ProviderConfig{API: apiMessages, BaseURL: server.URL}}
			result := executeReplayFixture(t, ep, stream)
			want := `[{"role":"assistant","content":` + blocks + `}]`
			if mode == "unfinished block" {
				want = `[{"role":"assistant","content":"Draft"}]`
			}
			checkHistoryReplay(t, prompt, ep, result, "messages", want)
			other := *ep
			other.Model = "two"
			checkHistoryReplay(t, prompt, &other, result, "messages", `[{"role":"assistant","content":"Draft"}]`)
		})
	}
}

func TestResponsesReplay(t *testing.T) {
	const items = `[{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"private summary"}],"encrypted_content":"opaque"},{"type":"message","id":"msg_1","role":"assistant","phase":"final_answer","status":"completed","content":[{"type":"output_text","text":"Draft","annotations":[{"type":"fixture","id":9007199254740993}]}]}]`
	for _, mode := range []string{"buffered", "streamed", "missing output"} {
		t.Run(mode, func(t *testing.T) {
			stream := mode != "buffered"
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				response := `{"status":"completed","output":` + items + `}`
				if !stream {
					io.WriteString(w, response)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				io.WriteString(w, "data: "+`{"type":"response.reasoning_summary_text.delta","delta":"private summary"}`+"\n\n")
				io.WriteString(w, "data: "+`{"type":"response.output_text.delta","delta":"Draft"}`+"\n\n")
				if mode == "missing output" {
					response = `{"status":"completed"}`
				}
				io.WriteString(w, "data: "+`{"type":"response.completed",`+"\ndata: "+`"response":`+response+`}`+"\n\n")
			}))
			defer server.Close()
			ep := &Endpoint{Provider: "test", Model: "one", ProviderConfig: ProviderConfig{API: apiResponses, BaseURL: server.URL}}
			result := executeReplayFixture(t, ep, stream)
			const visible = `[{"role":"assistant","content":"Draft"}]`
			want := items
			if mode == "missing output" {
				want = visible
			}
			checkHistoryReplay(t, &Prompt{}, ep, result, "input", want)
			other := *ep
			other.Model = "two"
			checkHistoryReplay(t, &Prompt{}, &other, result, "input", visible)
			other = *ep
			other.API = apiChatCompletions
			checkHistoryReplay(t, &Prompt{}, &other, result, "messages", visible)

			prompt := &Prompt{}
			for _, config := range []map[string]any{nil, {
				"store": false, "include": []string{"reasoning.encrypted_content"},
				"reasoning": map[string]any{"context": "all_turns"},
			}} {
				prompt.Frontmatter.Config = config
				body, err := BuildRequest(prompt, ep, []Message{result.historyMessage()})
				if err != nil {
					t.Fatal(err)
				}
				delete(body, "input")
				delete(body, "model")
				if len(body) != len(config) {
					t.Errorf("request options = %#v, want %#v", body, config)
				}
				for k, v := range config {
					if !reflect.DeepEqual(body[k], v) {
						t.Errorf("request option %s = %#v, want %#v", k, body[k], v)
					}
				}
			}
		})
	}
}

func TestRunResponsesReplayWithStoreFalse(t *testing.T) {
	const reasoning = `{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"opaque"}`
	const assistant = `{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Draft","annotations":[]}]}`
	const first = `{"role":"user","content":"Write a draft."}`
	const next = `{"role":"user","content":"Revise it."}`
	requests := make(chan json.RawMessage, 2)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Input []json.RawMessage
		}
		body, err := io.ReadAll(r.Body)
		if err == nil {
			err = json.Unmarshal(body, &request)
		}
		if err != nil {
			t.Error(err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		requests <- body
		if len(request.Input) == 1 {
			io.WriteString(w, `{"status":"completed","output":[`+reasoning+`,`+assistant+`]}`)
			return
		}
		io.WriteString(w, `{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"Revised"}]}]}`)
	}))
	defer server.Close()
	cfg := &Config{DefaultModel: "test/one", Providers: map[string]ProviderConfig{
		"test": {API: apiResponses, BaseURL: server.URL},
	}}
	const frontmatter = "---\nconfig:\n  store: false\n---\n"
	opts := &options{promptPaths: []string{
		writePrompt(t, frontmatter+"Write a draft."),
		writePrompt(t, frontmatter+"{{history}}\nRevise it."),
	}}
	var out bytes.Buffer
	if err := runChat(opts, cfg, "", nil, &out); err != nil {
		t.Fatal(err)
	}
	if len(requests) != 2 {
		t.Fatalf("got %d requests, want 2", len(requests))
	}
	const prefix = `{"model":"one","store":false,"input":[`
	checkReplayJSON(t, <-requests, prefix+first+`]}`)
	checkReplayJSON(t, <-requests, prefix+first+`,`+reasoning+`,`+assistant+`,`+next+`]}`)
}

func TestReplayKeepsCLIErrorFreeOfReasoning(t *testing.T) {
	const secret = "private reasoning fixture"
	for _, tc := range []struct{ api, reply string }{
		{apiChatCompletions, `{"choices":[{"message":{"content":"Draft","reasoning":"` + secret + `"}}]}`},
		{apiMessages, `{"content":[{"type":"thinking","thinking":"` + secret + `","signature":"signed"},{"type":"text","text":"Draft"}]}`},
		{apiResponses, `{"output":[{"type":"reasoning","encrypted_content":"` + secret + `"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Draft"}]}]}`},
	} {
		t.Run(tc.api, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var request struct {
					Messages []json.RawMessage
					Input    []json.RawMessage
				}
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					t.Error(err)
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				items := append(request.Messages, request.Input...)
				if len(items) == 1 {
					io.WriteString(w, tc.reply)
					return
				}
				if len(items) < 3 || !bytes.Contains(items[1], []byte(secret)) {
					t.Error("follow-up did not carry private history")
				}
				w.Header().Set("Content-Type", "text/event-stream")
				io.WriteString(w, "data: "+`{"echo":"`+secret+`",}`+"\n\n")
			}))
			defer server.Close()
			cfg := &Config{DefaultModel: "test/first", Providers: map[string]ProviderConfig{
				"test": {API: tc.api, BaseURL: server.URL},
			}}
			const frontmatter = "---\nconfig:\n  max_tokens: 1024\n---\n"
			opts := &options{jsonOutput: true, stream: true, promptPaths: []string{
				writePrompt(t, frontmatter+"Write a draft."),
				writePrompt(t, frontmatter+"{{history}}\nRevise it."),
			}}
			var out bytes.Buffer
			err := runChat(opts, cfg, "", nil, &out)
			if err == nil || !strings.Contains(err.Error(), "invalid stream event") || strings.Contains(err.Error(), secret) {
				t.Errorf("error = %v, want a parse error without reasoning", err)
			}
			if !strings.Contains(out.String(), "Draft") || strings.Contains(out.String(), secret) {
				t.Errorf("stdout = %q, want visible reply only", out.String())
			}
		})
	}
}

func executeReplayFixture(t *testing.T, ep *Endpoint, stream bool) ExecutionResult {
	t.Helper()
	var result ExecutionResult
	var err error
	if stream {
		var out strings.Builder
		result, err = ExecuteStream(context.Background(), ep, nil, &out, false)
		if out.String() != "Draft" {
			t.Errorf("stream output = %q, want Draft", out.String())
		}
	} else {
		result, err = Execute(context.Background(), ep, nil)
	}
	if err != nil || result.Text != "Draft" {
		t.Fatalf("text = %q, error = %v", result.Text, err)
	}
	return result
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
