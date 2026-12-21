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
	const draft = `{"role":"assistant","content":"Draft","reasoning_content":"hidden","reasoning_details":[{"id":9007199254740993},null,{"id":2}],"extension":"private"}`
	for _, tc := range []struct {
		name, model, wantAssistant string
	}{
		{"same endpoint", "origin/first", draft},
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
					io.WriteString(w, `{"choices":[{"message":`+draft+`}]}`)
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
			first, second := <-requests, <-requests
			got, err := json.Marshal(second)
			if err != nil {
				t.Fatal(err)
			}
			checkReplayJSON(t, got, `[{"role":"user","content":"Write a draft."},`+
				tc.wantAssistant+`,{"role":"user","content":"Revise it."}]`)
			checkConversation(t, json.NewDecoder(&out), []conversationTurn{
				{sent: first, reply: `[` + draft + `]`},
				{sent: second, reply: `[{"content":"Revised"}]`},
			})
		})
	}
}

func TestRunChatJSONConversation(t *testing.T) {
	const chat = `{"role":"assistant","content":"Draft","reasoning_content":"thought"}`
	const blocks = `[{"type":"thinking","thinking":"thought","signature":"signed"},{"type":"redacted_thinking","data":"opaque"},{"type":"text","text":"Draft"}]`
	const items = `[{"type":"reasoning","encrypted_content":"opaque"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Draft"}]}]`
	for _, tc := range []struct {
		api, field, body, reply string
		events                  []string
	}{
		{apiChatCompletions, "messages", `{"choices":[{"message":` + chat + `}]}`, `[` + chat + `]`, []string{
			`{"choices":[{"delta":{"role":"assistant","reasoning_content":"tho"}}]}`,
			`{"choices":[{"delta":{"content":"Draft","reasoning_content":"ught"},"finish_reason":"stop"}]}`,
		}},
		{apiMessages, "messages", `{"content":` + blocks + `}`, `[{"role":"assistant","content":` + blocks + `}]`, []string{
			`{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"thought"}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"signed"}}`,
			`{"type":"content_block_stop","index":0}`,
			`{"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"opaque"}}`,
			`{"type":"content_block_stop","index":1}`,
			`{"type":"content_block_start","index":2,"content_block":{"type":"text","text":"Draft"}}`,
			`{"type":"content_block_stop","index":2}`,
			`{"type":"message_stop"}`,
		}},
		{apiResponses, "input", `{"output":` + items + `}`, items, []string{
			`{"type":"response.output_text.delta","delta":"Draft"}`,
			`{"type":"response.completed","response":{"output":` + items + `}}`,
		}},
	} {
		t.Run(tc.api, func(t *testing.T) {
			requests := make(chan conversationTurn, 2)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]json.RawMessage
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				turn := conversationTurn{system: body["system"], reply: tc.reply}
				if err := json.Unmarshal(body[tc.field], &turn.sent); err != nil {
					t.Error(err)
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				stream := string(body["stream"]) == "true"
				if stream != (len(requests) == 1) {
					t.Errorf("stream = %t on request %d, want streaming only on the final request", stream, len(requests)+1)
				}
				requests <- turn
				if !stream {
					io.WriteString(w, tc.body)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				io.WriteString(w, "data: "+strings.Join(tc.events, "\n\ndata: ")+"\n\n")
			}))
			defer server.Close()

			cfg := &Config{DefaultModel: "test/one", Providers: map[string]ProviderConfig{
				"test": {API: tc.api, BaseURL: server.URL},
			}}
			const frontmatter = "---\nconfig:\n  max_tokens: 1024\n---\n"
			opts := &options{jsonOutput: true, stream: true, promptPaths: []string{
				writePrompt(t, frontmatter+"{{role \"system\"}}Be brief.\n{{role \"user\"}}Write a draft."),
				writePrompt(t, frontmatter+"{{history}}\nRevise it."),
			}}
			var out bytes.Buffer
			if err := runChat(opts, cfg, "", nil, &out); err != nil {
				t.Fatal(err)
			}
			if len(requests) != 2 {
				t.Fatalf("got %d requests, want 2", len(requests))
			}
			first, second := <-requests, <-requests
			if (first.system != nil) != (tc.api == apiMessages) || len(second.sent) <= len(first.sent)+1 {
				t.Fatalf("expected provider system placement and replayed history, got %#v and %#v", first, second)
			}
			checkConversation(t, json.NewDecoder(&out), []conversationTurn{first, second})
		})
	}
}

func TestRunChatJSONWithoutNativeReply(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, `data: {"type":"response.output_text.delta","delta":"Draft"}

data: {"type":"response.completed","response":{"status":"completed"}}

`)
	}))
	defer server.Close()
	cfg := &Config{DefaultModel: "test/one", Providers: map[string]ProviderConfig{
		"test": {API: apiResponses, BaseURL: server.URL},
	}}
	opts := &options{stream: true, promptPaths: []string{writePrompt(t, "Write a draft.")}}
	var out bytes.Buffer
	if err := runChat(opts, cfg, "", nil, &out); err != nil || out.String() != "Draft\n" {
		t.Fatalf("plain output = %q, error = %v, want Draft", out.String(), err)
	}
	opts.jsonOutput = true
	out.Reset()
	if err := runChat(opts, cfg, "", nil, &out); err != nil {
		t.Fatal(err)
	}
	decoder := json.NewDecoder(&out)
	var delta, completed struct {
		Type, Text string
		Messages   json.RawMessage
	}
	if err := decoder.Decode(&delta); err != nil || delta.Type != "delta" {
		t.Fatalf("first record = %+v, error = %v, want delta", delta, err)
	}
	if err := decoder.Decode(&completed); err != nil || completed.Type != "completed" || completed.Text != "Draft" {
		t.Fatalf("second record = %+v, error = %v, want completed Draft", completed, err)
	}
	checkReplayJSON(t, completed.Messages, `[{"role":"user","content":"Write a draft."}]`)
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
			var event struct{ Type, Text string }
			decoder := json.NewDecoder(&out)
			if err := decoder.Decode(&event); err != nil || event.Type != "completed" || event.Text != "Draft" {
				t.Fatalf("first record = %+v, error = %v, want completed draft", event, err)
			}
			if err := decoder.Decode(&event); err != io.EOF {
				t.Errorf("output includes record for failed turn: %+v, error = %v", event, err)
			}
		})
	}
}

type conversationTurn struct {
	sent   []json.RawMessage
	system json.RawMessage
	reply  string
}

func checkConversation(t *testing.T, decoder *json.Decoder, turns []conversationTurn) {
	t.Helper()
	for i, turn := range turns {
		for {
			var event struct {
				Type     string
				Turn     int
				Messages json.RawMessage
				System   json.RawMessage
			}
			if err := decoder.Decode(&event); err != nil {
				t.Fatalf("turn %d: %v", i+1, err)
			}
			if event.Turn != i+1 {
				t.Fatalf("event turn = %d, want %d", event.Turn, i+1)
			}
			if event.Type == "delta" {
				if event.Messages != nil || event.System != nil {
					t.Error("delta includes conversation fields")
				}
				continue
			}
			if event.Type != "completed" || event.Messages == nil {
				t.Fatalf("turn %d has no completed messages", i+1)
			}
			var reply []json.RawMessage
			if err := json.Unmarshal([]byte(turn.reply), &reply); err != nil {
				t.Fatal(err)
			}
			want, err := json.Marshal(append(turn.sent, reply...))
			if err != nil {
				t.Fatal(err)
			}
			checkReplayJSON(t, event.Messages, string(want))
			if turn.system != nil && event.System != nil {
				checkReplayJSON(t, event.System, string(turn.system))
			} else if event.System != nil || turn.system != nil {
				t.Errorf("system = %s, want %s", event.System, turn.system)
			}
			break
		}
	}
	if err := decoder.Decode(new(json.RawMessage)); err != io.EOF {
		t.Fatalf("unexpected record after final completed record: %v", err)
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
