package main

import (
	"encoding/json"
	"net/http"
	"slices"
	"strings"
)

type replayOrigin struct {
	provider, model, api, baseURL string
}

func originOf(ep *Endpoint) replayOrigin {
	return replayOrigin{ep.Provider, ep.Model, ep.api(), strings.TrimSuffix(ep.BaseURL, "/")}
}

type replyReplay struct {
	origin replayOrigin
	items  []json.RawMessage
}

func newReplyReplay(ep *Endpoint, resp *http.Response, items ...json.RawMessage) *replyReplay {
	if len(items) == 0 || resp.Request.Response != nil {
		return nil
	}
	return &replyReplay{originOf(ep), items}
}

type replayItem struct{ json.RawMessage }

func hasReplay(body map[string]any) bool {
	for _, key := range []string{"messages", "input"} {
		items, _ := body[key].([]any)
		for _, item := range items {
			if _, ok := item.(replayItem); ok {
				return true
			}
		}
	}
	return false
}

func backendDetail(replaying bool, detail string) string {
	if replaying {
		// A backend can echo private history in its diagnostics.
		return "backend details withheld because the request replayed assistant history"
	}
	return detail
}

func chatMessage(fields map[string]json.RawMessage) json.RawMessage {
	if _, ok := fields["role"]; !ok {
		fields["role"] = json.RawMessage(`"assistant"`)
	}
	raw, _ := json.Marshal(fields)
	return raw
}

type replayDeltas map[string][]json.RawMessage

func (d replayDeltas) read(raw json.RawMessage) error {
	if len(raw) == 0 {
		return nil
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return err
	}
	for name, value := range fields {
		d[name] = append(d[name], value)
	}
	return nil
}

func (d replayDeltas) complete(ep *Endpoint, resp *http.Response) *replyReplay {
	if len(d) == 0 {
		return nil
	}
	fields := make(map[string]json.RawMessage, len(d))
	for name, parts := range d {
		if name == "role" {
			fields[name] = parts[0]
		} else {
			fields[name] = joinReplay(parts)
		}
	}
	return newReplyReplay(ep, resp, chatMessage(fields))
}

func joinReplay(parts []json.RawMessage) json.RawMessage {
	// Null-only fields are preserved, but null deltas do not erase fragments.
	parts = slices.DeleteFunc(parts, func(p json.RawMessage) bool { return string(p) == "null" })
	if len(parts) == 0 {
		return json.RawMessage("null")
	}
	last := parts[len(parts)-1]
	if len(parts) == 1 || (last[0] != '"' && last[0] != '[') {
		return last
	}
	for _, p := range parts {
		if p[0] != last[0] {
			return last
		}
	}
	if last[0] == '"' {
		var text strings.Builder
		for _, p := range parts {
			var fragment string
			json.Unmarshal(p, &fragment)
			text.WriteString(fragment)
		}
		raw, _ := json.Marshal(text.String())
		return raw
	}
	items := make([]json.RawMessage, 0)
	for _, p := range parts {
		var fragment []json.RawMessage
		json.Unmarshal(p, &fragment)
		items = append(items, fragment...)
	}
	raw, _ := json.Marshal(items)
	return raw
}

func replayMessages(ep *Endpoint, resp *http.Response, blocks []json.RawMessage) *replyReplay {
	if len(blocks) == 0 {
		return nil
	}
	wire, _ := json.Marshal(map[string]any{"role": "assistant", "content": blocks})
	return newReplyReplay(ep, resp, wire)
}

type messagesBlock struct {
	fields  map[string]json.RawMessage
	deltas  replayDeltas
	input   strings.Builder
	stopped bool
}

type messagesBlocks struct {
	byIndex map[int]*messagesBlock
	invalid bool
}

func (b *messagesBlocks) start(index int, raw json.RawMessage) {
	var fields map[string]json.RawMessage
	if json.Unmarshal(raw, &fields) != nil || fields == nil || b.byIndex[index] != nil {
		b.invalid = true
		return
	}
	if b.byIndex == nil {
		b.byIndex = make(map[int]*messagesBlock)
	}
	b.byIndex[index] = &messagesBlock{fields: fields, deltas: make(replayDeltas)}
}

func (b *messagesBlocks) delta(event messagesStreamEvent) {
	block := b.byIndex[event.Index]
	if block == nil || block.stopped {
		b.invalid = true
		return
	}
	var field, fragment string
	switch event.Delta.Type {
	case "text_delta":
		field, fragment = "text", event.Delta.Text
	case "thinking_delta":
		field, fragment = "thinking", event.Delta.Thinking
	case "signature_delta":
		field, fragment = "signature", event.Delta.Signature
	case "input_json_delta":
		block.input.WriteString(event.Delta.PartialJSON)
		return
	case "citations_delta":
		if len(event.Delta.Citation) != 0 {
			raw, _ := json.Marshal([]json.RawMessage{event.Delta.Citation})
			block.deltas["citations"] = append(block.deltas["citations"], raw)
			return
		}
		fallthrough
	default:
		b.invalid = true
		return
	}
	raw, _ := json.Marshal(fragment)
	block.deltas[field] = append(block.deltas[field], raw)
}

func (b *messagesBlocks) stop(index int) {
	if block := b.byIndex[index]; block != nil {
		block.stopped = true
	} else {
		b.invalid = true
	}
}

func (b messagesBlocks) content() []json.RawMessage {
	if b.invalid {
		return nil
	}
	blocks := make([]json.RawMessage, len(b.byIndex))
	for i := range blocks {
		block := b.byIndex[i]
		if block == nil || !block.stopped {
			return nil
		}
		for field, parts := range block.deltas {
			if start, ok := block.fields[field]; ok {
				parts = append([]json.RawMessage{start}, parts...)
			}
			block.fields[field] = joinReplay(parts)
		}
		if block.input.Len() > 0 {
			input := json.RawMessage(block.input.String())
			if !json.Valid(input) {
				return nil
			}
			block.fields["input"] = input
		}
		blocks[i], _ = json.Marshal(block.fields)
	}
	return blocks
}
