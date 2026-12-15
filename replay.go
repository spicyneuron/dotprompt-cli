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
