package main

import (
	"encoding/json"
	"slices"
	"strings"
)

// chatReplay carries opaque Chat Completions fields and their origin through history.
type chatReplay struct {
	provider, baseURL string
	fields            map[string]json.RawMessage
}

func (r *chatReplay) write(ep *Endpoint, wire map[string]any) {
	if ep.Provider != r.provider || strings.TrimSuffix(ep.BaseURL, "/") != r.baseURL {
		return
	}
	for _, name := range ep.ReplayFields {
		if value, ok := r.fields[name]; ok {
			wire[name] = value
		}
	}
}

type replayDeltas map[string][]json.RawMessage

func (d *replayDeltas) read(ep *Endpoint, raw json.RawMessage) (string, error) {
	var message struct {
		Content string `json:"content"`
	}
	if len(raw) == 0 {
		return "", nil
	}
	if err := json.Unmarshal(raw, &message); err != nil {
		return "", err
	}
	if len(ep.ReplayFields) > 0 {
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(raw, &fields); err != nil {
			return "", err
		}
		// Iterate received keys so duplicate configured names cannot duplicate fragments.
		for name, value := range fields {
			if !slices.Contains(ep.ReplayFields, name) {
				continue
			}
			if *d == nil {
				*d = make(replayDeltas)
			}
			(*d)[name] = append((*d)[name], value)
		}
	}
	return message.Content, nil
}

func (d replayDeltas) complete(ep *Endpoint) *chatReplay {
	if len(d) == 0 {
		return nil
	}
	replay := &chatReplay{
		provider: ep.Provider,
		baseURL:  strings.TrimSuffix(ep.BaseURL, "/"),
		fields:   make(map[string]json.RawMessage, len(d)),
	}
	for name, parts := range d {
		replay.fields[name] = joinReplay(parts)
	}
	return replay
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
