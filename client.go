package main

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"mime"
	"net/http"
	"os"
	"path/filepath"
	"strings"
)

// configFieldNames maps Dotprompt config fields to their OpenAI wire names.
var configFieldNames = map[string]string{
	"topP":            "top_p",
	"topK":            "top_k",
	"maxOutputTokens": "max_tokens",
	"stopSequences":   "stop",
}

// BuildRequest assembles the chat completion request body. Dotprompt config
// fields are translated to wire names; all other fields pass through
// verbatim, so provider-specific samplers (min_p, seed, ...) need no
// explicit support here.
func BuildRequest(p *Prompt, model string, messages []Message) (map[string]any, error) {
	wireMessages := make([]any, len(messages))
	for i, m := range messages {
		content, err := messageContent(m.Content)
		if err != nil {
			return nil, err
		}
		wireMessages[i] = map[string]any{"role": m.Role, "content": content}
	}
	body := map[string]any{
		"model":    model,
		"messages": wireMessages,
	}
	for key, value := range p.Frontmatter.Config {
		if wire, ok := configFieldNames[key]; ok {
			key = wire
		}
		body[key] = value
	}

	format := p.Frontmatter.Output.Format
	if format == "" && p.Frontmatter.Output.Schema != nil {
		format = "json"
	}
	switch format {
	case "", "text":
	case "json":
		if schema := p.Frontmatter.Output.Schema; schema != nil {
			body["response_format"] = map[string]any{
				"type":        "json_schema",
				"json_schema": map[string]any{"name": "output", "schema": schema},
			}
		} else {
			body["response_format"] = map[string]any{"type": "json_object"}
		}
	default:
		return nil, fmt.Errorf("unsupported output format %q (want text or json)", format)
	}
	return body, nil
}

// messageContent returns the wire content for one message: a plain string,
// or a text/image parts array when the message contains {{media}} markers.
func messageContent(content string) (any, error) {
	locs := mediaMarkerRe.FindAllStringSubmatchIndex(content, -1)
	if locs == nil {
		return content, nil
	}
	var parts []any
	addText := func(s string) {
		if s = strings.TrimSpace(s); s != "" {
			parts = append(parts, map[string]any{"type": "text", "text": s})
		}
	}
	pos := 0
	for _, loc := range locs {
		addText(content[pos:loc[0]])
		part, err := mediaPart(content[loc[2]:loc[3]])
		if err != nil {
			return nil, err
		}
		parts = append(parts, part)
		pos = loc[1]
	}
	addText(content[pos:])
	return parts, nil
}

// mediaPart builds the wire content part for one {{media}} reference,
// shaped by MIME type: images as image_url, audio as input_audio, and
// anything else as a file attachment. Remote URLs pass through as
// image_url — the only part type servers fetch themselves.
func mediaPart(ref string) (map[string]any, error) {
	if strings.Contains(ref, "://") {
		return map[string]any{"type": "image_url", "image_url": map[string]any{"url": ref}}, nil
	}

	var mimeType, name, encoded string
	if strings.HasPrefix(ref, "data:") {
		meta, b64, ok := strings.Cut(strings.TrimPrefix(ref, "data:"), ",")
		if !ok || !strings.Contains(meta, "base64") {
			return nil, fmt.Errorf("media: expected a base64 data URL, got %.40q", ref)
		}
		mimeType = meta
		name = "attachment"
		encoded = b64
	} else {
		path := ref
		if strings.HasPrefix(path, "~/") {
			if home, err := os.UserHomeDir(); err == nil {
				path = filepath.Join(home, path[2:])
			}
		}
		b, err := os.ReadFile(path)
		if err != nil {
			return nil, fmt.Errorf("media %q: %w", path, err)
		}
		mimeType = mime.TypeByExtension(filepath.Ext(path))
		if mimeType == "" {
			mimeType = http.DetectContentType(b)
		}
		name = filepath.Base(path)
		encoded = base64.StdEncoding.EncodeToString(b)
	}
	mimeType, _, _ = strings.Cut(mimeType, ";") // drop charset and base64 markers

	switch {
	case strings.HasPrefix(mimeType, "image/"):
		return map[string]any{
			"type":      "image_url",
			"image_url": map[string]any{"url": "data:" + mimeType + ";base64," + encoded},
		}, nil
	case strings.HasPrefix(mimeType, "audio/"):
		format := strings.TrimPrefix(mimeType, "audio/")
		switch format {
		case "mpeg":
			format = "mp3"
		case "wave", "x-wav":
			format = "wav"
		}
		return map[string]any{
			"type":        "input_audio",
			"input_audio": map[string]any{"data": encoded, "format": format},
		}, nil
	default:
		return map[string]any{
			"type": "file",
			"file": map[string]any{
				"filename":  name,
				"file_data": "data:" + mimeType + ";base64," + encoded,
			},
		}, nil
	}
}

type chatResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

// Execute posts the request body to the endpoint's chat completions API and
// returns the first choice's content.
func Execute(ctx context.Context, ep *Endpoint, body map[string]any) (string, error) {
	payload, err := json.Marshal(body)
	if err != nil {
		return "", err
	}
	url := strings.TrimSuffix(ep.BaseURL, "/") + "/chat/completions"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(payload))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	if ep.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+ep.APIKey)
	}
	for k, v := range ep.Headers {
		req.Header.Set(k, v)
	}

	client := &http.Client{}
	if ep.InsecureSkipVerify {
		fmt.Fprintf(os.Stderr, "WARNING: TLS certificate verification disabled for provider %q\n", ep.Provider)
		client.Transport = &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}
	}

	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("%s: %w", ep.Provider, err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", fmt.Errorf("%s: %w", ep.Provider, err)
	}

	var parsed chatResponse
	json.Unmarshal(raw, &parsed) // best effort; failures surface as errors below

	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		msg := strings.TrimSpace(string(raw))
		if parsed.Error != nil && parsed.Error.Message != "" {
			msg = parsed.Error.Message
		}
		if len(msg) > 500 {
			msg = msg[:500] + "..."
		}
		return "", fmt.Errorf("%s: %s: %s", ep.Provider, resp.Status, msg)
	}
	if len(parsed.Choices) == 0 {
		return "", fmt.Errorf("%s: response contained no choices", ep.Provider)
	}
	return parsed.Choices[0].Message.Content, nil
}
