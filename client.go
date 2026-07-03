package main

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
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
	body := map[string]any{
		"model":    model,
		"messages": messages,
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
