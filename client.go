package main

import (
	"bufio"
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
	"time"
)

func (ep *Endpoint) api() string {
	if ep.API == apiResponses {
		return apiResponses
	}
	return apiChatCompletions
}

// BuildRequest assembles a request for the endpoint's configured API.
func BuildRequest(p *Prompt, ep *Endpoint, messages []Message) (map[string]any, error) {
	api := ep.api()
	wireMessages := make([]any, len(messages))
	for i, m := range messages {
		var content any = m.Content
		if !m.literal {
			var err error
			content, err = messageContent(m.Content, api)
			if err != nil {
				return nil, err
			}
		}
		wireMessages[i] = map[string]any{"role": m.Role, "content": content}
	}
	body := map[string]any{
		"model": ep.Model,
	}
	if api == apiResponses {
		body["input"] = wireMessages
	} else {
		body["messages"] = wireMessages
	}
	format := p.Frontmatter.Output.Format
	outputConfigured := format != "" || p.Frontmatter.Output.Schema != nil
	if format == "" && p.Frontmatter.Output.Schema != nil {
		format = "json"
	}
	for key, value := range p.Frontmatter.Config {
		switch key {
		case "model", "messages", "input", "stream":
			return nil, fmt.Errorf("config field %q is managed by dotprompt-cli", key)
		}
		if outputConfigured {
			if api == apiChatCompletions && key == "response_format" {
				return nil, fmt.Errorf(`config field "response_format" conflicts with output`)
			}
			if api == apiResponses && key == "text" {
				if text, ok := value.(map[string]any); ok {
					if _, exists := text["format"]; exists {
						return nil, fmt.Errorf(`config field "text.format" conflicts with output`)
					}
				}
			}
		}
		body[key] = value
	}

	switch format {
	case "", "text":
	case "json":
		schema := p.Frontmatter.Output.Schema
		if api == apiResponses {
			responseFormat := map[string]any{"type": "json_object"}
			if schema != nil {
				responseFormat = map[string]any{
					"type": "json_schema", "name": "output", "schema": schema,
				}
			}
			text := map[string]any{}
			if configured, exists := body["text"]; exists {
				configuredText, ok := configured.(map[string]any)
				if !ok {
					return nil, fmt.Errorf(`config field "text" must be an object when output format is json`)
				}
				text = make(map[string]any, len(configuredText)+1)
				for key, value := range configuredText {
					text[key] = value
				}
			}
			text["format"] = responseFormat
			body["text"] = text
		} else if schema != nil {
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
// or a content-parts array when the message contains {{media}} markers.
func messageContent(content, api string) (any, error) {
	locs := mediaMarkerRe.FindAllStringSubmatchIndex(content, -1)
	if locs == nil {
		return content, nil
	}
	var parts []any
	addText := func(s string) {
		if s = strings.TrimSpace(s); s != "" {
			partType := "text"
			if api == apiResponses {
				partType = "input_text"
			}
			parts = append(parts, map[string]any{"type": partType, "text": s})
		}
	}
	pos := 0
	for _, loc := range locs {
		addText(content[pos:loc[0]])
		part, err := mediaPart(content[loc[2]:loc[3]], api)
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
func mediaPart(ref, api string) (map[string]any, error) {
	if strings.Contains(ref, "://") {
		if api == apiResponses {
			return map[string]any{"type": "input_image", "image_url": ref}, nil
		}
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
		if api == apiResponses {
			return map[string]any{
				"type":      "input_image",
				"image_url": "data:" + mimeType + ";base64," + encoded,
			}, nil
		}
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
		if api == apiResponses {
			return map[string]any{
				"type":      "input_file",
				"filename":  name,
				"file_data": "data:" + mimeType + ";base64," + encoded,
			}, nil
		}
		return map[string]any{
			"type": "file",
			"file": map[string]any{
				"filename":  name,
				"file_data": "data:" + mimeType + ";base64," + encoded,
			},
		}, nil
	}
}

type tokenDetails struct {
	CachedTokens    *int `json:"cached_tokens"`
	ReasoningTokens *int `json:"reasoning_tokens"`
}

type apiUsage struct {
	PromptTokens      *int          `json:"prompt_tokens"`
	CompletionTokens  *int          `json:"completion_tokens"`
	PromptDetails     *tokenDetails `json:"prompt_tokens_details"`
	CompletionDetails *tokenDetails `json:"completion_tokens_details"`
	Cost              *float64      `json:"cost"`
}

type Metrics struct {
	RequestID          string   `json:"request_id,omitempty"`
	Model              string   `json:"model,omitempty"`
	PromptTokens       *int     `json:"prompt_tokens"`
	CachedPromptTokens *int     `json:"cached_prompt_tokens"`
	CompletionTokens   *int     `json:"completion_tokens"`
	ReasoningTokens    *int     `json:"reasoning_tokens"`
	TotalTokens        *int     `json:"total_tokens"`
	TTFTMilliseconds   *float64 `json:"ttft_ms"`
	TotalMilliseconds  float64  `json:"total_time_ms"`
	TokensPerSecond    *float64 `json:"tokens_per_second"`
	CostUSD            *float64 `json:"cost_usd"`
}

type ExecutionResult struct {
	Text    string
	Metrics Metrics
}

type chatResponse struct {
	ID      string `json:"id"`
	Model   string `json:"model"`
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Usage *apiUsage `json:"usage"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

type streamResponse struct {
	ID      string `json:"id"`
	Model   string `json:"model"`
	Choices []struct {
		Delta struct {
			Content string `json:"content"`
		} `json:"delta"`
	} `json:"choices"`
	Usage *apiUsage `json:"usage"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

type responsesUsage struct {
	InputTokens   *int          `json:"input_tokens"`
	OutputTokens  *int          `json:"output_tokens"`
	InputDetails  *tokenDetails `json:"input_tokens_details"`
	OutputDetails *tokenDetails `json:"output_tokens_details"`
	Cost          *float64      `json:"cost"`
}

func (u *responsesUsage) apiUsage() *apiUsage {
	if u == nil {
		return nil
	}
	usage := &apiUsage{
		PromptTokens:      u.InputTokens,
		CompletionTokens:  u.OutputTokens,
		PromptDetails:     u.InputDetails,
		CompletionDetails: u.OutputDetails,
		Cost:              u.Cost,
	}
	return usage
}

type responsesResponse struct {
	ID                string `json:"id"`
	Model             string `json:"model"`
	Status            string `json:"status"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Output []struct {
		Type    string `json:"type"`
		Content []struct {
			Type    string `json:"type"`
			Text    string `json:"text"`
			Refusal string `json:"refusal"`
		} `json:"content"`
	} `json:"output"`
	Usage *responsesUsage `json:"usage"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

func (r responsesResponse) incompleteReason() string {
	if r.IncompleteDetails != nil && r.IncompleteDetails.Reason != "" {
		return r.IncompleteDetails.Reason
	}
	return "unknown reason"
}

type responsesStreamEvent struct {
	Type     string            `json:"type"`
	Delta    string            `json:"delta"`
	Refusal  string            `json:"refusal"`
	Message  string            `json:"message"`
	Response responsesResponse `json:"response"`
}

func postRequest(ctx context.Context, ep *Endpoint, body map[string]any) (*http.Response, time.Time, error) {
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, time.Time{}, err
	}
	path := "/chat/completions"
	if ep.api() == apiResponses {
		path = "/responses"
	}
	url := strings.TrimSuffix(ep.BaseURL, "/") + path
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(payload))
	if err != nil {
		return nil, time.Time{}, err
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
		client.Transport = &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}
	}

	started := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return nil, time.Time{}, fmt.Errorf("%s: %w", ep.Provider, err)
	}
	return resp, started, nil
}

func responseError(ep *Endpoint, resp *http.Response) error {
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Errorf("%s: %w", ep.Provider, err)
	}
	var parsed chatResponse
	json.Unmarshal(raw, &parsed)
	msg := strings.TrimSpace(string(raw))
	if parsed.Error != nil && parsed.Error.Message != "" {
		msg = parsed.Error.Message
	}
	if len(msg) > 500 {
		msg = msg[:500] + "..."
	}
	return fmt.Errorf("%s: %s: %s", ep.Provider, resp.Status, msg)
}

func executionMetrics(id, model string, usage *apiUsage, elapsed time.Duration, ttft *time.Duration) Metrics {
	metrics := Metrics{
		RequestID:         id,
		Model:             model,
		TotalMilliseconds: float64(elapsed.Microseconds()) / 1000,
	}
	if usage != nil {
		metrics.PromptTokens = usage.PromptTokens
		metrics.CompletionTokens = usage.CompletionTokens
		metrics.CostUSD = usage.Cost
		if usage.PromptDetails != nil {
			metrics.CachedPromptTokens = usage.PromptDetails.CachedTokens
		}
		if usage.CompletionDetails != nil {
			metrics.ReasoningTokens = usage.CompletionDetails.ReasoningTokens
		}
		if usage.PromptTokens != nil && usage.CompletionTokens != nil {
			total := *usage.PromptTokens + *usage.CompletionTokens
			metrics.TotalTokens = &total
		}
		if usage.CompletionTokens != nil && elapsed > 0 {
			rate := float64(*usage.CompletionTokens) / elapsed.Seconds()
			metrics.TokensPerSecond = &rate
		}
	}
	if ttft != nil {
		ms := float64(ttft.Microseconds()) / 1000
		metrics.TTFTMilliseconds = &ms
	}
	return metrics
}

// Execute posts a buffered model request and retains response metadata.
func Execute(ctx context.Context, ep *Endpoint, body map[string]any) (ExecutionResult, error) {
	resp, started, err := postRequest(ctx, ep, body)
	if err != nil {
		return ExecutionResult{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return ExecutionResult{}, responseError(ep, resp)
	}
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return ExecutionResult{}, fmt.Errorf("%s: %w", ep.Provider, err)
	}
	elapsed := time.Since(started)

	if ep.api() == apiResponses {
		var parsed responsesResponse
		if err := json.Unmarshal(raw, &parsed); err != nil {
			return ExecutionResult{}, fmt.Errorf("%s: invalid response: %w", ep.Provider, err)
		}
		if parsed.Error != nil {
			return ExecutionResult{}, fmt.Errorf("%s: %s", ep.Provider, parsed.Error.Message)
		}
		if parsed.Status == "failed" {
			return ExecutionResult{}, fmt.Errorf("%s: response failed", ep.Provider)
		}
		if parsed.Status == "incomplete" {
			return ExecutionResult{}, fmt.Errorf("%s: response incomplete: %s", ep.Provider, parsed.incompleteReason())
		}
		var text strings.Builder
		var refusal strings.Builder
		foundText := false
		for _, item := range parsed.Output {
			if item.Type != "message" {
				continue
			}
			for _, content := range item.Content {
				if content.Type == "output_text" {
					foundText = true
					text.WriteString(content.Text)
				}
				if content.Type == "refusal" {
					refusal.WriteString(content.Refusal)
				}
			}
		}
		if refusal.Len() > 0 {
			return ExecutionResult{}, fmt.Errorf("%s: model refused: %s", ep.Provider, refusal.String())
		}
		if !foundText {
			return ExecutionResult{}, fmt.Errorf("%s: response contained no output text", ep.Provider)
		}
		return ExecutionResult{
			Text:    text.String(),
			Metrics: executionMetrics(parsed.ID, parsed.Model, parsed.Usage.apiUsage(), elapsed, nil),
		}, nil
	}

	var parsed chatResponse
	json.Unmarshal(raw, &parsed) // best effort; failures surface as errors below
	if len(parsed.Choices) == 0 {
		return ExecutionResult{}, fmt.Errorf("%s: response contained no choices", ep.Provider)
	}
	return ExecutionResult{
		Text:    parsed.Choices[0].Message.Content,
		Metrics: executionMetrics(parsed.ID, parsed.Model, parsed.Usage, elapsed, nil),
	}, nil
}

func enableStreaming(ep *Endpoint, body map[string]any, includeUsage bool) map[string]any {
	streamBody := make(map[string]any, len(body)+2)
	for key, value := range body {
		streamBody[key] = value
	}
	streamBody["stream"] = true
	if includeUsage && ep.api() == apiChatCompletions {
		streamOptions := map[string]any{"include_usage": true}
		if configured, ok := body["stream_options"].(map[string]any); ok {
			streamOptions = make(map[string]any, len(configured)+1)
			for key, value := range configured {
				streamOptions[key] = value
			}
			streamOptions["include_usage"] = true
		}
		streamBody["stream_options"] = streamOptions
	}
	return streamBody
}

// ExecuteStream writes content deltas as they arrive and returns the complete
// text plus metadata. TTFT is measured at the first non-empty content delta.
func ExecuteStream(ctx context.Context, ep *Endpoint, body map[string]any, out io.Writer, includeUsage bool) (ExecutionResult, error) {
	resp, started, err := postRequest(ctx, ep, enableStreaming(ep, body, includeUsage))
	if err != nil {
		return ExecutionResult{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return ExecutionResult{}, responseError(ep, resp)
	}

	var text strings.Builder
	var id, model string
	var usage *apiUsage
	var ttft *time.Duration
	var refusal strings.Builder
	responseCompleted := false
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 64*1024), 10*1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			break
		}
		if data == "" {
			continue
		}

		var content string
		if ep.api() == apiResponses {
			var event responsesStreamEvent
			if err := json.Unmarshal([]byte(data), &event); err != nil {
				return ExecutionResult{}, fmt.Errorf("%s: invalid stream event: %w", ep.Provider, err)
			}
			if event.Type == "error" {
				return ExecutionResult{}, fmt.Errorf("%s: %s", ep.Provider, event.Message)
			}
			if event.Response.Error != nil {
				return ExecutionResult{}, fmt.Errorf("%s: %s", ep.Provider, event.Response.Error.Message)
			}
			if event.Response.ID != "" {
				id = event.Response.ID
			}
			if event.Response.Model != "" {
				model = event.Response.Model
			}
			if event.Response.Usage != nil {
				usage = event.Response.Usage.apiUsage()
			}
			switch event.Type {
			case "response.completed":
				responseCompleted = true
			case "response.failed":
				return ExecutionResult{}, fmt.Errorf("%s: response failed", ep.Provider)
			case "response.incomplete":
				return ExecutionResult{}, fmt.Errorf("%s: response incomplete: %s", ep.Provider, event.Response.incompleteReason())
			case "response.refusal.delta":
				refusal.WriteString(event.Delta)
			case "response.refusal.done":
				if event.Refusal != "" {
					refusal.Reset()
					refusal.WriteString(event.Refusal)
				}
			case "response.output_text.delta":
				content = event.Delta
			}
		} else {
			var chunk streamResponse
			if err := json.Unmarshal([]byte(data), &chunk); err != nil {
				return ExecutionResult{}, fmt.Errorf("%s: invalid stream event: %w", ep.Provider, err)
			}
			if chunk.Error != nil {
				return ExecutionResult{}, fmt.Errorf("%s: %s", ep.Provider, chunk.Error.Message)
			}
			if chunk.ID != "" {
				id = chunk.ID
			}
			if chunk.Model != "" {
				model = chunk.Model
			}
			if chunk.Usage != nil {
				usage = chunk.Usage
			}
			for _, choice := range chunk.Choices {
				content += choice.Delta.Content
			}
		}
		if content == "" {
			continue
		}
		if ttft == nil {
			first := time.Since(started)
			ttft = &first
		}
		if _, err := io.WriteString(out, content); err != nil {
			return ExecutionResult{}, err
		}
		text.WriteString(content)
	}
	if err := scanner.Err(); err != nil {
		return ExecutionResult{}, fmt.Errorf("%s: %w", ep.Provider, err)
	}
	if ep.api() == apiResponses {
		if !responseCompleted {
			return ExecutionResult{}, fmt.Errorf("%s: stream ended before terminal response event", ep.Provider)
		}
		if refusal.Len() > 0 {
			return ExecutionResult{}, fmt.Errorf("%s: model refused: %s", ep.Provider, refusal.String())
		}
	}
	elapsed := time.Since(started)
	return ExecutionResult{
		Text:    text.String(),
		Metrics: executionMetrics(id, model, usage, elapsed, ttft),
	}, nil
}
