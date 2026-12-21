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
	if ep.API != "" {
		return ep.API
	}
	return apiChatCompletions
}

func requestMessagesField(api string) string {
	if api == apiResponses {
		return "input"
	}
	return "messages"
}

// BuildRequest assembles a request for the endpoint's configured API.
func BuildRequest(p *Prompt, ep *Endpoint, messages []Message) (map[string]any, error) {
	format := p.Frontmatter.Output.Format
	schema := p.Frontmatter.Output.Schema
	if format == "text" && schema != nil {
		return nil, fmt.Errorf("output.format: text cannot be used with output.schema")
	}
	outputConfigured := format != "" || schema != nil
	if format == "" && schema != nil {
		format = "json"
	}

	api := ep.api()
	wireMessages := make([]any, 0, len(messages))
	var system []any
	for _, m := range messages {
		if m.replay != nil && m.replay.origin == originOf(ep) {
			for _, item := range m.replay.items {
				wireMessages = append(wireMessages, item)
			}
			continue
		}
		if api == apiMessages {
			switch m.Role {
			case "system":
				if len(m.parts) != 0 {
					return nil, fmt.Errorf("Messages API system messages must contain only text")
				}
				system = append(system, map[string]any{"type": "text", "text": m.Content})
				continue
			case "user", "assistant":
			default:
				return nil, fmt.Errorf("unsupported Messages role %q (want system, user, or assistant)", m.Role)
			}
		}
		content, err := messageContent(m, api)
		if err != nil {
			return nil, err
		}
		wireMessages = append(wireMessages, map[string]any{"role": m.Role, "content": content})
	}
	body := map[string]any{
		"model":                   ep.Model,
		requestMessagesField(api): wireMessages,
	}
	if len(system) > 0 {
		body["system"] = system
	}
	formatField := ""
	switch api {
	case apiResponses:
		formatField = "text"
	case apiMessages:
		formatField = "output_config"
		if p.Frontmatter.Config["max_tokens"] == nil {
			return nil, fmt.Errorf("Messages API requires config.max_tokens")
		}
	}
	for key, value := range p.Frontmatter.Config {
		switch key {
		case "model", "messages", "input", "stream":
			return nil, fmt.Errorf("config field %q is managed by dotprompt-cli", key)
		case "system":
			if api == apiMessages {
				return nil, fmt.Errorf("config field %q is managed by dotprompt-cli", key)
			}
		}
		if outputConfigured {
			if api == apiChatCompletions && key == "response_format" {
				return nil, fmt.Errorf(`config field "response_format" conflicts with output`)
			}
			if formatField != "" && key == formatField {
				if options, ok := value.(map[string]any); ok {
					if _, exists := options["format"]; exists {
						return nil, fmt.Errorf("config field %q conflicts with output", key+".format")
					}
				}
			}
		}
		body[key] = value
	}

	switch format {
	case "", "text":
	case "json":
		if formatField != "" {
			responseFormat := map[string]any{"type": "json_object"}
			if schema != nil {
				responseFormat = map[string]any{"type": "json_schema", "schema": schema}
				if api == apiResponses {
					responseFormat["name"] = "output"
				}
			} else if api == apiMessages {
				return nil, fmt.Errorf("Messages API JSON output requires output.schema")
			}
			options := map[string]any{}
			if configured, exists := body[formatField]; exists {
				configuredOptions, ok := configured.(map[string]any)
				if !ok {
					return nil, fmt.Errorf("config field %q must be an object when output format is json", formatField)
				}
				for key, value := range configuredOptions {
					options[key] = value
				}
			}
			options["format"] = responseFormat
			body[formatField] = options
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
// or a content-parts array when the renderer produced media parts.
func messageContent(m Message, api string) (any, error) {
	if len(m.parts) == 0 {
		return m.Content, nil
	}
	textType := "text"
	if api == apiResponses {
		textType = "input_text"
	}
	parts := make([]any, 0, len(m.parts))
	for _, part := range m.parts {
		if part.media == "" {
			parts = append(parts, map[string]any{"type": textType, "text": part.text})
			continue
		}
		media, err := mediaPart(part.media, api)
		if err != nil {
			return nil, err
		}
		parts = append(parts, media)
	}
	return parts, nil
}

// mediaPart builds an API-specific content part for a {{media}} reference.
// Remote URLs are passed to the server as images, not downloaded here.
func mediaPart(ref, api string) (map[string]any, error) {
	if strings.Contains(ref, "://") {
		switch api {
		case apiMessages:
			return map[string]any{"type": "image", "source": map[string]any{"type": "url", "url": ref}}, nil
		case apiResponses:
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

	if api == apiMessages {
		var kind string
		switch mimeType {
		case "image/jpeg", "image/png", "image/gif", "image/webp":
			kind = "image"
		case "application/pdf":
			kind = "document"
		default:
			return nil, fmt.Errorf("Messages API media does not support MIME type %q", mimeType)
		}
		return map[string]any{
			"type":   kind,
			"source": map[string]any{"type": "base64", "media_type": mimeType, "data": encoded},
		}, nil
	}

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
		switch mimeType {
		case "audio/wave", "audio/x-wav":
			mimeType = "audio/wav"
		case "audio/mp3":
			mimeType = "audio/mpeg"
		}
		if api == apiResponses {
			return map[string]any{
				"type":      "input_audio",
				"audio_url": "data:" + mimeType + ";base64," + encoded,
			}, nil
		}
		format := strings.TrimPrefix(mimeType, "audio/")
		if format == "mpeg" {
			format = "mp3"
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
	Text              string
	Metrics           Metrics
	replay            *replyReplay
	originalChatReply json.RawMessage
}

func (r ExecutionResult) historyMessage() Message {
	return Message{Role: "assistant", Content: r.Text, replay: r.replay}
}

func (r ExecutionResult) replyItems() []json.RawMessage {
	if r.originalChatReply != nil {
		return []json.RawMessage{r.originalChatReply}
	}
	if r.replay != nil {
		return r.replay.items
	}
	return nil
}

type chatReply struct {
	Content string  `json:"content"`
	Refusal *string `json:"refusal"`
}

func chatOutcome(provider, finishReason string, reply chatReply) error {
	if reply.Refusal != nil {
		return fmt.Errorf("%s: model refused", provider)
	}
	switch finishReason {
	case "length":
		return fmt.Errorf("%s: response incomplete: %s", provider, finishReason)
	case "content_filter":
		return fmt.Errorf("%s: response blocked by content filter (%s)", provider, finishReason)
	case "tool_calls", "function_call":
		return fmt.Errorf("%s: tool calling is not supported", provider)
	}
	return nil
}

type chatResponse struct {
	ID      string `json:"id"`
	Model   string `json:"model"`
	Choices []struct {
		Index        int             `json:"index"`
		FinishReason string          `json:"finish_reason"`
		Message      json.RawMessage `json:"message"`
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
		Index        int             `json:"index"`
		FinishReason string          `json:"finish_reason"`
		Delta        json.RawMessage `json:"delta"`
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
	Output []json.RawMessage `json:"output"`
	Usage  *responsesUsage   `json:"usage"`
	Error  *struct {
		Message string `json:"message"`
	} `json:"error"`
}

func (r responsesResponse) incompleteReason() string {
	if r.IncompleteDetails != nil && r.IncompleteDetails.Reason != "" {
		return r.IncompleteDetails.Reason
	}
	return "unknown reason"
}

func (r responsesResponse) messageOutput() (text, refusal string, hasText bool, err error) {
	var reply, rejected strings.Builder
	for _, raw := range r.Output {
		var item struct {
			Type    string          `json:"type"`
			Content json.RawMessage `json:"content"`
		}
		if err := json.Unmarshal(raw, &item); err != nil {
			return "", "", false, err
		}
		if item.Type != "message" {
			continue
		}
		var parts []struct {
			Type    string `json:"type"`
			Text    string `json:"text"`
			Refusal string `json:"refusal"`
		}
		if len(item.Content) != 0 {
			if err := json.Unmarshal(item.Content, &parts); err != nil {
				return "", "", false, err
			}
		}
		for _, part := range parts {
			switch part.Type {
			case "output_text":
				hasText = true
				reply.WriteString(part.Text)
			case "refusal":
				rejected.WriteString(part.Refusal)
			}
		}
	}
	return reply.String(), rejected.String(), hasText, nil
}

func responsesOutcome(provider, refusal string, hasText bool) error {
	if refusal != "" {
		return fmt.Errorf("%s: model refused: %s", provider, refusal)
	}
	if !hasText {
		return fmt.Errorf("%s: response contained no output text", provider)
	}
	return nil
}

type responsesStreamEvent struct {
	Type     string            `json:"type"`
	Delta    string            `json:"delta"`
	Refusal  string            `json:"refusal"`
	Message  string            `json:"message"`
	Response responsesResponse `json:"response"`
	Part     struct {
		Type string `json:"type"`
	} `json:"part"`
}

type messagesUsage struct {
	InputTokens        *int `json:"input_tokens"`
	OutputTokens       *int `json:"output_tokens"`
	CacheCreationInput *int `json:"cache_creation_input_tokens"`
	CacheReadInput     *int `json:"cache_read_input_tokens"`
}

func (u messagesUsage) apiUsage() *apiUsage {
	promptTokens := u.InputTokens
	if promptTokens != nil {
		total := *promptTokens
		for _, cached := range []*int{u.CacheCreationInput, u.CacheReadInput} {
			if cached != nil {
				total += *cached
			}
		}
		promptTokens = &total
	}
	return &apiUsage{
		PromptTokens:     promptTokens,
		CompletionTokens: u.OutputTokens,
		PromptDetails:    &tokenDetails{CachedTokens: u.CacheReadInput},
	}
}

type messagesTextBlock struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type messagesResponse struct {
	ID         string            `json:"id"`
	Model      string            `json:"model"`
	Content    []json.RawMessage `json:"content"`
	StopReason string            `json:"stop_reason"`
	Usage      messagesUsage     `json:"usage"`
}

type messagesStreamEvent struct {
	Type         string           `json:"type"`
	Index        int              `json:"index"`
	Message      messagesResponse `json:"message"`
	ContentBlock json.RawMessage  `json:"content_block"`
	Delta        struct {
		Type        string          `json:"type"`
		Text        string          `json:"text"`
		Thinking    string          `json:"thinking"`
		Signature   string          `json:"signature"`
		PartialJSON string          `json:"partial_json"`
		Citation    json.RawMessage `json:"citation"`
		StopReason  string          `json:"stop_reason"`
	} `json:"delta"`
	Usage messagesUsage `json:"usage"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

func messagesOutcome(provider, stopReason string, hasText bool) error {
	switch stopReason {
	case "refusal":
		return fmt.Errorf("%s: model refused", provider)
	case "max_tokens", "model_context_window_exceeded", "pause_turn":
		return fmt.Errorf("%s: response incomplete: %s", provider, stopReason)
	case "tool_use":
		return fmt.Errorf("%s: tool calling is not supported", provider)
	}
	if !hasText {
		return fmt.Errorf("%s: response contained no output text", provider)
	}
	return nil
}

func postRequest(ctx context.Context, ep *Endpoint, body map[string]any) (*http.Response, time.Time, error) {
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, time.Time{}, err
	}
	path := "/chat/completions"
	api := ep.api()
	switch api {
	case apiResponses:
		path = "/responses"
	case apiMessages:
		path = "/messages"
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, ep.BaseURL, bytes.NewReader(payload))
	if err != nil {
		return nil, time.Time{}, err
	}
	if req.URL.Path == "" {
		req.URL.Path = "/" // JoinPath treats an empty base path as relative.
	}
	req.URL = req.URL.JoinPath(path)
	req.Header.Set("Content-Type", "application/json")
	if api == apiMessages {
		req.Header.Set("anthropic-version", "2023-06-01")
		if ep.APIKey != "" {
			req.Header.Set("x-api-key", ep.APIKey)
		}
	} else if ep.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+ep.APIKey)
	}
	for k, v := range ep.Headers {
		req.Header.Set(k, v)
	}

	client := &http.Client{
		CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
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
	if location := resp.Header.Get("Location"); resp.StatusCode >= 300 && resp.StatusCode < 400 && location != "" {
		return fmt.Errorf("%s: %s: redirect not followed (Location: %q)", ep.Provider, resp.Status, location)
	}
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

	if ep.api() == apiMessages {
		var parsed messagesResponse
		if err := json.Unmarshal(raw, &parsed); err != nil {
			return ExecutionResult{}, fmt.Errorf("%s: invalid response: %w", ep.Provider, err)
		}
		var text strings.Builder
		hasText := false
		for _, raw := range parsed.Content {
			var block messagesTextBlock
			if err := json.Unmarshal(raw, &block); err != nil {
				return ExecutionResult{}, fmt.Errorf("%s: invalid response: %w", ep.Provider, err)
			}
			if block.Type == "text" {
				hasText = true
				text.WriteString(block.Text)
			}
		}
		if err := messagesOutcome(ep.Provider, parsed.StopReason, hasText); err != nil {
			return ExecutionResult{}, err
		}
		return ExecutionResult{
			Text:    text.String(),
			Metrics: executionMetrics(parsed.ID, parsed.Model, parsed.Usage.apiUsage(), elapsed, nil),
			replay:  replayMessages(ep, parsed.Content),
		}, nil
	}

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
		text, refusal, hasText, err := parsed.messageOutput()
		if err != nil {
			return ExecutionResult{}, fmt.Errorf("%s: invalid response: %w", ep.Provider, err)
		}
		if err := responsesOutcome(ep.Provider, refusal, hasText); err != nil {
			return ExecutionResult{}, err
		}
		return ExecutionResult{
			Text:    text,
			Metrics: executionMetrics(parsed.ID, parsed.Model, parsed.Usage.apiUsage(), elapsed, nil),
			replay:  newReplyReplay(ep, parsed.Output...),
		}, nil
	}

	var parsed chatResponse
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return ExecutionResult{}, fmt.Errorf("%s: invalid response: %w", ep.Provider, err)
	}
	if parsed.Error != nil {
		return ExecutionResult{}, fmt.Errorf("%s: %s", ep.Provider, parsed.Error.Message)
	}
	for _, choice := range parsed.Choices {
		if choice.Index == 0 {
			var reply chatReply
			if len(choice.Message) != 0 {
				if err := json.Unmarshal(choice.Message, &reply); err != nil {
					return ExecutionResult{}, fmt.Errorf("%s: invalid response: %w", ep.Provider, err)
				}
			}
			if err := chatOutcome(ep.Provider, choice.FinishReason, reply); err != nil {
				return ExecutionResult{}, err
			}
			result := ExecutionResult{
				Text:    reply.Content,
				Metrics: executionMetrics(parsed.ID, parsed.Model, parsed.Usage, elapsed, nil),
			}
			var fields map[string]json.RawMessage
			if len(choice.Message) != 0 && json.Unmarshal(choice.Message, &fields) == nil && fields != nil {
				message := choice.Message
				if _, ok := fields["role"]; !ok {
					// History needs a role even when a compatible endpoint omits it.
					result.originalChatReply = message
					message = chatMessage(fields)
				}
				result.replay = newReplyReplay(ep, message)
			}
			return result, nil
		}
	}
	return ExecutionResult{}, fmt.Errorf("%s: response contained no choices at index 0", ep.Provider)
}

func enableStreaming(ep *Endpoint, body map[string]any, includeUsage bool) map[string]any {
	streamBody := make(map[string]any, len(body)+2)
	for key, value := range body {
		streamBody[key] = value
	}
	streamBody["stream"] = true
	if includeUsage && ep.api() == apiChatCompletions {
		configured, _ := body["stream_options"].(map[string]any)
		streamOptions := make(map[string]any, len(configured)+1)
		streamOptions["include_usage"] = true
		for key, value := range configured {
			streamOptions[key] = value
		}
		streamBody["stream_options"] = streamOptions
	}
	return streamBody
}

// ExecuteStream writes text as it arrives and returns the complete text plus
// metadata. TTFT is measured at the first non-empty text write.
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
	var native messagesResponse
	var blocks messagesBlocks
	var responseOutput []json.RawMessage
	chat := make(replayDeltas)
	hasText := false
	responseCompleted := false
	api := ep.api()
	const maxEventSize = 10 * 1024 * 1024
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 64*1024), maxEventSize)
	var fields []byte
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) != 0 {
			if value, ok := bytes.CutPrefix(line, []byte("data:")); ok || bytes.Equal(line, []byte("data")) {
				value = bytes.TrimPrefix(value, []byte(" "))
				if len(fields)+len(value)+1 > maxEventSize {
					return ExecutionResult{}, fmt.Errorf("%s: stream event exceeds %d bytes", ep.Provider, maxEventSize)
				}
				fields = append(append(fields, value...), '\n')
			}
			continue
		}
		// Only a blank line dispatches an event, even at EOF.
		data := bytes.TrimSpace(fields)
		fields = fields[:0]
		if bytes.Equal(data, []byte("[DONE]")) {
			if api == apiChatCompletions {
				responseCompleted = true
			}
			break
		}
		if len(data) == 0 {
			continue
		}

		var content string
		var outcome error
		if api == apiMessages {
			// message_delta usage is cumulative but may omit fields, so decode
			// it over the usage seen so far.
			event := messagesStreamEvent{Usage: native.Usage}
			if err := json.Unmarshal(data, &event); err != nil {
				return ExecutionResult{}, fmt.Errorf("%s: invalid stream event: %w", ep.Provider, err)
			}
			if event.Error != nil {
				return ExecutionResult{}, fmt.Errorf("%s: %s", ep.Provider, event.Error.Message)
			}
			if event.Type == "message_stop" {
				responseCompleted = true
				break
			}
			switch event.Type {
			case "error":
				return ExecutionResult{}, fmt.Errorf("%s: stream error", ep.Provider)
			case "message_start":
				native = event.Message
			case "message_delta":
				native.Usage = event.Usage
				if event.Delta.StopReason != "" {
					native.StopReason = event.Delta.StopReason
				}
			case "content_block_start":
				var block messagesTextBlock
				if err := json.Unmarshal(event.ContentBlock, &block); err != nil {
					return ExecutionResult{}, fmt.Errorf("%s: invalid stream event: %w", ep.Provider, err)
				}
				blocks.start(event.Index, event.ContentBlock)
				if block.Type == "text" {
					hasText = true
					content = block.Text
				}
			case "content_block_delta":
				blocks.delta(event)
				if event.Delta.Type == "text_delta" {
					hasText = true
					content = event.Delta.Text
				}
			case "content_block_stop":
				blocks.stop(event.Index)
			}
		} else if api == apiResponses {
			var event responsesStreamEvent
			if err := json.Unmarshal(data, &event); err != nil {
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
				sent := text.String()
				reply, rejected := sent, refusal.String()
				if len(event.Response.Output) > 0 {
					finalText, finalRefusal, finalHasText, err := event.Response.messageOutput()
					if err != nil {
						return ExecutionResult{}, fmt.Errorf("%s: invalid stream event: %w", ep.Provider, err)
					}
					reply, hasText = finalText, finalHasText
					if finalRefusal != "" {
						rejected = finalRefusal
					}
				}
				if err := responsesOutcome(ep.Provider, rejected, hasText); err != nil {
					return ExecutionResult{}, err
				}
				var ok bool
				content, ok = strings.CutPrefix(reply, sent)
				if !ok {
					return ExecutionResult{}, fmt.Errorf("%s: final response text does not match streamed text", ep.Provider)
				}
				responseCompleted = true
				responseOutput = event.Response.Output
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
				hasText = true
				content = event.Delta
			case "response.output_text.done":
				hasText = true
			case "response.content_part.added", "response.content_part.done":
				hasText = hasText || event.Part.Type == "output_text"
			}
		} else {
			var chunk streamResponse
			if err := json.Unmarshal(data, &chunk); err != nil {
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
				if choice.Index == 0 {
					var reply chatReply
					if len(choice.Delta) != 0 {
						if err := json.Unmarshal(choice.Delta, &reply); err != nil {
							return ExecutionResult{}, fmt.Errorf("%s: invalid stream event: %w", ep.Provider, err)
						}
					}
					content = reply.Content
					outcome = chatOutcome(ep.Provider, choice.FinishReason, reply)
					if outcome == nil {
						if err := chat.read(choice.Delta); err != nil {
							return ExecutionResult{}, fmt.Errorf("%s: invalid stream event: %w", ep.Provider, err)
						}
					}
					responseCompleted = responseCompleted || choice.FinishReason != ""
					break
				}
			}
		}
		if content != "" {
			if ttft == nil {
				first := time.Since(started)
				ttft = &first
			}
			if _, err := io.WriteString(out, content); err != nil {
				return ExecutionResult{}, err
			}
			text.WriteString(content)
		}
		if outcome != nil {
			return ExecutionResult{}, outcome
		}
		if api == apiResponses && responseCompleted {
			break
		}
	}
	if err := scanner.Err(); err != nil {
		return ExecutionResult{}, fmt.Errorf("%s: %w", ep.Provider, err)
	}
	var replay *replyReplay
	if api == apiMessages {
		if !responseCompleted {
			return ExecutionResult{}, fmt.Errorf("%s: stream ended before message_stop", ep.Provider)
		}
		if err := messagesOutcome(ep.Provider, native.StopReason, hasText); err != nil {
			return ExecutionResult{}, err
		}
		id, model, usage = native.ID, native.Model, native.Usage.apiUsage()
		replay = replayMessages(ep, blocks.content())
	} else if api == apiResponses {
		if !responseCompleted {
			return ExecutionResult{}, fmt.Errorf("%s: stream ended before terminal response event", ep.Provider)
		}
		replay = newReplyReplay(ep, responseOutput...)
	} else if !responseCompleted {
		return ExecutionResult{}, fmt.Errorf("%s: stream ended before [DONE] or a finish reason", ep.Provider)
	} else {
		replay = chat.complete(ep)
	}
	elapsed := time.Since(started)
	return ExecutionResult{
		Text:    text.String(),
		Metrics: executionMetrics(id, model, usage, elapsed, ttft),
		replay:  replay,
	}, nil
}
