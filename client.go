package main

import (
	"context"
	"crypto/tls"
	"fmt"
	"math"
	"net/http"
	"os"

	openai "github.com/sashabaranov/go-openai"
)

// BuildRequest maps the prompt's frontmatter config and rendered messages to
// an OpenAI-compatible chat completion request.
func BuildRequest(p *Prompt, model string, messages []Message) (openai.ChatCompletionRequest, error) {
	req := openai.ChatCompletionRequest{Model: model}
	for _, m := range messages {
		req.Messages = append(req.Messages, openai.ChatCompletionMessage{Role: m.Role, Content: m.Content})
	}
	for key, value := range p.Frontmatter.Config {
		switch key {
		case "temperature":
			req.Temperature = float32(toFloat(value))
			if req.Temperature == 0 {
				// go-openai omits zero values; this sentinel keeps an
				// explicit temperature: 0 on the wire.
				req.Temperature = math.SmallestNonzeroFloat32
			}
		case "topP":
			req.TopP = float32(toFloat(value))
		case "maxOutputTokens":
			req.MaxTokens = int(toFloat(value))
		case "stopSequences":
			seqs, _ := value.([]any)
			for _, s := range seqs {
				req.Stop = append(req.Stop, fmt.Sprint(s))
			}
		default:
			fmt.Fprintf(os.Stderr, "warning: ignoring unsupported config field %q\n", key)
		}
	}
	switch p.Frontmatter.Output.Format {
	case "", "text":
	case "json":
		req.ResponseFormat = &openai.ChatCompletionResponseFormat{
			Type: openai.ChatCompletionResponseFormatTypeJSONObject,
		}
	default:
		return req, fmt.Errorf("unsupported output format %q (want text or json)", p.Frontmatter.Output.Format)
	}
	return req, nil
}

func toFloat(v any) float64 {
	switch n := v.(type) {
	case int:
		return float64(n)
	case float64:
		return n
	}
	return 0
}

// Execute sends the request to the endpoint and returns the response text.
func Execute(ctx context.Context, ep *Endpoint, req openai.ChatCompletionRequest) (string, error) {
	cfg := openai.DefaultConfig(ep.APIKey)
	cfg.BaseURL = ep.BaseURL
	transport := http.DefaultTransport
	if ep.InsecureSkipVerify {
		fmt.Fprintf(os.Stderr, "WARNING: TLS certificate verification disabled for provider %q\n", ep.Provider)
		transport = &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}
	}
	cfg.HTTPClient = &http.Client{Transport: &headerTransport{base: transport, headers: ep.Headers}}

	resp, err := openai.NewClientWithConfig(cfg).CreateChatCompletion(ctx, req)
	if err != nil {
		return "", fmt.Errorf("%s: %w", ep.Provider, err)
	}
	if len(resp.Choices) == 0 {
		return "", fmt.Errorf("%s: response contained no choices", ep.Provider)
	}
	return resp.Choices[0].Message.Content, nil
}

// headerTransport adds configured extra headers to every request.
type headerTransport struct {
	base    http.RoundTripper
	headers map[string]string
}

func (t *headerTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	for k, v := range t.headers {
		r.Header.Set(k, v)
	}
	return t.base.RoundTrip(r)
}
