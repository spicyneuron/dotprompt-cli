package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestResolveEndpoint(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "sk-test")
	t.Setenv("ANTHROPIC_API_KEY", "anthropic-test")
	t.Setenv("MY_KEY", "custom-key")
	cfg := &Config{Providers: map[string]ProviderConfig{
		"home":      {BaseURL: "https://home:9999/v1", APIKey: "static"},
		"envkey":    {BaseURL: "https://x/v1", APIKeyEnv: "MY_KEY"},
		"nourl":     {APIKey: "k"},
		"badapi":    {API: "unknown", BaseURL: "https://x/v1"},
		"badreplay": {BaseURL: "https://x/v1", ReplayFields: []string{"content"}},
		"openai":    {BaseURL: "https://proxy/v1", APIKey: "override"},
		"anthropic": {API: apiChatCompletions, BaseURL: "https://api.anthropic.com/v1", APIKeyEnv: "ANTHROPIC_API_KEY"},
	}}

	tests := []struct {
		name     string
		modelRef string
		wantBase string
		wantKey  string
		wantName string
		wantAPI  string
		wantErr  string
	}{
		{
			name:     "explicit api overrides builtin default",
			modelRef: "anthropic/claude-sonnet",
			wantBase: "https://api.anthropic.com/v1",
			wantKey:  "anthropic-test",
			wantName: "claude-sonnet",
		},
		{
			name:     "user provider",
			modelRef: "home/utility",
			wantBase: "https://home:9999/v1",
			wantKey:  "static",
			wantName: "utility",
		},
		{
			name:     "user provider overrides builtin",
			modelRef: "openai/model",
			wantBase: "https://proxy/v1",
			wantKey:  "override",
			wantName: "model",
			wantAPI:  apiResponses,
		},
		{
			name:     "api key from env",
			modelRef: "envkey/m",
			wantBase: "https://x/v1",
			wantKey:  "custom-key",
			wantName: "m",
		},
		{
			name:     "model name may contain slashes",
			modelRef: "home/org/model-v1",
			wantBase: "https://home:9999/v1",
			wantKey:  "static",
			wantName: "org/model-v1",
		},
		{name: "missing provider prefix", modelRef: "model", wantErr: "provider/model"},
		{name: "unknown provider", modelRef: "nope/m", wantErr: "unknown provider"},
		{name: "provider without base_url", modelRef: "nourl/m", wantErr: "no base_url"},
		{name: "unsupported api", modelRef: "badapi/m", wantErr: "unsupported api"},
		{name: "replay cannot replace content", modelRef: "badreplay/m", wantErr: "invalid replay_fields"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ep, err := cfg.ResolveEndpoint(tt.modelRef)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("got err %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if ep.BaseURL != tt.wantBase {
				t.Errorf("base_url = %q, want %q", ep.BaseURL, tt.wantBase)
			}
			if ep.APIKey != tt.wantKey {
				t.Errorf("api_key = %q, want %q", ep.APIKey, tt.wantKey)
			}
			if ep.Model != tt.wantName {
				t.Errorf("model = %q, want %q", ep.Model, tt.wantName)
			}
			wantAPI := tt.wantAPI
			if wantAPI == "" {
				wantAPI = apiChatCompletions
			}
			if ep.API != wantAPI {
				t.Errorf("api = %q, want %q", ep.API, wantAPI)
			}
		})
	}

	for ref, want := range map[string]string{"openai/gpt-5": apiResponses, "anthropic/claude-sonnet": apiMessages} {
		ep, err := (&Config{}).ResolveEndpoint(ref)
		if err != nil {
			t.Fatal(err)
		}
		if ep.API != want {
			t.Errorf("built-in %s api = %q, want %q", ref, ep.API, want)
		}
		if ep.APIKey == "" {
			t.Errorf("built-in %s has no api key from env", ref)
		}
	}
}

func TestLoadConfig(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.yaml")
	content := "default_model: home/utility\nproviders:\n  home:\n    api: responses\n    base_url: https://home/v1\n    insecure_skip_verify: true\n"
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}

	cfg, err := LoadConfig(path, true)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.DefaultModel != "home/utility" {
		t.Errorf("default_model = %q", cfg.DefaultModel)
	}
	if !cfg.Providers["home"].InsecureSkipVerify {
		t.Error("insecure_skip_verify not parsed")
	}
	if cfg.Providers["home"].API != apiResponses {
		t.Errorf("api = %q", cfg.Providers["home"].API)
	}

	missing := filepath.Join(t.TempDir(), "nope.yaml")
	if _, err := LoadConfig(missing, false); err != nil {
		t.Errorf("missing default config should not error, got %v", err)
	}
	if _, err := LoadConfig(missing, true); err == nil {
		t.Error("missing explicit config should error")
	}
}
