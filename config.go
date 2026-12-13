package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"gopkg.in/yaml.v3"
)

const (
	apiChatCompletions = "chat_completions"
	apiResponses       = "responses"
	apiMessages        = "messages"
)

// ProviderConfig describes how to reach one model endpoint.
type ProviderConfig struct {
	API                string            `yaml:"api"`
	BaseURL            string            `yaml:"base_url"`
	APIKey             string            `yaml:"api_key"`
	APIKeyEnv          string            `yaml:"api_key_env"`
	Headers            map[string]string `yaml:"headers"`
	InsecureSkipVerify bool              `yaml:"insecure_skip_verify"`
	ReplayFields       []string          `yaml:"replay_fields"`
}

// Config is the user-level configuration file
// (~/.config/dotprompt-cli/config.yaml).
type Config struct {
	DefaultModel string                    `yaml:"default_model"`
	Providers    map[string]ProviderConfig `yaml:"providers"`
}

// builtinProviders are usable without any config file, given the API key env var.
var builtinProviders = map[string]ProviderConfig{
	"openai":    {API: apiResponses, BaseURL: "https://api.openai.com/v1", APIKeyEnv: "OPENAI_API_KEY"},
	"anthropic": {API: apiMessages, BaseURL: "https://api.anthropic.com/v1", APIKeyEnv: "ANTHROPIC_API_KEY"},
}

// DefaultConfigPath honors $XDG_CONFIG_HOME and falls back to ~/.config.
func DefaultConfigPath() string {
	dir := os.Getenv("XDG_CONFIG_HOME")
	if dir == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return ""
		}
		dir = filepath.Join(home, ".config")
	}
	return filepath.Join(dir, "dotprompt-cli", "config.yaml")
}

// LoadConfig reads the config file at path. A missing file is not an error
// unless the path was set explicitly.
func LoadConfig(path string, explicit bool) (*Config, error) {
	cfg := &Config{}
	if path == "" {
		return cfg, nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) && !explicit {
			return cfg, nil
		}
		return nil, err
	}
	if err := yaml.Unmarshal(raw, cfg); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return cfg, nil
}

// Endpoint is a fully resolved model target.
type Endpoint struct {
	Provider string
	Model    string
	ProviderConfig
}

// ResolveEndpoint splits a "provider/model" reference and resolves the
// provider from user config, then built-ins.
func (c *Config) ResolveEndpoint(modelRef string) (*Endpoint, error) {
	provider, model, ok := strings.Cut(modelRef, "/")
	if !ok || provider == "" || model == "" {
		return nil, fmt.Errorf("model %q must have the form provider/model", modelRef)
	}
	pc, found := c.Providers[provider]
	if !found {
		pc, found = builtinProviders[provider]
	} else if pc.API == "" {
		pc.API = builtinProviders[provider].API
	}
	if !found {
		return nil, fmt.Errorf("unknown provider %q: define it under providers in %s", provider, DefaultConfigPath())
	}
	if pc.BaseURL == "" {
		return nil, fmt.Errorf("provider %q has no base_url configured", provider)
	}
	if pc.API == "" {
		pc.API = apiChatCompletions
	}
	if pc.API != apiChatCompletions && pc.API != apiResponses && pc.API != apiMessages {
		return nil, fmt.Errorf("provider %q has unsupported api %q (want chat_completions, responses, or messages)", provider, pc.API)
	}
	if pc.API == apiChatCompletions {
		for _, field := range pc.ReplayFields {
			switch field {
			case "", "role", "content":
				return nil, fmt.Errorf("provider %q has invalid replay_fields entry %q", provider, field)
			}
		}
	}
	if pc.APIKey == "" && pc.APIKeyEnv != "" {
		pc.APIKey = os.Getenv(pc.APIKeyEnv)
	}
	return &Endpoint{Provider: provider, Model: model, ProviderConfig: pc}, nil
}
