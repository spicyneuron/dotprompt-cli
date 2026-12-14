package main

import (
	"fmt"
	"sort"
	"strings"
)

// normalizeSchema converts a frontmatter schema to JSON Schema. Values that
// already look like JSON Schema (a map with "type" or "properties") pass
// through unchanged — the same detection rule upstream Dotprompt uses.
func normalizeSchema(v any) (any, error) {
	if m, ok := v.(map[string]any); ok {
		if _, has := m["type"]; has {
			return v, nil
		}
		if _, has := m["properties"]; has {
			return v, nil
		}
	}
	return parsePico(v)
}

var picoScalars = map[string]bool{
	"string": true, "integer": true, "number": true,
	"boolean": true, "null": true, "any": true,
}

// parsePico converts a Picoschema value: either a scalar type shorthand
// ("string, optional description") or a map of fields.
func parsePico(v any) (map[string]any, error) {
	switch val := v.(type) {
	case string:
		typ, desc, _ := strings.Cut(val, ",")
		typ = strings.TrimSpace(typ)
		if !picoScalars[typ] {
			return nil, fmt.Errorf("picoschema: unsupported type %q", typ)
		}
		schema := map[string]any{}
		if typ != "any" {
			schema["type"] = typ
		}
		if desc = strings.TrimSpace(desc); desc != "" {
			schema["description"] = desc
		}
		return schema, nil
	case map[string]any:
		return parsePicoObject(val)
	default:
		return nil, fmt.Errorf("picoschema: expected type name or field map, got %T", v)
	}
}

// parsePicoObject converts a map of "name[?][(kind, description)]" fields
// into a JSON Schema object.
func parsePicoObject(fields map[string]any) (map[string]any, error) {
	properties := map[string]any{}
	schema := map[string]any{
		"type":                 "object",
		"properties":           properties,
		"additionalProperties": false,
	}
	var required []string

	for key, value := range fields {
		if key == "(*)" {
			wildcard, err := parsePico(value)
			if err != nil {
				return nil, err
			}
			schema["additionalProperties"] = wildcard
			continue
		}

		name, annotation, hasAnnotation := strings.Cut(key, "(")
		name = strings.TrimSpace(name)
		optional := strings.HasSuffix(name, "?")
		name = strings.TrimSuffix(name, "?")
		if name == "" {
			return nil, fmt.Errorf("picoschema: invalid field name %q", key)
		}
		if _, exists := properties[name]; exists {
			return nil, fmt.Errorf("picoschema: duplicate field %q", name)
		}

		var prop map[string]any
		var err error
		if !hasAnnotation {
			prop, err = parsePico(value)
			if err != nil {
				return nil, err
			}
		} else {
			kind, desc, _ := strings.Cut(strings.TrimSuffix(annotation, ")"), ",")
			switch strings.TrimSpace(kind) {
			case "array":
				items, err := parsePico(value)
				if err != nil {
					return nil, err
				}
				prop = map[string]any{"type": "array", "items": items}
			case "object":
				prop, err = parsePico(value)
				if err != nil {
					return nil, err
				}
			case "enum":
				values, ok := value.([]any)
				if !ok {
					return nil, fmt.Errorf("picoschema: enum field %q needs a list of values", name)
				}
				if optional {
					values = append(values, nil)
				}
				prop = map[string]any{"enum": values}
			default:
				return nil, fmt.Errorf("picoschema: unsupported annotation %q on field %q (want array, object, or enum)", kind, name)
			}
			if desc = strings.TrimSpace(desc); desc != "" {
				prop["description"] = desc
			}
		}

		if optional {
			if t, ok := prop["type"]; ok {
				prop["type"] = []any{t, "null"}
			}
		} else {
			required = append(required, name)
		}
		properties[name] = prop
	}

	if len(required) > 0 {
		sort.Strings(required) // deterministic despite map iteration order
		schema["required"] = required
	}
	return schema, nil
}
