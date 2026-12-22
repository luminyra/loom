package gemini

import (
	"bytes"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"strings"

	"github.com/luminyra/loom/internal/wire"
)

// jsonSchema turns Google's Schema, a subset of OpenAPI, into JSON Schema:
// its types are in upper case, nullable is a member of its own and its
// sizes may be strings. The members keep their order. A value that is not
// a schema is returned as it is.
func jsonSchema(v jsontext.Value) jsontext.Value {
	if v.Kind() != '{' {
		return v
	}
	members, ok := objectMembers(v)
	if !ok {
		return v
	}
	nullable := false
	for _, m := range members {
		nullable = nullable || (m.name == "nullable" && m.value.Kind() == 't')
	}
	out := members[:0]
	for _, m := range members {
		switch m.name {
		case "nullable":
			continue
		case "type":
			var t string
			if json.Unmarshal(m.value, &t) != nil {
				break
			}
			if t == "TYPE_UNSPECIFIED" {
				continue
			}
			t = strings.ToLower(t)
			if nullable && t != "null" {
				m.value, _ = wire.Marshal([]string{t, "null"})
			} else {
				m.value, _ = wire.Marshal(t)
			}
		case "properties", "$defs", "defs":
			if props, ok := objectMembers(m.value); ok {
				for i := range props {
					props[i].value = jsonSchema(props[i].value)
				}
				m.value = object(props)
			}
		case "items", "additionalProperties":
			m.value = jsonSchema(m.value)
		case "anyOf", "prefixItems":
			var list []jsontext.Value
			if json.Unmarshal(m.value, &list) == nil {
				for i := range list {
					list[i] = jsonSchema(list[i])
				}
				m.value, _ = wire.Marshal(list)
			}
		case "minItems", "maxItems", "minLength", "maxLength", "minProperties", "maxProperties":
			var n string
			if json.Unmarshal(m.value, &n) == nil && jsontext.Value(n).Kind() == '0' && jsontext.Value(n).IsValid() {
				m.value = jsontext.Value(n)
			}
		}
		out = append(out, m)
	}
	return object(out)
}

type member struct {
	name  string
	value jsontext.Value
}

func objectMembers(v jsontext.Value) ([]member, bool) {
	d := jsontext.NewDecoder(bytes.NewReader(v))
	if tok, err := d.ReadToken(); err != nil || tok.Kind() != '{' {
		return nil, false
	}
	var out []member
	for d.PeekKind() == '"' {
		tok, err := d.ReadToken()
		if err != nil {
			return nil, false
		}
		name := tok.String()
		value, err := d.ReadValue()
		if err != nil {
			return nil, false
		}
		out = append(out, member{name, value.Clone()})
	}
	return out, true
}

func object(members []member) jsontext.Value {
	out := []byte{'{'}
	for i, m := range members {
		if i > 0 {
			out = append(out, ',')
		}
		out, _ = jsontext.AppendQuote(out, m.name)
		out = append(append(out, ':'), m.value...)
	}
	return append(out, '}')
}
