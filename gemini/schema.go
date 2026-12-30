package gemini

import (
	"bytes"
	"cmp"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"slices"
	"strings"
)

// jsonSchema turns Google's Schema, a subset of OpenAPI, into JSON Schema:
// its types are in upper case, nullable is a member of its own and its
// sizes may be strings. The members keep their order. A value that is not
// a schema is returned as it is. It reads the schema once, however deep it
// nests.
func jsonSchema(v jsontext.Value) jsontext.Value {
	if v.Kind() != '{' {
		return v
	}
	c := converter{d: jsontext.NewDecoder(bytes.NewReader(v)), out: make([]byte, 0, len(v))}
	if c.schema() != nil {
		return v
	}
	return c.result()
}

// converter copies a schema from d to out as JSON Schema.
type converter struct {
	d   *jsontext.Decoder
	out []byte
	// nullable are the types in out that also allow null, which a schema
	// may say after it named the type.
	nullable []span
}

type span struct{ start, end int }

// result returns what was copied, with "null" beside the nullable types.
func (c *converter) result() jsontext.Value {
	slices.SortFunc(c.nullable, func(a, b span) int { return cmp.Compare(a.start, b.start) })
	out, at := make([]byte, 0, len(c.out)+len(`[,"null"]`)*len(c.nullable)), 0
	for _, s := range c.nullable {
		out = append(append(out, c.out[at:s.start]...), '[')
		out = append(append(out, c.out[s.start:s.end]...), `,"null"]`...)
		at = s.end
	}
	return append(out, c.out[at:]...)
}

// schema copies one schema, or another value as it is.
func (c *converter) schema() error {
	if c.d.PeekKind() != '{' {
		return c.value()
	}
	var typ span
	nullable := false
	err := c.object(func(name string) error {
		switch name {
		case "nullable":
			v, err := c.d.ReadValue()
			nullable = v.Kind() == 't'
			return err
		case "type":
			if c.d.PeekKind() != '"' {
				break
			}
			tok, err := c.d.ReadToken()
			if err != nil {
				return err
			}
			t := tok.String()
			if t == "TYPE_UNSPECIFIED" {
				return nil
			}
			t = strings.ToLower(t)
			c.name(name)
			start := len(c.out)
			c.out, err = jsontext.AppendQuote(c.out, t)
			if t != "null" {
				typ = span{start, len(c.out)}
			}
			return err
		case "properties", "$defs", "defs":
			if c.d.PeekKind() != '{' {
				break
			}
			c.name(name)
			return c.object(func(name string) error {
				c.name(name)
				return c.schema()
			})
		case "items", "additionalProperties":
			c.name(name)
			return c.schema()
		case "anyOf", "prefixItems":
			if c.d.PeekKind() != '[' {
				break
			}
			c.name(name)
			return c.schemas()
		case "minItems", "maxItems", "minLength", "maxLength", "minProperties", "maxProperties":
			v, err := c.d.ReadValue()
			if err != nil {
				return err
			}
			var n string
			if json.Unmarshal(v, &n) == nil && jsontext.Value(n).Kind() == '0' && jsontext.Value(n).IsValid() {
				v = jsontext.Value(n)
			}
			c.name(name)
			c.out = append(c.out, v...)
			return nil
		}
		c.name(name)
		return c.value()
	})
	if nullable && typ != (span{}) {
		c.nullable = append(c.nullable, typ)
	}
	return err
}

// schemas copies an array of schemas.
func (c *converter) schemas() error {
	if _, err := c.d.ReadToken(); err != nil {
		return err
	}
	c.out = append(c.out, '[')
	for first := true; c.d.PeekKind() != ']'; first = false {
		if !first {
			c.out = append(c.out, ',')
		}
		if err := c.schema(); err != nil {
			return err
		}
	}
	c.out = append(c.out, ']')
	_, err := c.d.ReadToken()
	return err
}

// object copies the braces of an object, calling member for the value of
// each name; a member that does not write its name is left out.
func (c *converter) object(member func(name string) error) error {
	if _, err := c.d.ReadToken(); err != nil {
		return err
	}
	c.out = append(c.out, '{')
	for c.d.PeekKind() != '}' {
		tok, err := c.d.ReadToken()
		if err != nil {
			return err
		}
		if err := member(tok.String()); err != nil {
			return err
		}
	}
	c.out = append(c.out, '}')
	_, err := c.d.ReadToken()
	return err
}

// name writes the name of the next member of an object.
func (c *converter) name(name string) {
	if c.out[len(c.out)-1] != '{' {
		c.out = append(c.out, ',')
	}
	c.out, _ = jsontext.AppendQuote(c.out, name)
	c.out = append(c.out, ':')
}

// value copies a value as it is.
func (c *converter) value() error {
	v, err := c.d.ReadValue()
	c.out = append(c.out, v...)
	return err
}
