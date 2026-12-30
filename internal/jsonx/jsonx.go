// Package jsonx edits members of a JSON object in place, keeping every other
// byte of the document.
package jsonx

import (
	"bytes"
	"encoding/json/jsontext"
	"errors"
	"io"
)

// ErrNotObject reports a document that is not a JSON object.
var ErrNotObject = errors.New("not a JSON object")

// Member returns the byte range of the value of the top-level member name.
func Member(body []byte, name string) (start, end int, ok bool, err error) {
	d := jsontext.NewDecoder(bytes.NewReader(body))
	if err := Open(d); err != nil {
		return 0, 0, false, err
	}
	for d.PeekKind() == '"' {
		tok, err := d.ReadToken()
		if err != nil {
			return 0, 0, false, err
		}
		if tok.String() == name {
			v, err := d.ReadValue()
			if err != nil {
				return 0, 0, false, err
			}
			end = int(d.InputOffset())
			return end - len(v), end, true, nil
		}
		if err := d.SkipValue(); err != nil {
			return 0, 0, false, err
		}
	}
	if _, err := d.ReadToken(); err != nil {
		return 0, 0, false, err
	}
	return 0, 0, false, nil
}

// MaxDepth is how deep the objects and arrays of a request may nest. JSON
// schemas and tool arguments, the deepest that clients send, stay far below.
const MaxDepth = 200

// ErrDepth reports a document that nests deeper than MaxDepth.
var ErrDepth = errors.New("the body nests deeper than 200 levels")

// CheckDepth fails for a document that nests deeper than MaxDepth. It does
// not otherwise check that body is JSON.
func CheckDepth(body []byte) error {
	depth, quoted := 0, false
	for i := 0; i < len(body); i++ {
		switch c := body[i]; {
		case quoted && c == '\\':
			i++
		case c == '"':
			quoted = !quoted
		case quoted:
		case c == '{', c == '[':
			if depth++; depth > MaxDepth {
				return ErrDepth
			}
		case c == '}', c == ']':
			depth--
		}
	}
	return nil
}

// Open reads the opening brace of an object.
func Open(d *jsontext.Decoder) error {
	tok, err := d.ReadToken()
	if err != nil {
		if err == io.EOF {
			return ErrNotObject
		}
		return err
	}
	if tok.Kind() != '{' {
		return ErrNotObject
	}
	return nil
}

// Set replaces the value of the top-level member name with value, or adds
// the member first in the object when it is absent.
func Set(body []byte, name string, value []byte) ([]byte, error) {
	start, end, ok, err := Member(body, name)
	if err != nil {
		return nil, err
	}
	if ok {
		out := make([]byte, 0, len(body)-(end-start)+len(value))
		out = append(out, body[:start]...)
		out = append(out, value...)
		return append(out, body[end:]...), nil
	}
	brace := bytes.IndexByte(body, '{')
	rest := bytes.TrimLeft(body[brace+1:], " \t\r\n")
	out := make([]byte, 0, len(body)+len(name)+len(value)+4)
	out = append(out, body[:brace+1]...)
	out, _ = jsontext.AppendQuote(out, name)
	out = append(out, ':')
	out = append(out, value...)
	if len(rest) > 0 && rest[0] != '}' {
		out = append(out, ',')
	}
	return append(out, body[brace+1:]...), nil
}

// SetPath replaces the value of the member at path, such as
// ["message", "model"] for a member of a top-level object member, with
// value. It reports false, and returns body unchanged, when a member on the
// path is absent or not an object.
func SetPath(body []byte, value []byte, path ...string) ([]byte, bool, error) {
	start, end := 0, len(body)
	for _, name := range path {
		s, e, ok, err := Member(body[start:end], name)
		if err != nil {
			if err == ErrNotObject && start > 0 {
				return body, false, nil
			}
			return body, false, err
		}
		if !ok {
			return body, false, nil
		}
		start, end = start+s, start+e
	}
	out := make([]byte, 0, len(body)-(end-start)+len(value))
	out = append(out, body[:start]...)
	out = append(out, value...)
	return append(out, body[end:]...), true, nil
}

// String returns s as a JSON string.
func String(s string) []byte {
	b, _ := jsontext.AppendQuote(nil, s)
	return b
}
