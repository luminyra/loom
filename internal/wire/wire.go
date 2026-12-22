// Package wire holds helpers shared by the dialect packages: server-sent
// event frames, data URLs and deterministic identifiers.
package wire

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"hash/fnv"
	"io"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Frame writes one server-sent event with an optional event type. data must
// not contain line breaks, as compact JSON does not.
func Frame(w io.Writer, event string, data []byte) error {
	n := len(data) + 8
	if event != "" {
		n += len(event) + 8
	}
	b := make([]byte, 0, n)
	if event != "" {
		b = append(b, "event: "...)
		b = append(b, event...)
		b = append(b, '\n')
	}
	b = append(b, "data: "...)
	b = append(b, data...)
	b = append(b, "\n\n"...)
	_, err := w.Write(b)
	return err
}

// JSONFrame marshals v and writes it as one event.
func JSONFrame(w io.Writer, event string, v any) error {
	data, err := Marshal(v)
	if err != nil {
		return err
	}
	return Frame(w, event, data)
}

// ParseDataURL splits a data URL into its media type and base64 data.
func ParseDataURL(url string) (mime, data string, ok bool) {
	rest, ok := strings.CutPrefix(url, "data:")
	if !ok {
		return "", "", false
	}
	meta, data, ok := strings.Cut(rest, ",")
	if !ok {
		return "", "", false
	}
	mime, b64 := strings.CutSuffix(meta, ";base64")
	if !b64 {
		return "", "", false
	}
	return mime, data, true
}

// DataURL builds a base64 data URL.
func DataURL(mime, data string) string { return "data:" + mime + ";base64," + data }

// ID derives a stable identifier from parts, with a prefix.
func ID(prefix string, parts ...string) string {
	h := fnv.New64a()
	for _, p := range parts {
		_, _ = io.WriteString(h, p)
		_, _ = h.Write([]byte{0})
	}
	return prefix + strconv.FormatUint(h.Sum64(), 36)
}

// IsAudio reports an audio media type.
func IsAudio(mime string) bool { return strings.HasPrefix(strings.ToLower(mime), "audio/") }

// Args returns a JSON arguments object, "{}" when empty.
func Args(v jsontext.Value) jsontext.Value {
	if len(v) == 0 {
		return jsontext.Value("{}")
	}
	return v
}

// ArgsString returns arguments as the compact JSON string that OpenAI
// expects.
func ArgsString(v jsontext.Value) string {
	v = Args(v)
	c := slices.Clone(v)
	if c.Compact() != nil {
		return string(v)
	}
	return string(c)
}

// ParseArgs turns an OpenAI arguments string into a JSON value. Text that
// is not valid JSON, as a truncated call may produce, is kept as a JSON
// string so that it survives the trip.
func ParseArgs(s string) jsontext.Value {
	if s == "" {
		return nil
	}
	v := jsontext.Value(s)
	if v.IsValid() {
		return v
	}
	q, _ := jsontext.AppendQuote(nil, s)
	return q
}

// Ptr returns a pointer to a copy of v.
//
//go:fix inline
func Ptr[T any](v T) *T { return new(v) }

// Marshal encodes v with object members in a stable order.
func Marshal(v any) ([]byte, error) { return json.Marshal(v, json.Deterministic(true)) }

// RuneLen returns the number of Unicode code points of s, the unit of
// citation offsets.
func RuneLen(s string) int { return utf8.RuneCountInString(s) }
