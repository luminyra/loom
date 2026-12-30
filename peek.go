package loom

import (
	"bytes"
	"encoding/json/jsontext"
	"errors"
	"io"

	"github.com/luminyra/loom/internal/jsonx"
)

// Info is what [Peek] reads from a request body.
type Info struct {
	// Model is the model member, empty for Gemini, whose URL names it.
	Model string
	// Stream is the stream member. Gemini selects streaming by URL instead.
	Stream bool
	// MaxTokens is the output limit from max_tokens, max_completion_tokens,
	// max_output_tokens or generationConfig.maxOutputTokens, the largest
	// when a body sets several.
	MaxTokens int
	// IncludeUsage is stream_options.include_usage of an OpenAI Chat request.
	IncludeUsage bool
	// Stateful reports an OpenAI Responses request that continues a stored
	// response with previous_response_id or a conversation, so it can only
	// go to a provider that stores responses.
	Stateful bool
}

// Peek reads the members of a request body that routing needs, without
// decoding the rest. It works with every dialect's request. A body whose
// objects and arrays nest deeper than 200 levels is malformed.
func Peek(body []byte) (Info, error) {
	var info Info
	if err := jsonx.CheckDepth(body); err != nil {
		return info, Malformed(err)
	}
	d := jsontext.NewDecoder(bytes.NewReader(body))
	if err := jsonx.Open(d); err != nil {
		return info, Malformed(err)
	}
	for d.PeekKind() == '"' {
		name, err := d.ReadToken()
		if err != nil {
			return info, Malformed(err)
		}
		switch name.String() {
		case "model":
			err = scalar(d, func(t jsontext.Token) {
				if t.Kind() == '"' {
					info.Model = t.String()
				}
			})
		case "stream":
			err = scalar(d, func(t jsontext.Token) { info.Stream = t.Kind() == 't' })
		case "max_tokens", "max_completion_tokens", "max_output_tokens":
			err = scalar(d, func(t jsontext.Token) { info.MaxTokens = max(info.MaxTokens, intToken(t)) })
		case "previous_response_id", "conversation":
			info.Stateful = info.Stateful || d.PeekKind() != 'n'
			err = d.SkipValue()
		case "stream_options":
			err = members(d, func(name string, t jsontext.Token) {
				if name == "include_usage" {
					info.IncludeUsage = t.Kind() == 't'
				}
			})
		case "generationConfig", "generation_config":
			err = members(d, func(name string, t jsontext.Token) {
				if name == "maxOutputTokens" || name == "max_output_tokens" {
					info.MaxTokens = max(info.MaxTokens, intToken(t))
				}
			})
		default:
			err = d.SkipValue()
		}
		if err != nil {
			return info, Malformed(err)
		}
	}
	if _, err := d.ReadToken(); err != nil {
		return info, Malformed(err)
	}
	if _, err := d.ReadToken(); err != io.EOF {
		return info, Malformed(errors.New("data after the object"))
	}
	return info, nil
}

// scalar reads one value and passes it to f when it is a scalar.
func scalar(d *jsontext.Decoder, f func(jsontext.Token)) error {
	switch d.PeekKind() {
	case '{', '[':
		return d.SkipValue()
	}
	t, err := d.ReadToken()
	if err == nil {
		f(t)
	}
	return err
}

// members passes the scalar members of an object to f and skips the rest.
func members(d *jsontext.Decoder, f func(string, jsontext.Token)) error {
	if d.PeekKind() != '{' {
		return d.SkipValue()
	}
	if _, err := d.ReadToken(); err != nil {
		return err
	}
	for d.PeekKind() == '"' {
		name, err := d.ReadToken()
		if err != nil {
			return err
		}
		key := name.String()
		if err := scalar(d, func(t jsontext.Token) { f(key, t) }); err != nil {
			return err
		}
	}
	_, err := d.ReadToken()
	return err
}

func intToken(t jsontext.Token) int {
	if t.Kind() != '0' {
		return 0
	}
	f, err := t.Float()
	if err != nil || f < 0 || f > 1<<31 {
		return 0
	}
	return int(f)
}

// RewriteModel replaces the top-level model member of a body with model,
// keeping every other byte. A body without a model member, such as a Gemini
// request, is returned unchanged.
func RewriteModel(body []byte, model string) ([]byte, error) {
	start, end, ok, err := jsonx.Member(body, "model")
	if err != nil {
		return nil, Malformed(err)
	}
	if !ok {
		return body, nil
	}
	q := jsonx.String(model)
	out := make([]byte, 0, len(body)-(end-start)+len(q))
	out = append(out, body[:start]...)
	out = append(out, q...)
	return append(out, body[end:]...), nil
}
