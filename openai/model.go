package openai

import (
	"bytes"

	"github.com/luminyra/loom/internal/jsonx"
	"github.com/luminyra/trans/sse"
)

// RewriteResponseModel replaces the model of a completion.
func (Chat) RewriteResponseModel(body []byte, model string) ([]byte, error) {
	out, _, err := jsonx.SetPath(body, jsonx.String(model), "model")
	return out, err
}

// RewriteEventModel replaces the model of a chunk.
func (Chat) RewriteEventModel(e sse.Event, model string) sse.Event {
	if bytes.Equal(e.Data, []byte("[DONE]")) {
		return e
	}
	if out, ok, err := jsonx.SetPath(e.Data, jsonx.String(model), "model"); ok && err == nil {
		e.Data = out
	}
	return e
}
