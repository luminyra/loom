package anthropic

import (
	"github.com/luminyra/loom/internal/jsonx"
	"github.com/luminyra/trans/sse"
)

// RewriteResponseModel replaces the model of a message.
func (Messages) RewriteResponseModel(body []byte, model string) ([]byte, error) {
	out, _, err := jsonx.SetPath(body, jsonx.String(model), "model")
	return out, err
}

// RewriteEventModel replaces the model of the message in message_start, the
// only event that names it.
func (Messages) RewriteEventModel(e sse.Event, model string) sse.Event {
	if e.Type != "message_start" && e.Type != "" {
		return e
	}
	if out, ok, err := jsonx.SetPath(e.Data, jsonx.String(model), "message", "model"); ok && err == nil {
		e.Data = out
	}
	return e
}
