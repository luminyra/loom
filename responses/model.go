package responses

import (
	"github.com/luminyra/loom/internal/jsonx"
	"github.com/luminyra/trans/sse"
)

// RewriteResponseModel replaces the model of a response.
func (API) RewriteResponseModel(body []byte, model string) ([]byte, error) {
	out, _, err := jsonx.SetPath(body, jsonx.String(model), "model")
	return out, err
}

// RewriteEventModel replaces the model of the response that the lifecycle
// events, such as response.created and response.completed, carry. Other
// events name no model and pass untouched.
func (API) RewriteEventModel(e sse.Event, model string) sse.Event {
	switch e.Type {
	case "response.created", "response.in_progress", "response.completed", "response.failed",
		"response.incomplete", "response.queued", "":
	default:
		return e
	}
	if out, ok, err := jsonx.SetPath(e.Data, jsonx.String(model), "response", "model"); ok && err == nil {
		e.Data = out
	}
	return e
}
