package gemini

import (
	"github.com/luminyra/loom/internal/jsonx"
	"github.com/luminyra/trans/sse"
)

// RewriteResponseModel replaces the modelVersion of a response.
func (API) RewriteResponseModel(body []byte, model string) ([]byte, error) {
	out, _, err := jsonx.SetPath(body, jsonx.String(model), "modelVersion")
	return out, err
}

// RewriteEventModel replaces the modelVersion of a streamed response.
func (API) RewriteEventModel(e sse.Event, model string) sse.Event {
	if out, ok, err := jsonx.SetPath(e.Data, jsonx.String(model), "modelVersion"); ok && err == nil {
		e.Data = out
	}
	return e
}
