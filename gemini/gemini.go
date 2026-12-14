// Package gemini is the Google Gemini dialect of loom
// (POST /v1beta/models/{model}:generateContent and
// :streamGenerateContent?alt=sse).
//
// Gemini names the model and selects streaming in the URL, so a decoded
// request has neither; the caller sets them from the URL, and builds the URL
// from the request it encodes. Streams must use alt=sse.
//
// Gemini 3 signs function calls and turns away a call in history that lost
// its signature; such calls, and calls made by other models, are sent with
// [SkipSignature]. Calls and results without IDs get stable synthetic IDs
// and are paired by name. Built-in tools such as googleSearch survive only
// between Gemini clients and Gemini upstreams.
package gemini

import "github.com/luminyra/loom"

const name = "gemini"

// API is the Gemini dialect. Use [Dialect].
type API struct{}

// Dialect speaks Google Gemini.
var Dialect loom.Dialect = API{}

// Name returns "gemini".
func (API) Name() string { return name }
