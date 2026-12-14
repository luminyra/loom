// Package responses is the OpenAI Responses dialect of loom
// (POST /v1/responses), as spoken by Codex and newer OpenAI SDKs.
//
// Requests for OpenAI are stateless: they set store to false and ask for
// encrypted reasoning, which comes back as the signature of thinking parts
// and goes upstream again as reasoning items. A request that continues a
// stored response (previous_response_id, conversation or item_reference)
// cannot be translated and fails with loom.ErrStateful; it can still pass
// through to an upstream of this dialect. Built-in tools such as web_search
// survive only between Responses clients and Responses upstreams. Function
// tools are sent with strict set to false unless the request sets it, since
// strict schemas reject most hand-written ones.
package responses

import "github.com/luminyra/loom"

const name = "responses"

// API is the Responses dialect. Use [Dialect].
type API struct{}

// Dialect speaks OpenAI Responses.
var Dialect loom.Dialect = API{}

// Name returns "responses".
func (API) Name() string { return name }
