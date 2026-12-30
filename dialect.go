package loom

import (
	"io"
	"slices"
	"strings"

	"github.com/luminyra/loom/internal/jsonx"
	"github.com/luminyra/trans/sse"
)

// Dialect is one provider API format. The sub-packages openai, responses,
// anthropic and gemini each provide one as their Dialect variable. The
// methods work on complete request and response bodies; the stream methods
// work event by event. Implementations are safe for concurrent use; the
// stream decoders and encoders they return are not.
type Dialect interface {
	// Name is the dialect's name, such as "anthropic". Two dialects with the
	// same name are the same format.
	Name() string

	// DecodeRequest parses a request body.
	DecodeRequest(body []byte) (*Request, error)
	// EncodeRequest renders req as a request body for this dialect.
	EncodeRequest(req *Request, opts *Options) ([]byte, error)
	// PrepareRequest adjusts a request body of this dialect that is
	// forwarded without translation, for example to ask for stream usage.
	PrepareRequest(body []byte) ([]byte, error)

	// DecodeResponse parses a non-streamed response body.
	// A body that reports the request's failure under a success status fails
	// with that *Error, beside a Response with the usage it reports.
	DecodeResponse(body []byte) (*Response, error)
	// EncodeResponse renders resp as a response body for this dialect.
	EncodeResponse(resp *Response, opts *Options) ([]byte, error)
	// ResponseUsage reads only the usage of a response body, and the failure
	// it reports, as DecodeResponse.
	ResponseUsage(body []byte) (Usage, error)

	// NewStreamDecoder returns a decoder of this dialect's event stream.
	NewStreamDecoder() StreamDecoder
	// NewStreamEncoder returns an encoder that writes this dialect's event
	// stream to w.
	NewStreamEncoder(w io.Writer, opts *Options) StreamEncoder

	// DecodeError parses an error response.
	DecodeError(status int, body []byte) *Error
	// EncodeError renders e as an error response with its HTTP status.
	EncodeError(e *Error) (status int, body []byte)
}

// ModelRewriter is implemented by dialects whose responses name the model,
// so that a response that passes through untranslated can name the model
// the client asked for rather than the upstream's. The dialects of the
// sub-packages implement it.
type ModelRewriter interface {
	// RewriteResponseModel replaces the model named in a non-streamed
	// response body. A body that names none is returned unchanged.
	RewriteResponseModel(body []byte, model string) ([]byte, error)
	// RewriteEventModel replaces the model named in one stream event,
	// returning the event unchanged when it names none or cannot be read.
	RewriteEventModel(e sse.Event, model string) sse.Event
}

// RewriteResponseModel replaces the model named in a response body of
// dialect d with model, or returns body unchanged when d does not name one.
func RewriteResponseModel(d Dialect, body []byte, model string) ([]byte, error) {
	if r, ok := d.(ModelRewriter); ok && model != "" {
		return r.RewriteResponseModel(body, model)
	}
	return body, nil
}

// Options tune encoding.
type Options struct {
	// Model, when not empty, replaces the model name in the output: the
	// upstream model in a request, or the model the client asked for in a
	// response, also one that passes through between the same dialect.
	Model string
	// MaxTokens is the output limit for a target that requires one, such as
	// Anthropic, when the request has none. Zero uses 8192.
	MaxTokens int
	// IncludeUsage sends usage in an OpenAI Chat stream, as the client's
	// stream_options.include_usage asks. See [Info.IncludeUsage].
	IncludeUsage bool
	// Loss, when not nil, is called for each feature that the target cannot
	// express and the encoder drops, such as "n>1" or "audio input". When
	// it returns an error, encoding stops with that error. Nil drops
	// silently; [Strict] fails instead.
	Loss func(feature string) error
	// Summary, when not nil, receives the upstream's response ID, model,
	// stop reason and usage from [TranslateResponse] and [TranslateStream],
	// for logs and traces. Other functions ignore it.
	Summary *Summary
	// Passthrough names top-level request members that a request
	// translated to another dialect keeps as they are: a member the
	// source dialect's decoder did not understand, and so kept in
	// [Request.Extra], is written to the target's body when its name is
	// listed and the encoded body has no member of that name. It is for
	// vendor extensions the caller knows the target accepts, such as
	// Volcengine Ark's "thinking" on its Responses API. A same-dialect
	// request passes through whole anyway.
	Passthrough []string
}

// Strict is a [Options.Loss] function that fails with an error matching
// [ErrLossy] on any loss.
func Strict(feature string) error { return &LossError{Feature: feature} }

// Lose reports a dropped feature to o.Loss. It is for dialect
// implementations.
func (o *Options) Lose(feature string) error {
	if o == nil || o.Loss == nil {
		return nil
	}
	return o.Loss(feature)
}

// DefaultMaxTokens returns MaxTokens or its default.
func (o *Options) DefaultMaxTokens() int {
	if o == nil || o.MaxTokens <= 0 {
		return 8192
	}
	return o.MaxTokens
}

// ModelOr returns Model, or model when Model is empty.
func (o *Options) ModelOr(model string) string {
	if o == nil || o.Model == "" {
		return model
	}
	return o.Model
}

// EventKind is the kind of a stream [Event].
type EventKind uint8

// The stream events. A well-formed stream is a Start, then parts, each a
// PartStart, deltas and a PartStop, one part at a time, then Usage and Stop
// in either order. Usage may repeat; each carries the totals so far.
const (
	// EventStart opens the response, with ID, Model and Created.
	EventStart EventKind = iota + 1
	// EventPartStart opens part Index of kind Part. A tool call has ID and
	// Name; a redacted thinking part has Signature; a web search part has
	// its whole Search, and an image or file part its whole Media, and no
	// deltas.
	EventPartStart
	// EventText appends Text to a text part.
	EventText
	// EventThinking appends Text to a thinking part.
	EventThinking
	// EventSignature sets the Signature of part Index.
	EventSignature
	// EventArgs appends Text to a tool call's JSON arguments.
	EventArgs
	// EventPartStop closes part Index.
	EventPartStop
	// EventUsage reports the token counts so far, in Usage.
	EventUsage
	// EventStop reports why the model stopped, in Stop, StopSequence and
	// RawStop.
	EventStop
	// EventError reports an error after the stream started, in Err.
	EventError
	// EventCitation adds Citation to text part Index, which may still be
	// open or already stopped. Its span counts from the start of the part.
	EventCitation
)

// Event is one step of a streamed response.
type Event struct {
	Kind         EventKind
	Index        int
	Part         PartKind
	ID           string
	Name         string
	Model        string
	Created      int64
	Text         string
	Signature    Signature
	Usage        Usage
	Stop         StopReason
	StopSequence string
	RawStop      string
	Err          *Error
	// Search is the search of a web search part's EventPartStart.
	Search *Search
	// Media is the content of an image or file part's EventPartStart.
	Media *Media
	// Citation is the citation of an EventCitation.
	Citation *Citation
}

// StreamDecoder turns a dialect's server-sent events into [Event] values.
type StreamDecoder interface {
	// Decode handles one upstream event and passes the events it produces
	// to emit, stopping at the first error emit returns.
	Decode(e sse.Event, emit func(Event) error) error
	// Close ends the stream. It closes any open part and reports a stop
	// that the stream did not.
	Close(emit func(Event) error) error
}

// UnseenCounter is implemented by the stream decoders of the sub-packages.
// Some output has no [Event], because the neutral form cannot express it:
// further choices, the input of custom tools and the code of hosted ones. A
// gateway that estimates what a broken stream used counts it as well.
type UnseenCounter interface {
	// Unseen returns the bytes of such output decoded so far.
	Unseen() int
}

// StreamEncoder writes [Event] values as a dialect's server-sent events.
type StreamEncoder interface {
	// Encode writes the frames for one event.
	Encode(e Event) error
	// Close writes the end of the stream.
	Close() error
}

// Same reports whether a and b are the same dialect.
func Same(a, b Dialect) bool { return a.Name() == b.Name() }

// Signature is an opaque reasoning token with the dialect that issued it.
// Only that dialect's provider accepts it back, so encoders send a token
// upstream only to its origin. When a client-facing encoder must place a
// foreign token in its own signature slot, it wraps it as
// "loom1:<origin>:<value>"; decoders unwrap it, so a token survives a round
// trip through a client of another dialect.
type Signature struct {
	// Origin is the name of the dialect that issued the token.
	Origin string
	// Value is the token.
	Value string
}

const envelope = "loom1:"

// IsZero reports whether s has no value.
func (s Signature) IsZero() bool { return s.Value == "" }

// For returns the token if dialect name issued it.
func (s Signature) For(name string) (string, bool) {
	if s.Value == "" || s.Origin != name {
		return "", false
	}
	return s.Value, true
}

// Wrap returns the value to put in dialect name's signature slot when
// encoding for a client: the token itself if name issued it, otherwise the
// token in an envelope.
func (s Signature) Wrap(name string) string {
	if s.Value == "" || s.Origin == name {
		return s.Value
	}
	return envelope + s.Origin + ":" + s.Value
}

// ParseSignature reads a signature found in dialect name's slot, unwrapping
// an envelope.
func ParseSignature(name, raw string) Signature {
	if raw == "" {
		return Signature{}
	}
	if rest, ok := strings.CutPrefix(raw, envelope); ok {
		if origin, value, ok := strings.Cut(rest, ":"); ok && origin != "" {
			return Signature{Origin: origin, Value: value}
		}
	}
	return Signature{Origin: name, Value: raw}
}

// LoseExtra reports to o.Loss each member of extra that dialect name drops
// because it came from another dialect, and the content of any dialect that
// its decoder could not keep, as "<dialect> unsupported <kind>". It is for dialect implementations.
func (o *Options) LoseExtra(name string, extra Extra) error {
	if o == nil || o.Loss == nil || len(extra.Members) == 0 {
		return nil
	}
	keys := make([]string, 0, len(extra.Members))
	for k := range extra.Members {
		if extra.Dialect == name && !jsonx.IsLost(k) {
			continue
		}
		if !slices.Contains(o.Passthrough, k) {
			keys = append(keys, k)
		}
	}
	slices.Sort(keys)
	for _, k := range keys {
		if err := o.Loss(extra.Dialect + " " + k); err != nil {
			return err
		}
	}
	return nil
}
