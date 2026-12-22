package loom

import (
	"bytes"
	"context"
	"encoding/json/jsontext"
	"errors"
	"io"
	"maps"
	"slices"

	"github.com/luminyra/trans/sse"
)

// TranslateRequest turns a request body of dialect from into one of dialect
// to. Between the same dialect the body passes through: only the model is
// replaced, when opts.Model is set, and the target's PrepareRequest runs, so
// members loom does not know survive. Otherwise the body is decoded and
// re-encoded with [PairToolCalls] applied, and a request that depends on
// provider-side state fails with [ErrStateful].
func TranslateRequest(body []byte, from, to Dialect, opts Options) ([]byte, error) {
	if Same(from, to) {
		out := body
		if opts.Model != "" {
			var err error
			if out, err = RewriteModel(body, opts.Model); err != nil {
				return nil, err
			}
		}
		return to.PrepareRequest(out)
	}
	req, err := from.DecodeRequest(body)
	if err != nil {
		return nil, err
	}
	req.Messages = PairToolCalls(req.Messages)
	if r := req.Reasoning; r != nil && from.Name() == "anthropic" && (r.Effort == "xhigh" || r.Effort == "max") {
		// Claude Code and others set these for Claude; many models of
		// other vendors reject a request that names them.
		r.Effort = "high"
	}
	return EncodeRequest(req, to, opts)
}

// EncodeRequest encodes req for dialect to, then adds the members of
// req.Extra that [Options.Passthrough] lists and that come from another
// dialect.
func EncodeRequest(req *Request, to Dialect, opts Options) ([]byte, error) {
	out, err := to.EncodeRequest(req, &opts)
	if err != nil || len(opts.Passthrough) == 0 || req.Extra.Dialect == to.Name() {
		return out, err
	}
	add := make(map[string]jsontext.Value, len(opts.Passthrough))
	for _, k := range opts.Passthrough {
		if v, ok := req.Extra.Members[k]; ok {
			add[k] = v
		}
	}
	if len(add) == 0 {
		return out, nil
	}
	return addMembers(out, add)
}

// addMembers adds to a JSON object the members it does not have, in name
// order, leaving the bytes of the others as they are.
func addMembers(obj []byte, add map[string]jsontext.Value) ([]byte, error) {
	dec := jsontext.NewDecoder(bytes.NewReader(obj))
	if tok, err := dec.ReadToken(); err != nil || tok.Kind() != '{' {
		return nil, Malformed(errors.New("the encoded request is not an object"))
	}
	for dec.PeekKind() != '}' {
		name, err := dec.ReadToken()
		if err != nil {
			return nil, Malformed(err)
		}
		delete(add, name.String())
		if err := dec.SkipValue(); err != nil {
			return nil, Malformed(err)
		}
	}
	end := bytes.LastIndexByte(obj, '}')
	keys := slices.Sorted(maps.Keys(add))
	if len(keys) == 0 {
		return obj, nil
	}
	out := bytes.Clone(obj[:end])
	empty := bytes.TrimSpace(out[bytes.IndexByte(out, '{')+1:])
	for _, k := range keys {
		if len(empty) > 0 || k != keys[0] {
			out = append(out, ',')
		}
		name, _ := jsontext.AppendQuote(nil, k)
		out = append(append(append(out, name...), ':'), add[k]...)
	}
	return append(out, obj[end:]...), nil
}

// maxEventSize bounds one event of an upstream stream. An event carries a
// whole generated image, and the last event of a Responses stream the whole
// answer. A buffer grows only as large as the events that arrive.
const maxEventSize = 64 << 20

func newReader(r io.Reader) *sse.Reader {
	reader := sse.NewReader(r)
	reader.MaxEventSize = maxEventSize
	return reader
}

// Summary describes the upstream's answer, as the gen_ai.response
// attributes of OpenTelemetry describe it: who answered, under which ID,
// why it stopped and what it cost. It is read before [Options.Model]
// renames the model, so Model is the upstream's own.
type Summary struct {
	// ID is the upstream's response ID, such as "chatcmpl-..." or
	// "msg_...". Gemini's is its responseId.
	ID string
	// Model is the model that answered, such as a dated snapshot of the
	// model asked for. Gemini's is its modelVersion.
	Model string
	// Stop is why the model stopped, the same for every dialect.
	Stop StopReason
	// RawStop is the provider's own value behind Stop, such as "length",
	// "end_turn" or "MAX_TOKENS". It is empty when the upstream named none,
	// such as a stream that ended without one.
	RawStop string
	// Usage is the token counts, as also returned.
	Usage Usage
}

func (s *Summary) set(r *Response) {
	*s = Summary{ID: r.ID, Model: r.Model, Stop: r.Stop, RawStop: r.RawStop, Usage: r.Usage}
}

// observe updates s with one stream event.
func (s *Summary) observe(e Event) {
	switch e.Kind {
	case EventStart:
		s.ID, s.Model = e.ID, e.Model
	case EventStop:
		s.Stop, s.RawStop = e.Stop, e.RawStop
	case EventUsage:
		s.Usage = e.Usage
	}
}

// TranslateResponse turns a non-streamed response body of dialect from (the
// upstream's) into one of dialect to (the client's), and returns its usage.
// Between the same dialect the body passes through unchanged, except for
// the model it names when opts.Model is set; filling [Options.Summary]
// then costs a decode of the body.
//
// A body that reports a failure under a success status, such as an error
// object instead of choices or a Responses status of failed, returns that
// *[Error] with the usage the body reports, so that a gateway can try
// another upstream. Between the same dialect it also returns the body.
func TranslateResponse(body []byte, from, to Dialect, opts Options) ([]byte, Usage, error) {
	if Same(from, to) {
		u, err := from.ResponseUsage(body)
		if opts.Summary != nil {
			*opts.Summary = Summary{}
			if r, _ := from.DecodeResponse(body); r != nil {
				opts.Summary.set(r)
			}
			opts.Summary.Usage = u
		}
		if err == nil && opts.Model != "" {
			body, err = RewriteResponseModel(to, body, opts.Model)
		}
		return body, u, err
	}
	resp, err := from.DecodeResponse(body)
	if resp == nil {
		resp = &Response{}
	}
	if opts.Summary != nil {
		opts.Summary.set(resp)
	}
	if err != nil {
		return nil, resp.Usage, err
	}
	out, err := to.EncodeResponse(resp, &opts)
	return out, resp.Usage, err
}

// TranslateError turns an upstream error response of dialect from into one
// of dialect to, with the status to send. Between the same dialect the body
// passes through with its status.
func TranslateError(status int, body []byte, from, to Dialect) (int, []byte) {
	if Same(from, to) {
		return status, body
	}
	return to.EncodeError(from.DecodeError(status, body))
}

// passer is implemented by dialects that hold back some events of a stream
// that passes through, such as usage the client did not ask for.
type passer interface {
	Pass(e sse.Event, opts *Options) bool
}

// TranslateStream reads the event stream of dialect from (the upstream's)
// from r and writes it to w as one of dialect to (the client's), flushing w
// after each upstream event when w has a Flush method, as an
// http.ResponseWriter does. It returns the usage the stream reported, also
// when it fails part way. It returns ErrTruncated on premature EOF or the
// upstream *Error after forwarding an error event, and fills [Options.Summary] with what it saw.
//
// Between the same dialect the events pass through as they are, except for
// the model they name when opts.Model is set, and are decoded only to read
// the usage. Otherwise a failure to read r is sent to
// the client as an error event before the stream ends. TranslateStream stops
// with ctx's error when ctx ends between events; to interrupt a blocked read,
// close r, as canceling an HTTP request does.
func TranslateStream(ctx context.Context, r io.Reader, from, to Dialect, w io.Writer, opts Options) (Usage, error) {
	var usage Usage
	var upstreamErr error
	sum := opts.Summary
	if sum != nil {
		*sum = Summary{}
	}
	track := func(next func(Event) error) func(Event) error {
		return func(e Event) error {
			if e.Kind == EventError && e.Err != nil {
				upstreamErr = e.Err
			}
			if e.Kind == EventUsage {
				usage = e.Usage
			}
			if sum != nil {
				sum.observe(e)
			}
			return next(e)
		}
	}
	flush := flusher(w)
	reader := newReader(r)
	dec := from.NewStreamDecoder()
	fail := func(enc StreamEncoder, err error) (Usage, error) {
		if upstreamErr != nil {
			return usage, upstreamErr
		}
		_ = enc.Encode(Event{Kind: EventError, Err: &Error{Kind: ErrorServer, Message: "upstream stream failed"}})
		_ = enc.Close()
		flush()
		return usage, err
	}
	if Same(from, to) {
		emit := track(func(Event) error { return nil })
		p, _ := to.(passer)
		rw, _ := to.(ModelRewriter)
		if opts.Model == "" {
			rw = nil
		}
		for {
			if err := ctx.Err(); err != nil {
				return usage, err
			}
			e, err := reader.Next()
			if err == io.EOF {
				if err := dec.Close(emit); err != nil {
					return fail(to.NewStreamEncoder(w, &opts), err)
				}
				return usage, upstreamErr
			}
			if err != nil {
				return fail(to.NewStreamEncoder(w, &opts), err)
			}
			_ = dec.Decode(e, emit) // only the usage is read; the client gets the bytes
			if p != nil && !p.Pass(e, &opts) {
				continue
			}
			if rw != nil {
				e = rw.RewriteEventModel(e, opts.Model)
			}
			if err := writeEvent(w, e); err != nil {
				return usage, err
			}
			flush()
		}
	}
	enc := to.NewStreamEncoder(w, &opts)
	emit := track(enc.Encode)
	for {
		if err := ctx.Err(); err != nil {
			return usage, err
		}
		e, err := reader.Next()
		if err == io.EOF {
			break
		}
		if err == nil {
			err = dec.Decode(e, emit)
		}
		if err != nil {
			return fail(enc, err)
		}
		flush()
	}
	if err := dec.Close(emit); err != nil {
		return fail(enc, err)
	}
	err := enc.Close()
	flush()
	if err != nil {
		return usage, err
	}
	return usage, upstreamErr
}

func flusher(w io.Writer) func() {
	switch f := w.(type) {
	case interface{ Flush() }:
		return f.Flush
	case interface{ Flush() error }:
		return func() { _ = f.Flush() }
	}
	return func() {}
}

// writeEvent writes e as it came, one data line per line of its data.
func writeEvent(w io.Writer, e sse.Event) error {
	b := make([]byte, 0, len(e.Data)+len(e.Type)+len(e.ID)+24)
	if e.Type != "" {
		b = append(append(append(b, "event: "...), e.Type...), '\n')
	}
	data := e.Data
	for {
		i := bytes.IndexByte(data, '\n')
		if i < 0 {
			break
		}
		b = append(append(append(b, "data: "...), data[:i]...), '\n')
		data = data[i+1:]
	}
	b = append(append(append(b, "data: "...), data...), "\n\n"...)
	_, err := w.Write(b)
	return err
}

// Events returns the stream events of a complete response, as a stream of
// it would carry them: a start, then each part opened, filled in one delta
// and closed, with the citations of a text part after its text, then the
// usage and the stop. A gateway that buffers an upstream answer, such as
// one it completed in several calls, replays it to a streaming client by
// passing these to the client dialect's [StreamEncoder].
func Events(r *Response) []Event {
	events := make([]Event, 0, 4+3*len(r.Parts))
	events = append(events, Event{Kind: EventStart, ID: r.ID, Model: r.Model, Created: r.Created})
	for i, p := range r.Parts {
		start := Event{Kind: EventPartStart, Index: i, Part: p.Kind}
		switch p.Kind {
		case PartToolCall:
			start.ID, start.Name = p.ToolCall.ID, p.ToolCall.Name
		case PartRedactedThinking:
			start.Signature = p.Signature
		case PartWebSearch:
			start.Search = p.Search
		case PartImage, PartFile:
			start.Media, start.Signature = p.Media, p.Signature
		}
		events = append(events, start)
		switch p.Kind {
		case PartText:
			if p.Text != "" {
				events = append(events, Event{Kind: EventText, Index: i, Text: p.Text})
			}
			for j := range p.Citations {
				events = append(events, Event{Kind: EventCitation, Index: i, Citation: &p.Citations[j]})
			}
		case PartThinking:
			if p.Text != "" {
				events = append(events, Event{Kind: EventThinking, Index: i, Text: p.Text})
			}
			if !p.Signature.IsZero() {
				events = append(events, Event{Kind: EventSignature, Index: i, Signature: p.Signature})
			}
		case PartToolCall:
			if len(p.ToolCall.Args) > 0 {
				events = append(events, Event{Kind: EventArgs, Index: i, Text: string(p.ToolCall.Args)})
			}
		}
		events = append(events, Event{Kind: EventPartStop, Index: i})
	}
	events = append(events, Event{Kind: EventUsage, Usage: r.Usage},
		Event{Kind: EventStop, Stop: r.Stop, StopSequence: r.StopSequence, RawStop: r.RawStop})
	return events
}

// StreamResponse writes a complete response to w as an event stream of
// dialect to, the replay of [Events], and flushes w as [TranslateStream]
// does.
func StreamResponse(w io.Writer, r *Response, to Dialect, opts Options) error {
	enc := to.NewStreamEncoder(w, &opts)
	for _, e := range Events(r) {
		if err := enc.Encode(e); err != nil {
			return err
		}
	}
	err := enc.Close()
	flusher(w)()
	return err
}
