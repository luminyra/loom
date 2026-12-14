package loom

import (
	"context"
	"io"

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
	return to.EncodeRequest(req, &opts)
}

// TranslateResponse turns a non-streamed response body of dialect from (the
// upstream's) into one of dialect to (the client's), and returns its usage.
// Between the same dialect the body passes through unchanged, except for
// the model it names when opts.Model is set.
func TranslateResponse(body []byte, from, to Dialect, opts Options) ([]byte, Usage, error) {
	if Same(from, to) {
		u, err := from.ResponseUsage(body)
		if err == nil && opts.Model != "" {
			body, err = RewriteResponseModel(to, body, opts.Model)
		}
		return body, u, err
	}
	resp, err := from.DecodeResponse(body)
	if err != nil {
		return nil, Usage{}, err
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
// when it fails part way.
//
// Between the same dialect the events pass through as they are, except for
// the model they name when opts.Model is set, and are decoded only to read
// the usage. Otherwise a failure to read r is sent to
// the client as an error event before the stream ends. TranslateStream stops
// with ctx's error when ctx ends between events; to interrupt a blocked read,
// close r, as canceling an HTTP request does.
func TranslateStream(ctx context.Context, r io.Reader, from, to Dialect, w io.Writer, opts Options) (Usage, error) {
	var usage Usage
	track := func(next func(Event) error) func(Event) error {
		return func(e Event) error {
			if e.Kind == EventUsage {
				usage = e.Usage
			}
			return next(e)
		}
	}
	flush := flusher(w)
	reader := sse.NewReader(r)
	dec := from.NewStreamDecoder()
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
				return usage, dec.Close(emit)
			}
			if err != nil {
				return usage, err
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
			_ = emit(Event{Kind: EventError, Err: &Error{Kind: ErrorServer, Message: "upstream stream failed"}})
			_ = enc.Close()
			flush()
			return usage, err
		}
		flush()
	}
	if err := dec.Close(emit); err != nil {
		return usage, err
	}
	err := enc.Close()
	flush()
	return usage, err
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
		i := indexNL(data)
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

func indexNL(b []byte) int {
	for i, c := range b {
		if c == '\n' {
			return i
		}
	}
	return -1
}
