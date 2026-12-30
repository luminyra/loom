package gemini

import (
	"bytes"
	"cmp"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"io"
	"strings"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/wire"
	"github.com/luminyra/trans/sse"
)

// NewStreamDecoder returns a decoder of streamGenerateContent events, as
// sent with alt=sse.
func (API) NewStreamDecoder() loom.StreamDecoder { return &decoder{} }

type decoder struct {
	started  bool
	stopped  bool
	open     loom.PartKind
	index    int
	next     int
	calls    int
	sawCall  bool
	finish   string
	raw      string
	id       string
	finished bool
	grounded loom.Usage // its searches and other calls
	unseen   int
}

// Unseen implements loom.UnseenCounter.
func (d *decoder) Unseen() int { return d.unseen }

func (d *decoder) Decode(e sse.Event, emit func(loom.Event) error) error {
	data := bytes.TrimSpace(e.Data)
	if len(data) == 0 || d.finished {
		return nil
	}
	var w Response
	if err := json.Unmarshal(data, &w); err != nil {
		return loom.Malformed(err)
	}
	if w.Error != nil {
		d.finished = true
		return emit(loom.Event{Kind: loom.EventError, Err: decodeErrorBody(w.Error.Code, w.Error)})
	}
	if !d.started {
		d.started = true
		d.id = w.ResponseID
		if err := emit(loom.Event{Kind: loom.EventStart, ID: w.ResponseID, Model: w.ModelVersion}); err != nil {
			return err
		}
	}
	var g loom.Usage
	countGrounding(&g, w.Candidates)
	d.grounded.WebSearches = max(d.grounded.WebSearches, g.WebSearches)
	d.grounded.OtherCalls = max(d.grounded.OtherCalls, g.OtherCalls)
	d.unseen += unseen(w.Candidates)
	if len(w.Candidates) > 0 {
		c := w.Candidates[0]
		for _, p := range c.Content.Parts {
			if err := d.part(p, emit); err != nil {
				return err
			}
		}
		if c.FinishReason != "" {
			d.finish, d.raw = c.FinishReason, c.FinishReason
		}
	} else if w.PromptFeedback != nil && w.PromptFeedback.BlockReason != "" {
		d.finish, d.raw = "SAFETY", w.PromptFeedback.BlockReason
	}
	if w.UsageMetadata != nil {
		u := decodeUsage(w.UsageMetadata)
		u.WebSearches, u.OtherCalls = d.grounded.WebSearches, d.grounded.OtherCalls
		if err := emit(loom.Event{Kind: loom.EventUsage, Usage: u}); err != nil {
			return err
		}
	}
	if d.finish != "" {
		d.finished = true
		return d.stop(emit)
	}
	return nil
}

func (d *decoder) part(p Part, emit func(loom.Event) error) error {
	sig := loom.Signature{}
	if p.ThoughtSignature != "" && p.ThoughtSignature != SkipSignature {
		sig = loom.ParseSignature(name, p.ThoughtSignature)
	}
	switch {
	case p.FunctionCall != nil:
		fc := p.FunctionCall
		if err := d.closePart(emit); err != nil {
			return err
		}
		id := fc.ID
		if id == "" {
			id = callID(d.id, 0, d.calls, fc.Name)
		}
		d.calls++
		d.sawCall = true
		i := d.next
		d.next++
		if err := emit(loom.Event{Kind: loom.EventPartStart, Index: i, Part: loom.PartToolCall, ID: id, Name: fc.Name}); err != nil {
			return err
		}
		if len(fc.Args) > 0 {
			if err := emit(loom.Event{Kind: loom.EventArgs, Index: i, Text: string(fc.Args)}); err != nil {
				return err
			}
		}
		if !sig.IsZero() {
			if err := emit(loom.Event{Kind: loom.EventSignature, Index: i, Signature: sig}); err != nil {
				return err
			}
		}
		return emit(loom.Event{Kind: loom.EventPartStop, Index: i})
	case p.InlineData != nil || p.FileData != nil:
		if err := d.closePart(emit); err != nil {
			return err
		}
		lp := partMedia(p)
		i := d.next
		d.next++
		if err := emit(loom.Event{Kind: loom.EventPartStart, Index: i, Part: lp.Kind, Media: lp.Media, Signature: sig}); err != nil {
			return err
		}
		return emit(loom.Event{Kind: loom.EventPartStop, Index: i})
	case p.Text != nil || !sig.IsZero():
		empty := p.Text == nil || *p.Text == ""
		if empty && sig.IsZero() {
			return nil
		}
		kind, ev := loom.PartText, loom.EventText
		if p.Thought {
			kind, ev = loom.PartThinking, loom.EventThinking
		}
		if empty && d.open != 0 {
			// A signature alone belongs to the part before it.
			kind = d.open
		} else if empty {
			kind = loom.PartThinking
		}
		if d.open != kind {
			if err := d.closePart(emit); err != nil {
				return err
			}
			d.open, d.index = kind, d.next
			d.next++
			if err := emit(loom.Event{Kind: loom.EventPartStart, Index: d.index, Part: kind}); err != nil {
				return err
			}
		}
		if !empty {
			if err := emit(loom.Event{Kind: ev, Index: d.index, Text: *p.Text}); err != nil {
				return err
			}
		}
		if !sig.IsZero() {
			return emit(loom.Event{Kind: loom.EventSignature, Index: d.index, Signature: sig})
		}
	}
	return nil
}

func (d *decoder) closePart(emit func(loom.Event) error) error {
	if d.open == 0 {
		return nil
	}
	d.open = 0
	return emit(loom.Event{Kind: loom.EventPartStop, Index: d.index})
}

func (d *decoder) stop(emit func(loom.Event) error) error {
	if d.stopped {
		return nil
	}
	if err := d.closePart(emit); err != nil {
		return err
	}
	d.stopped = true
	s := decodeFinish(d.finish, nil)
	if d.sawCall && s == loom.StopEnd {
		s = loom.StopToolUse
	}
	return emit(loom.Event{Kind: loom.EventStop, Stop: s, RawStop: d.raw})
}

func (d *decoder) Close(func(loom.Event) error) error {
	if !d.finished {
		return loom.ErrTruncated
	}
	return nil
}

// NewStreamEncoder returns an encoder of streamGenerateContent events, in
// the alt=sse form. Function calls are sent whole when their part ends, as
// Gemini does.
func (API) NewStreamEncoder(w io.Writer, opts *loom.Options) loom.StreamEncoder {
	e := &encoder{w: w, opts: opts}
	if opts != nil {
		e.model = opts.Model
	}
	return e
}

type encoder struct {
	w      io.Writer
	opts   *loom.Options
	model  string
	id     string
	call   *loom.Event
	args   strings.Builder
	sig    loom.Signature
	usage  loom.Usage
	stop   loom.StopReason
	closed bool
}

func (e *encoder) chunk(parts []Part, finish string, usage *UsageMetadata) error {
	c := Candidate{Content: Content{Role: "model", Parts: parts}, FinishReason: finish}
	return wire.JSONFrame(e.w, "", &Response{Candidates: []Candidate{c}, UsageMetadata: usage, ModelVersion: e.model, ResponseID: e.id})
}

func (e *encoder) Encode(ev loom.Event) error {
	if e.closed {
		return nil
	}
	switch ev.Kind {
	case loom.EventStart:
		e.id = ev.ID
		if e.model == "" {
			e.model = ev.Model
		}
	case loom.EventPartStart:
		if ev.Part == loom.PartToolCall {
			c := ev
			e.call, e.sig = &c, loom.Signature{}
			e.args.Reset()
		}
		if gp, ok := mediaPart(ev.Media); ok {
			gp.ThoughtSignature = ev.Signature.Wrap(name)
			return e.chunk([]Part{gp}, "", nil)
		}
	case loom.EventText:
		t := ev.Text
		return e.chunk([]Part{{Text: &t}}, "", nil)
	case loom.EventThinking:
		t := ev.Text
		return e.chunk([]Part{{Text: &t, Thought: true}}, "", nil)
	case loom.EventArgs:
		e.args.WriteString(ev.Text)
	case loom.EventSignature:
		if e.call != nil && e.call.Index == ev.Index {
			e.sig = ev.Signature
			return nil
		}
		empty := ""
		return e.chunk([]Part{{Text: &empty, Thought: true, ThoughtSignature: ev.Signature.Wrap(name)}}, "", nil)
	case loom.EventPartStop:
		if e.call == nil || e.call.Index != ev.Index {
			return nil
		}
		c := e.call
		e.call = nil
		args := jsontext.Value(e.args.String())
		if truncated(args) {
			return e.opts.Lose(truncatedCall)
		}
		return e.chunk([]Part{{FunctionCall: &FunctionCall{ID: c.ID, Name: c.Name, Args: wire.Args(args)}, ThoughtSignature: e.sig.Wrap(name)}}, "", nil)
	case loom.EventUsage:
		e.usage = ev.Usage
	case loom.EventStop:
		e.stop = ev.Stop
	case loom.EventError:
		// A caller-built event may lack its error.
		errv := cmp.Or(ev.Err, &loom.Error{Message: "stream failed"})
		e.closed = true
		_, body := API{}.EncodeError(errv)
		return wire.Frame(e.w, "", body)
	}
	return nil
}

func (e *encoder) Close() error {
	if e.closed {
		return nil
	}
	e.closed = true
	empty := ""
	return e.chunk([]Part{{Text: &empty}}, encodeFinish(e.stop), encodeUsage(e.usage))
}
