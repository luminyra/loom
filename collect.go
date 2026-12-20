package loom

import (
	"encoding/json/jsontext"
	"io"
	"strings"

	"github.com/luminyra/trans/sse"
)

// CollectStream reads a whole event stream of dialect from into the
// response it carries, the inverse of [Events]: text, thinking with its
// signature, tool calls with their arguments, web searches and
// citations, the last usage and the stop. A stream that reports an error
// fails with that *Error; one that ends before its terminal event fails
// with [ErrTruncated].
func CollectStream(r io.Reader, from Dialect) (*Response, error) {
	resp := &Response{}
	open := map[int]int{}               // event index to part
	texts := map[int]*strings.Builder{} // part to its text so far
	defer func() {
		for i, b := range texts {
			resp.Parts[i].Text = b.String()
		}
	}()
	var failed error
	emit := func(e Event) error {
		switch e.Kind {
		case EventStart:
			resp.ID, resp.Model, resp.Created = e.ID, e.Model, e.Created
		case EventPartStart:
			p := Part{Kind: e.Part, Signature: e.Signature, Search: e.Search}
			if e.Part == PartToolCall {
				p.ToolCall = &ToolCall{ID: e.ID, Name: e.Name}
			}
			open[e.Index] = len(resp.Parts)
			resp.Parts = append(resp.Parts, p)
		case EventText, EventThinking:
			if i, ok := open[e.Index]; ok {
				b := texts[i]
				if b == nil {
					b = &strings.Builder{}
					b.WriteString(resp.Parts[i].Text)
					texts[i] = b
				}
				b.WriteString(e.Text)
			}
		case EventSignature:
			if i, ok := open[e.Index]; ok {
				resp.Parts[i].Signature = e.Signature
			}
		case EventArgs:
			if i, ok := open[e.Index]; ok && resp.Parts[i].ToolCall != nil {
				resp.Parts[i].ToolCall.Args = append(resp.Parts[i].ToolCall.Args, e.Text...)
			}
		case EventCitation:
			if i, ok := open[e.Index]; ok && e.Citation != nil {
				resp.Parts[i].Citations = append(resp.Parts[i].Citations, *e.Citation)
			}
		case EventUsage:
			resp.Usage = e.Usage
		case EventStop:
			resp.Stop, resp.StopSequence, resp.RawStop = e.Stop, e.StopSequence, e.RawStop
		case EventError:
			if e.Err != nil {
				failed = e.Err
			}
		}
		return nil
	}
	dec := from.NewStreamDecoder()
	reader := sse.NewReader(r)
	for {
		e, err := reader.Next()
		if err == io.EOF {
			break
		}
		if err == nil {
			err = dec.Decode(e, emit)
		}
		if err != nil {
			return resp, err
		}
	}
	if err := dec.Close(emit); err != nil {
		return resp, err
	}
	if failed != nil {
		return resp, failed
	}
	for i := range resp.Parts {
		if tc := resp.Parts[i].ToolCall; tc != nil && len(tc.Args) > 0 && !jsontext.Value(tc.Args).IsValid() {
			return resp, Malformed(io.ErrUnexpectedEOF)
		}
	}
	return resp, nil
}
