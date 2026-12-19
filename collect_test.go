package loom_test

import (
	"bytes"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/gemini"
	"github.com/luminyra/loom/openai"
	"github.com/luminyra/loom/responses"
)

// CollectStream reads back what StreamResponse wrote, web searches and
// citations included, as the decoders see it.
func TestCollectStreamRoundTrip(t *testing.T) {
	for _, d := range []loom.Dialect{responses.Dialect, anthropic.Dialect, openai.Dialect, gemini.Dialect} {
		var w bytes.Buffer
		if err := loom.StreamResponse(&w, searchResponse(), d, loom.Options{IncludeUsage: true}); err != nil {
			t.Fatal(err)
		}
		got, err := loom.CollectStream(bytes.NewReader(w.Bytes()), d)
		if err != nil {
			t.Fatalf("%s: %v", d.Name(), err)
		}
		want := assemble(t, d, w.Bytes())
		if len(got.Parts) != len(want.Parts) || got.Usage != want.Usage || got.Stop != want.Stop || got.ID != want.ID {
			t.Errorf("%s: %+v, want %+v", d.Name(), got, want)
			continue
		}
		for i := range got.Parts {
			g, x := got.Parts[i], want.Parts[i]
			if g.Kind != x.Kind || g.Text != x.Text || !reflect.DeepEqual(g.Search, x.Search) || !reflect.DeepEqual(g.Citations, x.Citations) {
				t.Errorf("%s part %d: %+v, want %+v", d.Name(), i, g, x)
			}
		}
	}

	// Thinking with its signature, and a tool call's arguments.
	r := &loom.Response{ID: "msg_1", Model: "m", Stop: loom.StopToolUse, Parts: []loom.Part{
		{Kind: loom.PartThinking, Text: "hmm", Signature: loom.Signature{Origin: "anthropic", Value: "sig"}},
		{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: "toolu_1", Name: "f", Args: []byte(`{"a":1}`)}},
	}}
	var w bytes.Buffer
	if err := loom.StreamResponse(&w, r, anthropic.Dialect, loom.Options{}); err != nil {
		t.Fatal(err)
	}
	got, err := loom.CollectStream(&w, anthropic.Dialect)
	if err != nil || len(got.Parts) != 2 || got.Parts[0].Signature.Value != "sig" || got.Parts[0].Text != "hmm" ||
		string(got.Parts[1].ToolCall.Args) != `{"a":1}` || got.Stop != loom.StopToolUse {
		t.Errorf("collect %+v %v", got, err)
	}
}

func TestCollectStreamErrors(t *testing.T) {
	// An error event is the stream's result.
	stream := "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\"}}\n\n"
	_, err := loom.CollectStream(strings.NewReader(stream), anthropic.Dialect)
	var le *loom.Error
	if !errors.As(err, &le) || le.Kind != loom.ErrorOverloaded {
		t.Errorf("error event: %v", err)
	}
	// A stream cut before its end is truncated.
	cut := "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n"
	if _, err := loom.CollectStream(strings.NewReader(cut), openai.Dialect); !errors.Is(err, loom.ErrTruncated) {
		t.Errorf("truncated: %v", err)
	}
	// A frame the decoder cannot read.
	if _, err := loom.CollectStream(strings.NewReader("data: {nope\n\n"), openai.Dialect); err == nil {
		t.Error("malformed frame")
	}
	// Tool arguments that never close.
	bad := "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\":\"}}]}}]}\n\n" +
		"data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n"
	if _, err := loom.CollectStream(strings.NewReader(bad), openai.Dialect); !errors.Is(err, loom.ErrMalformed) {
		t.Errorf("unclosed arguments: %v", err)
	}
}
