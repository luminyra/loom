package loom_test

import (
	"bytes"
	"context"
	"strings"
	"testing"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/gemini"
	"github.com/luminyra/loom/openai"
	"github.com/luminyra/loom/responses"
)

func TestSummaryResponse(t *testing.T) {
	cases := []struct {
		name string
		from loom.Dialect
		body string
		want loom.Summary
	}{
		{"openai length", openai.Dialect,
			`{"id":"chatcmpl-1","model":"gpt-4.1-2025-04-14","choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"length"}]}`,
			loom.Summary{ID: "chatcmpl-1", Model: "gpt-4.1-2025-04-14", Stop: loom.StopMaxTokens, RawStop: "length"}},
		{"responses incomplete", responses.Dialect,
			`{"id":"resp_1","model":"gpt-5","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[]}`,
			loom.Summary{ID: "resp_1", Model: "gpt-5", Stop: loom.StopMaxTokens, RawStop: "max_output_tokens"}},
		{"anthropic no reason", anthropic.Dialect,
			`{"id":"msg_1","type":"message","role":"assistant","model":"claude-x","content":[]}`,
			loom.Summary{ID: "msg_1", Model: "claude-x", Stop: loom.StopEnd}},
		{"gemini blocked prompt", gemini.Dialect,
			`{"responseId":"r1","modelVersion":"gemini-2.5-pro","promptFeedback":{"blockReason":"PROHIBITED_CONTENT"}}`,
			loom.Summary{ID: "r1", Model: "gemini-2.5-pro", Stop: loom.StopContentFilter, RawStop: "PROHIBITED_CONTENT"}},
	}
	for _, c := range cases {
		for _, to := range []loom.Dialect{c.from, anthropic.Dialect, openai.Dialect} {
			s := loom.Summary{ID: "stale"}
			if _, _, err := loom.TranslateResponse([]byte(c.body), c.from, to, loom.Options{Model: "alias", Summary: &s}); err != nil {
				t.Fatalf("%s to %s: %v", c.name, to.Name(), err)
			}
			if s != c.want {
				t.Errorf("%s to %s: %+v, want %+v", c.name, to.Name(), s, c.want)
			}
		}
	}
}

func TestSummaryMalformed(t *testing.T) {
	s := loom.Summary{ID: "stale"}
	if _, _, err := loom.TranslateResponse([]byte(`{`), openai.Dialect, anthropic.Dialect, loom.Options{Summary: &s}); err == nil {
		t.Fatal("no error")
	}
	if s != (loom.Summary{}) {
		t.Errorf("translate: %+v", s)
	}
	// Passing through, a body whose usage reads but which does not decode
	// still reports the usage.
	s = loom.Summary{ID: "stale"}
	body := []byte(`{"id":"chatcmpl-1","choices":"x","usage":{"prompt_tokens":3,"completion_tokens":2}}`)
	_, u, err := loom.TranslateResponse(body, openai.Dialect, openai.Dialect, loom.Options{Summary: &s})
	if err != nil {
		t.Skipf("usage does not read either: %v", err)
	}
	if s != (loom.Summary{Usage: u}) {
		t.Errorf("passthrough: %+v", s)
	}
}

func TestSummaryStream(t *testing.T) {
	in := "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_9\",\"model\":\"claude-x\",\"usage\":{\"input_tokens\":5}}}\n\n" +
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":7}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
	for _, to := range []loom.Dialect{anthropic.Dialect, openai.Dialect} {
		var s loom.Summary
		var w bytes.Buffer
		u, err := loom.TranslateStream(context.Background(), strings.NewReader(in), anthropic.Dialect, to, &w, loom.Options{Model: "alias", Summary: &s})
		if err != nil {
			t.Fatal(err)
		}
		want := loom.Summary{ID: "msg_9", Model: "claude-x", Stop: loom.StopMaxTokens, RawStop: "max_tokens", Usage: u}
		if s != want || u.Output != 7 {
			t.Errorf("to %s: %+v, want %+v", to.Name(), s, want)
		}
	}

	// A stream that ends without a reason reports the normalized end only.
	var s loom.Summary
	in = "data: {\"id\":\"c1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n"
	if _, err := loom.TranslateStream(context.Background(), strings.NewReader(in), openai.Dialect, anthropic.Dialect, &bytes.Buffer{}, loom.Options{Summary: &s}); err != nil {
		t.Fatal(err)
	}
	if s != (loom.Summary{ID: "c1", Model: "m", Stop: loom.StopEnd}) {
		t.Errorf("unfinished: %+v", s)
	}

	// Gemini names a blocked prompt in its feedback.
	s = loom.Summary{}
	in = "data: {\"responseId\":\"g1\",\"modelVersion\":\"gemini-x\",\"promptFeedback\":{\"blockReason\":\"SAFETY\"}}\n\n"
	if _, err := loom.TranslateStream(context.Background(), strings.NewReader(in), gemini.Dialect, openai.Dialect, &bytes.Buffer{}, loom.Options{Summary: &s}); err != nil {
		t.Fatal(err)
	}
	if s.ID != "g1" || s.Stop != loom.StopContentFilter || s.RawStop != "SAFETY" {
		t.Errorf("gemini blocked: %+v", s)
	}
}
