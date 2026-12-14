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
	"github.com/luminyra/trans/sse"
)

func TestRewriteResponseModel(t *testing.T) {
	for _, tc := range []struct {
		d          loom.Dialect
		body, want string
	}{
		{openai.Dialect, `{"id":"c","model":"up","choices":[]}`, `{"id":"c","model":"alias","choices":[]}`},
		{openai.Compat, `{"model": "up"}`, `{"model": "alias"}`},
		{responses.Dialect, `{"id":"r","model":"up"}`, `{"id":"r","model":"alias"}`},
		{anthropic.Dialect, `{"type":"message","model":"up"}`, `{"type":"message","model":"alias"}`},
		{gemini.Dialect, `{"candidates":[],"modelVersion":"up"}`, `{"candidates":[],"modelVersion":"alias"}`},
		{anthropic.Dialect, `{"type":"message"}`, `{"type":"message"}`},
	} {
		got, err := loom.RewriteResponseModel(tc.d, []byte(tc.body), "alias")
		if err != nil || string(got) != tc.want {
			t.Errorf("%s %s: %s %v", tc.d.Name(), tc.body, got, err)
		}
	}
	if got, _ := loom.RewriteResponseModel(openai.Dialect, []byte(`{"model":"up"}`), ""); string(got) != `{"model":"up"}` {
		t.Errorf("empty model rewrote: %s", got)
	}
	if _, err := loom.RewriteResponseModel(openai.Dialect, []byte(`[1]`), "alias"); err == nil {
		t.Error("an array was accepted")
	}
}

func TestRewriteEventModel(t *testing.T) {
	for _, tc := range []struct {
		d          loom.ModelRewriter
		typ        string
		data, want string
	}{
		{openai.Dialect.(loom.ModelRewriter), "", `{"id":"c","model":"up","choices":[]}`, `{"id":"c","model":"alias","choices":[]}`},
		{openai.Dialect.(loom.ModelRewriter), "", `[DONE]`, `[DONE]`},
		{openai.Dialect.(loom.ModelRewriter), "", `not json`, `not json`},
		{responses.Dialect.(loom.ModelRewriter), "response.completed", `{"type":"response.completed","response":{"id":"r","model":"up"}}`, `{"type":"response.completed","response":{"id":"r","model":"alias"}}`},
		{responses.Dialect.(loom.ModelRewriter), "response.output_text.delta", `{"type":"response.output_text.delta","delta":"model"}`, `{"type":"response.output_text.delta","delta":"model"}`},
		{responses.Dialect.(loom.ModelRewriter), "", `{"type":"response.created","response":"odd"}`, `{"type":"response.created","response":"odd"}`},
		{anthropic.Dialect.(loom.ModelRewriter), "message_start", `{"type":"message_start","message":{"model":"up","content":[]}}`, `{"type":"message_start","message":{"model":"alias","content":[]}}`},
		{anthropic.Dialect.(loom.ModelRewriter), "content_block_delta", `{"type":"content_block_delta","delta":{"text":"x"}}`, `{"type":"content_block_delta","delta":{"text":"x"}}`},
		{gemini.Dialect.(loom.ModelRewriter), "", `{"candidates":[],"modelVersion":"up"}`, `{"candidates":[],"modelVersion":"alias"}`},
	} {
		got := tc.d.RewriteEventModel(sse.Event{Type: tc.typ, Data: []byte(tc.data)}, "alias")
		if string(got.Data) != tc.want || got.Type != tc.typ {
			t.Errorf("%s: %s", tc.data, got.Data)
		}
	}
}

func TestPassthroughKeepsUpstreamModelWithoutOption(t *testing.T) {
	body := []byte(`{"id":"c","object":"chat.completion","model":"up","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}`)
	out, _, err := loom.TranslateResponse(body, openai.Dialect, openai.Dialect, loom.Options{})
	if err != nil || !bytes.Equal(out, body) {
		t.Errorf("%s %v", out, err)
	}
	stream := "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"up\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n"
	var w bytes.Buffer
	if _, err := loom.TranslateStream(context.Background(), strings.NewReader(stream), openai.Dialect, openai.Dialect, &w, loom.Options{}); err != nil || !strings.Contains(w.String(), `"model":"up"`) {
		t.Errorf("%s %v", w.String(), err)
	}
	w.Reset()
	if _, err := loom.TranslateStream(context.Background(), strings.NewReader(stream), openai.Dialect, openai.Dialect, &w, loom.Options{Model: "alias"}); err != nil || !strings.Contains(w.String(), `"model":"alias"`) || !strings.Contains(w.String(), "[DONE]") {
		t.Errorf("%s %v", w.String(), err)
	}
}
