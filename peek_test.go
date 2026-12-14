package loom_test

import (
	"errors"
	"testing"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/openai"
)

func TestPeek(t *testing.T) {
	cases := []struct {
		body string
		want loom.Info
	}{
		{`{"model":"gpt-4.1","stream":true,"stream_options":{"include_usage":true},"max_tokens":10}`, loom.Info{Model: "gpt-4.1", Stream: true, IncludeUsage: true, MaxTokens: 10}},
		{`{"messages":[{"model":"no"}],"model":"m","max_completion_tokens":7,"stream":false}`, loom.Info{Model: "m", MaxTokens: 7}},
		{`{"model":"gpt-5","previous_response_id":"resp_1","max_output_tokens":5}`, loom.Info{Model: "gpt-5", Stateful: true, MaxTokens: 5}},
		{`{"model":"gpt-5","previous_response_id":null,"conversation":{"id":"c"}}`, loom.Info{Model: "gpt-5", Stateful: true}},
		{`{"contents":[],"generationConfig":{"maxOutputTokens":99,"topK":{"x":1}}}`, loom.Info{MaxTokens: 99}},
		{`{"generation_config":{"max_output_tokens":42}}`, loom.Info{MaxTokens: 42}},
		{`{"model":{"x":1},"stream":[true],"stream_options":"x","max_tokens":-1}`, loom.Info{}},
		{`{"max_tokens":1.5e12,"generationConfig":[1]}`, loom.Info{}},
		{`{}`, loom.Info{}},
	}
	for _, c := range cases {
		got, err := loom.Peek([]byte(c.body))
		if err != nil {
			t.Fatalf("Peek(%s): %v", c.body, err)
		}
		if got != c.want {
			t.Errorf("Peek(%s) = %+v, want %+v", c.body, got, c.want)
		}
	}
	for _, bad := range []string{``, `[1]`, `{"model":`, `{"model":"x"`, `{"a":1}x`, `{"stream_options":{"include_usage":}}`} {
		if _, err := loom.Peek([]byte(bad)); !errors.Is(err, loom.ErrMalformed) {
			t.Errorf("Peek(%q) = %v, want ErrMalformed", bad, err)
		}
	}
}

func TestRewriteModel(t *testing.T) {
	got, err := loom.RewriteModel([]byte(`{ "x": {"model":"inner"}, "model" : "old", "y":[1] }`), `new"one`)
	if err != nil {
		t.Fatal(err)
	}
	if want := `{ "x": {"model":"inner"}, "model" : "new\"one", "y":[1] }`; string(got) != want {
		t.Errorf("got %s, want %s", got, want)
	}
	body := []byte(`{"contents":[]}`)
	if got, _ := loom.RewriteModel(body, "m"); string(got) != string(body) {
		t.Errorf("body without model changed: %s", got)
	}
	for _, bad := range []string{`[]`, `{"model":}`, `{"a":1`} {
		if _, err := loom.RewriteModel([]byte(bad), "m"); !errors.Is(err, loom.ErrMalformed) {
			t.Errorf("RewriteModel(%s) = %v", bad, err)
		}
	}
}

func TestPrepareRequestIncludeUsage(t *testing.T) {
	cases := map[string]string{
		`{"model":"m","stream":true}`: `{"stream_options":{"include_usage":true},"model":"m","stream":true}`,
		`{ }`:                         `{ }`,
		`{"model":"m","stream":true,"stream_options":{"x":1}}`:                 `{"model":"m","stream":true,"stream_options":{"include_usage":true,"x":1}}`,
		`{"model":"m","stream":true,"stream_options":{"include_usage":false}}`: `{"model":"m","stream":true,"stream_options":{"include_usage":true}}`,
		`{"model":"m","stream":true,"stream_options":{"include_usage":true}}`:  `{"model":"m","stream":true,"stream_options":{"include_usage":true}}`,
		`{"model":"m","stream":false}`:                                         `{"model":"m","stream":false}`,
		`{"model":"m","stream":true,"stream_options":null}`:                    `{"model":"m","stream":true,"stream_options":{"include_usage":true}}`,
		"{\n  \"stream\": true\n}":                                             "{\"stream_options\":{\"include_usage\":true},\n  \"stream\": true\n}",
	}
	for in, want := range cases {
		got, err := loom.TranslateRequest([]byte(in), openai.Dialect, openai.Compat, loom.Options{})
		if err != nil {
			t.Fatalf("%s: %v", in, err)
		}
		if string(got) != want {
			t.Errorf("%s: got %s, want %s", in, got, want)
		}
	}
	if _, err := openai.Dialect.PrepareRequest([]byte(`{"stream":`)); !errors.Is(err, loom.ErrMalformed) {
		t.Errorf("malformed: %v", err)
	}
}

func TestTranslateRequestSameDialectModel(t *testing.T) {
	got, err := loom.TranslateRequest([]byte(`{"model":"a","x":1}`), openai.Dialect, openai.Dialect, loom.Options{Model: "b"})
	if err != nil || string(got) != `{"model":"b","x":1}` {
		t.Fatalf("got %s, %v", got, err)
	}
	if _, err := loom.TranslateRequest([]byte(`[`), openai.Dialect, openai.Dialect, loom.Options{Model: "b"}); err == nil {
		t.Fatal("malformed body passed")
	}
}
