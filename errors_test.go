package loom_test

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/gemini"
	"github.com/luminyra/loom/openai"
)

var kinds = []loom.ErrorKind{
	loom.ErrorServer, loom.ErrorInvalidRequest, loom.ErrorAuthentication, loom.ErrorPermission, loom.ErrorNotFound,
	loom.ErrorTooLarge, loom.ErrorRateLimit, loom.ErrorOverloaded, loom.ErrorTimeout,
}

// TestErrorRoundTrip encodes each kind in each dialect and decodes it back.
// The kinds a dialect cannot tell apart decode as their nearest kind.
func TestErrorRoundTrip(t *testing.T) {
	for _, d := range dialects {
		for _, k := range kinds {
			status, body := d.EncodeError(&loom.Error{Kind: k, Message: "boom " + k.String()})
			e := d.DecodeError(status, body)
			if e.Message != "boom "+k.String() {
				t.Errorf("%s %v: message %q", d.Name(), k, e.Message)
			}
			want := k
			if k == loom.ErrorTooLarge && d.Name() != "anthropic" {
				want = loom.ErrorInvalidRequest
				if d.Name() != "gemini" {
					want = loom.ErrorTooLarge
				}
			}
			if e.Kind != want {
				t.Errorf("%s %v: decoded as %v (status %d, %s)", d.Name(), k, e.Kind, status, body)
			}
		}
	}
}

func TestTranslateError(t *testing.T) {
	status, body := loom.TranslateError(529, []byte(`{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`), anthropic.Dialect, openai.Dialect)
	if status != 503 || !strings.Contains(string(body), `"Overloaded"`) {
		t.Errorf("anthropic to openai: %d %s", status, body)
	}
	status, body = loom.TranslateError(429, []byte(`{"error":{"message":"slow down","type":"requests","code":"rate_limit_exceeded"}}`), openai.Dialect, anthropic.Dialect)
	if status != 429 || !strings.Contains(string(body), `"rate_limit_error"`) {
		t.Errorf("openai to anthropic: %d %s", status, body)
	}
	status, body = loom.TranslateError(503, []byte(`{"error":{"code":503,"message":"busy","status":"UNAVAILABLE"}}`), gemini.Dialect, anthropic.Dialect)
	if status != 529 || !strings.Contains(string(body), `"overloaded_error"`) {
		t.Errorf("gemini to anthropic: %d %s", status, body)
	}
	raw := []byte(`upstream exploded`)
	if s, b := loom.TranslateError(502, raw, openai.Dialect, openai.Dialect); s != 502 || string(b) != string(raw) {
		t.Errorf("same dialect changed: %d %s", s, b)
	}
}

func TestDecodeErrorFallbacks(t *testing.T) {
	for _, d := range dialects {
		e := d.DecodeError(502, []byte("  <html>bad gateway</html> "))
		if e.Kind != loom.ErrorServer || e.Message != "<html>bad gateway</html>" || e.Status != 502 {
			t.Errorf("%s: %+v", d.Name(), e)
		}
		if e := d.DecodeError(404, nil); e.Message != "Not Found" || e.Kind != loom.ErrorNotFound {
			t.Errorf("%s empty: %+v", d.Name(), e)
		}
	}
	e := gemini.Dialect.DecodeError(429, []byte(`[{"error":{"code":429,"message":"quota","status":"RESOURCE_EXHAUSTED"}}]`))
	if e.Kind != loom.ErrorRateLimit || e.Message != "quota" {
		t.Errorf("gemini array: %+v", e)
	}
	e = openai.Dialect.DecodeError(400, []byte(`{"error":{"message":"too long","type":"invalid_request_error","code":"context_length_exceeded"}}`))
	if e.Kind != loom.ErrorInvalidRequest || e.Type != "context_length_exceeded" {
		t.Errorf("openai code: %+v", e)
	}
	e = openai.Dialect.DecodeError(403, []byte(`{"error":{"message":"no money","type":"insufficient_quota","code":null}}`))
	if e.Kind != loom.ErrorRateLimit {
		t.Errorf("openai quota: %+v", e)
	}
}

func TestKindOfStatusOf(t *testing.T) {
	cases := map[int]loom.ErrorKind{
		400: loom.ErrorInvalidRequest, 401: loom.ErrorAuthentication, 402: loom.ErrorPermission, 403: loom.ErrorPermission,
		404: loom.ErrorNotFound, 405: loom.ErrorInvalidRequest, 408: loom.ErrorTimeout, 409: loom.ErrorInvalidRequest,
		413: loom.ErrorTooLarge, 422: loom.ErrorInvalidRequest, 429: loom.ErrorRateLimit, 500: loom.ErrorServer,
		503: loom.ErrorOverloaded, 504: loom.ErrorTimeout, 529: loom.ErrorOverloaded,
	}
	for status, want := range cases {
		if got := loom.KindOf(status); got != want {
			t.Errorf("KindOf(%d) = %v, want %v", status, got, want)
		}
	}
	for _, k := range kinds {
		if got := loom.KindOf(loom.StatusOf(k)); got != k {
			t.Errorf("KindOf(StatusOf(%v)) = %v", k, got)
		}
	}
	if loom.ErrorKind(200).String() != "unknown" || loom.ErrorRateLimit.String() != "rate limit" {
		t.Error("ErrorKind.String")
	}
}

func TestErrorValues(t *testing.T) {
	if s := (&loom.Error{Kind: loom.ErrorTimeout}).Error(); s != "loom: provider error: timeout" {
		t.Errorf("Error() = %q", s)
	}
	if s := (&loom.Error{Message: "x"}).Error(); s != "loom: provider error: x" {
		t.Errorf("Error() = %q", s)
	}
	inner := fmt.Errorf("bad")
	err := loom.Malformed(inner)
	if !errors.Is(err, loom.ErrMalformed) || !errors.Is(err, inner) || !strings.Contains(err.Error(), "bad") {
		t.Errorf("Malformed: %v", err)
	}
	if loom.Malformed(nil) != nil {
		t.Error("Malformed(nil) != nil")
	}
	le := loom.Strict("top_k")
	if !errors.Is(le, loom.ErrLossy) || le.Error() != "loom: lossy conversion: top_k" {
		t.Errorf("Strict: %v", le)
	}
}

// TestErrorCode renders a machine-readable code in each dialect's place
// for it and reads it back.
func TestErrorCode(t *testing.T) {
	wants := map[string]string{
		"openai":    `{"error":{"message":"no","type":"invalid_request_error","code":"web_search_unsupported"}}`,
		"responses": `{"error":{"message":"no","type":"invalid_request_error","code":"web_search_unsupported"}}`,
		"anthropic": `{"type":"error","error":{"type":"invalid_request_error","message":"no","code":"web_search_unsupported"}}`,
		"gemini":    `{"error":{"code":400,"message":"no","status":"INVALID_ARGUMENT","details":[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"web_search_unsupported"}]}}`,
	}
	for _, d := range dialects {
		status, body := d.EncodeError(&loom.Error{Kind: loom.ErrorInvalidRequest, Message: "no", Code: "web_search_unsupported"})
		if status != 400 || string(body) != wants[d.Name()] {
			t.Errorf("%s: %d %s", d.Name(), status, body)
		}
		if e := d.DecodeError(status, body); e.Code != "web_search_unsupported" || e.Kind != loom.ErrorInvalidRequest {
			t.Errorf("%s decoded: %+v", d.Name(), e)
		}
		// Without a code the body is as before.
		if _, body := d.EncodeError(&loom.Error{Kind: loom.ErrorInvalidRequest, Message: "no"}); strings.Contains(string(body), "code\":\"") || strings.Contains(string(body), "details") {
			t.Errorf("%s without code: %s", d.Name(), body)
		}
	}
	// A code crosses dialects.
	_, body := loom.TranslateError(502, []byte(`{"error":{"message":"x","type":"server_error","code":"web_search_missing"}}`), openai.Dialect, anthropic.Dialect)
	if !strings.Contains(string(body), `"code":"web_search_missing"`) {
		t.Errorf("openai to anthropic: %s", body)
	}
	// Gemini details of other types are skipped.
	e := gemini.Dialect.DecodeError(400, []byte(`{"error":{"code":400,"message":"x","status":"INVALID_ARGUMENT","details":[{"@type":"type.googleapis.com/google.rpc.BadRequest"},{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"API_KEY_INVALID"}]}}`))
	if e.Code != "API_KEY_INVALID" {
		t.Errorf("gemini details: %+v", e)
	}
}

func TestStreamErrorCode(t *testing.T) {
	var out strings.Builder
	enc := anthropic.Dialect.NewStreamEncoder(&out, &loom.Options{})
	if err := enc.Encode(loom.Event{Kind: loom.EventError, Err: &loom.Error{Kind: loom.ErrorServer, Message: "x", Code: "web_search_missing"}}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), `"code":"web_search_missing"`) {
		t.Errorf("anthropic stream: %s", out.String())
	}
}
