package loom_test

import (
	"encoding/json/jsontext"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/openai"
	"github.com/luminyra/loom/responses"
)

// TestPassthrough translates a Chat Completions request with vendor
// extensions to Responses and Anthropic: the listed ones pass, the others
// are dropped, and a member the target already encoded is not replaced.
func TestPassthrough(t *testing.T) {
	body, err := os.ReadFile(filepath.Join("testdata", "passthrough", "request.json"))
	if err != nil {
		t.Fatal(err)
	}
	var lost []string
	opts := loom.Options{Model: "target-model", Passthrough: []string{"thinking", "enable_thinking", "absent"},
		Loss: func(f string) error { lost = append(lost, f); return nil }}
	for _, to := range []loom.Dialect{responses.Dialect, anthropic.Dialect} {
		lost = nil
		out, err := loom.TranslateRequest(body, openai.Dialect, to, opts)
		if err != nil {
			t.Fatalf("%s: %v", to.Name(), err)
		}
		golden(t, filepath.Join("testdata", "passthrough", "to_"+to.Name()+".json"), normalize(out, true))
		if strings.Join(lost, ",") != "openai seed" {
			t.Errorf("%s: lost %v, want only seed", to.Name(), lost)
		}
	}
	// Between the same dialect the body passes through byte for byte.
	same, err := loom.TranslateRequest(body, openai.Dialect, openai.Dialect, loom.Options{Passthrough: []string{"thinking"}})
	if err != nil || string(same) != string(body) {
		t.Errorf("same dialect changed: %v\n%s", err, same)
	}
	// Without the option the extensions are dropped, as before.
	out, err := loom.TranslateRequest(body, openai.Dialect, responses.Dialect, loom.Options{})
	if err != nil || strings.Contains(string(out), "thinking") {
		t.Errorf("without passthrough: %v %s", err, out)
	}
}

func TestEncodeRequestPassthrough(t *testing.T) {
	req := &loom.Request{Model: "m", Messages: []loom.Message{{Role: loom.RoleUser, Parts: []loom.Part{{Kind: loom.PartText, Text: "hi"}}}},
		Extra: loom.Extra{Dialect: "openai", Members: map[string]jsontext.Value{"model": jsontext.Value(`"other"`), "thinking": jsontext.Value(`{"type":"disabled"}`)}}}
	out, err := loom.EncodeRequest(req, responses.Dialect, loom.Options{Passthrough: []string{"model", "thinking"}})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"model":"m"`) || strings.Contains(string(out), `"other"`) || !strings.HasSuffix(string(out), `,"thinking":{"type":"disabled"}}`) {
		t.Errorf("encoded: %s", out)
	}
	// A dialect whose encoder fails passes its error on.
	if _, err := loom.EncodeRequest(req, failing{responses.Dialect}, loom.Options{Passthrough: []string{"thinking"}}); !errors.Is(err, loom.ErrMalformed) {
		t.Errorf("not an object: %v", err)
	}
}

// failing encodes requests as a JSON array.
type failing struct{ loom.Dialect }

func (failing) EncodeRequest(*loom.Request, *loom.Options) ([]byte, error) { return []byte(`[]`), nil }
