package loom_test

import (
	"strings"
	"testing"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/openai"
	"github.com/luminyra/loom/responses"
)

// Thinking turned off must reach the upstream as effort "none": left out,
// a reasoning model thinks at its default effort and may spend the whole
// output budget on it.
func TestReasoningDisabledIsEncoded(t *testing.T) {
	r := &loom.Request{Model: "m", Reasoning: &loom.Reasoning{Disabled: true},
		Messages: []loom.Message{{Role: loom.RoleUser, Parts: []loom.Part{{Kind: loom.PartText, Text: "hi"}}}}}
	for name, d := range map[string]loom.Dialect{"chat": openai.Dialect, "responses": responses.Dialect} {
		body, err := loom.EncodeRequest(r, d, loom.Options{})
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if !strings.Contains(string(body), `"none"`) {
			t.Errorf("%s: thinking off not sent: %s", name, body)
		}
	}
}
