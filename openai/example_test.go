package openai_test

import (
	"fmt"
	"log"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/openai"
)

// ExampleDialect translates an OpenAI Chat request into an Anthropic Messages
// request.
func ExampleDialect() {
	body := []byte(`{"model":"gpt-4o","messages":[{"role":"user","content":"Hello"}]}`)
	out, err := loom.TranslateRequest(body, openai.Dialect, anthropic.Dialect, loom.Options{Model: "claude-opus-5-5"})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(string(out))
	// Output:
	// {"model":"claude-opus-5-5","messages":[{"role":"user","content":[{"type":"text","text":"Hello"}]}],"max_tokens":8192}
}
