package anthropic_test

import (
	"fmt"
	"log"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/openai"
)

// ExampleDialect translates an Anthropic Messages request into an OpenAI
// Chat request.
func ExampleDialect() {
	body := []byte(`{"model":"claude-opus-5-5","max_tokens":64,"messages":[{"role":"user","content":"Hello"}]}`)
	out, err := loom.TranslateRequest(body, anthropic.Dialect, openai.Dialect, loom.Options{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(string(out))
	// Output:
	// {"model":"claude-opus-5-5","messages":[{"role":"user","content":"Hello"}],"max_completion_tokens":64}
}
