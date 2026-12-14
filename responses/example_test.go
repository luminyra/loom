package responses_test

import (
	"fmt"
	"log"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/openai"
	"github.com/luminyra/loom/responses"
)

// ExampleDialect translates an OpenAI Responses request into an OpenAI Chat
// request.
func ExampleDialect() {
	body := []byte(`{"model":"gpt-4o","input":"Hello"}`)
	out, err := loom.TranslateRequest(body, responses.Dialect, openai.Dialect, loom.Options{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(string(out))
	// Output:
	// {"model":"gpt-4o","messages":[{"role":"user","content":"Hello"}]}
}
