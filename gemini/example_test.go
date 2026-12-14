package gemini_test

import (
	"fmt"
	"log"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/gemini"
	"github.com/luminyra/loom/openai"
)

// ExampleDialect translates a Gemini generateContent request into an OpenAI
// Chat request. Gemini names the model in the URL, so the model is passed in
// the options.
func ExampleDialect() {
	body := []byte(`{"contents":[{"role":"user","parts":[{"text":"Hello"}]}]}`)
	out, err := loom.TranslateRequest(body, gemini.Dialect, openai.Dialect, loom.Options{Model: "gpt-4o"})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(string(out))
	// Output:
	// {"model":"gpt-4o","messages":[{"role":"user","content":"Hello"}]}
}
