package loom_test

import (
	"bytes"
	"context"
	stdjson "encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"testing"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/gemini"
	"github.com/luminyra/loom/openai"
	"github.com/luminyra/loom/responses"
)

var update = flag.Bool("update", false, "rewrite the golden files")

var dialects = []loom.Dialect{openai.Dialect, responses.Dialect, anthropic.Dialect, gemini.Dialect}

func fixture(t testing.TB, d loom.Dialect, file string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", d.Name(), file))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

var created = regexp.MustCompile(`"(created|created_at)":\d+`)

// normalize removes what depends on the clock and indents JSON.
func normalize(b []byte, isJSON bool) []byte {
	b = created.ReplaceAll(b, []byte(`"$1":0`))
	if isJSON {
		var out bytes.Buffer
		if stdjson.Indent(&out, b, "", "  ") == nil {
			out.WriteByte('\n')
			return out.Bytes()
		}
	}
	return b
}

func golden(t *testing.T, path string, got []byte) {
	t.Helper()
	if *update {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, got, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("%v (run go test -update)", err)
	}
	if !bytes.Equal(got, want) {
		t.Errorf("%s differs from the golden file:\n%s", path, got)
	}
}

// TestGolden translates every fixture between every pair of dialects and
// compares the output with the golden files in testdata/golden.
func TestGolden(t *testing.T) {
	for _, from := range dialects {
		for _, to := range dialects {
			dir := filepath.Join("testdata", "golden", from.Name()+"_to_"+to.Name())
			t.Run(from.Name()+"_to_"+to.Name(), func(t *testing.T) {
				req, err := loom.TranslateRequest(fixture(t, from, "request.json"), from, to, loom.Options{Model: "target-model"})
				if err != nil {
					t.Fatalf("request: %v", err)
				}
				golden(t, filepath.Join(dir, "request.json"), normalize(req, true))

				var respSum, streamSum loom.Summary
				resp, usage, err := loom.TranslateResponse(fixture(t, from, "response.json"), from, to, loom.Options{Model: "client-model", Summary: &respSum})
				if err != nil {
					t.Fatalf("response: %v", err)
				}
				golden(t, filepath.Join(dir, "response.json"), normalize(resp, true))

				var stream bytes.Buffer
				streamUsage, err := loom.TranslateStream(context.Background(), bytes.NewReader(fixture(t, from, "stream.sse")), from, to, &stream, loom.Options{Model: "client-model", IncludeUsage: true, Summary: &streamSum})
				if err != nil {
					t.Fatalf("stream: %v", err)
				}
				golden(t, filepath.Join(dir, "stream.sse"), normalize(stream.Bytes(), false))
				golden(t, filepath.Join(dir, "usage.txt"), fmt.Appendf(nil, "response %+v\nstream   %+v\n", usage, streamUsage))
				golden(t, filepath.Join(dir, "summary.txt"), fmt.Appendf(nil, "response %+v\nstream   %+v\n", respSum, streamSum))
			})
		}
	}
}
