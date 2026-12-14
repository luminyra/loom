package loom_test

import (
	"bytes"
	"context"
	"io"
	"testing"

	"github.com/luminyra/loom"
)

func seed(f *testing.F, file string) {
	for _, d := range dialects {
		f.Add(fixture(f, d, file))
	}
}

// FuzzDecodeRequest checks that no request body makes a decoder or an
// encoder panic.
func FuzzDecodeRequest(f *testing.F) {
	seed(f, "request.json")
	f.Fuzz(func(t *testing.T, body []byte) {
		_, _ = loom.Peek(body)
		_, _ = loom.RewriteModel(body, "m")
		for _, d := range dialects {
			_, _ = d.PrepareRequest(body)
			req, err := d.DecodeRequest(body)
			if err != nil {
				continue
			}
			req.Messages = loom.PairToolCalls(req.Messages)
			for _, to := range dialects {
				_, _ = to.EncodeRequest(req, nil)
			}
		}
	})
}

// FuzzDecodeResponse checks that no response or error body makes a dialect
// panic.
func FuzzDecodeResponse(f *testing.F) {
	seed(f, "response.json")
	f.Fuzz(func(t *testing.T, body []byte) {
		for _, d := range dialects {
			_, _ = d.ResponseUsage(body)
			_ = d.DecodeError(500, body)
			resp, err := d.DecodeResponse(body)
			if err != nil {
				continue
			}
			for _, to := range dialects {
				_, _ = to.EncodeResponse(resp, nil)
			}
		}
	})
}

// FuzzStream checks that no event stream makes a stream decoder or encoder
// panic.
func FuzzStream(f *testing.F) {
	seed(f, "stream.sse")
	f.Fuzz(func(t *testing.T, stream []byte) {
		for _, from := range dialects {
			for _, to := range dialects {
				_, _ = loom.TranslateStream(context.Background(), bytes.NewReader(stream), from, to, io.Discard, loom.Options{IncludeUsage: true})
			}
		}
	})
}
