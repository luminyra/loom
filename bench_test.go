package loom_test

import (
	"bytes"
	"context"
	"io"
	"testing"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/openai"
)

func BenchmarkPeek(b *testing.B) {
	body := fixture(b, anthropic.Dialect, "request.json")
	b.SetBytes(int64(len(body)))
	b.ReportAllocs()
	for b.Loop() {
		if _, err := loom.Peek(body); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkPassthroughRequest(b *testing.B) {
	body := fixture(b, anthropic.Dialect, "request.json")
	b.SetBytes(int64(len(body)))
	b.ReportAllocs()
	for b.Loop() {
		if _, err := loom.TranslateRequest(body, anthropic.Dialect, anthropic.Dialect, loom.Options{Model: "upstream"}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkTranslateRequest(b *testing.B) {
	body := fixture(b, anthropic.Dialect, "request.json")
	b.SetBytes(int64(len(body)))
	b.ReportAllocs()
	for b.Loop() {
		if _, err := loom.TranslateRequest(body, anthropic.Dialect, openai.Dialect, loom.Options{Model: "upstream"}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkPassthroughStream(b *testing.B) {
	stream := fixture(b, anthropic.Dialect, "stream.sse")
	b.SetBytes(int64(len(stream)))
	b.ReportAllocs()
	for b.Loop() {
		if _, err := loom.TranslateStream(context.Background(), bytes.NewReader(stream), anthropic.Dialect, anthropic.Dialect, io.Discard, loom.Options{}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkTranslateStream(b *testing.B) {
	stream := fixture(b, openai.Dialect, "stream.sse")
	b.SetBytes(int64(len(stream)))
	b.ReportAllocs()
	for b.Loop() {
		if _, err := loom.TranslateStream(context.Background(), bytes.NewReader(stream), openai.Dialect, anthropic.Dialect, io.Discard, loom.Options{}); err != nil {
			b.Fatal(err)
		}
	}
}

// The model rewrite of a stream that passes through, per dialect, against
// BenchmarkPassthroughStream without it.
func BenchmarkPassthroughStreamModel(b *testing.B) {
	for _, d := range dialects {
		b.Run(d.Name(), func(b *testing.B) {
			stream := fixture(b, d, "stream.sse")
			b.SetBytes(int64(len(stream)))
			b.ReportAllocs()
			for b.Loop() {
				if _, err := loom.TranslateStream(context.Background(), bytes.NewReader(stream), d, d, io.Discard, loom.Options{Model: "client-model", IncludeUsage: true}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkPassthroughResponseModel(b *testing.B) {
	for _, d := range dialects {
		b.Run(d.Name(), func(b *testing.B) {
			body := fixture(b, d, "response.json")
			b.SetBytes(int64(len(body)))
			b.ReportAllocs()
			for b.Loop() {
				if _, _, err := loom.TranslateResponse(body, d, d, loom.Options{Model: "client-model"}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
