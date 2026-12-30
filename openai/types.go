package openai

import (
	"encoding/json/jsontext"
	"encoding/json/v2"

	"github.com/luminyra/loom/internal/jsonx"
)

// Request is a Chat Completions request body.
type Request struct {
	Model               string          `json:"model"`
	Messages            []Message       `json:"messages"`
	Tools               []Tool          `json:"tools,omitzero"`
	ToolChoice          jsontext.Value  `json:"tool_choice,omitzero"`
	ParallelToolCalls   *bool           `json:"parallel_tool_calls,omitzero"`
	MaxTokens           int             `json:"max_tokens,omitzero"`
	MaxCompletionTokens int             `json:"max_completion_tokens,omitzero"`
	Temperature         *float64        `json:"temperature,omitzero"`
	TopP                *float64        `json:"top_p,omitzero"`
	TopK                *int            `json:"top_k,omitzero"`
	Stop                jsontext.Value  `json:"stop,omitzero"`
	ReasoningEffort     string          `json:"reasoning_effort,omitzero"`
	ResponseFormat      *ResponseFormat `json:"response_format,omitzero"`
	Stream              bool            `json:"stream,omitzero"`
	StreamOptions       *StreamOptions  `json:"stream_options,omitzero"`
	User                string          `json:"user,omitzero"`
	// WebSearchOptions turns on the web search of OpenAI's search models.
	WebSearchOptions *WebSearchOptions `json:"web_search_options,omitzero"`
	// Extra holds every other member, such as seed or n.
	Extra map[string]jsontext.Value `json:",embed"`
}

// WebSearchOptions configures web search.
type WebSearchOptions struct {
	SearchContextSize string                    `json:"search_context_size,omitzero"`
	UserLocation      *UserLocation             `json:"user_location,omitzero"`
	Extra             map[string]jsontext.Value `json:",embed"`
}

// UserLocation is the approximate location of a web search's user.
type UserLocation struct {
	Type        string       `json:"type"`
	Approximate *Approximate `json:"approximate,omitzero"`
}

// Approximate is an approximate location.
type Approximate struct {
	Country  string `json:"country,omitzero"`
	Region   string `json:"region,omitzero"`
	City     string `json:"city,omitzero"`
	Timezone string `json:"timezone,omitzero"`
}

// Annotation annotates a message's content, such as with a url_citation.
type Annotation struct {
	Type        string       `json:"type"`
	URLCitation *URLCitation `json:"url_citation,omitzero"`
}

// URLCitation cites a web page for a span of the content, in code points.
type URLCitation struct {
	StartIndex int    `json:"start_index"`
	EndIndex   int    `json:"end_index"`
	URL        string `json:"url"`
	Title      string `json:"title,omitzero"`
}

// StreamOptions configures a streamed response.
type StreamOptions struct {
	IncludeUsage bool                      `json:"include_usage"`
	Extra        map[string]jsontext.Value `json:",embed"`
}

// Message is one message of a request, or the message of a response.
type Message struct {
	Role             string     `json:"role"`
	Content          Content    `json:"content,omitzero"`
	Name             string     `json:"name,omitzero"`
	ToolCalls        []ToolCall `json:"tool_calls,omitzero"`
	ToolCallID       string     `json:"tool_call_id,omitzero"`
	Refusal          string     `json:"refusal,omitzero"`
	ReasoningContent string     `json:"reasoning_content,omitzero"`
	// Reasoning is the reasoning text that OpenRouter and some others use
	// instead of reasoning_content.
	Reasoning string `json:"reasoning,omitzero"`
	// Annotations are a response message's citations.
	Annotations []Annotation `json:"annotations,omitzero"`
}

// Content is a message's content: either a string or an array of parts.
type Content struct {
	Text  string
	Parts []ContentPart
}

// IsZero reports empty content.
func (c Content) IsZero() bool { return c.Text == "" && c.Parts == nil }

// MarshalJSONTo writes a string, or the parts when there are any.
func (c Content) MarshalJSONTo(enc *jsontext.Encoder) error {
	if c.Parts != nil {
		return json.MarshalEncode(enc, c.Parts)
	}
	return json.MarshalEncode(enc, c.Text)
}

// UnmarshalJSON reads a string, an array of parts or null.
func (c *Content) UnmarshalJSON(b []byte) error {
	*c = Content{}
	switch jsontext.Value(b).Kind() {
	case 'n':
		return nil
	case '"':
		return json.Unmarshal(b, &c.Text)
	}
	c.Parts = []ContentPart{}
	return json.Unmarshal(b, &c.Parts)
}

// ContentPart is one part of an array content.
type ContentPart struct {
	Type       string         `json:"type"`
	Text       string         `json:"text,omitzero"`
	Refusal    string         `json:"refusal,omitzero"`
	ImageURL   *ImageURL      `json:"image_url,omitzero"`
	File       *File          `json:"file,omitzero"`
	InputAudio jsontext.Value `json:"input_audio,omitzero"`
}

// ImageURL is an image given by URL or data URL.
type ImageURL struct {
	URL    string `json:"url"`
	Detail string `json:"detail,omitzero"`
}

// File is a document given inline as a data URL or by file ID.
type File struct {
	FileData string `json:"file_data,omitzero"`
	FileID   string `json:"file_id,omitzero"`
	Filename string `json:"filename,omitzero"`
}

// ToolCall is a function call in an assistant message or a stream delta.
type ToolCall struct {
	Index    *int         `json:"index,omitzero"`
	ID       string       `json:"id,omitzero"`
	Type     string       `json:"type,omitzero"`
	Function FunctionCall `json:"function"`
	// Custom is the call of a custom tool.
	Custom *CustomCall `json:"custom,omitzero"`
}

// CustomCall names a custom tool and its input, which is plain text.
type CustomCall struct {
	Name  string `json:"name,omitzero"`
	Input string `json:"input,omitzero"`
}

// FunctionCall names a function and its arguments as a JSON string.
type FunctionCall struct {
	Name      string `json:"name,omitzero"`
	Arguments string `json:"arguments"`
}

// Tool is a function the model may call.
type Tool struct {
	Type     string      `json:"type"`
	Function FunctionDef `json:"function"`
}

// FunctionDef declares a function.
type FunctionDef struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitzero"`
	Parameters  jsontext.Value `json:"parameters,omitzero"`
	Strict      *bool          `json:"strict,omitzero"`
}

// ResponseFormat asks for JSON output.
type ResponseFormat struct {
	Type       string      `json:"type"`
	JSONSchema *JSONSchema `json:"json_schema,omitzero"`
}

// JSONSchema is a named schema for structured output.
type JSONSchema struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitzero"`
	Schema      jsontext.Value `json:"schema,omitzero"`
	Strict      *bool          `json:"strict,omitzero"`
}

// Sources is what providers list beside the choices when they searched the
// web, each under a name of its own.
type Sources struct {
	SearchResults jsontext.Value `json:"search_results,omitzero"`
	WebSearch     jsontext.Value `json:"web_search,omitzero"`
	Citations     jsontext.Value `json:"citations,omitzero"`
}

// any reports whether a source is listed.
func (s Sources) any() bool {
	for _, v := range []jsontext.Value{s.SearchResults, s.WebSearch, s.Citations} {
		if v.Kind() == '[' && !jsonx.IsEmpty(v) {
			return true
		}
	}
	return false
}

// Completion is a non-streamed response body.
type Completion struct {
	ID                string   `json:"id"`
	Object            string   `json:"object"`
	Created           int64    `json:"created"`
	Model             string   `json:"model"`
	Choices           []Choice `json:"choices"`
	Usage             *Usage   `json:"usage,omitzero"`
	SystemFingerprint string   `json:"system_fingerprint,omitzero"`
	ServiceTier       string   `json:"service_tier,omitzero"`
	// Error is what some providers send instead of choices, with status 200.
	Error jsontext.Value `json:"error,omitzero"`
	Sources
}

// Choice is one generated message.
type Choice struct {
	Index        int     `json:"index"`
	Message      Message `json:"message"`
	FinishReason string  `json:"finish_reason"`
}

// Usage counts tokens. PromptTokens includes cached tokens.
type Usage struct {
	PromptTokens            int64          `json:"prompt_tokens"`
	CompletionTokens        int64          `json:"completion_tokens"`
	TotalTokens             int64          `json:"total_tokens"`
	PromptTokensDetails     *PromptDetails `json:"prompt_tokens_details,omitzero"`
	CompletionTokensDetails *OutputDetails `json:"completion_tokens_details,omitzero"`
	// Plugins counts the web searches that DashScope ran.
	Plugins *PluginUsage `json:"plugins,omitzero"`
	// NumSearchQueries counts the web searches that Perplexity ran.
	NumSearchQueries int64 `json:"num_search_queries,omitzero"`
}

// PluginUsage counts the calls of a provider's plugins.
type PluginUsage struct {
	Search struct {
		Count int64 `json:"count"`
	} `json:"search"`
}

// PromptDetails breaks down prompt tokens.
type PromptDetails struct {
	CachedTokens int64 `json:"cached_tokens"`
	// CacheWriteTokens is reported by some compatible providers.
	CacheWriteTokens int64 `json:"cache_write_tokens,omitzero"`
}

// OutputDetails breaks down completion tokens.
type OutputDetails struct {
	ReasoningTokens int64 `json:"reasoning_tokens"`
}

// Chunk is one event of a streamed response.
type Chunk struct {
	ID      string        `json:"id"`
	Object  string        `json:"object"`
	Created int64         `json:"created"`
	Model   string        `json:"model"`
	Choices []ChunkChoice `json:"choices"`
	Usage   *Usage        `json:"usage,omitzero"`
	Error   *ErrorBody    `json:"error,omitzero"`
	// ServiceTier is the tier that serves the request.
	ServiceTier string `json:"service_tier,omitzero"`
	Sources
}

// ChunkChoice is the delta of one choice.
type ChunkChoice struct {
	Index        int     `json:"index"`
	Delta        Delta   `json:"delta"`
	FinishReason *string `json:"finish_reason"`
}

// Delta is the new content of a chunk.
type Delta struct {
	Role             string       `json:"role,omitzero"`
	Content          *string      `json:"content,omitzero"`
	ReasoningContent string       `json:"reasoning_content,omitzero"`
	Reasoning        string       `json:"reasoning,omitzero"`
	Refusal          string       `json:"refusal,omitzero"`
	ToolCalls        []ToolCall   `json:"tool_calls,omitzero"`
	Annotations      []Annotation `json:"annotations,omitzero"`
}

// ErrorResponse is an error response body.
type ErrorResponse struct {
	Error ErrorBody `json:"error"`
}

// ErrorBody describes an error.
type ErrorBody struct {
	Message string         `json:"message"`
	Type    string         `json:"type"`
	Param   jsontext.Value `json:"param,omitzero"`
	Code    jsontext.Value `json:"code,omitzero"`
}
