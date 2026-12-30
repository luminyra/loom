package anthropic

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
)

// Request is a Messages request body.
type Request struct {
	Model         string        `json:"model"`
	System        System        `json:"system,omitzero"`
	Messages      []Message     `json:"messages"`
	MaxTokens     int           `json:"max_tokens"`
	Temperature   *float64      `json:"temperature,omitzero"`
	TopP          *float64      `json:"top_p,omitzero"`
	TopK          *int          `json:"top_k,omitzero"`
	StopSequences []string      `json:"stop_sequences,omitzero"`
	Stream        bool          `json:"stream,omitzero"`
	Tools         []Tool        `json:"tools,omitzero"`
	ToolChoice    *ToolChoice   `json:"tool_choice,omitzero"`
	Thinking      *Thinking     `json:"thinking,omitzero"`
	Metadata      *Metadata     `json:"metadata,omitzero"`
	OutputConfig  *OutputConfig `json:"output_config,omitzero"`
	// OutputFormat is the deprecated form of OutputConfig.Format, which the
	// API takes only with a beta header. It is read, not written.
	OutputFormat *OutputFormat             `json:"output_format,omitzero"`
	Extra        map[string]jsontext.Value `json:",embed"`
}

// System is the system prompt: a string or an array of text blocks.
type System struct {
	Text   string
	Blocks []Block
}

// IsZero reports an empty system prompt.
func (s System) IsZero() bool { return s.Text == "" && s.Blocks == nil }

// MarshalJSONTo writes a string, or the blocks when there are any.
func (s System) MarshalJSONTo(enc *jsontext.Encoder) error {
	if s.Blocks != nil {
		return json.MarshalEncode(enc, s.Blocks)
	}
	return json.MarshalEncode(enc, s.Text)
}

// UnmarshalJSON reads a string or an array of blocks.
func (s *System) UnmarshalJSON(b []byte) error {
	*s = System{}
	switch jsontext.Value(b).Kind() {
	case 'n':
		return nil
	case '"':
		return json.Unmarshal(b, &s.Text)
	}
	s.Blocks = []Block{}
	return json.Unmarshal(b, &s.Blocks)
}

// Message is one message of a request.
type Message struct {
	Role    string  `json:"role"`
	Content Content `json:"content"`
}

// Content is a message's content: a string or an array of blocks. The
// content of a web_search_tool_result that failed is an error object,
// kept in Object.
type Content struct {
	Text   string
	Blocks []Block
	Object jsontext.Value
}

// MarshalJSONTo writes a string, or the blocks when there are any.
func (c Content) MarshalJSONTo(enc *jsontext.Encoder) error {
	if c.Object != nil {
		return enc.WriteValue(c.Object)
	}
	if c.Blocks != nil {
		return json.MarshalEncode(enc, c.Blocks)
	}
	return json.MarshalEncode(enc, c.Text)
}

// UnmarshalJSON reads a string or an array of blocks.
func (c *Content) UnmarshalJSON(b []byte) error { return json.Unmarshal(b, c) }

// UnmarshalJSONFrom is UnmarshalJSON in one pass, however deep the results
// of tools nest: json prefers it.
func (c *Content) UnmarshalJSONFrom(d *jsontext.Decoder) error {
	*c = Content{}
	switch d.PeekKind() {
	case 'n':
		return d.SkipValue()
	case '"':
		return json.UnmarshalDecode(d, &c.Text)
	case '{':
		v, err := d.ReadValue()
		c.Object = v.Clone()
		return err
	}
	c.Blocks = []Block{}
	return json.UnmarshalDecode(d, &c.Blocks)
}

// Block is a content block. Type selects the members that apply.
type Block struct {
	Type string `json:"type"`
	// text
	Text string `json:"text,omitzero"`
	// image and document
	Source *Source `json:"source,omitzero"`
	Title  string  `json:"title,omitzero"`
	// tool_use
	ID    string         `json:"id,omitzero"`
	Name  string         `json:"name,omitzero"`
	Input jsontext.Value `json:"input,omitzero"`
	// tool_result
	ToolUseID string   `json:"tool_use_id,omitzero"`
	Content   *Content `json:"content,omitzero"`
	IsError   bool     `json:"is_error,omitzero"`
	// thinking and redacted_thinking
	Thinking  *string `json:"thinking,omitzero"`
	Signature *string `json:"signature,omitzero"`
	Data      string  `json:"data,omitzero"`
	// text citations
	Citations Citations `json:"citations,omitzero"`
	// web_search_result
	URL              string  `json:"url,omitzero"`
	PageAge          string  `json:"page_age,omitzero"`
	EncryptedContent *string `json:"encrypted_content,omitzero"`

	CacheControl *CacheControl             `json:"cache_control,omitzero"`
	Extra        map[string]jsontext.Value `json:",embed"`
}

// Citations are the citations of a text block. A document or search result
// block of a request has settings there instead, which read as none.
type Citations []Citation

// UnmarshalJSON reads an array of citations, or a block's citation settings.
func (c *Citations) UnmarshalJSON(b []byte) error {
	*c = nil
	if jsontext.Value(b).Kind() != '[' {
		return nil
	}
	return json.Unmarshal(b, (*[]Citation)(c))
}

// Citation is a citation of a text block, such as a
// web_search_result_location.
type Citation struct {
	Type           string                    `json:"type"`
	URL            string                    `json:"url,omitzero"`
	Title          string                    `json:"title,omitzero"`
	CitedText      string                    `json:"cited_text,omitzero"`
	EncryptedIndex *string                   `json:"encrypted_index,omitzero"`
	Extra          map[string]jsontext.Value `json:",embed"`
}

// SearchError is the content of a web_search_tool_result whose search
// failed.
type SearchError struct {
	Type      string `json:"type"`
	ErrorCode string `json:"error_code"`
}

// Source is the content of an image or document block. The source of a
// search_result block is a string, read into URL.
type Source struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type,omitzero"`
	Data      string `json:"data,omitzero"`
	URL       string `json:"url,omitzero"`
	FileID    string `json:"file_id,omitzero"`
}

// UnmarshalJSON reads a source object, or the string of a search result.
func (s *Source) UnmarshalJSON(b []byte) error {
	type plain Source
	*s = Source{}
	if jsontext.Value(b).Kind() == '"' {
		return json.Unmarshal(b, &s.URL)
	}
	return json.Unmarshal(b, (*plain)(s))
}

// CacheControl marks a prompt-cache breakpoint.
type CacheControl struct {
	Type string `json:"type"`
	TTL  string `json:"ttl,omitzero"`
}

// Tool is a client tool, or a server tool such as web search, whose Type is
// set and whose members are kept in Extra.
type Tool struct {
	Type         string                    `json:"type,omitzero"`
	Name         string                    `json:"name"`
	Description  string                    `json:"description,omitzero"`
	InputSchema  jsontext.Value            `json:"input_schema,omitzero"`
	CacheControl *CacheControl             `json:"cache_control,omitzero"`
	Extra        map[string]jsontext.Value `json:",embed"`
}

// ToolChoice constrains tool use.
type ToolChoice struct {
	Type                   string `json:"type"`
	Name                   string `json:"name,omitzero"`
	DisableParallelToolUse bool   `json:"disable_parallel_tool_use,omitzero"`
}

// Thinking configures thinking. Type is adaptive, enabled with a
// BudgetTokens, or disabled.
type Thinking struct {
	Type         string `json:"type"`
	BudgetTokens int    `json:"budget_tokens,omitzero"`
	// Display is summarized or omitted, for the text of thinking blocks.
	Display string `json:"display,omitzero"`
}

// OutputConfig sets the effort and the format of the output.
type OutputConfig struct {
	// Effort is low, medium, high, xhigh or max.
	Effort string                    `json:"effort,omitzero"`
	Format *OutputFormat             `json:"format,omitzero"`
	Extra  map[string]jsontext.Value `json:",embed"`
}

// Metadata identifies the end user.
type Metadata struct {
	UserID string `json:"user_id,omitzero"`
}

// OutputFormat asks for JSON matching a schema (structured outputs).
type OutputFormat struct {
	Type   string         `json:"type"`
	Schema jsontext.Value `json:"schema,omitzero"`
}

// Response is a non-streamed response body, and the message of a
// message_start event.
type Response struct {
	ID           string  `json:"id"`
	Type         string  `json:"type"`
	Role         string  `json:"role"`
	Model        string  `json:"model"`
	Content      []Block `json:"content"`
	StopReason   *string `json:"stop_reason"`
	StopSequence *string `json:"stop_sequence"`
	Usage        Usage   `json:"usage"`
}

// Usage counts tokens. InputTokens excludes cache reads and writes.
type Usage struct {
	InputTokens              int64          `json:"input_tokens"`
	CacheCreationInputTokens int64          `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     int64          `json:"cache_read_input_tokens"`
	CacheCreation            *CacheCreation `json:"cache_creation,omitzero"`
	OutputTokens             int64          `json:"output_tokens"`
	ServerToolUse            *ServerToolUse `json:"server_tool_use,omitzero"`
	// Speed is fast when the request ran in fast mode, else standard.
	Speed string `json:"speed,omitzero"`
	// Iterations are the model runs that made up the response, when there
	// can be several. The counts above are those of its message runs alone.
	Iterations []Iteration `json:"iterations,omitzero"`
}

// Iteration is one model run of a response: message, compaction, or that of
// another model, such as advisor_message.
type Iteration struct {
	Type                     string         `json:"type"`
	InputTokens              int64          `json:"input_tokens"`
	CacheCreationInputTokens int64          `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     int64          `json:"cache_read_input_tokens"`
	CacheCreation            *CacheCreation `json:"cache_creation,omitzero"`
	OutputTokens             int64          `json:"output_tokens"`
}

// ServerToolUse counts the server tool calls of a response.
type ServerToolUse struct {
	WebSearchRequests     int64 `json:"web_search_requests"`
	WebFetchRequests      int64 `json:"web_fetch_requests,omitzero"`
	CodeExecutionRequests int64 `json:"code_execution_requests,omitzero"`
}

// CacheCreation splits cache writes by lifetime.
type CacheCreation struct {
	Ephemeral5m int64 `json:"ephemeral_5m_input_tokens"`
	Ephemeral1h int64 `json:"ephemeral_1h_input_tokens"`
}

// StreamEvent is one event of a streamed response.
type StreamEvent struct {
	Type         string     `json:"type"`
	Message      *Response  `json:"message,omitzero"`
	Index        int        `json:"index"`
	ContentBlock *Block     `json:"content_block,omitzero"`
	Delta        *Delta     `json:"delta,omitzero"`
	Usage        *Usage     `json:"usage,omitzero"`
	Error        *ErrorBody `json:"error,omitzero"`
}

// Delta is the delta of a content_block_delta or message_delta event.
type Delta struct {
	Type         string    `json:"type,omitzero"`
	Text         string    `json:"text,omitzero"`
	Thinking     string    `json:"thinking,omitzero"`
	Signature    string    `json:"signature,omitzero"`
	PartialJSON  *string   `json:"partial_json,omitzero"`
	StopReason   *string   `json:"stop_reason,omitzero"`
	StopSequence *string   `json:"stop_sequence,omitzero"`
	Citation     *Citation `json:"citation,omitzero"`
}

// ErrorResponse is an error response body.
type ErrorResponse struct {
	Type  string    `json:"type"`
	Error ErrorBody `json:"error"`
}

// ErrorBody describes an error.
type ErrorBody struct {
	Type    string `json:"type"`
	Message string `json:"message"`
	// Code is a machine-readable reason beside the type; Anthropic's own
	// errors have none. See loom.Error.Code.
	Code string `json:"code,omitzero"`
}
