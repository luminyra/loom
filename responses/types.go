package responses

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
)

// Request is a Responses request body.
type Request struct {
	Model              string                    `json:"model"`
	Instructions       string                    `json:"instructions,omitzero"`
	Input              Input                     `json:"input,omitzero"`
	Tools              []Tool                    `json:"tools,omitzero"`
	ToolChoice         jsontext.Value            `json:"tool_choice,omitzero"`
	ParallelToolCalls  *bool                     `json:"parallel_tool_calls,omitzero"`
	MaxOutputTokens    int                       `json:"max_output_tokens,omitzero"`
	Temperature        *float64                  `json:"temperature,omitzero"`
	TopP               *float64                  `json:"top_p,omitzero"`
	Reasoning          *Reasoning                `json:"reasoning,omitzero"`
	Text               *TextConfig               `json:"text,omitzero"`
	Stream             bool                      `json:"stream,omitzero"`
	Store              *bool                     `json:"store,omitzero"`
	Include            []string                  `json:"include,omitzero"`
	User               string                    `json:"user,omitzero"`
	PreviousResponseID string                    `json:"previous_response_id,omitzero"`
	Conversation       jsontext.Value            `json:"conversation,omitzero"`
	Extra              map[string]jsontext.Value `json:",embed"`
}

// Input is a request's input: a string or a list of items.
type Input struct {
	Text  string
	Items []Item
}

// IsZero reports empty input.
func (in Input) IsZero() bool { return in.Text == "" && in.Items == nil }

// MarshalJSONTo writes a string, or the items when there are any.
func (in Input) MarshalJSONTo(enc *jsontext.Encoder) error {
	if in.Items != nil {
		return json.MarshalEncode(enc, in.Items)
	}
	return json.MarshalEncode(enc, in.Text)
}

// UnmarshalJSON reads a string or a list of items.
func (in *Input) UnmarshalJSON(b []byte) error {
	*in = Input{}
	switch jsontext.Value(b).Kind() {
	case 'n':
		return nil
	case '"':
		return json.Unmarshal(b, &in.Text)
	}
	in.Items = []Item{}
	return json.Unmarshal(b, &in.Items)
}

// Item is an input or output item. Type selects the members that apply; an
// input message may omit Type.
type Item struct {
	Type   string `json:"type,omitzero"`
	ID     string `json:"id,omitzero"`
	Status string `json:"status,omitzero"`
	// message
	Role    string  `json:"role,omitzero"`
	Content Content `json:"content,omitzero"`
	// function_call and function_call_output
	CallID    string         `json:"call_id,omitzero"`
	Name      string         `json:"name,omitzero"`
	Arguments *string        `json:"arguments,omitzero"`
	Output    jsontext.Value `json:"output,omitzero"`
	// reasoning
	Summary          []Part `json:"summary,omitzero"`
	EncryptedContent string `json:"encrypted_content,omitzero"`
	// custom_tool_call
	Input *string `json:"input,omitzero"`
	// web_search_call
	Action *Action `json:"action,omitzero"`
	// image_generation_call
	Result       *string `json:"result,omitzero"`
	OutputFormat string  `json:"output_format,omitzero"`
}

// anyString reads a string member that holds another JSON value as the text
// of that value.
var anyString = json.WithUnmarshalers(json.UnmarshalFromFunc(func(d *jsontext.Decoder, s *string) error {
	if k := d.PeekKind(); k == '"' || k == 'n' {
		return errors.ErrUnsupported
	}
	v, err := d.ReadValue()
	*s = string(v)
	return err
}))

// UnmarshalJSONFrom reads an item of any type. The item types share member
// names but not their shapes: the arguments of a tool_search_call are an
// object where those of a function_call are a string. A string member with
// another value gets its JSON text, so that an item loom does not know never
// fails the whole response or request.
func (it *Item) UnmarshalJSONFrom(d *jsontext.Decoder) error {
	type plain Item
	return json.UnmarshalDecode(d, (*plain)(it), anyString)
}

// Action is what a web_search_call item did.
type Action struct {
	Type    string                    `json:"type"`
	Query   string                    `json:"query,omitzero"`
	Queries []string                  `json:"queries,omitzero"`
	Sources []ActionSource            `json:"sources,omitzero"`
	Extra   map[string]jsontext.Value `json:",embed"`
}

// ActionSource is a source a web search consulted.
type ActionSource struct {
	Type  string                    `json:"type"`
	URL   string                    `json:"url,omitzero"`
	Title string                    `json:"title,omitzero"`
	Extra map[string]jsontext.Value `json:",embed"`
}

// Annotation is an annotation of output text, such as a url_citation.
type Annotation struct {
	Type       string `json:"type"`
	StartIndex int    `json:"start_index"`
	EndIndex   int    `json:"end_index"`
	URL        string `json:"url,omitzero"`
	Title      string `json:"title,omitzero"`
}

// SearchTool holds the members of a web_search tool.
type SearchTool struct {
	Filters           *SearchFilters `json:"filters,omitzero"`
	UserLocation      *UserLocation  `json:"user_location,omitzero"`
	SearchContextSize string         `json:"search_context_size,omitzero"`
}

// SearchFilters limit the domains a web search reads.
type SearchFilters struct {
	AllowedDomains []string `json:"allowed_domains,omitzero"`
	BlockedDomains []string `json:"blocked_domains,omitzero"`
}

// UserLocation is the approximate location of a web search's user.
type UserLocation struct {
	Type     string `json:"type,omitzero"`
	Country  string `json:"country,omitzero"`
	Region   string `json:"region,omitzero"`
	City     string `json:"city,omitzero"`
	Timezone string `json:"timezone,omitzero"`
}

// Content is a message's content: a string or a list of parts.
type Content struct {
	Text  string
	Parts []Part
}

// IsZero reports content that is neither text nor a list.
func (c Content) IsZero() bool { return c.Text == "" && c.Parts == nil }

// MarshalJSONTo writes a string, or the parts when there is a list.
func (c Content) MarshalJSONTo(enc *jsontext.Encoder) error {
	if c.Parts != nil {
		return json.MarshalEncode(enc, c.Parts)
	}
	return json.MarshalEncode(enc, c.Text)
}

// UnmarshalJSON reads a string or a list of parts.
func (c *Content) UnmarshalJSON(b []byte) error {
	*c = Content{}
	switch jsontext.Value(b).Kind() {
	case 'n':
		return nil
	case '"':
		return json.Unmarshal(b, &c.Text)
	}
	c.Parts = []Part{}
	return json.Unmarshal(b, &c.Parts)
}

// Part is a content, summary or output part.
type Part struct {
	Type        string           `json:"type"`
	Text        *string          `json:"text,omitzero"`
	Refusal     string           `json:"refusal,omitzero"`
	ImageURL    string           `json:"image_url,omitzero"`
	FileID      string           `json:"file_id,omitzero"`
	FileData    string           `json:"file_data,omitzero"`
	FileURL     string           `json:"file_url,omitzero"`
	Filename    string           `json:"filename,omitzero"`
	Detail      string           `json:"detail,omitzero"`
	Annotations []jsontext.Value `json:"annotations,omitzero"`
}

func (p Part) text() string {
	if p.Text == nil {
		return ""
	}
	return *p.Text
}

// Tool is a function tool, or a built-in tool such as web_search whose
// other members are kept in Extra.
type Tool struct {
	Type        string                    `json:"type"`
	Name        string                    `json:"name,omitzero"`
	Description string                    `json:"description,omitzero"`
	Parameters  jsontext.Value            `json:"parameters,omitzero"`
	Strict      *bool                     `json:"strict,omitzero"`
	Extra       map[string]jsontext.Value `json:",embed"`
}

// Reasoning configures reasoning.
type Reasoning struct {
	Effort  string `json:"effort,omitzero"`
	Summary string `json:"summary,omitzero"`
}

// TextConfig configures text output.
type TextConfig struct {
	Format    *Format `json:"format,omitzero"`
	Verbosity string  `json:"verbosity,omitzero"`
}

// Format is the text output format.
type Format struct {
	Type        string         `json:"type"`
	Name        string         `json:"name,omitzero"`
	Description string         `json:"description,omitzero"`
	Schema      jsontext.Value `json:"schema,omitzero"`
	Strict      *bool          `json:"strict,omitzero"`
}

// Response is a response object, in a response body or a stream event.
type Response struct {
	ID                string             `json:"id"`
	Object            string             `json:"object"`
	CreatedAt         int64              `json:"created_at"`
	Status            string             `json:"status"`
	Model             string             `json:"model"`
	Output            []Item             `json:"output"`
	Usage             *Usage             `json:"usage,omitzero"`
	IncompleteDetails *IncompleteDetails `json:"incomplete_details,omitzero"`
	Error             *ErrorBody         `json:"error,omitzero"`
	ServiceTier       string             `json:"service_tier,omitzero"`
}

// IncompleteDetails says why a response is incomplete.
type IncompleteDetails struct {
	Reason string `json:"reason"`
}

// Usage counts tokens. InputTokens includes cached tokens.
type Usage struct {
	InputTokens         int64         `json:"input_tokens"`
	InputTokensDetails  InputDetails  `json:"input_tokens_details"`
	OutputTokens        int64         `json:"output_tokens"`
	OutputTokensDetails OutputDetails `json:"output_tokens_details"`
	TotalTokens         int64         `json:"total_tokens"`
}

// InputDetails breaks down input tokens.
type InputDetails struct {
	CachedTokens int64 `json:"cached_tokens"`
	// CacheWriteTokens are the tokens written to the cache, which
	// CachedTokens excludes.
	CacheWriteTokens int64 `json:"cache_write_tokens,omitzero"`
	// CacheWriteDetails breaks CacheWriteTokens down by cache lifetime.
	CacheWriteDetails *CacheWriteDetails `json:"cache_write_tokens_details,omitzero"`
}

// CacheWriteDetails breaks down the tokens written to the cache.
type CacheWriteDetails struct {
	TTL30m int64 `json:"ttl_30m_tokens"`
	TTL12h int64 `json:"ttl_12h_tokens"`
}

// OutputDetails breaks down output tokens.
type OutputDetails struct {
	ReasoningTokens int64 `json:"reasoning_tokens"`
}

// StreamEvent is one event of a streamed response.
type StreamEvent struct {
	Type           string         `json:"type"`
	SequenceNumber int            `json:"sequence_number"`
	Response       *Response      `json:"response,omitzero"`
	OutputIndex    int            `json:"output_index"`
	ContentIndex   int            `json:"content_index"`
	SummaryIndex   int            `json:"summary_index"`
	ItemID         string         `json:"item_id,omitzero"`
	Item           *Item          `json:"item,omitzero"`
	Part           *Part          `json:"part,omitzero"`
	Delta          string         `json:"delta,omitzero"`
	Text           string         `json:"text,omitzero"`
	Arguments      string         `json:"arguments,omitzero"`
	Code           string         `json:"code,omitzero"`
	Message        string         `json:"message,omitzero"`
	Annotation     jsontext.Value `json:"annotation,omitzero"`
}

// ErrorBody describes the error of a failed response.
type ErrorBody struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}
