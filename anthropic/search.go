package anthropic

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"slices"
	"strconv"
	"strings"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/wire"
)

// The web search server tool.
const (
	searchTool     = "web_search"
	searchToolType = "web_search_20250305"
	searchResult   = "web_search_tool_result"
	searchLocation = "web_search_result_location"
)

// isSearchTool reports a web search server tool, of any version.
func isSearchTool(t Tool) bool { return strings.HasPrefix(t.Type, "web_search_") }

// searchOptions are the members of a web search tool.
type searchOptions struct {
	MaxUses        int           `json:"max_uses,omitzero"`
	AllowedDomains []string      `json:"allowed_domains,omitzero"`
	BlockedDomains []string      `json:"blocked_domains,omitzero"`
	UserLocation   *userLocation `json:"user_location,omitzero"`
}

type userLocation struct {
	Type     string `json:"type"`
	City     string `json:"city,omitzero"`
	Region   string `json:"region,omitzero"`
	Country  string `json:"country,omitzero"`
	Timezone string `json:"timezone,omitzero"`
}

func decodeSearchTool(t Tool) *loom.WebSearch {
	var o searchOptions
	if b, err := wire.Marshal(t.Extra); err == nil {
		_ = json.Unmarshal(b, &o)
	}
	ws := &loom.WebSearch{MaxUses: o.MaxUses, AllowedDomains: o.AllowedDomains, BlockedDomains: o.BlockedDomains}
	if l := o.UserLocation; l != nil {
		ws.Location = &loom.Location{Country: l.Country, Region: l.Region, City: l.City, Timezone: l.Timezone}
	}
	return ws
}

func encodeSearchTool(ws *loom.WebSearch) Tool {
	o := searchOptions{MaxUses: ws.MaxUses, AllowedDomains: ws.AllowedDomains, BlockedDomains: ws.BlockedDomains}
	if l := ws.Location; l != nil {
		o.UserLocation = &userLocation{Type: "approximate", City: l.City, Region: l.Region, Country: l.Country, Timezone: l.Timezone}
	}
	t := Tool{Type: searchToolType, Name: searchTool}
	b, _ := wire.Marshal(o)
	_ = json.Unmarshal(b, &t.Extra)
	if len(t.Extra) == 0 {
		t.Extra = nil
	}
	return t
}

// searchQuery reads the query of a server_tool_use input.
func searchQuery(input jsontext.Value) string {
	var in struct {
		Query string `json:"query"`
	}
	_ = json.Unmarshal(input, &in)
	return in.Query
}

// fillSearch sets the results of a web_search_tool_result on s.
func fillSearch(s *loom.Search, c *Content) {
	if c == nil {
		return
	}
	if c.Object != nil {
		var e SearchError
		_ = json.Unmarshal(c.Object, &e)
		s.Error = e.ErrorCode
		if s.Error == "" {
			s.Error = "unavailable"
		}
		return
	}
	for _, b := range c.Blocks {
		if b.Type == "web_search_result" {
			s.Sources = append(s.Sources, loom.Source{URL: b.URL, Title: b.Title, PageAge: b.PageAge})
		}
	}
}

// decodeCitations reads the web search citations of a text block, which
// cite the whole block.
func decodeCitations(b Block) []loom.Citation {
	var out []loom.Citation
	n := wire.RuneLen(b.Text)
	for _, c := range b.Citations {
		if c.Type == searchLocation {
			out = append(out, loom.Citation{URL: c.URL, Title: c.Title, Snippet: c.CitedText, End: n})
		}
	}
	return out
}

// searchUseID returns the server_tool_use ID of a search.
func searchUseID(s *loom.Search, n int) string {
	if s.ID != "" && strings.HasPrefix(s.ID, "srvtoolu_") {
		return toolID(s.ID)
	}
	id := s.ID
	if id == "" {
		id = s.Query
	}
	return wire.ID("srvtoolu_", id, strconv.Itoa(n))
}

// searchBlocks renders a web search as a server_tool_use block and its
// web_search_tool_result.
func searchBlocks(s *loom.Search, n int) (use, result Block) {
	id := searchUseID(s, n)
	input, _ := wire.Marshal(struct {
		Query string `json:"query"`
	}{s.Query})
	use = Block{Type: "server_tool_use", ID: id, Name: searchTool, Input: input}
	return use, Block{Type: searchResult, ToolUseID: id, Content: searchContent(s)}
}

func searchContent(s *loom.Search) *Content {
	if s.Error != "" {
		b, _ := wire.Marshal(SearchError{Type: "web_search_tool_result_error", ErrorCode: s.Error})
		return &Content{Object: b}
	}
	blocks := make([]Block, 0, len(s.Sources))
	for _, src := range s.Sources {
		empty := ""
		blocks = append(blocks, Block{Type: "web_search_result", URL: src.URL, Title: src.Title, PageAge: src.PageAge, EncryptedContent: &empty})
	}
	return &Content{Blocks: blocks}
}

// encodeCitation renders a citation of the text t.
func encodeCitation(c loom.Citation, t string) Citation {
	cited := c.Snippet
	if cited == "" {
		cited = t
	}
	empty := ""
	return Citation{Type: searchLocation, URL: c.URL, Title: c.Title, CitedText: cited, EncryptedIndex: &empty}
}

// citedBlocks renders a cited text part as text blocks split at the
// boundaries of its citations' spans, each block carrying the citations
// that cover it. Unbound citations go with the first block.
func citedBlocks(p loom.Part) []Block {
	if len(p.Citations) == 0 {
		return []Block{{Type: "text", Text: p.Text}}
	}
	runes := []rune(p.Text)
	n := len(runes)
	cuts := []int{0, n}
	var unbound []loom.Citation
	for _, c := range p.Citations {
		if c.End == 0 {
			unbound = append(unbound, c)
			continue
		}
		cuts = append(cuts, min(max(c.Start, 0), n), min(max(c.End, 0), n))
	}
	slices.Sort(cuts)
	cuts = slices.Compact(cuts)
	var blocks []Block
	for i := 0; i+1 < len(cuts); i++ {
		a, b := cuts[i], cuts[i+1]
		text := string(runes[a:b])
		block := Block{Type: "text", Text: text}
		for _, c := range p.Citations {
			if c.End != 0 && c.Start <= a && c.End >= b {
				block.Citations = append(block.Citations, encodeCitation(c, text))
			}
		}
		blocks = append(blocks, block)
	}
	if len(blocks) == 0 {
		blocks = []Block{{Type: "text", Text: p.Text}}
	}
	for _, c := range unbound {
		blocks[0].Citations = append(blocks[0].Citations, encodeCitation(c, p.Text))
	}
	return blocks
}

// spanText returns the text a citation spans, or all of t when unbound.
func spanText(t string, c loom.Citation) string {
	if c.End == 0 {
		return t
	}
	r := []rune(t)
	a, b := min(max(c.Start, 0), len(r)), min(max(c.End, 0), len(r))
	if a >= b {
		return t
	}
	return string(r[a:b])
}
