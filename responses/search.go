package responses

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"strings"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/wire"
)

// sourcesInclude asks for the sources of web_search_call items.
const sourcesInclude = "web_search_call.action.sources"

// isSearchTool reports a web search tool type, dated variants included.
func isSearchTool(t string) bool {
	return t == "web_search" || t == "web_search_preview" ||
		strings.HasPrefix(t, "web_search_2") || strings.HasPrefix(t, "web_search_preview_2")
}

// decodeSearchTool reads a web search tool's members.
func decodeSearchTool(t Tool) *loom.WebSearch {
	ws := &loom.WebSearch{}
	var st SearchTool
	if b, err := wire.Marshal(t.Extra); err == nil {
		_ = json.Unmarshal(b, &st)
	}
	if f := st.Filters; f != nil {
		ws.AllowedDomains, ws.BlockedDomains = f.AllowedDomains, f.BlockedDomains
	}
	if l := st.UserLocation; l != nil {
		ws.Location = &loom.Location{Country: l.Country, Region: l.Region, City: l.City, Timezone: l.Timezone}
	}
	ws.ContextSize = st.SearchContextSize
	return ws
}

// encodeSearchTool renders a web search tool.
func encodeSearchTool(ws *loom.WebSearch) Tool {
	st := SearchTool{SearchContextSize: ws.ContextSize}
	if len(ws.AllowedDomains)+len(ws.BlockedDomains) > 0 {
		st.Filters = &SearchFilters{AllowedDomains: ws.AllowedDomains, BlockedDomains: ws.BlockedDomains}
	}
	if l := ws.Location; l != nil {
		st.UserLocation = &UserLocation{Type: "approximate", Country: l.Country, Region: l.Region, City: l.City, Timezone: l.Timezone}
	}
	t := Tool{Type: "web_search"}
	b, _ := wire.Marshal(st)
	_ = json.Unmarshal(b, &t.Extra)
	if len(t.Extra) == 0 {
		t.Extra = nil
	}
	return t
}

// searchChoice reports a tool_choice that names the web search tool.
func searchChoice(v jsontext.Value) bool {
	if v.Kind() != '{' {
		return false
	}
	var o struct {
		Type string `json:"type"`
	}
	return json.Unmarshal(v, &o) == nil && isSearchTool(o.Type)
}

// decodeSearch reads a web_search_call item.
func decodeSearch(it Item) *loom.Search {
	s := &loom.Search{ID: it.ID}
	if a := it.Action; a != nil {
		s.Query = a.Query
		if s.Query == "" && len(a.Queries) > 0 {
			s.Query = a.Queries[0]
		}
		for _, src := range a.Sources {
			if src.URL != "" {
				s.Sources = append(s.Sources, loom.Source{URL: src.URL, Title: src.Title})
			}
		}
	}
	if it.Status == "failed" {
		s.Error = "failed"
	}
	return s
}

// searchItem renders a web search as a web_search_call item.
func searchItem(id, status string, s *loom.Search) Item {
	if s != nil && s.ID != "" {
		id = s.ID
	}
	it := Item{Type: "web_search_call", ID: id, Status: status}
	if status != "completed" || s == nil {
		return it
	}
	if s.Error != "" {
		it.Status = "failed"
	}
	a := &Action{Type: "search", Query: s.Query}
	for _, src := range s.Sources {
		a.Sources = append(a.Sources, ActionSource{Type: "url", URL: src.URL, Title: src.Title})
	}
	it.Action = a
	return it
}

// decodeCitations reads the url_citation annotations of output text.
func decodeCitations(annotations []jsontext.Value) []loom.Citation {
	var out []loom.Citation
	for _, v := range annotations {
		var a Annotation
		if json.Unmarshal(v, &a) != nil || a.Type != "url_citation" {
			continue
		}
		out = append(out, decodeCitation(a))
	}
	return out
}

func decodeCitation(a Annotation) loom.Citation {
	return loom.Citation{URL: a.URL, Title: a.Title, Start: a.StartIndex, End: a.EndIndex}
}

// encodeCitation renders a citation as a url_citation annotation.
func encodeCitation(c loom.Citation) jsontext.Value {
	b, _ := wire.Marshal(Annotation{Type: "url_citation", StartIndex: c.Start, EndIndex: c.End, URL: c.URL, Title: c.Title})
	return b
}

func encodeCitations(cs []loom.Citation) []jsontext.Value {
	out := make([]jsontext.Value, 0, len(cs))
	for _, c := range cs {
		out = append(out, encodeCitation(c))
	}
	return out
}

// countCall counts an output item that providers bill per call. The items
// of functions, custom tools, remote MCP servers and tools that the client
// runs cost no more than their tokens.
func countCall(u *loom.Usage, item string) {
	switch item {
	case "web_search_call":
		u.WebSearches++
	case "image_generation_call", "code_interpreter_call", "file_search_call", "x_search_call", "collections_search_call":
		u.OtherCalls++
	}
}
