package jsonx

import (
	"encoding/json/jsontext"
	"strings"
)

// lostPrefix starts the names under which a decoder keeps, among a
// request's extra members, the content it has no neutral form for. It has a
// space, so that no request member has such a name.
const lostPrefix = "unsupported "

// Lost collects the kinds of content that a request decoder drops, so that
// the encoder reports them as losses. A nil *Lost ignores them.
type Lost struct{ kinds []string }

// Add records a kind of content, such as "input_audio".
func (l *Lost) Add(kind string) {
	if l != nil {
		l.kinds = append(l.kinds, kind)
	}
}

// Into adds the recorded kinds to a request's extra members, which may be
// nil.
func (l *Lost) Into(extra map[string]jsontext.Value) map[string]jsontext.Value {
	for _, k := range l.kinds {
		if extra == nil {
			extra = map[string]jsontext.Value{}
		}
		extra[lostPrefix+k] = jsontext.Value("true")
	}
	return extra
}

// IsLost reports a name that Into gave.
func IsLost(name string) bool { return strings.HasPrefix(name, lostPrefix) }

// HasError reports whether the error member of a response body describes an
// error: a string, or an object with a message or a code.
func HasError(v jsontext.Value) bool {
	switch v.Kind() {
	case '"':
		return string(v) != `""`
	case '{':
		for _, name := range []string{"message", "code"} {
			if s, e, ok, err := Member(v, name); err == nil && ok {
				if m := string(v[s:e]); m != "null" && m != `""` && m != "0" {
					return true
				}
			}
		}
	}
	return false
}

// IsEmpty reports a member that is absent, null or an empty array.
func IsEmpty(v jsontext.Value) bool {
	switch v.Kind() {
	case 0, 'n':
		return true
	case '[':
		c := v.Clone()
		return c.Compact() == nil && string(c) == "[]"
	}
	return false
}
