module github.com/luminyra/loom

go 1.27

require github.com/luminyra/trans/sse v0.3.0

// Until trans/sse v0.3.0, with Reader, is released.
replace github.com/luminyra/trans/sse => ../trans/sse
