package realtime_test

import (
	"fmt"

	"github.com/luminyra/loom/realtime"
)

// A session with Qwen: dial the endpoint, send the setup, stream audio up
// and turn what comes down into events.
func Example() {
	d, _ := realtime.Lookup("qwen")
	url, _, _ := d.Endpoint(realtime.Endpoint{Model: "qwen3.8-omni-flash-realtime", APIKey: "sk-..."})
	fmt.Println(url)

	codec, _ := d.NewCodec(realtime.Config{Model: "qwen3.8-omni-flash-realtime", Voice: "Tina", Instructions: "Be brief."})
	setup, _ := codec.Setup()
	fmt.Println(len(setup), "setup message")

	evs, _ := codec.Decode([]byte(`{"type":"session.updated"}`))
	fmt.Println(evs[0].Kind)
	evs, _ = codec.Decode([]byte(`{"type":"response.audio_transcript.done","transcript":"你好"}`))
	fmt.Println(evs[0].Kind, evs[0].Final, evs[0].Text)
	// Output:
	// wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime?model=qwen3.8-omni-flash-realtime
	// 1 setup message
	// ready
	// output_transcript true 你好
}
