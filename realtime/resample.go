package realtime

import "encoding/binary"

// Resampler converts a stream of 16-bit little-endian mono PCM from one
// sample rate to another by linear interpolation, chunk by chunk: the
// output of the chunks joined is that of the stream joined, whatever the
// chunks' sizes, odd ones included. Linear interpolation is enough for
// speech sent to a model; it is not for music. A Resampler is not safe for
// concurrent use.
type Resampler struct {
	from, to int
	// pos is the position of the next output sample, in units of 1/to of
	// an input sample, from the first sample of the next chunk; -to is
	// the last sample of the previous one, prev.
	pos     int
	prev    int16
	started bool
	odd     []byte // a byte left over from a chunk of odd length
}

// NewResampler returns a resampler from the rate from to the rate to, in
// Hz. Both must be positive.
func NewResampler(from, to int) *Resampler {
	if from <= 0 || to <= 0 {
		panic("realtime: NewResampler needs positive rates")
	}
	return &Resampler{from: from, to: to}
}

// Process returns the output of the next chunk of the stream. It holds back
// what it needs of the input to interpolate the next chunk's first
// samples.
func (r *Resampler) Process(pcm []byte) []byte {
	if len(r.odd) > 0 {
		pcm = append(r.odd, pcm...)
		r.odd = nil
	}
	if len(pcm)%2 == 1 {
		r.odd = []byte{pcm[len(pcm)-1]}
		pcm = pcm[:len(pcm)-1]
	}
	if r.from == r.to {
		return pcm
	}
	n := len(pcm) / 2
	if n == 0 {
		return nil
	}
	sample := func(i int) int {
		if i < 0 {
			return int(r.prev)
		}
		return int(int16(binary.LittleEndian.Uint16(pcm[2*i:])))
	}
	if !r.started {
		r.started = true
		r.pos = 0
	}
	out := make([]byte, 0, (n*r.to/r.from+2)*2)
	for {
		i := floorDiv(r.pos, r.to)
		if i+1 >= n {
			// The last input sample alone is exact; anything past it waits
			// for the next chunk.
			if i == n-1 && r.pos%r.to == 0 {
				out = binary.LittleEndian.AppendUint16(out, uint16(int16(sample(i)))) //nolint:gosec // a sample
				r.pos += r.from
				continue
			}
			break
		}
		frac := r.pos - i*r.to
		left, right := sample(i), sample(i+1)
		v := left + (right-left)*frac/r.to
		out = binary.LittleEndian.AppendUint16(out, uint16(int16(v))) //nolint:gosec // between two samples
		r.pos += r.from
	}
	r.pos -= n * r.to
	r.prev = int16(sample(n - 1)) //nolint:gosec // a sample
	return out
}

// floorDiv divides rounding towards negative infinity.
func floorDiv(a, b int) int {
	q := a / b
	if a%b != 0 && (a < 0) != (b < 0) {
		q--
	}
	return q
}
