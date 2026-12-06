package models

var primaryLabels = map[string]struct{}{
	"accepted":              {},
	"compile_error":         {},
	"memory_limit_exceeded": {},
	"output_limit_exceeded": {},
	"presentation_error":    {},
	"runtime_error":         {},
	"time_limit_exceeded":   {},
	"wrong_answer":          {},
}

func IsPrimaryLabel(label string) bool {
	_, ok := primaryLabels[label]
	return ok
}
