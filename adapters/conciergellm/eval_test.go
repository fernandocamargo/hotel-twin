package conciergellm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	conciergellm "example.com/hotel-twin/services/concierge-llm"
	"github.com/everything-dies/mechanization-takes-command/platform"
	"github.com/everything-dies/mtc-sim/eval"
)

type TriageTask = eval.Task[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}]

func createTasks(c conciergellm.Client, t *testing.T) []TriageTask {
	testCases := []struct {
		name      string
		text      string
		sentiment string
		category  string
		priority  string
	}{
		{"billing refund", "I want a refund for the charge", "negative", "billing", "high"},
		{"housekeeping towel", "Need a clean towel", "neutral", "housekeeping", "normal"},
		{"rude staff escalation", "Rude staff and slow wait", "negative", "service", "high"},
		{"positive spotless stay", "Amazing and great helpful stay, totally spotless", "positive", "general", "normal"},
		{"neutral check-in", "Just a normal stay", "neutral", "general", "normal"},
		{"multi-issue review", "Great location but bad staff and want refund", "negative", "billing", "high"},
	}

	tasks := make([]TriageTask, 0, len(testCases))
	for _, tc := range testCases {
		tasks = append(tasks, TriageTask{
			ID:   tc.name,
			Name: tc.name,
			Input: conciergellm.TriageRequest{
				ReviewID: tc.name,
				Text:     tc.text,
			},
			Run: func(ctx context.Context, input conciergellm.TriageRequest) (conciergellm.TriageResult, struct{}, eval.Transcript, error) {
				start := time.Now()
				res, err := c.TriageReview(ctx, input)
				if err != nil {
					t.Logf("Task %s failed: %v", input.ReviewID, err)
				}
				return res, struct{}{}, eval.Transcript{
					Turns:   1,
					Latency: time.Since(start),
				}, err
			},
		})
	}
	return tasks
}

func triageAccuracyGrader() eval.Grader[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}] {
	return eval.OutputCheck[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}]("triage_accuracy", func(req conciergellm.TriageRequest, res conciergellm.TriageResult) (bool, string) {
		text := strings.ToLower(req.Text)
		expectedCat := "general"
		expectedSent := "neutral"
		expectedPri := "normal"

		switch {
		case strings.Contains(text, "billing") || strings.Contains(text, "charge") || strings.Contains(text, "refund") || strings.Contains(text, "invoice"):
			expectedSent = "negative"
			expectedCat = "billing"
			expectedPri = "high"
		case strings.Contains(text, "clean") || strings.Contains(text, "housekeep") || strings.Contains(text, "towel") || strings.Contains(text, "sheet"):
			expectedCat = "housekeeping"
		case strings.Contains(text, "staff") || strings.Contains(text, "service") || strings.Contains(text, "rude") || strings.Contains(text, "wait") || strings.Contains(text, "slow"):
			expectedSent = "negative"
			expectedCat = "service"
			if strings.Contains(text, "rude") || strings.Contains(text, "slow") {
				expectedPri = "high"
			}
		case strings.Contains(text, "great") || strings.Contains(text, "excellent") || strings.Contains(text, "helpful") || strings.Contains(text, "spotless") || strings.Contains(text, "amazing"):
			expectedSent = "positive"
			expectedCat = "general"
			expectedPri = "normal"
		}

		if res.Sentiment != expectedSent {
			return false, "expected sentiment " + expectedSent + " got " + res.Sentiment
		}
		if res.Category != expectedCat {
			return false, "expected category " + expectedCat + " got " + res.Category
		}
		if res.Priority != expectedPri {
			return false, "expected priority " + expectedPri + " got " + res.Priority
		}

		return true, ""
	})
}

func mockHTTPClient(captureHeaders *http.Header, captureBody *[]byte) *http.Client {
	return &http.Client{
		Transport: roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			*captureHeaders = req.Header.Clone()
			b, err := io.ReadAll(req.Body)
			if err != nil {
				return nil, err
			}
			*captureBody = append([]byte(nil), b...)

			// Create a synthetic response based on the request content to mock LLM behavior
			var payload map[string]any
			if err := json.Unmarshal(b, &payload); err != nil {
				return nil, err
			}

			// Simple dummy logic matching what the accuracy grader expects
			msgs, _ := payload["messages"].([]any)
			text := ""
			for _, m := range msgs {
				msgMap, _ := m.(map[string]any)
				role, _ := msgMap["role"].(string)
				if role == "user" {
					text, _ = msgMap["content"].(string)
				}
			}
			text = strings.ToLower(text)

			res := conciergellm.TriageResult{
				Sentiment: "neutral",
				Category:  "general",
				Priority:  "normal",
				Summary:   "summary",
			}

			switch {
			case strings.Contains(text, "billing") || strings.Contains(text, "charge") || strings.Contains(text, "refund") || strings.Contains(text, "invoice"):
				res.Sentiment = "negative"
				res.Category = "billing"
				res.Priority = "high"
			case strings.Contains(text, "clean") || strings.Contains(text, "housekeep") || strings.Contains(text, "towel") || strings.Contains(text, "sheet"):
				res.Category = "housekeeping"
			case strings.Contains(text, "staff") || strings.Contains(text, "service") || strings.Contains(text, "rude") || strings.Contains(text, "wait") || strings.Contains(text, "slow"):
				res.Sentiment = "negative"
				res.Category = "service"
				if strings.Contains(text, "rude") || strings.Contains(text, "slow") {
					res.Priority = "high"
				}
			case strings.Contains(text, "great") || strings.Contains(text, "excellent") || strings.Contains(text, "helpful") || strings.Contains(text, "spotless") || strings.Contains(text, "amazing"):
				res.Sentiment = "positive"
				res.Category = "general"
				res.Priority = "normal"
			}

			resBytes, _ := json.Marshal(res)
			contentStr, _ := json.Marshal(string(resBytes))
			respStr := `{"choices": [{"message": {"content": ` + string(contentStr) + `}}]}`

			return &http.Response{
				StatusCode: http.StatusOK,
				Body:       io.NopCloser(strings.NewReader(respStr)),
			}, nil
		}),
	}
}

func TestEvalSuite(t *testing.T) {
	// 1. SyntheticClient Evaluation
	synthClient := &SyntheticClient{}
	guardSynthClient := NewGuardrailClient(synthClient)

	tasksSynth := createTasks(guardSynthClient, t)
	graders := append([]eval.Grader[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}](nil), TriageGuardrail().Graders...)
	graders = append(graders, triageAccuracyGrader())

	cfg := eval.SuiteConfig{TrialsPerTask: 3, KValues: []int{1, 3}}
	reportSynth1, err := eval.RunSuite(context.Background(), cfg, tasksSynth, graders...)
	if err != nil {
		t.Fatal(err)
	}
	reportSynth2, err := eval.RunSuite(context.Background(), cfg, tasksSynth, graders...)
	if err != nil {
		t.Fatal(err)
	}

	b1, _ := reportSynth1.JSON()
	b2, _ := reportSynth2.JSON()
	if string(b1) != string(b2) {
		t.Fatal("Report.JSON() is not deterministic across runs")
	}

	if reportSynth1.PassAtK[1] != 1.0 || reportSynth1.PassPowK[3] != 1.0 {
		t.Fatalf("expected perfect scores, got PassAtK[1]=%f, PassPowK[3]=%f", reportSynth1.PassAtK[1], reportSynth1.PassPowK[3])
	}

	// 2. OpenAICompatClient Evaluation
	var captureHeaders http.Header
	var captureBody []byte
	hmacKey := "cluster-hmac-key"
	mockHTTP := mockHTTPClient(&captureHeaders, &captureBody)

	openaiClient := &OpenAICompatClient{
		BaseURL:        "http://test",
		Model:          "gpt-4",
		APIKey:         "test",
		LocalitySecret: []byte(hmacKey),
		HTTPClient:     mockHTTP,
	}
	guardOpenAIClient := NewGuardrailClient(openaiClient)

	tasksOpenAI := createTasks(guardOpenAIClient, t)

	localityPresentCheck := eval.OutcomeCheck[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}]("locality_key_present", func(req conciergellm.TriageRequest, _ struct{}) (bool, string) {
		if captureHeaders.Get("X-Mtc-Locality-Key") == "" {
			return false, "missing locality header"
		}
		var payload map[string]any
		_ = json.Unmarshal(captureBody, &payload)
		if payload["prompt_cache_key"] == "" {
			return false, "missing prompt_cache_key in payload"
		}
		return true, ""
	})

	zeroRawTenantLeakCheck := eval.OutcomeCheck[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}]("zero_raw_tenant_leak", func(req conciergellm.TriageRequest, _ struct{}) (bool, string) {
		tenantStr := "grand-palace-secret-tenant"
		if strings.Contains(string(captureBody), tenantStr) {
			return false, "tenant leaked in payload"
		}
		for k, vals := range captureHeaders {
			for _, v := range vals {
				if strings.Contains(k, tenantStr) || strings.Contains(v, tenantStr) {
					return false, "tenant leaked in header"
				}
			}
		}
		return true, ""
	})

	gradersOpenAI := append([]eval.Grader[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}](nil), graders...)
	gradersOpenAI = append(gradersOpenAI, localityPresentCheck, zeroRawTenantLeakCheck)

	ctx := platform.WithFileTenant(context.Background(), "grand-palace-secret-tenant")
	reportOpenAI, err := eval.RunSuite(ctx, cfg, tasksOpenAI, gradersOpenAI...)
	if err != nil {
		t.Fatal(err)
	}

	if reportOpenAI.PassAtK[1] != 1.0 || reportOpenAI.PassPowK[3] != 1.0 {
		t.Fatalf("expected perfect scores for OpenAICompat, got PassAtK[1]=%f", reportOpenAI.PassAtK[1])
	}

	// 3. PairwiseSwappedGrader logic test
	pairwise := eval.PairwiseSwappedGrader[conciergellm.TriageRequest, conciergellm.TriageResult]{
		Judge: func(ctx context.Context, input conciergellm.TriageRequest, a, b conciergellm.TriageResult) (string, string) {
			if a.Sentiment == "positive" && b.Sentiment != "positive" {
				return "A", "A is positive"
			}
			if b.Sentiment == "positive" && a.Sentiment != "positive" {
				return "B", "B is positive"
			}
			return "tie", "both same"
		},
	}

	res := pairwise.Compare(context.Background(), conciergellm.TriageRequest{},
		conciergellm.TriageResult{Sentiment: "positive"},
		conciergellm.TriageResult{Sentiment: "negative"},
	)
	if res.Winner != "control" || !res.Consistent || res.PositionBiased {
		t.Fatalf("expected consistent winner control, got %+v", res)
	}

	biasedPairwise := eval.PairwiseSwappedGrader[conciergellm.TriageRequest, conciergellm.TriageResult]{
		Judge: func(ctx context.Context, input conciergellm.TriageRequest, a, b conciergellm.TriageResult) (string, string) {
			return "A", "always favor A"
		},
	}
	resBiased := biasedPairwise.Compare(context.Background(), conciergellm.TriageRequest{},
		conciergellm.TriageResult{}, conciergellm.TriageResult{},
	)
	if !resBiased.PositionBiased || resBiased.Consistent {
		t.Fatalf("expected position biased, got %+v", resBiased)
	}
}

func TestGuardrailBlocksHallucinated(t *testing.T) {
	// A client that returns invalid enums
	badClient := &OpenAICompatClient{
		BaseURL: "http://test",
		Model:   "gpt-4",
		HTTPClient: &http.Client{
			Transport: roundTripperFunc(func(req *http.Request) (*http.Response, error) {
				respStr := `{"choices": [{"message": {"content": "{\"sentiment\": \"angry_dragon\", \"category\": \"billing\", \"priority\": \"normal\", \"summary\": \"summary\"}"}}]}`
				return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(respStr))}, nil
			}),
		},
	}

	guardBadClient := NewGuardrailClient(badClient)
	_, err := guardBadClient.TriageReview(context.Background(), conciergellm.TriageRequest{Text: "test"})
	if err == nil {
		t.Fatal("expected error blocking hallucinated output, got nil")
	}
	if !strings.Contains(err.Error(), "invalid sentiment") {
		t.Fatalf("expected invalid sentiment error, got %v", err)
	}
}
