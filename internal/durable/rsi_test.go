package durable

import (
	"context"
	"iter"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
	"go.temporal.io/googleadk"
	"go.temporal.io/sdk/testsuite"
	"go.temporal.io/sdk/workflow"
	"google.golang.org/adk/v2/model"

	"github.com/triageagent-dev/alwayson/internal/ego"
)

// rsiEnv runs the self-correction workflows with a scripted spot.
func rsiEnv(t *testing.T, responses ...*model.LLMResponse) *testsuite.TestWorkflowEnvironment {
	e := env(t, responses...)
	e.RegisterWorkflow(RSIWorkflow)
	e.RegisterWorkflow(RuleWorkflow)
	e.RegisterActivity(&RSIActivities{})
	spawns(e)
	return e
}

var ghFails = Failure{Key: "error:spot_rca:get_file_contents:ab", Agent: "spot_rca", Title: "get_file_contents failed 3 times", Evidence: "401 Bad credentials"}

func proposes(rule string) []*model.LLMResponse {
	return []*model.LLMResponse{call("propose_rule", map[string]any{"rule": rule, "reason": "no token"}), text("proposed")}
}

func rules(t *testing.T, e *testsuite.TestWorkflowEnvironment) []Rule {
	v, err := e.QueryWorkflow(QueryRules)
	require.NoError(t, err)
	var out []Rule
	require.NoError(t, v.Get(&out))
	return out
}

func settings(mode string) RSIInput {
	return RSIInput{RSISettings: RSISettings{Every: 15 * time.Minute, Mode: mode, Model: fake}}
}

// stop ends the loop after d.
func stop(e *testsuite.TestWorkflowEnvironment, d time.Duration) {
	e.RegisterDelayedCallback(func() { e.SignalWorkflow(SignalRSI, RSISettings{}) }, d)
}

func TestProposedRuleWaitsForAPerson(t *testing.T) {
	e := rsiEnv(t, proposes("Do not call GitHub tools {no token}.\nSay so instead.")...)
	e.OnActivity(rsiActs.Failures, mock.Anything).Return([]Failure{ghFails}, nil)
	e.OnActivity(rsiActs.Register, mock.Anything, mock.Anything).Return("cor-1", nil)
	var before []Rule
	e.RegisterDelayedCallback(func() {
		before = rules(t, e)
		e.AssertNotCalled(t, "Register", mock.Anything, mock.Anything)
		e.SignalWorkflow(SignalDecide, RuleDecision{ID: "r1", Approve: true})
	}, 20*time.Minute)
	var after []Rule
	e.RegisterDelayedCallback(func() { after = rules(t, e) }, 21*time.Minute)
	stop(e, 22*time.Minute)

	e.ExecuteWorkflow(RSIWorkflow, settings(RSIPropose))

	require.NoError(t, e.GetWorkflowError())
	require.Len(t, before, 1)
	require.Equal(t, RuleProposed, before[0].State)
	require.Equal(t, "Do not call GitHub tools (no token). Say so instead.", before[0].Text)
	require.Equal(t, RuleActive, after[0].State)
	require.Equal(t, "cor-1", after[0].CorrectionID)
}

func TestFailedRuleIsRemovedAndAnotherTried(t *testing.T) {
	e := rsiEnv(t, append(proposes("first rule"), proposes("second rule")...)...)
	e.OnActivity(rsiActs.Failures, mock.Anything).Return([]Failure{ghFails}, nil)
	e.OnActivity(rsiActs.Register, mock.Anything, mock.Anything).Return("cor", nil)
	e.OnActivity(rsiActs.Judge, mock.Anything, mock.Anything).Return([]Verdict{{ID: "r1", State: RuleFailed, Detail: "again"}}, nil).Once()
	e.OnActivity(rsiActs.Judge, mock.Anything, mock.Anything).Return([]Verdict{{ID: "r2", State: RuleVerified}}, nil)
	var got []Rule
	e.RegisterDelayedCallback(func() { got = rules(t, e) }, 50*time.Minute)
	stop(e, 51*time.Minute)

	e.ExecuteWorkflow(RSIWorkflow, settings(RSIApply))

	require.NoError(t, e.GetWorkflowError())
	require.Len(t, got, 2, "two rules and no third")
	require.Equal(t, RuleFailed, got[0].State)
	require.Equal(t, RuleVerified, got[1].State)
	require.Equal(t, []string{"second rule"}, standing(got, "spot_rca"))
}

func TestNothingNewStartsNoSpot(t *testing.T) {
	e := rsiEnv(t)
	e.OnActivity(rsiActs.Failures, mock.Anything).Return([]Failure{}, nil)
	stop(e, time.Hour)

	e.ExecuteWorkflow(RSIWorkflow, settings(RSIApply))

	require.NoError(t, e.GetWorkflowError())
	e.AssertNotCalled(t, "Spawn", mock.Anything, mock.Anything)
}

func TestNextTakesOneChangePerAgent(t *testing.T) {
	other := Failure{Key: "k2", Agent: "spot_watch"}
	in := RSIInput{Rules: []Rule{{Agent: "spot_rca", State: RuleActive, Source: "x"}}}
	f, _, ok := next(in, []Failure{ghFails, other})
	require.True(t, ok)
	require.Equal(t, "k2", f.Key)
	in.Handled = []string{"k2"}
	_, _, ok = next(in, []Failure{ghFails, other})
	require.False(t, ok)
}

func TestErrorKeyIgnoresNumbers(t *testing.T) {
	a := ego.ErrorGroup{Agent: "spot_rca", Tool: "get", Message: "port 80 refused"}
	b := a
	b.Message = "port 8080 refused"
	require.Equal(t, errorKey(a), errorKey(b))
	require.True(t, ours("spot_rca") && ours("leader_chat"))
	require.False(t, ours("spot_rsi") || ours("leader_decision") || ours("claude-code"))
}

type seeing struct{ system *string }

func (s seeing) Name() string { return fake }
func (s seeing) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	for _, p := range req.Config.SystemInstruction.Parts {
		*s.system += p.Text
	}
	return func(yield func(*model.LLMResponse, error) bool) { yield(googleadk.TextResponse("ok"), nil) }
}

func TestSpotWorksUnderItsRules(t *testing.T) {
	var system string
	var suite testsuite.WorkflowTestSuite
	e := suite.NewTestWorkflowEnvironment()
	acts, err := googleadk.NewActivities(googleadk.Config{Models: map[string]googleadk.ModelFactory{
		fake: func(context.Context, string) (model.LLM, error) { return seeing{&system}, nil },
	}})
	require.NoError(t, err)
	acts.Register(e)
	e.RegisterActivity(&LeaderActivities{})
	e.RegisterWorkflowWithOptions((&spotHost{}).Run, workflow.RegisterOptions{Name: SpotWorkflowName})
	e.RegisterWorkflow(RCAWorkflow)
	spawns(e)
	remembers(e)
	e.OnActivity(leaderActs.AgentRules, mock.Anything, "spot_rca").Return(rulesText([]string{"say when you cannot read a repository"}), nil)

	e.ExecuteWorkflow(RCAWorkflow, RCARequest{Subject: "x", Model: fake})

	require.NoError(t, e.GetWorkflowError())
	require.True(t, strings.Contains(system, "say when you cannot read a repository"), system)
}

func TestPassOnRequest(t *testing.T) {
	e := rsiEnv(t)
	e.OnActivity(rsiActs.Failures, mock.Anything).Return([]Failure{}, nil)
	// What "make rsi" and the chat tool send: a signal with no input.
	e.RegisterDelayedCallback(func() { e.SignalWorkflow(SignalRSINow, nil) }, time.Minute)
	stop(e, 2*time.Minute)

	e.ExecuteWorkflow(RSIWorkflow, settings(RSIApply))

	require.NoError(t, e.GetWorkflowError())
	e.AssertNumberOfCalls(t, "Failures", 1)
}

func TestNoRulesWhenOff(t *testing.T) {
	got, err := (&LeaderActivities{o: Options{RSIMode: RSIOff}}).AgentRules(context.Background(), "spot_rca")
	require.NoError(t, err)
	require.Empty(t, got)
}

// A spot's traces and its rules must go by one name, whatever its kind.
func TestSpotNameIsTheSameInTracesAndRules(t *testing.T) {
	for _, kind := range []string{KindRCA, KindWatch, KindReflection, KindReasoning, KindRSI} {
		task := agentName(kind, "0190-aaaa-bbbb-cccc-dddddddddddd")
		require.Equal(t, agentOf(kind), agentOf(roleOf(task)), kind)
	}
}
