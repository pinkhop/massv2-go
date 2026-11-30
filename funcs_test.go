package massv2

import (
	"errors"
	"math"
	"slices"
	"testing"
)

const floatToleranceForFuncsTest = 2e-6

func TestFindBestMatch_Inputs_ReturnsBestMatchOrError(t *testing.T) {
	t.Parallel()

	type testCase struct {
		name                        string
		inputTimeSeries             []float64
		inputQuery                  []float64
		expectedIndex               int
		expectedZNormalizedDistance float64
		expectedErr                 error
	}

	testCases := []testCase{
		{
			name:                        "basic exact match",
			inputTimeSeries:             []float64{1.1, 1.9, 4.1, 8.1, 15.8, 15.1, 12.9, 9.25, 1.2, 0.1},
			inputQuery:                  []float64{4.1, 8.1, 15.8},
			expectedIndex:               2,
			expectedZNormalizedDistance: 0.0,
		},
		{
			name:                        "tie between multiple perfect matches returns earliest index",
			inputTimeSeries:             []float64{1, 2, 3, 1, 2, 3},
			inputQuery:                  []float64{1, 2, 3},
			expectedIndex:               0,
			expectedZNormalizedDistance: 0.0,
		},
		{
			name:                        "initial distance is +Inf, later finite best match is chosen",
			inputTimeSeries:             []float64{2, 2, 2, 1, 2, 3}, // the first window [2,2,2] has zero variance -> +Inf distance
			inputQuery:                  []float64{1, 2, 3},
			expectedIndex:               3,
			expectedZNormalizedDistance: 0.0,
		},
		{
			name:            "error when query longer than time-series",
			inputTimeSeries: []float64{1, 2, 3},
			inputQuery:      []float64{1, 2, 3, 4},
			expectedErr:     ErrQueryLongerThanTimeSeries,
		},
		{
			name:            "error when query has zero variance",
			inputTimeSeries: []float64{1, 2, 3, 4, 5},
			inputQuery:      []float64{2, 2, 2},
			expectedErr:     ErrQueryHasZeroVariance,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// WHEN
			actualIndex, actualDistance, actualErr := FindBestMatch(tc.inputTimeSeries, tc.inputQuery)

			// THEN
			if actualErr != nil && tc.expectedErr == nil {
				t.Fatalf("FindBestMatch failed: %v", actualErr)
			}

			if tc.expectedErr != nil {
				if !errors.Is(actualErr, tc.expectedErr) {
					t.Errorf("expected error %v, got %v", tc.expectedErr, actualErr)
				}
				return
			}

			if actualIndex != tc.expectedIndex {
				t.Errorf("expected index %d, got %d", tc.expectedIndex, actualIndex)
			}
			if math.Abs(actualDistance-tc.expectedZNormalizedDistance) > floatToleranceForFuncsTest {
				t.Errorf("expected z-normalized distance %.10e, got %.10e (difference of %.10e)", tc.expectedZNormalizedDistance, actualDistance, math.Abs(actualDistance-tc.expectedZNormalizedDistance))
			}
		})
	}
}

func TestFindTopKMatches_Inputs_ReturnsTopKMatchesOrError(t *testing.T) {
	t.Parallel()

	type testCase struct {
		name                         string
		inputTimeSeries              []float64
		inputQuery                   []float64
		inputK                       int
		expectedIndices              []int
		expectedZNormalizedDistances []float64
		expectedErr                  error
		allowIndicesInAnyOrder       bool // when all the distances are "the same", floating point imprecision can cause "random" ordering
	}

	testCases := []testCase{
		{
			name: "basic exact match when k=1",
			inputTimeSeries: []float64{
				1.1, 1.9,
				4.1, 8.1, 15.8, // starting at index 2, exact match
				15.1, 12.9, 9.25, 31.2,
			},
			inputQuery:                   []float64{4.1, 8.1, 15.8},
			inputK:                       1,
			expectedIndices:              []int{2},
			expectedZNormalizedDistances: []float64{0.0},
		},
		{
			name: "basic exact matches when k>1",
			inputTimeSeries: []float64{
				1.1, 1.9,
				4.1, 8.1, 15.8, // starting at index 2, exact match
				15.1, 12.9, 12.9,
				4.1, 8.1, 15.8, // starting at index 8, exact match
				9.25, 1.2, 0.1,
			},
			inputQuery:                   []float64{4.1, 8.1, 15.8}, // exact matches at 2 and 8
			inputK:                       2,
			expectedIndices:              []int{2, 8},
			expectedZNormalizedDistances: []float64{0.0, 0.0},
			allowIndicesInAnyOrder:       true, // k>1 and all matching distances are the same
		},
		{
			name: "matches different amplitudes (z-normalization)",
			inputTimeSeries: []float64{
				1.1, 1.9,
				8.2, 16.2, 31.6, // starting at index 2, query values * 2
				15.1, 88.8, 77.7, 12.9, -1.2,
				41, 81, 158, // starting at index 10, query values * 10
				9.25, 1.2, 0.1,
			},
			inputQuery:                   []float64{4.1, 8.1, 15.8},
			inputK:                       2,
			expectedIndices:              []int{2, 10},
			expectedZNormalizedDistances: []float64{0.0, 0.0},
			allowIndicesInAnyOrder:       true, // k>1 and all matching distances are the same
		},
		{
			name: "matches different offsets (z-normalization)",
			inputTimeSeries: []float64{
				1.1, 1.9, 0.2,
				10.0, 14.0, 21.7, // starting at index 3, matches query +5.9
				16.3, 12.9,
				-22.1, -18.1, -10.4, // starting at index 8, matches query -26.2
				9.25, 1.2, 0.1,
			},
			inputQuery:                   []float64{4.1, 8.1, 15.8},
			inputK:                       2,
			expectedIndices:              []int{3, 8},
			expectedZNormalizedDistances: []float64{0.0, 0.0},
			allowIndicesInAnyOrder:       true, // k>1 and all matching distances are the same
		},
		{
			name: "matches different amplitudes and offsets (z-normalization)",
			inputTimeSeries: []float64{
				1.1, 1.9, 0.2,
				42, 82, 159, // starting at index 3, query *10 +1
				15.1,
				-6.67, 6.53, 31.94, // starting at index 7, query *3.3 -20.2
				9.25, 1.2, 0.1,
			},
			inputQuery:                   []float64{4.1, 8.1, 15.8},
			inputK:                       2,
			expectedIndices:              []int{3, 7},
			expectedZNormalizedDistances: []float64{0.0, 0.0},
			allowIndicesInAnyOrder:       true, // k>1 and all matching distances are the same
		},
		{
			name:                         "no exact match, k=2 returns smallest distances in index order when tied",
			inputTimeSeries:              []float64{0, 1, 4, 9, 3, 6, 10},
			inputQuery:                   []float64{1, 2, 4},
			inputK:                       2,
			expectedIndices:              []int{1, 0}, // z-norm distances: [0.157, 0.081, 2.834, 2.822, 0.186]
			expectedZNormalizedDistances: []float64{0.08101454540986468, 0.15740530704225447},
		},
		{
			name:                         "k greater than number of windows is capped (all ties by index)",
			inputTimeSeries:              []float64{1, 2, 4, 8, 16, 32},
			inputQuery:                   []float64{1, 2, 4},
			inputK:                       10,
			expectedIndices:              []int{0, 1, 2, 3},
			expectedZNormalizedDistances: []float64{0, 0, 0, 0},
			allowIndicesInAnyOrder:       true,
		},
		{
			name:                         "when k=2 and there is a tie between multiple perfect matches, returns both",
			inputTimeSeries:              []float64{1, 2, 3, 1, 2, 3},
			inputQuery:                   []float64{1, 2, 3},
			inputK:                       2,
			expectedIndices:              []int{0, 3},
			expectedZNormalizedDistances: []float64{0.0, 0.0},
			allowIndicesInAnyOrder:       true, // k>1 and all matching distances are the same
		},
		{
			name:            "error when k=0",
			inputTimeSeries: []float64{1, 2, 3, 4, 5},
			inputQuery:      []float64{2, 3},
			inputK:          0,
			expectedErr:     ErrKMustBePositive,
		},
		{
			name:            "error when k<0",
			inputTimeSeries: []float64{1, 2, 3, 4, 5},
			inputQuery:      []float64{2, 3},
			inputK:          -1,
			expectedErr:     ErrKMustBePositive,
		},
		{
			name:            "error when query longer than time-series",
			inputTimeSeries: []float64{1, 2, 3},
			inputQuery:      []float64{1, 2, 3, 4},
			inputK:          1,
			expectedErr:     ErrQueryLongerThanTimeSeries,
		},
		{
			name:            "error when query has zero variance",
			inputTimeSeries: []float64{1, 2, 3, 4, 5},
			inputQuery:      []float64{2, 2, 2},
			inputK:          1,
			expectedErr:     ErrQueryHasZeroVariance,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// WHEN
			actualIndices, actualDistances, actualErr := FindTopKMatches(tc.inputTimeSeries, tc.inputQuery, tc.inputK)

			// THEN
			if actualErr != nil && tc.expectedErr == nil {
				t.Fatalf("FindTopKMatches failed: %v", actualErr)
			}

			if tc.expectedErr != nil {
				if !errors.Is(actualErr, tc.expectedErr) {
					t.Errorf("expected error %v, got %v", tc.expectedErr, actualErr)
				}
				return
			}

			if len(actualIndices) != len(tc.expectedIndices) {
				t.Fatalf("expected %d indices, got %d", len(tc.expectedIndices), len(actualIndices))
			}
			if len(actualDistances) != len(tc.expectedZNormalizedDistances) {
				t.Fatalf("expected %d z-normalized distances, got %d", len(tc.expectedZNormalizedDistances), len(actualDistances))
			}

			if tc.allowIndicesInAnyOrder {
				for _, expected := range tc.expectedIndices {
					if !slices.Contains(actualIndices, expected) {
						t.Errorf("expected indices to include %d, but it is missing from %v", expected, actualIndices)
					}
				}
			} else {
				for i, expected := range tc.expectedIndices {
					actual := actualIndices[i]
					if actual != expected {
						t.Errorf("expected top k result at index %d to be %d, got %d", i, expected, actual)
					}
				}
			}

			for i, expected := range tc.expectedZNormalizedDistances {
				actual := actualDistances[i]
				if math.Abs(actual-expected) > floatToleranceForFuncsTest {
					t.Errorf("expected top k distance at index %d to be %f, got %f (difference of %.10e; distances=%v)", i, expected, actual, math.Abs(actual-expected), actualDistances)
				}
			}
		})
	}
}
