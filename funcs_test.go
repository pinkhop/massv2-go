package massv2

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"
)

const floatToleranceForFuncsTest = 2e-6

////////////////////////////////////////////////////////////////////////////////
// BENCHMARKS

func BenchmarkFindTopKMatches(b *testing.B) {
	const (
		seriesLength = 200_000
		queryLength  = 200
	)
	timeSeries := generateSyntheticData(seriesLength, 42)
	query := generateSyntheticData(queryLength, 84)

	for _, k := range []int{5, 50} {
		b.Run(fmt.Sprintf("n=%d_m=%d_k=%d", seriesLength, queryLength, k), func(b *testing.B) {
			for b.Loop() {
				_, _, err := FindTopKMatches(timeSeries, query, k)
				if err != nil {
					b.Fatalf("FindTopKMatches failed: %v", err)
				}
			}
		})
	}
}

func BenchmarkFindTopKMatchesWithExclusionZone(b *testing.B) {
	const (
		seriesLength  = 200_000
		queryLength   = 200
		exclusionZone = queryLength / 2
	)
	timeSeries := generateSyntheticData(seriesLength, 42)
	query := generateSyntheticData(queryLength, 84)

	for _, k := range []int{5, 50} {
		b.Run(fmt.Sprintf("n=%d_m=%d_k=%d_ez=%d", seriesLength, queryLength, k, exclusionZone), func(b *testing.B) {
			for b.Loop() {
				_, _, err := FindTopKMatchesWithExclusionZone(timeSeries, query, k, exclusionZone)
				if err != nil {
					b.Fatalf("FindTopKMatchesWithExclusionZone failed: %v", err)
				}
			}
		})
	}
}

////////////////////////////////////////////////////////////////////////////////
// UNIT TESTS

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
			name:                        "single window when query length equals time series length",
			inputTimeSeries:             []float64{1, 2, 4},
			inputQuery:                  []float64{-1, -2, -4},
			expectedIndex:               0,
			expectedZNormalizedDistance: 2.0 * math.Sqrt(3),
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
			name:            "error when all subsequences have zero variance (all constant)",
			inputTimeSeries: []float64{5, 5, 5, 5, 5, 5},
			inputQuery:      []float64{1, 2, 3},
			expectedErr:     ErrNoFiniteMatch,
		},
		{
			name:            "error when all subsequences have zero variance (non-binary constant)",
			inputTimeSeries: []float64{1.3, 1.3, 1.3, 1.3, 1.3},
			inputQuery:      []float64{1, 2, 3},
			expectedErr:     ErrNoFiniteMatch,
		},
		{
			name:            "error when query is empty",
			inputTimeSeries: []float64{1, 2, 3},
			inputQuery:      nil,
			expectedErr:     ErrEmptyQuery,
		},
		{
			name:            "error when time-series is empty",
			inputTimeSeries: nil,
			inputQuery:      []float64{1, 2, 3},
			expectedErr:     ErrEmptyTimeSeries,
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
		{
			name:            "error when query contains NaN",
			inputTimeSeries: []float64{1, 2, 3, 4, 5},
			inputQuery:      []float64{1, math.NaN(), 3},
			expectedErr:     ErrNonFiniteQuery,
		},
		{
			name:            "error when query contains +Inf",
			inputTimeSeries: []float64{1, 2, 3, 4, 5},
			inputQuery:      []float64{1, math.Inf(1), 3},
			expectedErr:     ErrNonFiniteQuery,
		},
		{
			name:            "error when query contains -Inf",
			inputTimeSeries: []float64{1, 2, 3, 4, 5},
			inputQuery:      []float64{1, math.Inf(-1), 3},
			expectedErr:     ErrNonFiniteQuery,
		},
		{
			name:            "error when time-series contains NaN",
			inputTimeSeries: []float64{1, math.NaN(), 3, 4, 5},
			inputQuery:      []float64{1, 2, 3},
			expectedErr:     ErrNonFiniteTimeSeries,
		},
		{
			name:            "error when time-series contains +Inf",
			inputTimeSeries: []float64{1, math.Inf(1), 3, 4, 5},
			inputQuery:      []float64{1, 2, 3},
			expectedErr:     ErrNonFiniteTimeSeries,
		},
		{
			name:            "error when time-series contains -Inf",
			inputTimeSeries: []float64{1, math.Inf(-1), 3, 4, 5},
			inputQuery:      []float64{1, 2, 3},
			expectedErr:     ErrNonFiniteTimeSeries,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// WHEN
			actualIndex, actualDistance, actualErr := FindBestMatch(tc.inputTimeSeries, tc.inputQuery)

			// THEN
			if tc.expectedErr != nil {
				if !errors.Is(actualErr, tc.expectedErr) {
					t.Errorf("expected error %v, got %v", tc.expectedErr, actualErr)
				}
				if actualIndex != 0 {
					t.Errorf("expected zero index on error, got %d", actualIndex)
				}
				if actualDistance != 0 {
					t.Errorf("expected zero distance on error, got %v", actualDistance)
				}
				return
			}

			if actualErr != nil {
				t.Fatalf("FindBestMatch failed: %v", actualErr)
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
			name:                         "mixed constant and non-constant series omits +Inf windows",
			inputTimeSeries:              []float64{5, 5, 1, 5, 5}, // windows: [5,5](+Inf), [5,1](2*sqrt(2)), [1,5](0), [5,5](+Inf)
			inputQuery:                   []float64{1, 5},
			inputK:                       5,
			expectedIndices:              []int{2, 1},
			expectedZNormalizedDistances: []float64{0.0, 2.0 * math.Sqrt(2)},
		},
		{
			name:                         "all-constant series returns empty slices and nil error",
			inputTimeSeries:              []float64{5, 5, 5, 5, 5, 5},
			inputQuery:                   []float64{1, 2, 3},
			inputK:                       3,
			expectedIndices:              []int{},
			expectedZNormalizedDistances: []float64{},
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
		{
			name:            "error when query contains NaN",
			inputTimeSeries: []float64{1, 2, 3, 4, 5},
			inputQuery:      []float64{1, math.NaN(), 3},
			inputK:          2,
			expectedErr:     ErrNonFiniteQuery,
		},
		{
			name:            "error when query contains +Inf",
			inputTimeSeries: []float64{1, 2, 3, 4, 5},
			inputQuery:      []float64{1, math.Inf(1), 3},
			inputK:          2,
			expectedErr:     ErrNonFiniteQuery,
		},
		{
			name:            "error when time-series contains NaN",
			inputTimeSeries: []float64{1, 2, math.NaN(), 4, 5},
			inputQuery:      []float64{1, 2, 3},
			inputK:          2,
			expectedErr:     ErrNonFiniteTimeSeries,
		},
		{
			name:            "error when time-series contains -Inf",
			inputTimeSeries: []float64{1, 2, math.Inf(-1), 4, 5},
			inputQuery:      []float64{1, 2, 3},
			inputK:          2,
			expectedErr:     ErrNonFiniteTimeSeries,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// WHEN
			actualIndices, actualDistances, actualErr := FindTopKMatches(tc.inputTimeSeries, tc.inputQuery, tc.inputK)

			// THEN
			if tc.expectedErr != nil {
				if !errors.Is(actualErr, tc.expectedErr) {
					t.Errorf("expected error %v, got %v", tc.expectedErr, actualErr)
				}
				if actualIndices != nil || actualDistances != nil {
					t.Errorf("expected nil slices on error, got indices=%v distances=%v", actualIndices, actualDistances)
				}
				return
			}

			if actualErr != nil {
				t.Fatalf("FindTopKMatches failed: %v", actualErr)
			}
			if actualIndices == nil || actualDistances == nil {
				t.Fatalf("expected non-nil slices, got indices=%v distances=%v", actualIndices, actualDistances)
			}
			if len(actualIndices) != len(tc.expectedIndices) {
				t.Fatalf("expected %d indices, got %d (indices=%v)", len(tc.expectedIndices), len(actualIndices), actualIndices)
			}
			if len(actualDistances) != len(tc.expectedZNormalizedDistances) {
				t.Fatalf("expected %d z-normalized distances, got %d (distances=%v)", len(tc.expectedZNormalizedDistances), len(actualDistances), actualDistances)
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

func TestFindTopKMatches_MatchesNaiveReference_AcrossSmallAndLargeK(t *testing.T) {
	t.Parallel()

	// GIVEN
	const (
		seriesLength = 250
		queryLength  = 15
	)
	timeSeries := generateSyntheticData(seriesLength, 101, 202)
	query := generateSyntheticData(queryLength, 303, 404)

	allDistances, err := MASSV2(timeSeries, query)
	if err != nil {
		t.Fatalf("precondition MASSV2 failed: %v", err)
	}

	for _, k := range []int{1, 3, 5, 32, 33, 50, 200, 500} {
		t.Run(fmt.Sprintf("k=%d", k), func(t *testing.T) {
			t.Parallel()

			// GIVEN
			expectedIndices, expectedDistances := naiveTopKWithExclusionZone(allDistances, k, 0)

			// WHEN
			actualIndices, actualDistances, actualErr := FindTopKMatches(timeSeries, query, k)

			// THEN
			if actualErr != nil {
				t.Fatalf("FindTopKMatches failed: %v", actualErr)
			}
			if !slices.Equal(actualIndices, expectedIndices) {
				t.Errorf("indices mismatch:\nexpected: %v\nactual:   %v", expectedIndices, actualIndices)
			}
			if !slices.Equal(actualDistances, expectedDistances) {
				t.Errorf("distances mismatch:\nexpected: %v\nactual:   %v", expectedDistances, actualDistances)
			}
		})
	}
}

func TestFindTopKMatchesWithExclusionZone_PeriodicSineWave_FindsDistinctOccurrences(t *testing.T) {
	t.Parallel()

	// GIVEN
	const (
		seriesLength  = 1000
		queryLength   = 50
		k             = 3
		exclusionZone = queryLength / 2
	)
	// Three full cycles over 1000 samples gives periods ~333.33 samples apart.
	timeSeries := generateSineWave(seriesLength, 3.0, 1.0, 0.0)
	query := slices.Clone(timeSeries[100 : 100+queryLength])

	// WHEN
	indices, distances, err := FindTopKMatchesWithExclusionZone(timeSeries, query, k, exclusionZone)
	// THEN
	if err != nil {
		t.Fatalf("FindTopKMatchesWithExclusionZone failed: %v", err)
	}
	if len(indices) != k || len(distances) != k {
		t.Fatalf("expected %d matches, got len(indices)=%d len(distances)=%d", k, len(indices), len(distances))
	}

	// Verify pairwise exclusion zone separation.
	for i := range indices {
		for j := i + 1; j < len(indices); j++ {
			diff := indices[i] - indices[j]
			if diff < 0 {
				diff = -diff
			}
			if diff <= exclusionZone {
				t.Errorf("indices[%d]=%d and indices[%d]=%d violate exclusionZone=%d (diff=%d)",
					i, indices[i], j, indices[j], exclusionZone, diff)
			}
		}
	}

	// Verify the three periodic occurrences near 100, 433, and 766 are found.
	sortedIndices := slices.Clone(indices)
	slices.Sort(sortedIndices)
	expectedCenters := []int{100, 433, 766}
	for i, center := range expectedCenters {
		if absDiff := sortedIndices[i] - center; absDiff < -2 || absDiff > 2 {
			t.Errorf("expected occurrence %d near %d, got %d (all sorted indices: %v)",
				i, center, sortedIndices[i], sortedIndices)
		}
	}
	for i, dist := range distances {
		if dist > 0.1 {
			t.Errorf("expected small distance for periodic occurrence %d, got %.6f", i, dist)
		}
	}
}

func TestFindTopKMatchesWithExclusionZone_ZeroExclusionZone_MatchesFindTopKMatches(t *testing.T) {
	t.Parallel()

	// GIVEN
	timeSeries := generateSyntheticData(300, 77, 88)
	query := generateSyntheticData(20, 99, 111)
	const k = 10

	expectedIndices, expectedDistances, err := FindTopKMatches(timeSeries, query, k)
	if err != nil {
		t.Fatalf("precondition FindTopKMatches failed: %v", err)
	}

	// WHEN
	actualIndices, actualDistances, actualErr := FindTopKMatchesWithExclusionZone(timeSeries, query, k, 0)

	// THEN
	if actualErr != nil {
		t.Fatalf("FindTopKMatchesWithExclusionZone failed: %v", actualErr)
	}
	if !slices.Equal(actualIndices, expectedIndices) {
		t.Errorf("indices mismatch:\nexpected: %v\nactual:   %v", expectedIndices, actualIndices)
	}
	if !slices.Equal(actualDistances, expectedDistances) {
		t.Errorf("distances mismatch:\nexpected: %v\nactual:   %v", expectedDistances, actualDistances)
	}
}

func TestFindTopKMatchesWithExclusionZone_InvalidInputs_ReturnsError(t *testing.T) {
	t.Parallel()

	type testCase struct {
		name          string
		timeSeries    []float64
		query         []float64
		k             int
		exclusionZone int
		expectedErr   error
	}

	testCases := []testCase{
		{
			name:          "negative exclusion zone -1",
			timeSeries:    []float64{1, 2, 3, 4, 5},
			query:         []float64{1, 2},
			k:             2,
			exclusionZone: -1,
			expectedErr:   ErrNegativeExclusionZone,
		},
		{
			name:          "negative exclusion zone -100",
			timeSeries:    []float64{1, 2, 3, 4, 5},
			query:         []float64{1, 2},
			k:             2,
			exclusionZone: -100,
			expectedErr:   ErrNegativeExclusionZone,
		},
		{
			name:          "non-positive k=0",
			timeSeries:    []float64{1, 2, 3, 4, 5},
			query:         []float64{1, 2},
			k:             0,
			exclusionZone: 1,
			expectedErr:   ErrKMustBePositive,
		},
		{
			name:          "non-positive k=-3 takes precedence over negative exclusion zone",
			timeSeries:    []float64{1, 2, 3, 4, 5},
			query:         []float64{1, 2},
			k:             -3,
			exclusionZone: -1,
			expectedErr:   ErrKMustBePositive,
		},
		{
			name:          "NaN in query",
			timeSeries:    []float64{1, 2, 3, 4, 5},
			query:         []float64{1, math.NaN()},
			k:             2,
			exclusionZone: 1,
			expectedErr:   ErrNonFiniteQuery,
		},
		{
			name:          "+Inf in time-series",
			timeSeries:    []float64{1, 2, math.Inf(1), 4, 5},
			query:         []float64{1, 2},
			k:             2,
			exclusionZone: 1,
			expectedErr:   ErrNonFiniteTimeSeries,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// WHEN
			indices, distances, err := FindTopKMatchesWithExclusionZone(tc.timeSeries, tc.query, tc.k, tc.exclusionZone)

			// THEN
			if !errors.Is(err, tc.expectedErr) {
				t.Errorf("expected error %v, got %v", tc.expectedErr, err)
			}
			if indices != nil || distances != nil {
				t.Errorf("expected nil slices on error, got indices=%v distances=%v", indices, distances)
			}
		})
	}
}

func TestFindTopKMatchesWithExclusionZone_LargeExclusionZone_ReturnsSingleMatch(t *testing.T) {
	t.Parallel()

	// GIVEN
	timeSeries := generateSyntheticData(60, 11, 22)
	query := generateSyntheticData(8, 33, 44)
	numWindows := len(timeSeries) - len(query) + 1

	bestIndex, bestDistance, err := FindBestMatch(timeSeries, query)
	if err != nil {
		t.Fatalf("precondition FindBestMatch failed: %v", err)
	}

	testCases := []struct {
		name          string
		k             int
		exclusionZone int
	}{
		{name: "small k with exclusionZone == numWindows", k: 5, exclusionZone: numWindows},
		{name: "large k with exclusionZone == numWindows", k: 40, exclusionZone: numWindows},
		{name: "small k with exclusionZone == MaxInt", k: 5, exclusionZone: math.MaxInt},
		{name: "large k with exclusionZone == MaxInt", k: 40, exclusionZone: math.MaxInt},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// WHEN
			indices, distances, actualErr := FindTopKMatchesWithExclusionZone(timeSeries, query, tc.k, tc.exclusionZone)

			// THEN
			if actualErr != nil {
				t.Fatalf("FindTopKMatchesWithExclusionZone failed: %v", actualErr)
			}
			if len(indices) != 1 || len(distances) != 1 {
				t.Fatalf("expected exactly 1 match, got indices=%v distances=%v", indices, distances)
			}
			if indices[0] != bestIndex {
				t.Errorf("expected index %d, got %d", bestIndex, indices[0])
			}
			if distances[0] != bestDistance {
				t.Errorf("expected distance %.12e, got %.12e", bestDistance, distances[0])
			}
		})
	}
}

func TestFindTopKMatchesWithExclusionZone_SingleWindow_ReturnsSingleMatchAcrossPaths(t *testing.T) {
	t.Parallel()

	// GIVEN
	timeSeries := []float64{2, 4, 8}
	query := []float64{2, 4, 8}

	for _, tc := range []struct {
		name          string
		k             int
		exclusionZone int
	}{
		{name: "heap path ez=0", k: 5, exclusionZone: 0},
		{name: "small-k exclusion path", k: 5, exclusionZone: 2},
		{name: "large-k exclusion path", k: 40, exclusionZone: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// WHEN
			indices, distances, err := FindTopKMatchesWithExclusionZone(timeSeries, query, tc.k, tc.exclusionZone)
			// THEN
			if err != nil {
				t.Fatalf("FindTopKMatchesWithExclusionZone failed: %v", err)
			}
			if !slices.Equal(indices, []int{0}) {
				t.Errorf("expected indices [0], got %v", indices)
			}
			if len(distances) != 1 || math.Abs(distances[0]) > floatToleranceForFuncsTest {
				t.Errorf("expected single ~0 distance, got %v", distances)
			}
		})
	}
}

func TestFindTopKMatchesWithExclusionZone_FewerNonOverlappingMatchesThanK_ReturnsAvailableMatches(t *testing.T) {
	t.Parallel()

	// GIVEN
	// 10 windows total; with exclusionZone=4, at most 2 or 3 non-overlapping
	// indices can fit in [0, 9], strictly fewer than k=10.
	timeSeries := []float64{1, 3, 2, 5, 4, 8, 6, 9, 7, 10, 12, 11}
	query := []float64{1, 3, 2}
	const (
		k             = 10
		exclusionZone = 4
	)

	allDistances, err := MASSV2(timeSeries, query)
	if err != nil {
		t.Fatalf("precondition MASSV2 failed: %v", err)
	}
	expectedIndices, expectedDistances := naiveTopKWithExclusionZone(allDistances, k, exclusionZone)
	if len(expectedIndices) >= k {
		t.Fatalf("precondition failed: expected fewer than %d matches, got %d", k, len(expectedIndices))
	}

	// WHEN
	actualIndices, actualDistances, actualErr := FindTopKMatchesWithExclusionZone(timeSeries, query, k, exclusionZone)

	// THEN
	if actualErr != nil {
		t.Fatalf("FindTopKMatchesWithExclusionZone failed: %v", actualErr)
	}
	if !slices.Equal(actualIndices, expectedIndices) {
		t.Errorf("indices mismatch: expected %v, got %v", expectedIndices, actualIndices)
	}
	if !slices.Equal(actualDistances, expectedDistances) {
		t.Errorf("distances mismatch: expected %v, got %v", expectedDistances, actualDistances)
	}
}

func TestFindTopKMatchesWithExclusionZone_ConstantSeries_OmitsInfDistances(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name          string
		timeSeries    []float64
		query         []float64
		k             int
		exclusionZone int
	}{
		{
			name:          "all-constant series returns empty slices (small k)",
			timeSeries:    []float64{5, 5, 5, 5, 5, 5, 5, 5},
			query:         []float64{1, 2, 3},
			k:             3,
			exclusionZone: 2,
		},
		{
			name:          "all-constant series returns empty slices (large k)",
			timeSeries:    []float64{5, 5, 5, 5, 5, 5, 5, 5},
			query:         []float64{1, 2, 3},
			k:             40,
			exclusionZone: 2,
		},
		{
			name:          "mixed constant and non-constant series omits +Inf while applying exclusion zone",
			timeSeries:    []float64{5, 5, 5, 1, 2, 4, 5, 5, 5, 1, 2, 4, 5, 5, 5},
			query:         []float64{1, 2, 4},
			k:             10,
			exclusionZone: 2,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// GIVEN
			allDistances, err := MASSV2(tc.timeSeries, tc.query)
			if err != nil {
				t.Fatalf("precondition MASSV2 failed: %v", err)
			}
			expectedIndices, expectedDistances := naiveTopKWithExclusionZone(allDistances, tc.k, tc.exclusionZone)

			// WHEN
			actualIndices, actualDistances, actualErr := FindTopKMatchesWithExclusionZone(tc.timeSeries, tc.query, tc.k, tc.exclusionZone)

			// THEN
			if actualErr != nil {
				t.Fatalf("FindTopKMatchesWithExclusionZone failed: %v", actualErr)
			}
			if actualIndices == nil || actualDistances == nil {
				t.Fatalf("expected non-nil slices, got indices=%v distances=%v", actualIndices, actualDistances)
			}
			if !slices.Equal(actualIndices, expectedIndices) {
				t.Errorf("indices mismatch: expected %v, got %v", expectedIndices, actualIndices)
			}
			if !slices.Equal(actualDistances, expectedDistances) {
				t.Errorf("distances mismatch: expected %v, got %v", expectedDistances, actualDistances)
			}
			for i, dist := range actualDistances {
				if math.IsInf(dist, 0) || math.IsNaN(dist) {
					t.Errorf("distances[%d] should be finite, got %v", i, dist)
				}
			}
		})
	}
}

func TestFindTopKMatchesWithExclusionZone_SmallAndLargeKPaths_MatchNaiveGreedyReference(t *testing.T) {
	t.Parallel()

	// GIVEN
	const (
		seriesLength = 400
		queryLength  = 12
	)
	timeSeries := generateSyntheticData(seriesLength, 555, 666)
	query := generateSyntheticData(queryLength, 777, 888)

	allDistances, err := MASSV2(timeSeries, query)
	if err != nil {
		t.Fatalf("precondition MASSV2 failed: %v", err)
	}

	testCases := []struct {
		k             int
		exclusionZone int
	}{
		{k: 1, exclusionZone: 3},
		{k: 5, exclusionZone: 6},
		{k: 32, exclusionZone: 3},
		{k: 33, exclusionZone: 3},
		{k: 40, exclusionZone: 4},
		{k: 60, exclusionZone: 2},
		{k: 100, exclusionZone: 6},
	}

	for _, tc := range testCases {
		t.Run(fmt.Sprintf("k=%d_ez=%d", tc.k, tc.exclusionZone), func(t *testing.T) {
			t.Parallel()

			// GIVEN
			expectedIndices, expectedDistances := naiveTopKWithExclusionZone(allDistances, tc.k, tc.exclusionZone)

			// WHEN
			actualIndices, actualDistances, actualErr := FindTopKMatchesWithExclusionZone(timeSeries, query, tc.k, tc.exclusionZone)

			// THEN
			if actualErr != nil {
				t.Fatalf("FindTopKMatchesWithExclusionZone failed: %v", actualErr)
			}
			if !slices.Equal(actualIndices, expectedIndices) {
				t.Errorf("indices mismatch:\nexpected: %v\nactual:   %v", expectedIndices, actualIndices)
			}
			if !slices.Equal(actualDistances, expectedDistances) {
				t.Errorf("distances mismatch:\nexpected: %v\nactual:   %v", expectedDistances, actualDistances)
			}
		})
	}
}

func TestTopKSelectors_TiedAndNonFiniteDistances_BreakTiesDeterministically(t *testing.T) {
	t.Parallel()

	// GIVEN
	// Exact ties and non-finite entries exercise heap ordering and both
	// exclusion-zone selection paths directly without FFT rounding noise.
	rawDistances := []float64{
		math.Inf(1), // 0: omitted
		0.5,         // 1
		0.5,         // 2
		0.25,        // 3
		math.NaN(),  // 4: omitted defensively
		0.25,        // 5
		0.5,         // 6
		0.5,         // 7
		0.25,        // 8
		math.Inf(1), // 9: omitted
		0.1,         // 10
		0.1,         // 11
	}

	t.Run("heap selector ez=0", func(t *testing.T) {
		t.Parallel()

		// GIVEN
		const k = 6
		expectedIndices, expectedDistances := naiveTopKWithExclusionZone(rawDistances, k, 0)

		// WHEN
		actualIndices, actualDistances := selectTopKHeap(rawDistances, k)

		// THEN
		if !slices.Equal(actualIndices, expectedIndices) {
			t.Errorf("indices mismatch: expected %v, got %v", expectedIndices, actualIndices)
		}
		if !slices.Equal(actualDistances, expectedDistances) {
			t.Errorf("distances mismatch: expected %v, got %v", expectedDistances, actualDistances)
		}
	})

	t.Run("small-k exclusion selector matches large-k exclusion selector on ties", func(t *testing.T) {
		t.Parallel()

		// GIVEN
		const (
			k             = 6
			exclusionZone = 1
		)
		expectedIndices, expectedDistances := naiveTopKWithExclusionZone(rawDistances, k, exclusionZone)

		// WHEN
		smallIndices, smallDistances := selectTopKWithExclusionZoneSmallK(rawDistances, k, exclusionZone)
		largeIndices, largeDistances := selectTopKWithExclusionZoneLargeK(rawDistances, k, exclusionZone)

		// THEN
		if !slices.Equal(smallIndices, expectedIndices) || !slices.Equal(smallDistances, expectedDistances) {
			t.Errorf("small-k mismatch: expected (%v, %v), got (%v, %v)",
				expectedIndices, expectedDistances, smallIndices, smallDistances)
		}
		if !slices.Equal(largeIndices, expectedIndices) || !slices.Equal(largeDistances, expectedDistances) {
			t.Errorf("large-k mismatch: expected (%v, %v), got (%v, %v)",
				expectedIndices, expectedDistances, largeIndices, largeDistances)
		}
	})
}

////////////////////////////////////////////////////////////////////////////////
// TEST HELPERS

// naiveTopKWithExclusionZone is an independent reference implementation that
// filters finite distances, sorts ascending by (distance, index), and greedily
// picks up to k candidates respecting |j - i| <= exclusionZone.
func naiveTopKWithExclusionZone(allDistances []float64, k, exclusionZone int) ([]int, []float64) {
	type entry struct {
		index    int
		distance float64
	}

	entries := make([]entry, 0, len(allDistances))
	for i, dist := range allDistances {
		if math.IsNaN(dist) || math.IsInf(dist, 0) {
			continue
		}
		entries = append(entries, entry{index: i, distance: dist})
	}

	slices.SortFunc(entries, func(a, b entry) int {
		return cmp.Or(cmp.Compare(a.distance, b.distance), cmp.Compare(a.index, b.index))
	})

	indices := make([]int, 0, min(k, len(entries)))
	distances := make([]float64, 0, min(k, len(entries)))

	for _, e := range entries {
		if len(indices) == k {
			break
		}
		if exclusionZone > 0 {
			excluded := false
			for _, picked := range indices {
				diff := e.index - picked
				if diff < 0 {
					diff = -diff
				}
				if diff <= exclusionZone {
					excluded = true
					break
				}
			}
			if excluded {
				continue
			}
		}
		indices = append(indices, e.index)
		distances = append(distances, e.distance)
	}

	return indices, distances
}
