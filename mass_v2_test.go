// MIT License
//
// Copyright (c) 2025 David L Kinney <david@pinkhop.com> <david@kinney.io>
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
// sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
// IN THE SOFTWARE.

package massv2

import (
	"errors"
	"fmt"
	"math"
	"math/bits"
	"math/rand/v2"
	"slices"
	"testing"
	"time"

	"gonum.org/v1/gonum/stat"
)

const floatToleranceForMASSV2Test = 2e-6

var (
	defaultSeed0 uint64 = 0x7fa2_2276_889c_4782
	defaultSeed1 uint64 = 0xaf4f_33b8_2757_b871
)

////////////////////////////////////////////////////////////////////////////////
// BENCHMARKS

func BenchmarkMASSV2_withMEqual200(b *testing.B) {
	const queryLength = 200
	sizes := []int{50_000, 65_536, 100_000, 200_000, 262_144}

	for _, n := range sizes {
		timeSeries := generateSyntheticData(n, 42)
		query := generateSyntheticData(queryLength, 84)

		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			for b.Loop() {
				_, err := MASSV2(timeSeries, query)
				if err != nil {
					b.Fatalf("MASSV2 failed: %v", err)
				}
			}
		})
	}
}

func BenchmarkMASSV2_withMEqual1000(b *testing.B) {
	const queryLength = 1_000
	sizes := []int{50_000, 65_536, 100_000, 200_000, 262_144}

	for _, n := range sizes {
		timeSeries := generateSyntheticData(n, 42)
		query := generateSyntheticData(queryLength, 84)

		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			for b.Loop() {
				_, err := MASSV2(timeSeries, query)
				if err != nil {
					b.Fatalf("MASSV2 failed: %v", err)
				}
			}
		})
	}
}

func BenchmarkMASSV2_withMEqual5000(b *testing.B) {
	const queryLength = 5_000
	sizes := []int{50_000, 65_536, 100_000, 200_000, 262_144}

	for _, n := range sizes {
		timeSeries := generateSyntheticData(n, defaultSeed0, defaultSeed1)
		query := generateSyntheticData(queryLength, defaultSeed0, defaultSeed1)

		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			for b.Loop() {
				_, err := MASSV2(timeSeries, query)
				if err != nil {
					b.Fatalf("MASSV2 failed: %v", err)
				}
			}
		})
	}
}

////////////////////////////////////////////////////////////////////////////////
// TESTS

func TestMASSV2_KnownPattern_FindsExactMatch(t *testing.T) {
	t.Parallel()

	// GIVEN
	timeSeries := []float64{1.1, 1.9, 4.1, 8.1, 15.8, 15.1, 12.9, 9.25, 1.2, 0.1}
	query := []float64{4.1, 8.1, 15.8}
	const (
		expectedLength     = 8
		expectedMotifIndex = 2
	)

	// WHEN
	actualDistances, err := MASSV2(timeSeries, query)
	// THEN
	if err != nil {
		t.Fatalf("MASSV2 failed: %v", err)
	}

	if len(actualDistances) != expectedLength {
		t.Fatalf("expected %d distances, got %d", expectedLength, len(actualDistances))
	}

	for i, dist := range actualDistances {
		if dist < 0 {
			t.Errorf("found negative distance %f at index %d", dist, i)
		}
	}

	minIdx := 0
	minDist := actualDistances[0]
	for i, dist := range actualDistances {
		if dist < minDist {
			minDist = dist
			minIdx = i
		}
	}

	if minIdx != expectedMotifIndex {
		t.Errorf("expected perfect match at index %d, got index %d with distance %f\ndistances=%#v", expectedMotifIndex, minIdx, minDist, actualDistances)
	}

	if minDist > floatToleranceForMASSV2Test {
		t.Errorf("expected perfect match distance to be very close to 0.0, got %e", minDist)
	}
}

func TestMASSV2_QueryExtractedFromTimeSeries_FindsZeroDistanceAtOrigin(t *testing.T) {
	t.Parallel()

	// GIVEN
	timeSeries := generateSyntheticData(100, defaultSeed0, defaultSeed1)
	const (
		startIdx    = 20
		queryLength = 10
	)
	query := slices.Clone(timeSeries[startIdx : startIdx+queryLength])

	// WHEN
	distances, err := MASSV2(timeSeries, query)
	// THEN
	if err != nil {
		t.Fatalf("MASSV2 failed: %v", err)
	}

	if !almostEqual(distances[startIdx], 0, floatToleranceForMASSV2Test) {
		t.Errorf("self-match at index %d should have distance ~0, got %.12e", startIdx, distances[startIdx])
	}
}

func TestMASSV2_RepeatedLinearPatterns_FindsAllExactMatches(t *testing.T) {
	t.Parallel()

	// GIVEN
	timeSeries := []float64{1, 2, 3, -3, -2, -1, 4, 5, 6, 12, 24}
	query := []float64{1, 2, 3}
	perfectMatches := []int{0, 3, 6}

	// WHEN
	distances, err := MASSV2(timeSeries, query)
	// THEN
	if err != nil {
		t.Fatalf("MASSV2 failed: %v", err)
	}

	for _, idx := range perfectMatches {
		if !almostEqual(distances[idx], 0, floatToleranceForMASSV2Test) {
			t.Errorf("expected perfect match at index %d, got distance %.12e", idx, distances[idx])
		}
	}
}

func TestMASSV2_InvalidInputs_ReturnsExpectedError(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name        string
		timeSeries  []float64
		query       []float64
		expectedErr error
	}{
		{
			name:        "empty time series returns ErrEmptyTimeSeries",
			timeSeries:  []float64{},
			query:       []float64{1, 2, 3},
			expectedErr: ErrEmptyTimeSeries,
		},
		{
			name:        "nil time series returns ErrEmptyTimeSeries",
			timeSeries:  nil,
			query:       []float64{1, 2, 3},
			expectedErr: ErrEmptyTimeSeries,
		},
		{
			name:        "empty query returns ErrEmptyQuery",
			timeSeries:  []float64{1, 2, 3, 4, 5},
			query:       []float64{},
			expectedErr: ErrEmptyQuery,
		},
		{
			name:        "nil query returns ErrEmptyQuery",
			timeSeries:  []float64{1, 2, 3, 4, 5},
			query:       nil,
			expectedErr: ErrEmptyQuery,
		},
		{
			name:        "query longer than time series returns ErrQueryLongerThanTimeSeries",
			timeSeries:  []float64{1, 2, 3},
			query:       []float64{1, 2, 3, 4, 5},
			expectedErr: ErrQueryLongerThanTimeSeries,
		},
		{
			name:        "zero variance query returns ErrQueryHasZeroVariance",
			timeSeries:  []float64{1, 2, 3, 4, 5},
			query:       []float64{2, 2, 2},
			expectedErr: ErrQueryHasZeroVariance,
		},
		{
			name:        "single-element query returns ErrQueryHasZeroVariance",
			timeSeries:  []float64{1, 2, 3, 4, 5},
			query:       []float64{42},
			expectedErr: ErrQueryHasZeroVariance,
		},
		{
			name:        "subnormal-only query returns ErrQueryHasZeroVariance",
			timeSeries:  []float64{1, 2, 3, 4, 5},
			query:       []float64{1e-320, 2e-320, 3e-320},
			expectedErr: ErrQueryHasZeroVariance,
		},
		{
			name:        "NaN in query returns ErrNonFiniteQuery",
			timeSeries:  []float64{1, 2, 3, 4, 5},
			query:       []float64{1, math.NaN(), 3},
			expectedErr: ErrNonFiniteQuery,
		},
		{
			name:        "+Inf in query returns ErrNonFiniteQuery",
			timeSeries:  []float64{1, 2, 3, 4, 5},
			query:       []float64{1, math.Inf(1), 3},
			expectedErr: ErrNonFiniteQuery,
		},
		{
			name:        "-Inf in query returns ErrNonFiniteQuery",
			timeSeries:  []float64{1, 2, 3, 4, 5},
			query:       []float64{1, math.Inf(-1), 3},
			expectedErr: ErrNonFiniteQuery,
		},
		{
			name:        "NaN in time series returns ErrNonFiniteTimeSeries",
			timeSeries:  []float64{math.NaN(), 2, 3, 4, 5},
			query:       []float64{1, 2, 3},
			expectedErr: ErrNonFiniteTimeSeries,
		},
		{
			name:        "+Inf in time series returns ErrNonFiniteTimeSeries",
			timeSeries:  []float64{1, 2, math.Inf(1), 4, 5},
			query:       []float64{1, 2, 3},
			expectedErr: ErrNonFiniteTimeSeries,
		},
		{
			name:        "-Inf in time series returns ErrNonFiniteTimeSeries",
			timeSeries:  []float64{1, 2, 3, 4, math.Inf(-1)},
			query:       []float64{1, 2, 3},
			expectedErr: ErrNonFiniteTimeSeries,
		},
		{
			name:        "valid input returns no error",
			timeSeries:  []float64{1, 2, 3, 4, 5},
			query:       []float64{2, 3, 4},
			expectedErr: nil,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// WHEN
			_, err := MASSV2(tc.timeSeries, tc.query)

			// THEN
			if tc.expectedErr == nil {
				if err != nil {
					t.Errorf("expected no error, got %v", err)
				}
				return
			}

			if !errors.Is(err, tc.expectedErr) {
				t.Errorf("expected error %v, got %v", tc.expectedErr, err)
			}
		})
	}
}

func TestMASSV2_ZeroVarianceSubsequences_ReturnsInfiniteDistance(t *testing.T) {
	t.Parallel()

	// GIVEN
	timeSeries := []float64{1, 1, 1, 2, 3, 4, 5, 5, 5, 6}
	query := []float64{2, 3, 4}

	// WHEN
	distances, err := MASSV2(timeSeries, query)
	// THEN
	if err != nil {
		t.Fatalf("MASSV2 failed: %v", err)
	}

	// Subsequences with zero variance: [1,1,1] at index 0, [5,5,5] at index 6
	if !math.IsInf(distances[0], 1) {
		t.Errorf("expected infinite distance for zero variance subsequence at index 0, got %f", distances[0])
	}
	if !math.IsInf(distances[6], 1) {
		t.Errorf("expected infinite distance for zero variance subsequence at index 6, got %f", distances[6])
	}

	const perfectMatchIdx = 3
	if !almostEqual(distances[perfectMatchIdx], 0, floatToleranceForMASSV2Test) {
		t.Errorf("expected perfect match at index %d, got distance %f", perfectMatchIdx, distances[perfectMatchIdx])
	}
}

func TestMASSV2_PeriodicSineWave_FindsPeriodicMatches(t *testing.T) {
	t.Parallel()

	// GIVEN
	const (
		n           = 1000
		queryStart  = 100
		queryLength = 50
	)
	timeSeries := generateSineWave(n, 0.1, 1.0, 0)
	query := timeSeries[queryStart : queryStart+queryLength]

	// WHEN
	distances, err := MASSV2(timeSeries, query)
	// THEN
	if err != nil {
		t.Fatalf("MASSV2 failed: %v", err)
	}

	if !almostEqual(distances[queryStart], 0, floatToleranceForMASSV2Test) {
		t.Errorf("expected perfect match at index %d, got distance %.12e", queryStart, distances[queryStart])
	}

	goodMatches := 0
	for _, dist := range distances {
		if dist < 0.1 {
			goodMatches++
		}
	}

	if goodMatches < 2 {
		t.Errorf("expected multiple good matches in periodic data, found only %d", goodMatches)
	}
}

func TestMASSV2_VaryingScales_PreservesExactMatch(t *testing.T) {
	t.Parallel()

	scales := []float64{1e-120, 1e-9, 1e-6, 1e-5, 1e-3, 1, 1e3, 1e5, 1e9, 1e120}
	baseData := []float64{-1, 1, 4, 5, 6, 6, 8, 12, 20, 36}
	baseQuery := []float64{3, 4, 5}
	expectedDistances := naiveMASSV2(baseData, baseQuery)

	for _, scale := range scales {
		t.Run(fmt.Sprintf("scale_%e", scale), func(t *testing.T) {
			t.Parallel()

			// GIVEN
			timeSeries := make([]float64, len(baseData))
			for i, v := range baseData {
				timeSeries[i] = v * scale
			}
			query := make([]float64, len(baseQuery))
			for i, v := range baseQuery {
				query[i] = v * scale
			}

			// WHEN
			distances, err := MASSV2(timeSeries, query)
			// THEN
			if err != nil {
				t.Fatalf("MASSV2 failed at scale %e: %v", scale, err)
			}

			if len(distances) != len(expectedDistances) {
				t.Fatalf("at scale %e: expected %d distances, got %d", scale, len(expectedDistances), len(distances))
			}

			for i, expected := range expectedDistances {
				if !almostEqual(distances[i], expected, floatToleranceForMASSV2Test) {
					t.Errorf("at scale %e, index %d: expected distance %.12e, got %.12e", scale, i, expected, distances[i])
				}
			}

			minIdx := 0
			minDist := distances[0]
			for i, dist := range distances {
				if dist < minDist {
					minDist = dist
					minIdx = i
				}
			}

			if minIdx != 2 {
				t.Errorf("at scale %e: expected perfect match at index 2, got index %d", scale, minIdx)
			}

			if minDist > floatToleranceForMASSV2Test {
				t.Errorf("at scale %e: perfect match distance %.12e should be close to 0", scale, minDist)
			}
		})
	}
}

func TestMASSV2_OneULPQuantizationJitterQuery_ReturnsZeroVarianceError(t *testing.T) {
	t.Parallel()

	// GIVEN
	timeSeries := []float64{1, 2, 3, 4, 5, 6}
	query := []float64{1e12, math.Nextafter(1e12, math.Inf(1)), 1e12}

	// WHEN
	_, err := MASSV2(timeSeries, query)

	// THEN
	if !errors.Is(err, ErrQueryHasZeroVariance) {
		t.Errorf("expected ErrQueryHasZeroVariance, got %v", err)
	}
}

func TestMASSV2_ExtremeMaxFloat64AndAsymmetricTransforms_PreservesDistanceProfile(t *testing.T) {
	t.Parallel()

	t.Run("alternating ±MaxFloat64 does not overflow", func(t *testing.T) {
		t.Parallel()

		// GIVEN
		baseTS := []float64{-1, 1, -1, 1}
		baseQuery := []float64{-1, 1}
		expected := naiveMASSV2(baseTS, baseQuery)

		timeSeries := []float64{-math.MaxFloat64, math.MaxFloat64, -math.MaxFloat64, math.MaxFloat64}
		query := []float64{-math.MaxFloat64, math.MaxFloat64}

		// WHEN
		actual, err := MASSV2(timeSeries, query)
		// THEN
		if err != nil {
			t.Fatalf("MASSV2 failed for ±MaxFloat64: %v", err)
		}
		if len(actual) != len(expected) {
			t.Fatalf("expected %d distances, got %d", len(expected), len(actual))
		}
		for i, exp := range expected {
			if !almostEqual(actual[i], exp, floatToleranceForMASSV2Test) {
				t.Errorf("index %d: expected %.12e, got %.12e", i, exp, actual[i])
			}
		}
	})

	t.Run("asymmetric extreme scales and offsets preserve distance profile", func(t *testing.T) {
		t.Parallel()

		// GIVEN
		baseTS := []float64{1.1, 1.9, 4.1, 8.1, 15.8, 15.1, 12.9, 9.25, 1.2, 0.1}
		baseQuery := []float64{4.1, 8.1, 15.8}
		expected := naiveMASSV2(baseTS, baseQuery)

		cases := []struct {
			name    string
			tsScale float64
			tsShift float64
			qScale  float64
			qShift  float64
		}{
			{name: "ts 1e120 vs query 1e-120", tsScale: 1e120, qScale: 1e-120},
			{name: "ts 1e-120 vs query 1e120", tsScale: 1e-120, qScale: 1e120},
			{name: "shifted ts +1e9 vs unshifted query", tsScale: 1, tsShift: 1e9, qScale: 1},
			{name: "unshifted ts vs shifted query +1e9", tsScale: 1, qScale: 1, qShift: 1e9},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				ts := make([]float64, len(baseTS))
				for i, v := range baseTS {
					ts[i] = v*tc.tsScale + tc.tsShift
				}
				q := make([]float64, len(baseQuery))
				for i, v := range baseQuery {
					q[i] = v*tc.qScale + tc.qShift
				}

				// WHEN
				actual, err := MASSV2(ts, q)
				// THEN
				if err != nil {
					t.Fatalf("MASSV2 failed: %v", err)
				}
				for i, exp := range expected {
					if !almostEqual(actual[i], exp, floatToleranceForMASSV2Test) {
						t.Errorf("index %d: expected %.12e, got %.12e (diff %.3e)", i, exp, actual[i], math.Abs(actual[i]-exp))
					}
				}
			})
		}
	})
}

func TestMASSV2_AdditiveShift_PreservesDistanceProfile(t *testing.T) {
	t.Parallel()

	baseSeries := []float64{1.1, 1.9, 4.1, 8.1, 15.8, 15.1, 12.9, 9.25, 1.2, 0.1}
	baseQuery := []float64{4.1, 8.1, 15.8}
	offsets := []float64{1e5, 1e6, 1e7, 1e8, 1e9}

	for _, offset := range offsets {
		t.Run(fmt.Sprintf("offset_%e", offset), func(t *testing.T) {
			t.Parallel()

			// GIVEN
			timeSeries := make([]float64, len(baseSeries))
			for i, v := range baseSeries {
				timeSeries[i] = v + offset
			}
			query := make([]float64, len(baseQuery))
			for i, v := range baseQuery {
				query[i] = v + offset
			}
			expected := naiveMASSV2(timeSeries, query)

			// WHEN
			actual, err := MASSV2(timeSeries, query)
			// THEN
			if err != nil {
				t.Fatalf("MASSV2 failed at offset %e: %v", offset, err)
			}
			if len(actual) != len(expected) {
				t.Fatalf("expected %d distances, got %d", len(expected), len(actual))
			}

			for i, exp := range expected {
				if math.IsInf(actual[i], 0) || math.IsNaN(actual[i]) {
					t.Errorf("at offset %e, index %d: expected finite distance %.12e, got %v", offset, i, exp, actual[i])
					continue
				}
				if !almostEqual(actual[i], exp, 1e-7) {
					t.Errorf("at offset %e, index %d: expected %.12e, got %.12e (diff %.3e)", offset, i, exp, actual[i], math.Abs(actual[i]-exp))
				}
			}

			minIdx := 0
			for i := 1; i < len(actual); i++ {
				if actual[i] < actual[minIdx] {
					minIdx = i
				}
			}
			if minIdx != 2 {
				t.Errorf("at offset %e: expected best match at index 2, got %d (dist=%e)", offset, minIdx, actual[minIdx])
			}
		})
	}
}

func TestMASSV2_TransientSpike_RecoversPostSpikeWindows(t *testing.T) {
	t.Parallel()

	const (
		n          = 500
		m          = 20
		matchIndex = 300
	)
	spikes := []float64{1e6, 1e8, 1e9}

	for _, spike := range spikes {
		t.Run(fmt.Sprintf("spike_%e", spike), func(t *testing.T) {
			t.Parallel()

			// GIVEN
			timeSeries := generateSyntheticData(n, defaultSeed0, defaultSeed1)
			query := slices.Clone(timeSeries[matchIndex : matchIndex+m])
			timeSeries[0] = spike
			expected := naiveMASSV2(timeSeries, query)

			// WHEN
			actual, err := MASSV2(timeSeries, query)
			// THEN
			if err != nil {
				t.Fatalf("MASSV2 failed with spike %e: %v", spike, err)
			}

			for i := m; i < len(actual); i++ {
				if math.IsInf(actual[i], 0) || math.IsNaN(actual[i]) {
					t.Errorf("post-spike window %d: expected finite distance %.6f, got %v", i, expected[i], actual[i])
					continue
				}
				// Near dist == 0, sqrt amplifies an O(eps*spike) FFT rounding residual
				// in distSquared by sqrt; away from 0 the distance error is much smaller.
				tol := 5e-3
				if expected[i] > 0.1 {
					tol = 1e-4
				}
				if !almostEqual(actual[i], expected[i], tol) {
					t.Errorf("post-spike window %d: expected %.10e, got %.10e (diff %.3e)", i, expected[i], actual[i], math.Abs(actual[i]-expected[i]))
				}
			}

			bestIdx := 0
			for i := 1; i < len(actual); i++ {
				if actual[i] < actual[bestIdx] {
					bestIdx = i
				}
			}
			if bestIdx != matchIndex {
				t.Errorf("with spike %e: expected best match at index %d, got %d (dist=%e)", spike, matchIndex, bestIdx, actual[bestIdx])
			}
		})
	}
}

func TestMASSV2_NonBinaryConstantSubsequences_ReturnsInfiniteDistance(t *testing.T) {
	t.Parallel()

	constants := []float64{0.1, 0.2, 0.3, 1.3, 7.7, 100.3, 1000.7}

	for _, c := range constants {
		t.Run(fmt.Sprintf("constant_%g", c), func(t *testing.T) {
			t.Parallel()

			// GIVEN
			timeSeries := []float64{1000, -500, 250, c, c, c, c, c, 10, 9, 8, 7, 6}
			query := []float64{1, 2, 3, 4, 5}

			// WHEN
			distances, err := MASSV2(timeSeries, query)
			// THEN
			if err != nil {
				t.Fatalf("MASSV2 failed for constant %g: %v", c, err)
			}

			if !math.IsInf(distances[3], 1) {
				t.Errorf("expected +Inf for constant window [%g,...] at index 3, got %.12e", c, distances[3])
			}

			expectedAntiCorrelated := 2.0 * math.Sqrt(float64(len(query)))
			if !almostEqual(distances[8], expectedAntiCorrelated, floatToleranceForMASSV2Test) {
				t.Errorf("expected anti-correlated distance %.12e at index 8, got %.12e", expectedAntiCorrelated, distances[8])
			}
		})
	}
}

func TestMASSV2_OneULPQuantizationJitterWindow_ReturnsInfiniteDistance(t *testing.T) {
	t.Parallel()

	// GIVEN
	timeSeries := []float64{1, 2, 3, 1e12, math.Nextafter(1e12, math.Inf(1)), 1e12, 4, 5, 6}
	query := []float64{1, 2, 4}

	// WHEN
	distances, err := MASSV2(timeSeries, query)
	// THEN
	if err != nil {
		t.Fatalf("MASSV2 failed: %v", err)
	}

	if !math.IsInf(distances[3], 1) {
		t.Errorf("expected +Inf for 1-ULP quantization jitter window at index 3, got %.12e", distances[3])
	}
}

func TestMASSV2_DiverseShapes_MatchesNaiveOracle(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name       string
		timeSeries []float64
		query      []float64
	}{
		{
			name:       "minimum query length m=2",
			timeSeries: []float64{3, 1, 4, 1, 5, 9, 2, 6},
			query:      []float64{1, 5},
		},
		{
			name:       "query length equals time series length m=n",
			timeSeries: []float64{2.5, -1.0, 4.0, 0.5, 3.2},
			query:      []float64{-2.5, 1.0, -4.0, -0.5, -3.2},
		},
		{
			name:       "anti-correlated pattern achieves upper bound 2*sqrt(m)",
			timeSeries: []float64{1, 2, 4, 8, -1, -2, -4, -8, 3, 1},
			query:      []float64{1, 2, 4, 8},
		},
		{
			name:       "power-of-two n=64",
			timeSeries: generateSyntheticData(64, defaultSeed0, defaultSeed1),
			query:      generateSyntheticData(7, defaultSeed1, defaultSeed0),
		},
		{
			name:       "non-power-of-two n=65",
			timeSeries: generateSyntheticData(65, defaultSeed0, defaultSeed1),
			query:      generateSyntheticData(7, defaultSeed1, defaultSeed0),
		},
		{
			name:       "power-of-two n=128 with m=16",
			timeSeries: generateSyntheticData(128, 11, 22),
			query:      generateSyntheticData(16, 33, 44),
		},
		{
			name:       "mixed constant and non-constant regions",
			timeSeries: []float64{5, 5, 5, 1, 2, 4, 1.3, 1.3, 1.3, -2, -4, -8, 0, 0, 0},
			query:      []float64{1, 2, 4},
		},
		{
			name:       "all-zero time series returns all +Inf",
			timeSeries: []float64{0, 0, 0, 0, 0, 0},
			query:      []float64{1, 2, 3},
		},
		{
			name:       "all-constant non-binary time series returns all +Inf",
			timeSeries: []float64{1.3, 1.3, 1.3, 1.3, 1.3, 1.3},
			query:      []float64{1, 2, 3},
		},
		{
			name:       "subnormal-only time series returns all +Inf",
			timeSeries: []float64{1e-320, 2e-320, 3e-320, 1e-320, 2e-320},
			query:      []float64{1, 2, 3},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// GIVEN
			expected := naiveMASSV2(tc.timeSeries, tc.query)
			maxAllowed := 2.0 * math.Sqrt(float64(len(tc.query)))

			// WHEN
			actual, err := MASSV2(tc.timeSeries, tc.query)
			// THEN
			if err != nil {
				t.Fatalf("MASSV2 failed: %v", err)
			}
			if len(actual) != len(expected) {
				t.Fatalf("expected %d distances, got %d", len(expected), len(actual))
			}

			for i, exp := range expected {
				if math.IsInf(exp, 1) {
					if !math.IsInf(actual[i], 1) {
						t.Errorf("index %d: expected +Inf, got %.12e", i, actual[i])
					}
					continue
				}

				if math.IsNaN(actual[i]) || math.IsInf(actual[i], 0) {
					t.Errorf("index %d: expected finite %.12e, got %v", i, exp, actual[i])
					continue
				}
				if actual[i] < 0 || actual[i] > maxAllowed {
					t.Errorf("index %d: distance %.12e outside valid bounds [0, %.12e]", i, actual[i], maxAllowed)
				}
				if !almostEqual(actual[i], exp, floatToleranceForMASSV2Test) {
					t.Errorf("index %d: expected %.12e, got %.12e (diff %.3e)", i, exp, actual[i], math.Abs(actual[i]-exp))
				}
			}
		})
	}
}

func TestMASSV2_IncreasingSizes_ScalesSubQuadratically(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping time complexity test in short mode")
	}
	t.Parallel()

	// GIVEN
	sizes := []int{1000, 2000, 4000, 8000}
	const queryLength = 50
	inputs := make([][]float64, len(sizes))
	for i, n := range sizes {
		inputs[i] = generateSyntheticData(n, 12345)
	}
	query := generateSyntheticData(queryLength, 54321)

	// WHEN
	times := make([]time.Duration, len(sizes))
	for i, timeSeries := range inputs {
		start := time.Now()
		_, err := MASSV2(timeSeries, query)
		elapsed := time.Since(start)
		if err != nil {
			t.Fatalf("MASSV2 failed for size %d: %v", sizes[i], err)
		}

		times[i] = elapsed
		t.Logf("Size %d: %v", sizes[i], elapsed)
	}

	// THEN
	for i := 1; i < len(sizes); i++ {
		ratio := float64(times[i]) / float64(times[i-1])
		sizeRatio := float64(sizes[i]) / float64(sizes[i-1])
		logRatio := math.Log(float64(sizes[i])) / math.Log(float64(sizes[i-1]))
		expectedRatio := sizeRatio * logRatio

		if ratio > expectedRatio*3 {
			t.Errorf("time complexity appears worse than O(n log n): size ratio %.1f, time ratio %.1f, expected ~%.1f",
				sizeRatio, ratio, expectedRatio)
		}

		t.Logf("Size ratio: %.1f, Time ratio: %.1f, Expected O(n log n) ratio: %.1f",
			sizeRatio, ratio, expectedRatio)
	}
}

func TestMASSV2_RandomData_SatisfiesLengthAndBounds(t *testing.T) {
	t.Parallel()

	seed := []uint64{defaultSeed0, defaultSeed1}
	prng := newPRNG(seed...)

	const numTests = 50
	for i := range numTests {
		// GIVEN
		n := prng.IntN(500) + 100 // 100 to 600
		m := prng.IntN(n/2) + 3   // 3 to n/2
		timeSeries := generateSyntheticData(n, seed...)
		query := generateSyntheticData(m, seed[1], seed[0])

		if stat.PopStdDev(query, nil) < relZeroVarTol {
			continue
		}

		t.Run(fmt.Sprintf("case_%d_n=%d_m=%d", i, n, m), func(t *testing.T) {
			t.Parallel()

			// WHEN
			distances, err := MASSV2(timeSeries, query)
			// THEN
			if err != nil {
				t.Fatalf("MASSV2 failed (n=%d, m=%d): %v", n, m, err)
			}

			expectedLength := n - m + 1
			if len(distances) != expectedLength {
				t.Errorf("expected %d distances, got %d", expectedLength, len(distances))
			}

			maxDist := 2.0 * math.Sqrt(float64(m))
			for j, dist := range distances {
				if math.IsInf(dist, 1) {
					continue
				}
				if math.IsNaN(dist) || dist < 0 || dist > maxDist {
					t.Errorf("distance[%d] = %e outside valid bounds [0, %e]", j, dist, maxDist)
				}
			}
		})
	}
}

func TestMASSV2_InsertedQuery_FindsSelfMatchNearZero(t *testing.T) {
	t.Parallel()

	seed := []uint64{defaultSeed0, defaultSeed1}
	prng := newPRNG(seed...)

	const numTests = 50
	for i := range numTests {
		// GIVEN
		n := prng.IntN(500) + 100 // 100 to 600
		m := prng.IntN(n/2) + 3   // 3 to n/2
		if n <= 2*m {
			continue
		}

		timeSeries := generateSyntheticData(n, seed...)
		query := generateSyntheticData(m, seed[1], seed[0])
		if stat.PopStdDev(query, nil) < relZeroVarTol {
			continue
		}

		insertPos := m
		testSeries := slices.Clone(timeSeries)
		copy(testSeries[insertPos:insertPos+m], query)

		t.Run(fmt.Sprintf("case_%d_n=%d_m=%d", i, n, m), func(t *testing.T) {
			t.Parallel()

			// WHEN
			selfDistances, err := MASSV2(testSeries, query)
			// THEN
			if err != nil {
				t.Fatalf("MASSV2 failed (n=%d, m=%d): %v", n, m, err)
			}

			if len(selfDistances) <= insertPos {
				t.Fatalf("expected at least %d distances, got %d", insertPos+1, len(selfDistances))
			}

			if selfDistances[insertPos] > floatToleranceForMASSV2Test {
				t.Errorf("self-match distance %f should be close to 0", selfDistances[insertPos])
			}
		})
	}
}

func TestNextPowerOfTwo_Inputs_ReturnsExpectedResultOrError(t *testing.T) {
	t.Parallel()

	maxValidPowerOfTwo := 1 << (bits.UintSize - 2)
	tests := []struct {
		name        string
		input       int
		expected    int
		expectedErr error
	}{
		{name: "negative returns 1", input: -5, expected: 1},
		{name: "zero returns 1", input: 0, expected: 1},
		{name: "one returns 1", input: 1, expected: 1},
		{name: "two returns 2", input: 2, expected: 2},
		{name: "three returns 4", input: 3, expected: 4},
		{name: "four returns 4", input: 4, expected: 4},
		{name: "five returns 8", input: 5, expected: 8},
		{name: "exact power of two 65536", input: 65_536, expected: 65_536},
		{name: "one above power of two 65537", input: 65_537, expected: 131_072},
		{name: "largest valid power of two", input: maxValidPowerOfTwo, expected: maxValidPowerOfTwo},
		{name: "overflow at maxValidPowerOfTwo+1", input: maxValidPowerOfTwo + 1, expectedErr: ErrTimeSeriesTooLarge},
		{name: "overflow at math.MaxInt", input: math.MaxInt, expectedErr: ErrTimeSeriesTooLarge},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// WHEN
			actual, err := nextPowerOfTwo(tc.input)

			// THEN
			if tc.expectedErr != nil {
				if !errors.Is(err, tc.expectedErr) {
					t.Errorf("expected error %v, got %v", tc.expectedErr, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("nextPowerOfTwo(%d) failed: %v", tc.input, err)
			}
			if actual != tc.expected {
				t.Errorf("nextPowerOfTwo(%d) = %d, expected %d", tc.input, actual, tc.expected)
			}
		})
	}
}

func TestFFTConvolveRealCircular_Inputs_ReturnsExpectedDotProductsOrError(t *testing.T) {
	t.Parallel()

	t.Run("non-power-of-two signal matches exact sliding dot products", func(t *testing.T) {
		t.Parallel()

		// GIVEN
		signal := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
		query := []float64{3, 4, 5}
		n, m := len(signal), len(query)
		fftLen, err := nextPowerOfTwo(n)
		if err != nil {
			t.Fatalf("nextPowerOfTwo failed: %v", err)
		}

		paddedSignal := make([]float64, fftLen)
		copy(paddedSignal, signal)
		paddedKernel := make([]float64, fftLen)
		for j, v := range query {
			paddedKernel[m-1-j] = v
		}
		// Expected dot products sum_{j=0}^{m-1} signal[i+j]*query[j]:
		expectedDots := []float64{26, 38, 50, 62, 74, 86, 98, 110}

		// WHEN
		conv, err := fftConvolveRealCircular(paddedSignal, paddedKernel)
		// THEN
		if err != nil {
			t.Fatalf("fftConvolveRealCircular failed: %v", err)
		}

		for i, expected := range expectedDots {
			actual := conv[m+i-1] / float64(fftLen)
			if !almostEqual(actual, expected, 1e-11) {
				t.Errorf("dot[%d] = %.12e, expected %.12e", i, actual, expected)
			}
		}
	})

	t.Run("power-of-two signal requires no 2n padding", func(t *testing.T) {
		t.Parallel()

		// GIVEN
		signal := []float64{2, -1, 3, 0, 4, -2, 1, 5} // len 8 (exact power of two)
		query := []float64{1, -2, 3}
		n, m := len(signal), len(query)
		paddedSignal := slices.Clone(signal)
		paddedKernel := make([]float64, n)
		for j, v := range query {
			paddedKernel[m-1-j] = v
		}

		// WHEN
		conv, err := fftConvolveRealCircular(paddedSignal, paddedKernel)
		// THEN
		if err != nil {
			t.Fatalf("fftConvolveRealCircular failed: %v", err)
		}

		for i := range n - m + 1 {
			var expected float64
			for j := range m {
				expected += signal[i+j] * query[j]
			}
			actual := conv[m+i-1] / float64(n)
			if !almostEqual(actual, expected, 1e-11) {
				t.Errorf("dot[%d] = %.12e, expected %.12e", i, actual, expected)
			}
		}
	})

	errorCases := []struct {
		name         string
		paddedSignal []float64
		paddedKernel []float64
	}{
		{name: "empty signal", paddedSignal: []float64{}, paddedKernel: []float64{1, 2}},
		{name: "nil signal", paddedSignal: nil, paddedKernel: []float64{1, 2}},
		{name: "empty kernel", paddedSignal: []float64{1, 2}, paddedKernel: []float64{}},
		{name: "mismatched lengths", paddedSignal: []float64{1, 2, 3, 4}, paddedKernel: []float64{1, 2}},
	}

	for _, tc := range errorCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// WHEN
			_, err := fftConvolveRealCircular(tc.paddedSignal, tc.paddedKernel)

			// THEN
			if !errors.Is(err, errInvalidFFTInputs) {
				t.Errorf("expected errInvalidFFTInputs, got %v", err)
			}
		})
	}
}

func TestSlidingStdDevAndMaxAbs_Windows_ComputesExpectedStats(t *testing.T) {
	t.Parallel()

	type testCase struct {
		name            string
		inputData       []float64
		inputWindowSize int
		expectedSigmas  []float64
		expectedMaxAbs  []float64
	}

	testCases := []testCase{
		{
			name:            "basic functionality",
			inputData:       []float64{1, 2, 4, 8, 16},
			inputWindowSize: 3,
			expectedSigmas:  []float64{1.2472191289, 2.4944382578, 4.9888765157},
			expectedMaxAbs:  []float64{4, 8, 16},
		},
		{
			name:            "negative values reflected in maxAbs",
			inputData:       []float64{-10, 2, -3, 1, 5},
			inputWindowSize: 3,
			expectedSigmas:  []float64{4.9216076867, 2.1602468995, 3.2659863237},
			expectedMaxAbs:  []float64{10, 3, 5},
		},
		{
			name:            "windowSize equals 1 gives zero sigmas",
			inputData:       []float64{-3, 0, 7.5},
			inputWindowSize: 1,
			expectedSigmas:  []float64{0, 0, 0},
			expectedMaxAbs:  []float64{3, 0, 7.5},
		},
		{
			name:            "windowSize equals len(data)",
			inputData:       []float64{1, 2, 4},
			inputWindowSize: 3,
			expectedSigmas:  []float64{1.2472191289},
			expectedMaxAbs:  []float64{4},
		},
		{
			name:            "non-binary constants after spike yield exact zero sigma",
			inputData:       []float64{1e9, 1.3, 1.3, 1.3, 0.1, 0.1, 0.1},
			inputWindowSize: 3,
			expectedSigmas: []float64{
				stat.PopStdDev([]float64{1e9, 1.3, 1.3}, nil),
				0,
				stat.PopStdDev([]float64{1.3, 1.3, 0.1}, nil),
				stat.PopStdDev([]float64{1.3, 0.1, 0.1}, nil),
				0,
			},
			expectedMaxAbs: []float64{1e9, 1.3, 1.3, 1.3, 0.1},
		},
		{
			name:            "nil values when windowSize exceeds len(data)",
			inputData:       []float64{1, 2, 4, 8, 16, 32},
			inputWindowSize: 7,
			expectedSigmas:  nil,
			expectedMaxAbs:  nil,
		},
		{
			name:            "nil values when windowSize is zero",
			inputData:       []float64{1, 2, 4},
			inputWindowSize: 0,
			expectedSigmas:  nil,
			expectedMaxAbs:  nil,
		},
		{
			name:            "nil values when windowSize is negative",
			inputData:       []float64{1, 2, 4},
			inputWindowSize: -3,
			expectedSigmas:  nil,
			expectedMaxAbs:  nil,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// WHEN
			actualSigmas, actualMaxAbs := slidingStdDevAndMaxAbs(tc.inputData, tc.inputWindowSize)

			// THEN
			if len(actualSigmas) != len(tc.expectedSigmas) {
				t.Fatalf("expected %d sliding sigmas, got %d", len(tc.expectedSigmas), len(actualSigmas))
			}
			for i, expected := range tc.expectedSigmas {
				if expected == 0 {
					if actualSigmas[i] != 0 {
						t.Errorf("expected exact 0 sigma at %d, got %.12e", i, actualSigmas[i])
					}
					continue
				}
				tol := max(1e-9*expected, 1e-9)
				if !almostEqual(actualSigmas[i], expected, tol) {
					t.Errorf("expected sliding sigma at %d to be %.12e, got %.12e", i, expected, actualSigmas[i])
				}
			}

			if len(actualMaxAbs) != len(tc.expectedMaxAbs) {
				t.Fatalf("expected %d sliding maxAbs, got %d", len(tc.expectedMaxAbs), len(actualMaxAbs))
			}
			for i, expected := range tc.expectedMaxAbs {
				if actualMaxAbs[i] != expected {
					t.Errorf("expected sliding maxAbs at %d to be %g, got %g", i, expected, actualMaxAbs[i])
				}
			}
		})
	}
}

func TestSlidingStdDevAndMaxAbs_ExtremeScales_AvoidsOverflowAndUnderflow(t *testing.T) {
	t.Parallel()

	scales := []float64{1e-120, 1e120}
	base := []float64{1, 2, 4, 8, 16}
	baseSigmas := []float64{1.247219128924647, 2.494438257849294, 4.988876515698588}
	baseMaxAbs := []float64{4, 8, 16}

	for _, scale := range scales {
		t.Run(fmt.Sprintf("scale_%e", scale), func(t *testing.T) {
			t.Parallel()

			// GIVEN
			data := make([]float64, len(base))
			for i, v := range base {
				data[i] = v * scale
			}

			// WHEN
			actualSigmas, actualMaxAbs := slidingStdDevAndMaxAbs(data, 3)

			// THEN
			if len(actualSigmas) != len(baseSigmas) {
				t.Fatalf("expected %d sigmas, got %d", len(baseSigmas), len(actualSigmas))
			}
			for i, expBase := range baseSigmas {
				expected := expBase * scale
				if !almostEqual(actualSigmas[i], expected, 1e-12*expected) {
					t.Errorf("at scale %e, sigma[%d] = %.12e, expected %.12e", scale, i, actualSigmas[i], expected)
				}
				expectedMax := baseMaxAbs[i] * scale
				if !almostEqual(actualMaxAbs[i], expectedMax, 1e-12*expectedMax) {
					t.Errorf("at scale %e, maxAbs[%d] = %.12e, expected %.12e", scale, i, actualMaxAbs[i], expectedMax)
				}
			}
		})
	}
}

// Run `go test -short ./...` to skip this test.
func TestSlidingStdDevAndMaxAbs_LongSeriesWithOffsetAndSpike_MatchesNaiveWithinTolerance(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping floating point accumulation error test in short mode")
	}
	t.Parallel()

	// GIVEN
	const (
		m        = 60 * 24 // 1 day of observations @ 1-minute intervals
		n        = 60 * 24 * 366 * 10
		dcOffset = 1e8
		spike    = 1e9
	)

	seed := []uint64{defaultSeed0, defaultSeed1}
	ts := generateNoisySineWave(n, 97, 100, 0, seed...)
	for i := range ts {
		ts[i] += dcOffset
	}
	ts[0] = spike

	// WHEN
	actualSigmas, actualMaxAbs := slidingStdDevAndMaxAbs(ts, m)

	// THEN
	expectedLen := n - m + 1
	if len(actualSigmas) != expectedLen {
		t.Fatalf("expected %d sliding standard deviations, got %d", expectedLen, len(actualSigmas))
	}
	if len(actualMaxAbs) != expectedLen {
		t.Fatalf("expected %d sliding maxAbs values, got %d", expectedLen, len(actualMaxAbs))
	}

	sampleIndices := []int{0, 1, m - 1, m, m + 1, expectedLen / 4, expectedLen / 2, expectedLen - 1}
	for _, idx := range sampleIndices {
		window := ts[idx : idx+m]
		expectedSigma := stat.PopStdDev(window, nil)
		if !almostEqual(actualSigmas[idx], expectedSigma, floatToleranceForMASSV2Test) {
			t.Errorf("sigma[%d]: actual %.12e and expected %.12e differ by %e [seed: %v]",
				idx, actualSigmas[idx], expectedSigma, math.Abs(actualSigmas[idx]-expectedSigma), seed)
		}
	}
}

////////////////////////////////////////////////////////////////////////////////
// HELPER FUNCTIONS

// almostEqual reports whether two float64 values are within tolerance of each
// other.
func almostEqual(a, b, tolerance float64) bool {
	return math.Abs(a-b) <= tolerance
}

// generateNoisySineWave generates sinusoidal data with noise up to +-10% of
// amplitude.
func generateNoisySineWave(n int, frequency, amplitude, phase float64, seed ...uint64) []float64 {
	noiseMax := math.Abs(amplitude) * 0.1
	noiseStdDev := noiseMax * 0.333

	prng := newPRNG(seed...)
	data := make([]float64, n)
	for i := range data {
		data[i] = amplitude * math.Sin(2*math.Pi*frequency*float64(i)/float64(n)+phase)

		noise := prng.NormFloat64() * noiseStdDev
		if math.Abs(noise) <= noiseMax {
			data[i] += noise
		}
	}

	return data
}

// generateSineWave generates sinusoidal data.
func generateSineWave(n int, frequency, amplitude, phase float64) []float64 {
	data := make([]float64, n)
	for i := range data {
		data[i] = amplitude * math.Sin(2*math.Pi*frequency*float64(i)/float64(n)+phase)
	}
	return data
}

// generateSyntheticData generates synthetic normally distributed time-series
// data.
func generateSyntheticData(n int, seed ...uint64) []float64 {
	prng := newPRNG(seed...)
	data := make([]float64, n)
	for i := range data {
		data[i] = prng.NormFloat64()
	}
	return data
}

// naiveMASSV2 computes the exact two-pass z-normalized Euclidean distance
// profile directly without FFT or incremental sliding sums, serving as an
// independent numerical oracle for tests.
func naiveMASSV2(timeSeries, query []float64) []float64 {
	n := len(timeSeries)
	m := len(query)

	qMean, qSigma := stat.PopMeanStdDev(query, nil)
	normQ := make([]float64, m)
	for j, v := range query {
		normQ[j] = (v - qMean) / qSigma
	}

	distances := make([]float64, n-m+1)
	for i := range distances {
		window := timeSeries[i : i+m]
		var winMaxAbs float64
		for _, v := range window {
			if absV := math.Abs(v); absV > winMaxAbs {
				winMaxAbs = absV
			}
		}
		wMean, wSigma := stat.PopMeanStdDev(window, nil)
		if wSigma == 0 || wSigma <= 1e-12*winMaxAbs || wSigma <= 0x1p-1022 {
			distances[i] = math.Inf(1)
			continue
		}

		var sumSq float64
		for j, v := range window {
			diff := (v-wMean)/wSigma - normQ[j]
			sumSq += diff * diff
		}
		distances[i] = math.Sqrt(sumSq)
	}

	return distances
}

func newPRNG(seed ...uint64) *rand.Rand {
	seed0 := defaultSeed0
	seed1 := defaultSeed1
	if len(seed) > 0 {
		seed0 = seed[0]
		if len(seed) > 1 {
			seed1 = seed[1]
		}
	}

	src := rand.NewPCG(seed0, seed1)
	return rand.New(src)
}
