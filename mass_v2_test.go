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
	sizes := []int{50_000, 100_000, 200_000}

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
	sizes := []int{50_000, 100_000, 200_000}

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
	sizes := []int{50_000, 100_000, 200_000}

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

	scales := []float64{1e-5, 1e-3, 1, 1e3, 1e5}

	for _, scale := range scales {
		t.Run(fmt.Sprintf("scale_%e", scale), func(t *testing.T) {
			t.Parallel()

			// GIVEN
			baseData := []float64{-1, 1, 4, 5, 6, 6, 8, 12, 20, 36}
			timeSeries := make([]float64, len(baseData))
			for i, v := range baseData {
				timeSeries[i] = v * scale
			}
			query := []float64{3 * scale, 4 * scale, 5 * scale}

			// WHEN
			distances, err := MASSV2(timeSeries, query)
			// THEN
			if err != nil {
				t.Fatalf("MASSV2 failed at scale %e: %v", scale, err)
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

func TestMASSV2_RandomData_SatisfiesLengthAndNonNegativity(t *testing.T) {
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

		if stat.PopStdDev(query, nil) < floatTolerance {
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

			for j, dist := range distances {
				if dist < 0 && !math.IsInf(dist, 1) {
					t.Errorf("distance[%d] = %f should be non-negative", j, dist)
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
		if stat.PopStdDev(query, nil) < floatTolerance {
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

func TestFFTConvolutionLinear_Inputs_ReturnsExpectedDotProductsOrError(t *testing.T) {
	t.Parallel()

	type testCase struct {
		name                string
		inputSignal         []float64
		inputKernel         []float64
		expectedDotProducts []float64
		expectedError       error
	}

	testCases := []testCase{
		{
			name:                "basic functionality",
			inputSignal:         []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
			inputKernel:         []float64{5, 4, 3},
			expectedDotProducts: []float64{5, 14, 26, 38, 50, 62, 74, 86, 98, 110, 67, 30},
		},
		{
			name:          "empty signal returns error",
			inputSignal:   []float64{},
			inputKernel:   []float64{5, 4, 3},
			expectedError: errEmptyFFTConvolutionInputs,
		},
		{
			name:          "nil signal returns error",
			inputSignal:   nil,
			inputKernel:   []float64{5, 4, 3},
			expectedError: errEmptyFFTConvolutionInputs,
		},
		{
			name:          "empty kernel returns error",
			inputSignal:   []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
			inputKernel:   []float64{},
			expectedError: errEmptyFFTConvolutionInputs,
		},
		{
			name:          "nil kernel returns error",
			inputSignal:   []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
			inputKernel:   nil,
			expectedError: errEmptyFFTConvolutionInputs,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// WHEN
			actualDotProducts, err := fftConvolutionLinear(tc.inputSignal, tc.inputKernel)

			// THEN
			if err != nil && tc.expectedError == nil {
				t.Fatalf("fftConvolutionLinear failed: %v", err)
			}

			if tc.expectedError != nil {
				if !errors.Is(err, tc.expectedError) {
					t.Errorf("expected error %v, got %v", tc.expectedError, err)
				}
				return
			}

			if len(actualDotProducts) != len(tc.expectedDotProducts) {
				t.Fatalf("expected returned slice to have length %d, got length %d", len(tc.expectedDotProducts), len(actualDotProducts))
			}

			for i, expected := range tc.expectedDotProducts {
				actual := actualDotProducts[i]
				if !almostEqual(actual, expected, floatTolerance) {
					t.Errorf("expected returned slice index %d to be %f, got %f", i, expected, actual)
				}
			}
		})
	}
}

func TestSlidingMeanStdDev_Windows_ComputesExpectedStats(t *testing.T) {
	t.Parallel()

	type testCase struct {
		name            string
		inputData       []float64
		inputWindowSize int
		expectedMeans   []float64
		expectedSigmas  []float64
	}

	testCases := []testCase{
		{
			name:            "basic functionality",
			inputData:       []float64{1, 2, 4, 8, 16},
			inputWindowSize: 3,
			expectedMeans:   []float64{2.3333333333, 4.6666666667, 9.3333333333}, // [1,2,4], [2,4,8], [4,8,16]
			expectedSigmas:  []float64{1.2472191289, 2.4944382578, 4.9888765157}, // [1,2,4], [2,4,8], [4,8,16]
		},
		{
			name:            "nil values when windowSize exceeds len(data)",
			inputData:       []float64{1, 2, 4, 8, 16, 32},
			inputWindowSize: 7, // len(data) + 1
			expectedMeans:   nil,
			expectedSigmas:  nil,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// WHEN
			actualMeans, actualSigmas := slidingMeanStdDev(tc.inputData, tc.inputWindowSize)

			// THEN
			if len(actualMeans) != len(tc.expectedMeans) {
				t.Fatalf("expected %d sliding means, got %d", len(tc.expectedMeans), len(actualMeans))
			}
			for i, expected := range tc.expectedMeans {
				if !almostEqual(actualMeans[i], expected, floatTolerance) {
					t.Errorf("expected sliding mean at %d to be %f, got %f", i, expected, actualMeans[i])
				}
			}

			if len(actualSigmas) != len(tc.expectedSigmas) {
				t.Fatalf("expected %d sliding sigmas, got %d", len(tc.expectedSigmas), len(actualSigmas))
			}
			for i, expected := range tc.expectedSigmas {
				if !almostEqual(actualSigmas[i], expected, floatTolerance) {
					t.Errorf("expected sliding sigma at %d to be %f, got %f", i, expected, actualSigmas[i])
				}
			}
		})
	}
}

// Run `go test -short ./...` to skip this test.
func TestSlidingMeanStdDev_LongSeries_MatchesNaiveWithinTolerance(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping floating point accumulation error test in short mode")
	}
	t.Parallel()

	// GIVEN
	const (
		m = 60 * 24 // 1 day of observations @ 1-minute intervals

		// Generate a time-series with ~5.27 million values, which is enough to
		// hold 10 years of observations taken every minute.
		n = 60 * 24 * 366 * 10
	)

	seed := []uint64{defaultSeed0, defaultSeed1}
	ts := generateNoisySineWave(n, 97, 100, 0, seed...)
	expectedMeans, expectedSigmas := naiveSlidingMeanStdDev(ts, m)

	// WHEN
	actualMeans, actualSigmas := slidingMeanStdDev(ts, m)

	// THEN
	if len(actualMeans) != len(expectedMeans) {
		t.Fatalf("expected sliding means to have length %d, got %d", len(expectedMeans), len(actualMeans))
	}
	if len(actualSigmas) != len(expectedSigmas) {
		t.Fatalf("expected sliding standard deviations to have length %d, got %d", len(expectedSigmas), len(actualSigmas))
	}

	lastIndex := len(actualMeans) - 1

	lastActualMean := actualMeans[lastIndex]
	lastExpectedMean := expectedMeans[lastIndex]
	if !almostEqual(lastActualMean, lastExpectedMean, floatToleranceForMASSV2Test) {
		t.Errorf("last actual mean and the last expected mean differ by excessive margin: %e [seed: %v]", math.Abs(lastActualMean-lastExpectedMean), seed)
	}

	lastActualStdDev := actualSigmas[lastIndex]
	lastExpectedStdDev := expectedSigmas[lastIndex]
	if !almostEqual(lastActualStdDev, lastExpectedStdDev, floatToleranceForMASSV2Test) {
		t.Errorf("last actual standard deviation and the last expected standard deviation differ by excessive margin: %e [seed: %v]", math.Abs(lastActualStdDev-lastExpectedStdDev), seed)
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

// naiveSlidingMeanStdDev computes the mean and standard deviation of every
// sliding window in data of size windowSize by recomputing the entire content
// of each window. This approach avoids floating-point accumulation error.
func naiveSlidingMeanStdDev(data []float64, windowSize int) (means, sigmas []float64) {
	n := len(data)
	if windowSize > n {
		return nil, nil
	}

	means = make([]float64, n-windowSize+1)
	sigmas = make([]float64, n-windowSize+1)

	for i := range n - windowSize + 1 {
		means[i], sigmas[i] = stat.PopMeanStdDev(data[i:i+windowSize], nil)
	}

	return means, sigmas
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
