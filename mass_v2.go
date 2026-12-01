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

// Package massv2 implements version 2 of Mueen's Algorithm for Similarity
// Search (MASS_V2). MASS is an algorithm to create Distance Profile of a query
// to a long time series: given a query subsequence Q of length m and a long
// time-series T of length n, MASS computes the z-normalized Euclidean distance
// between Q and every subsequence in T of length m. Additionally, this package
// provides convenience functions to find the best match, or the top K matches,
// in the time-series.
//
// Citation: Abdullah Mueen, Sheng Zhong, Yan Zhu, Michael Yeh, Kaveh Kamgar,
// Krishnamurthy Viswanathan, Chetan Kumar Gupta and Eamonn Keogh (2022), The
// Fastest Similarity Search Algorithm for Time Series Subsequences under
// Euclidean Distance, URL:
// http://www.cs.unm.edu/~mueen/FastestSimilaritySearch.html
package massv2

import (
	"errors"
	"math"
	"math/bits"

	"gonum.org/v1/gonum/dsp/fourier"
)

const (
	// relZeroVarTol is the scale-relative threshold below which a query or
	// time-series subsequence standard deviation is treated as zero variance.
	relZeroVarTol = 1e-12

	// smallestNormalFloat64 is the smallest positive normal IEEE 754 float64
	// value (2^-1022). Values at or below this floor cannot be divided safely
	// without subnormal precision loss or overflow.
	smallestNormalFloat64 = 0x1p-1022

	// extremeScaleHigh and extremeScaleLow bound the normal magnitude range in
	// which squaring cannot overflow or underflow. Inputs outside this range
	// are rescaled by an exact power of two during variance and FFT evaluation.
	extremeScaleHigh      = 1e100
	extremeScaleLow       = 1e-100
	maxPowerOfTwoScaleExp = 1022
)

var (
	ErrEmptyQuery                = errors.New("empty or nil query")
	ErrEmptyTimeSeries           = errors.New("empty or nil time-series")
	ErrQueryHasZeroVariance      = errors.New("query has zero variance (all values are the same)")
	ErrQueryLongerThanTimeSeries = errors.New("query length exceeds time-series length")
	ErrNonFiniteQuery            = errors.New("query contains non-finite value (NaN or Inf)")
	ErrNonFiniteTimeSeries       = errors.New("time-series contains non-finite value (NaN or Inf)")
	ErrTimeSeriesTooLarge        = errors.New("time-series length exceeds maximum FFT size")

	errInvalidFFTInputs = errors.New("invalid inputs for real circular FFT convolution")
)

// MASSV2 computes and returns the z-normalized Euclidean distance between the
// query sequence and every subsequence of the same length in the time-series.
// The algorithm operates in O(n log n) time with O(n) space complexity.
//
// Both timeSeries and query must be non-empty and contain only finite values
// (NaN and ±Inf are rejected with ErrNonFiniteTimeSeries and
// ErrNonFiniteQuery). The query must have length at least 2, must not exceed
// the length of timeSeries, and must have non-zero variance (within a
// scale-relative noise floor; otherwise ErrQueryHasZeroVariance is returned).
//
// Subsequences in timeSeries that are constant (zero variance within the
// scale-relative noise floor) receive a distance of +Inf. All finite distances
// lie in [0, 2*sqrt(len(query))].
func MASSV2(timeSeries, query []float64) (distances []float64, err error) {
	n := len(timeSeries)
	m := len(query)

	if m <= 0 {
		return nil, ErrEmptyQuery
	}
	if n <= 0 {
		return nil, ErrEmptyTimeSeries
	}
	if m > n {
		return nil, ErrQueryLongerThanTimeSeries
	}

	// Validate finiteness and measure peak magnitude for query and time-series.
	var queryMaxAbs float64
	for _, v := range query {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, ErrNonFiniteQuery
		}
		if absV := math.Abs(v); absV > queryMaxAbs {
			queryMaxAbs = absV
		}
	}

	var tsSum, tsMaxAbs float64
	for _, v := range timeSeries {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, ErrNonFiniteTimeSeries
		}
		tsSum += v
		if absV := math.Abs(v); absV > tsMaxAbs {
			tsMaxAbs = absV
		}
	}

	fftLen, err := nextPowerOfTwo(n)
	if err != nil {
		return nil, err
	}

	// Compute query mean and population standard deviation using exact
	// power-of-two rescaling when magnitudes are extreme and anchor shifting to
	// preserve full mantissa precision under large DC offsets.
	queryScale, _ := powerOfTwoScale(queryMaxAbs)
	queryAnchor, scaledQueryRelMean, scaledQuerySigma := welfordMeanStdDev(query, queryScale)
	if isFlatScaled(scaledQuerySigma, queryMaxAbs*queryScale, queryScale) {
		return nil, ErrQueryHasZeroVariance
	}

	// Short-circuit all-zero or subnormal time-series where every window is flat.
	numWindows := n - m + 1
	if tsMaxAbs <= smallestNormalFloat64 {
		distances = make([]float64, numWindows)
		for i := range distances {
			distances[i] = math.Inf(1)
		}
		return distances, nil
	}

	// Compute time-series scaling and global mean for DC-offset removal.
	tsScale, _ := powerOfTwoScale(tsMaxAbs)
	var scaledTSMean float64
	if tsScale == 1 {
		scaledTSMean = tsSum / float64(n)
	} else {
		var scaledSum float64
		for _, v := range timeSeries {
			scaledSum += v * tsScale
		}
		scaledTSMean = scaledSum / float64(n)
	}

	// Compute scaled sliding population standard deviations and window max
	// magnitudes, staying in scaled coordinates to avoid overflow at ±MaxFloat64
	// and redundant rescale round-trips.
	scaledSigmas, scaledWindowMaxAbs := slidingStdDevAndMaxAbsScaled(timeSeries, m, tsScale)

	// Prepare real circular FFT buffers: mean-centered time-series and
	// pre-z-normalized reversed query, both zero-padded to fftLen.
	paddedSignal := make([]float64, fftLen)
	for i, v := range timeSeries {
		paddedSignal[i] = v*tsScale - scaledTSMean
	}

	paddedKernel := make([]float64, fftLen)
	for j, v := range query {
		paddedKernel[m-1-j] = ((v*queryScale - queryAnchor) - scaledQueryRelMean) / scaledQuerySigma
	}

	conv, err := fftConvolveRealCircular(paddedSignal, paddedKernel)
	if err != nil {
		return nil, err
	}

	// Compute z-normalized Euclidean distances, reusing scaledSigmas
	// (exact length n-m+1) to avoid an extra O(n) allocation.
	mF64 := float64(m)
	maxDistSquared := 4.0 * mF64
	fftScale := float64(fftLen)

	distances = scaledSigmas
	for i, scaledSigma := range scaledSigmas {
		if isFlatScaled(scaledSigma, scaledWindowMaxAbs[i], tsScale) {
			distances[i] = math.Inf(1)
			continue
		}

		// With a pre-z-normalized query (mean 0, stddev 1), dot / scaledSigma
		// equals m * rho, where rho is the Pearson correlation coefficient.
		dot := conv[m+i-1] / fftScale
		distSquared := min(max(2.0*(mF64-dot/scaledSigma), 0), maxDistSquared)
		distances[i] = math.Sqrt(distSquared)
	}

	return distances, nil
}

// isFlatScaled reports whether a scaled standard deviation is zero or
// indistinguishable from floating-point noise relative to the signal's scaled
// peak magnitude, or falls at or below the smallest normal float64 in unscaled
// coordinates.
func isFlatScaled(scaledSigma, scaledMaxAbs, scale float64) bool {
	return scaledSigma == 0 ||
		scaledSigma <= relZeroVarTol*scaledMaxAbs ||
		scaledSigma <= smallestNormalFloat64*scale
}

// powerOfTwoScale returns an exact power-of-two scale factor and its inverse so
// extreme magnitudes (outside [extremeScaleLow, extremeScaleHigh]) are mapped
// near O(1) with zero mantissa rounding before squaring.
func powerOfTwoScale(maxAbs float64) (scale, invScale float64) {
	if maxAbs <= smallestNormalFloat64 || (maxAbs >= extremeScaleLow && maxAbs <= extremeScaleHigh) {
		return 1, 1
	}
	_, exp := math.Frexp(maxAbs)
	scaleExp := max(min(-exp, maxPowerOfTwoScaleExp), -maxPowerOfTwoScaleExp)
	return math.Ldexp(1, scaleExp), math.Ldexp(1, -scaleExp)
}

// welfordMeanStdDev computes the population mean (as anchor + relMean) and
// standard deviation of values scaled by scale using anchor-shifted Welford's
// algorithm so large DC offsets do not degrade mantissa precision.
func welfordMeanStdDev(values []float64, scale float64) (anchor, relMean, sigma float64) {
	anchor = values[0] * scale
	var m2 float64
	for i := 1; i < len(values); i++ {
		u := values[i]*scale - anchor
		delta := u - relMean
		relMean += delta / float64(i+1)
		delta2 := u - relMean
		m2 += delta * delta2
	}
	return anchor, relMean, math.Sqrt(max(m2/float64(len(values)), 0))
}

// fftConvolveRealCircular computes the unnormalized circular convolution of
// paddedSignal and paddedKernel using a real FFT. Both slices must have the
// same non-zero length. The result overwrites paddedSignal in place and is
// returned; divide each element by float64(len(paddedSignal)) to normalize.
func fftConvolveRealCircular(paddedSignal, paddedKernel []float64) ([]float64, error) {
	fftLen := len(paddedSignal)
	if fftLen == 0 || len(paddedKernel) != fftLen {
		return nil, errInvalidFFTInputs
	}

	fft := fourier.NewFFT(fftLen)

	signalSpectrum := fft.Coefficients(nil, paddedSignal)
	kernelSpectrum := fft.Coefficients(nil, paddedKernel)

	for i := range signalSpectrum {
		signalSpectrum[i] *= kernelSpectrum[i]
	}

	return fft.Sequence(paddedSignal, signalSpectrum), nil
}

// nextPowerOfTwo returns the smallest power of two >= x, or
// ErrTimeSeriesTooLarge if the result would overflow int.
func nextPowerOfTwo(x int) (int, error) {
	if x <= 1 {
		return 1, nil
	}
	shift := bits.Len(uint(x - 1))
	if shift >= bits.UintSize-1 {
		return 0, ErrTimeSeriesTooLarge
	}
	return 1 << shift, nil
}

type welfordState struct {
	relMean float64
	m2      float64
	maxAbs  float64
}

// slidingStdDevAndMaxAbs computes the population standard deviation and maximum
// absolute value of every sliding window of size windowSize in data using an
// anchor-shifted two-stack (block prefix/suffix) Welford algorithm. It never
// subtracts leaving elements, avoiding DC-offset cancellation and
// transient-spike drift.
func slidingStdDevAndMaxAbs(data []float64, windowSize int) (sigmas, maxAbs []float64) {
	if windowSize <= 0 || windowSize > len(data) {
		return nil, nil
	}

	var dataMaxAbs float64
	for _, v := range data {
		if absV := math.Abs(v); absV > dataMaxAbs {
			dataMaxAbs = absV
		}
	}
	scale, invScale := powerOfTwoScale(dataMaxAbs)
	sigmas, maxAbs = slidingStdDevAndMaxAbsScaled(data, windowSize, scale)
	if invScale != 1 {
		for i := range sigmas {
			sigmas[i] *= invScale
			maxAbs[i] *= invScale
		}
	}
	return sigmas, maxAbs
}

func slidingStdDevAndMaxAbsScaled(data []float64, windowSize int, scale float64) (scaledSigmas, scaledMaxAbs []float64) {
	n := len(data)
	if windowSize <= 0 || windowSize > n {
		return nil, nil
	}

	numWindows := n - windowSize + 1
	scaledSigmas = make([]float64, numWindows)
	scaledMaxAbs = make([]float64, numWindows)
	suffix := make([]welfordState, windowSize)
	windowSizeF64 := float64(windowSize)

	for blockStart := 0; blockStart < numWindows; blockStart += windowSize {
		// Build right-to-left anchor-shifted Welford suffix states for the full
		// block [blockStart, blockStart+windowSize).
		last := blockStart + windowSize - 1
		sAnchor := data[last] * scale
		var sRelMean, sM2 float64
		sMaxAbs := math.Abs(sAnchor)
		suffix[windowSize-1] = welfordState{relMean: 0, m2: 0, maxAbs: sMaxAbs}

		for k := windowSize - 2; k >= 0; k-- {
			x := data[blockStart+k] * scale
			u := x - sAnchor
			count := float64(windowSize - k)
			delta := u - sRelMean
			sRelMean += delta / count
			delta2 := u - sRelMean
			sM2 += delta * delta2
			if absX := math.Abs(x); absX > sMaxAbs {
				sMaxAbs = absX
			}
			suffix[k] = welfordState{relMean: sRelMean, m2: sM2, maxAbs: sMaxAbs}
		}

		// Window starting at blockStart is the entire block.
		scaledSigmas[blockStart] = math.Sqrt(max(suffix[0].m2/windowSizeF64, 0))
		scaledMaxAbs[blockStart] = suffix[0].maxAbs

		// Stream left-to-right anchor-shifted Welford prefix states for the
		// next block and merge with suffix states via Chan's parallel variance
		// formula.
		split := blockStart + windowSize
		limit := min(windowSize-1, numWindows-1-blockStart)
		var pAnchor, pRelMean, pM2, pMaxAbs float64
		for offset := 1; offset <= limit; offset++ {
			x := data[split+offset-1] * scale
			if offset == 1 {
				pAnchor = x
				pRelMean = 0
				pM2 = 0
				pMaxAbs = math.Abs(x)
			} else {
				u := x - pAnchor
				delta := u - pRelMean
				pRelMean += delta / float64(offset)
				delta2 := u - pRelMean
				pM2 += delta * delta2
				if absX := math.Abs(x); absX > pMaxAbs {
					pMaxAbs = absX
				}
			}

			left := suffix[offset]
			nLeft := float64(windowSize - offset)
			nRight := float64(offset)
			delta := (pAnchor - sAnchor) + (pRelMean - left.relMean)
			combinedM2 := left.m2 + pM2 + delta*delta*(nLeft*nRight/windowSizeF64)

			windowIdx := blockStart + offset
			scaledSigmas[windowIdx] = math.Sqrt(max(combinedM2/windowSizeF64, 0))
			scaledMaxAbs[windowIdx] = max(left.maxAbs, pMaxAbs)
		}
	}

	return scaledSigmas, scaledMaxAbs
}
