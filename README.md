# Mueen's Algorithm for Similarity Search (MASS)

This Go module (`github.com/pinkhop/massv2-go`, package `massv2`) implements version 2 of Mueen's Algorithm for Similarity Search (`MASS_V2`). Given a query subsequence `Q` of length _m_ and a time-series `T` of length _n_, `MASS_V2` computes the distance profile — the z-normalized Euclidean distance between `Q` and every subsequence of `T` of length _m_.

The key idea behind MASS is that z-normalized Euclidean distance reduces to sliding dot products of `Q` against subsequences of `T` combined with sliding standard deviations. Computing those sliding dot products via real FFT circular cross-correlation yields the entire distance profile in O(n log n) time, independent of data distribution. Alongside the core `MASSV2` function, this package provides convenience helpers for finding the best match and the top _k_ matches, with or without a trivial-match exclusion zone.


## Installation

```shell
go get github.com/pinkhop/massv2-go
```


## Usage

```go
package main

import (
	"fmt"
	"log"

	massv2 "github.com/pinkhop/massv2-go"
)

func main() {
	timeSeries := []float64{1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1}
	query := []float64{1, 2, 3, 2}

	// Compute the full z-normalized Euclidean distance profile.
	distances, err := massv2.MASSV2(timeSeries, query)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("distance profile (%d windows): %.4f\n", len(distances), distances)

	// Find the single best-matching subsequence.
	bestIdx, bestDist, err := massv2.FindBestMatch(timeSeries, query)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("best match at index %d (distance %.4f)\n", bestIdx, bestDist)

	// Find up to 2 non-trivial matches using the conventional len(query)/2 exclusion zone.
	indices, topDists, err := massv2.FindTopKMatchesWithExclusionZone(
		timeSeries,
		query,
		2,
		len(query)/2,
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("top matches: indices=%v distances=%.4f\n", indices, topDists)
}
```


## Public API

- `MASSV2(timeSeries, query []float64) ([]float64, error)` computes the z-normalized Euclidean distance profile of length `len(timeSeries) - len(query) + 1`. All finite distances lie in `[0, 2*sqrt(len(query))]`; constant subsequences in `timeSeries` receive `+Inf`.
- `FindBestMatch(timeSeries, query []float64) (int, float64, error)` returns the starting index and distance of the closest finite match in `timeSeries`, breaking ties by smaller index. It returns `(0, 0, ErrNoFiniteMatch)` when all subsequences are constant, and `(0, 0, err)` on any error.
- `FindTopKMatches(timeSeries, query []float64, k int) ([]int, []float64, error)` returns up to `k` starting indices and distances for the closest finite matches in ascending distance order (breaking ties by smaller index), without an exclusion zone. It requires `k >= 1` (`ErrKMustBePositive`), omits `+Inf` entries, and returns empty slices when no finite match exists.
- `FindTopKMatchesWithExclusionZone(timeSeries, query []float64, k, exclusionZone int) ([]int, []float64, error)` greedily selects up to `k` finite matches in ascending distance order (breaking ties by smaller index). After selecting index `i`, it excludes every index `j` where `|j - i| <= exclusionZone`. It requires `k >= 1` (`ErrKMustBePositive`) and `exclusionZone >= 0` (`ErrNegativeExclusionZone`); passing `exclusionZone == 0` matches `FindTopKMatches`. A conventional exclusion zone for avoiding overlapping trivial matches is `len(query) / 2`. Because `+Inf` entries are omitted and excluded indices are skipped, fewer than `k` matches (or empty slices) may be returned.


## Input Requirements and Edge Cases

- **Non-Empty, Bounded Inputs:** Both `timeSeries` and `query` must be non-empty (`ErrEmptyTimeSeries`, `ErrEmptyQuery`), `len(query)` must not exceed `len(timeSeries)` (`ErrQueryLongerThanTimeSeries`), and `len(timeSeries)` must fit within the power-of-two FFT length limit (`ErrTimeSeriesTooLarge`).
- **Finite Values:** Every element of `query` and `timeSeries` must be finite; `NaN`, `+Inf`, and `-Inf` are rejected with `ErrNonFiniteQuery` and `ErrNonFiniteTimeSeries`, respectively.
- **Query Length and Variance:** Because z-normalization divides by standard deviation, `query` must have length `>= 2` and non-zero variance. Flat queries — including length-1 queries and nearly constant queries whose standard deviation falls at or below the scale-relative noise floor (`1e-12 * max(|x|)`) or the smallest normal `float64` — are rejected with `ErrQueryHasZeroVariance`.
- **Constant Time-Series Subsequences:** Subsequences of `timeSeries` that are flat under the same scale-relative flatness check have undefined z-normalization. `MASSV2` reports `+Inf` for those windows; `FindBestMatch` ignores `+Inf` windows and returns `(0, 0, ErrNoFiniteMatch)` when all subsequences are constant (and `(0, 0, err)` on every error); `FindTopKMatches` and `FindTopKMatchesWithExclusionZone` omit `+Inf` entries and return empty slices (`[]int{}`, `[]float64{}`, `nil`) when no finite match exists.


## Algorithm Complexity

- **Time:** O(n log n)
    - Dominated by the real FFT cross-correlation in `MASSV2`
    - `FindTopKMatches` adds O(n log k) selection overhead over the distance profile
- **Space:** O(n)
    - Stores the distance profile, sliding-window statistics, and FFT working buffers


## Citation

Abdullah Mueen, Sheng Zhong, Yan Zhu, Michael Yeh, Kaveh Kamgar, Krishnamurthy Viswanathan, Chetan Kumar Gupta, and Eamonn Keogh (2022), "The Fastest Similarity Search Algorithm for Time Series Subsequences under Euclidean Distance".

URL: http://www.cs.unm.edu/~mueen/FastestSimilaritySearch.html
