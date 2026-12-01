package massv2

import (
	"cmp"
	"errors"
	"math"
	"slices"
)

var (
	ErrKMustBePositive       = errors.New("k must be a positive integer")
	ErrNegativeExclusionZone = errors.New("exclusion zone must be non-negative")
	ErrNoFiniteMatch         = errors.New("time-series has no finite match (all subsequences have zero variance)")
)

// smallKExclusionThreshold switches between O(k*n) zero-allocation iterative
// minimum extraction and O(n log n) sort-and-mask greedy selection when
// exclusionZone > 0.
const smallKExclusionThreshold = 32

// FindBestMatch uses MASSV2 to identify the starting index of the subsequence
// in the time-series that best matches the query. FindBestMatch returns the
// starting index of the best match and its z-normalized Euclidean distance from
// the query.
//
// Ties between equal finite distances are broken deterministically by choosing
// the earliest starting index. If all subsequences in timeSeries have zero
// variance (all distances are +Inf), FindBestMatch returns (0, 0, ErrNoFiniteMatch).
// When MASSV2 returns an error while processing timeSeries and query,
// FindBestMatch returns (0, 0, err).
func FindBestMatch(timeSeries, query []float64) (index int, distance float64, err error) {
	distances, err := MASSV2(timeSeries, query)
	if err != nil {
		return 0, 0, err
	}

	bestIndex := 0
	bestDistance := math.Inf(1)
	found := false

	for i, currentDistance := range distances {
		if !isFinite(currentDistance) {
			continue
		}
		if !found || currentDistance < bestDistance {
			bestDistance = currentDistance
			bestIndex = i
			found = true
		}
	}

	if !found {
		return 0, 0, ErrNoFiniteMatch
	}

	return bestIndex, bestDistance, nil
}

// FindTopKMatches uses MASSV2 to identify up to k subsequences in the
// time-series that best match the query without excluding overlapping
// neighbors (equivalent to FindTopKMatchesWithExclusionZone with
// exclusionZone == 0). FindTopKMatches returns the starting indices and
// z-normalized Euclidean distances in ascending distance order, breaking ties
// deterministically by smaller index.
//
// Subsequences with zero variance (+Inf distance) are omitted; if no finite
// match exists, empty slices and a nil error are returned. Because +Inf
// distances are omitted and k may exceed the number of subsequences, callers
// should expect len(indices) <= k. To suppress trivial overlapping matches
// around each chosen subsequence, use FindTopKMatchesWithExclusionZone
// (conventionally with exclusionZone = len(query) / 2).
//
// FindTopKMatches returns ErrKMustBePositive when k < 1, or any error returned
// by MASSV2.
func FindTopKMatches(
	timeSeries,
	query []float64,
	k int,
) (indices []int, distances []float64, err error) {
	return FindTopKMatchesWithExclusionZone(timeSeries, query, k, 0)
}

// FindTopKMatchesWithExclusionZone uses MASSV2 to identify up to k
// subsequences in the time-series that best match the query while suppressing
// trivial overlapping matches around each chosen subsequence. Matches are
// selected greedily in ascending distance order, breaking ties deterministically
// by smaller index.
//
// When exclusionZone > 0, selecting a match at index i excludes every candidate
// index j satisfying |j - i| <= exclusionZone. A conventional choice in
// time-series similarity search is len(query) / 2. When exclusionZone == 0, no
// neighbors are excluded and the behavior is identical to FindTopKMatches.
//
// Subsequences with zero variance (+Inf distance) are omitted; if no finite
// match exists, empty slices and a nil error are returned. Because of the
// exclusion zone, +Inf omission, and finite series length, callers should
// expect len(indices) <= k.
//
// FindTopKMatchesWithExclusionZone returns ErrKMustBePositive when k < 1,
// ErrNegativeExclusionZone when exclusionZone < 0, or any error returned by
// MASSV2.
func FindTopKMatchesWithExclusionZone(
	timeSeries,
	query []float64,
	k,
	exclusionZone int,
) (indices []int, distances []float64, err error) {
	if k < 1 {
		return nil, nil, ErrKMustBePositive
	}
	if exclusionZone < 0 {
		return nil, nil, ErrNegativeExclusionZone
	}

	allDistances, err := MASSV2(timeSeries, query)
	if err != nil {
		return nil, nil, err
	}

	if exclusionZone == 0 {
		indices, distances = selectTopKHeap(allDistances, k)
		return indices, distances, nil
	}

	if k <= smallKExclusionThreshold {
		indices, distances = selectTopKWithExclusionZoneSmallK(allDistances, k, exclusionZone)
		return indices, distances, nil
	}

	indices, distances = selectTopKWithExclusionZoneLargeK(allDistances, k, exclusionZone)
	return indices, distances, nil
}

type matchCandidate struct {
	index    int
	distance float64
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func isBetterMatch(a, b matchCandidate) bool {
	if a.distance != b.distance {
		return a.distance < b.distance
	}
	return a.index < b.index
}

func isWorseMatch(a, b matchCandidate) bool {
	if a.distance != b.distance {
		return a.distance > b.distance
	}
	return a.index > b.index
}

func compareMatchCandidates(a, b matchCandidate) int {
	if a.distance < b.distance {
		return -1
	}
	if a.distance > b.distance {
		return 1
	}
	return cmp.Compare(a.index, b.index)
}

// selectTopKHeap selects up to k finite matches with smallest (distance, index)
// using a bounded size-k binary max-heap in O(n log k) time and O(k) extra
// space without interface boxing.
func selectTopKHeap(allDistances []float64, k int) (indices []int, distances []float64) {
	limit := min(k, len(allDistances))
	heap := make([]matchCandidate, 0, limit)

	for i, dist := range allDistances {
		if !isFinite(dist) {
			continue
		}
		cand := matchCandidate{index: i, distance: dist}
		if len(heap) < limit {
			heap = append(heap, cand)
			siftUpMax(heap, len(heap)-1)
		} else if isBetterMatch(cand, heap[0]) {
			heap[0] = cand
			siftDownMax(heap, 0)
		}
	}

	if len(heap) == 0 {
		return []int{}, []float64{}
	}

	slices.SortFunc(heap, compareMatchCandidates)

	indices = make([]int, len(heap))
	distances = make([]float64, len(heap))
	for i, cand := range heap {
		indices[i] = cand.index
		distances[i] = cand.distance
	}

	return indices, distances
}

func siftUpMax(heap []matchCandidate, idx int) {
	for idx > 0 {
		parent := (idx - 1) / 2
		if !isWorseMatch(heap[idx], heap[parent]) {
			break
		}
		heap[idx], heap[parent] = heap[parent], heap[idx]
		idx = parent
	}
}

func siftDownMax(heap []matchCandidate, idx int) {
	n := len(heap)
	for {
		left := 2*idx + 1
		if left >= n {
			break
		}
		worst := left
		if right := left + 1; right < n && isWorseMatch(heap[right], heap[left]) {
			worst = right
		}
		if !isWorseMatch(heap[worst], heap[idx]) {
			break
		}
		heap[idx], heap[worst] = heap[worst], heap[idx]
		idx = worst
	}
}

// selectTopKWithExclusionZoneSmallK greedily extracts up to k non-overlapping
// finite matches via iterative minimum scans, avoiding any O(n) auxiliary slice
// allocation for small k.
func selectTopKWithExclusionZoneSmallK(
	allDistances []float64,
	k,
	exclusionZone int,
) (indices []int, distances []float64) {
	limit := min(k, len(allDistances))
	indices = make([]int, 0, limit)
	distances = make([]float64, 0, limit)

	for range limit {
		bestIdx := 0
		bestDist := 0.0
		found := false

		for i, dist := range allDistances {
			if !isFinite(dist) || (found && dist >= bestDist) {
				continue
			}
			if isIndexExcluded(i, indices, exclusionZone) {
				continue
			}
			bestIdx = i
			bestDist = dist
			found = true
		}

		if !found {
			break
		}

		indices = append(indices, bestIdx)
		distances = append(distances, bestDist)
	}

	return indices, distances
}

func isIndexExcluded(candidate int, selected []int, exclusionZone int) bool {
	for _, picked := range selected {
		diff := candidate - picked
		if diff < 0 {
			diff = -diff
		}
		if diff <= exclusionZone {
			return true
		}
	}
	return false
}

// selectTopKWithExclusionZoneLargeK collects finite candidates, sorts once in
// O(n log n), and greedily selects up to k non-overlapping matches using an
// O(n) boolean exclusion mask.
func selectTopKWithExclusionZoneLargeK(
	allDistances []float64,
	k,
	exclusionZone int,
) (indices []int, distances []float64) {
	n := len(allDistances)
	limit := min(k, n)

	candidates := make([]matchCandidate, 0, n)
	for i, dist := range allDistances {
		if isFinite(dist) {
			candidates = append(candidates, matchCandidate{index: i, distance: dist})
		}
	}
	if len(candidates) == 0 {
		return []int{}, []float64{}
	}

	slices.SortFunc(candidates, compareMatchCandidates)

	// Clamp exclusionZone to n-1 so cand.index +/- ez cannot overflow int.
	ez := min(exclusionZone, n-1)
	excluded := make([]bool, n)
	indices = make([]int, 0, limit)
	distances = make([]float64, 0, limit)

	for _, cand := range candidates {
		if excluded[cand.index] {
			continue
		}
		indices = append(indices, cand.index)
		distances = append(distances, cand.distance)
		if len(indices) == limit {
			break
		}

		lo := max(0, cand.index-ez)
		hi := min(n-1, cand.index+ez)
		for j := lo; j <= hi; j++ {
			excluded[j] = true
		}
	}

	return indices, distances
}
