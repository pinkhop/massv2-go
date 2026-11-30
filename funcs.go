package massv2

import (
	"cmp"
	"errors"
	"slices"
)

var ErrKMustBePositive = errors.New("k must be a positive integer")

// FindBestMatch uses MASSV2 to identify the starting index of the subsequence
// in the time-series that best matches the query. FindBestMatch returns the
// index of the best match and its z-normalized Euclidean Distance from the
// query.
//
// When MASSV2 returns an error while processing timeSeries and query,
// FindBestMatch returns that error.
func FindBestMatch(timeSeries, query []float64) (index int, distance float64, err error) {
	distances, err := MASSV2(timeSeries, query)
	if err != nil {
		return -1, -1, err
	}

	index = 0
	distance = distances[0]

	for i, currentDistance := range distances {
		if currentDistance < distance {
			distance = currentDistance
			index = i
		}
	}

	return index, distance, nil
}

// FindTopKMatches uses MASSV2 to identify the k subsequences in the
// time-series that best match the query. FindTopKMatches returns the indices
// of the top k matches and their z-normalized Euclidean Distances from the
// query.
//
// When MASSV2 returns an error while processing timeSeries and query,
// FindTopKMatches returns that error.
func FindTopKMatches(
	timeSeries,
	query []float64,
	k int,
) (indices []int, distances []float64, err error) {
	// Guard statements
	if k < 1 {
		return nil, nil, ErrKMustBePositive
	}

	allDistances, err := MASSV2(timeSeries, query)
	if err != nil {
		return nil, nil, err
	}

	k = min(k, len(allDistances))

	type match struct {
		index    int
		distance float64
	}

	// Sort the subsequence distances, shortest first.
	matches := make([]match, len(allDistances))
	for i, dist := range allDistances {
		matches[i] = match{index: i, distance: dist}
	}
	slices.SortFunc(matches, func(a, b match) int {
		return cmp.Or(cmp.Compare(a.distance, b.distance), cmp.Compare(a.index, b.index))
	})

	indices = make([]int, k)
	distances = make([]float64, k)
	for i := range k {
		indices[i] = matches[i].index
		distances[i] = matches[i].distance
	}

	return indices, distances, nil
}
