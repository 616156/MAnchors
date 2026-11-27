"""Feature-pair scoring and top-k mappings from memory to a new input.

A custom scorer receives both feature batches in one call and returns a
matrix: rows are source (memory) features and columns are target (current)
features. Larger scores mean better matches; scores need not be probabilities.
"""

import numbers

import numpy as np


def _real_matrix(values, name):
    try:
        matrix = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError('%s must be a rectangular numeric matrix' % name) from exc
    if matrix.ndim != 2 or matrix.dtype.kind not in 'buif':
        raise ValueError('%s must be a two-dimensional real numeric matrix' % name)
    matrix = matrix.astype(float, copy=False)
    if not np.all(np.isfinite(matrix)):
        raise ValueError('%s must contain only finite scores or feature values' % name)
    return matrix


def feature_similarity_matrix(source_features, target_features,
                              similarity_fn=None):
    """Score every source/target feature pair.

    With ``similarity_fn=None``, both batches must be two-dimensional numeric
    feature-vector arrays and normalized cosine similarity is used. Zero
    vectors have similarity zero.

    A custom ``similarity_fn(source_features, target_features)`` receives the
    original batches, which may contain strings, image crops or other feature
    objects. It must return a finite real matrix of shape
    ``(len(source_features), len(target_features))``. Negative scores are valid.
    The callback owns any embedding/model work needed for those features.

    Empty batches produce an empty matrix without calling the scorer.
    """
    if similarity_fn is not None and not callable(similarity_fn):
        raise TypeError('similarity_fn must be callable or None')
    shape = (len(source_features), len(target_features))
    if 0 in shape:
        return np.empty(shape, dtype=float)
    if similarity_fn is None:
        source = _real_matrix(source_features, 'source_features')
        target = _real_matrix(target_features, 'target_features')
        if source.shape[1] != target.shape[1]:
            raise ValueError('source and target feature-vector dimensions must match')
        source_norms = np.linalg.norm(source, axis=1, keepdims=True)
        target_norms = np.linalg.norm(target, axis=1, keepdims=True)
        source_norms[source_norms == 0] = 1e-9
        target_norms[target_norms == 0] = 1e-9
        scores = np.dot(source / source_norms, (target / target_norms).T)
    else:
        scores = similarity_fn(source_features, target_features)
    scores = _real_matrix(scores, 'similarity scores')
    if scores.shape != shape:
        raise ValueError(
            'similarity scores must have shape %s (source rows, target columns); '
            'got %s' % (shape, scores.shape))
    return scores


def _feature_ids(ids, size, name):
    if ids is None:
        return list(range(size))
    ids = list(ids)
    if len(ids) != size:
        raise ValueError('%s must have one ID per feature' % name)
    if any(isinstance(value, (bool, np.bool_)) or
           not isinstance(value, numbers.Integral) for value in ids):
        raise ValueError('%s must contain integer feature IDs' % name)
    ids = [int(value) for value in ids]
    if len(set(ids)) != len(ids):
        raise ValueError('%s must contain unique feature IDs' % name)
    return ids


def match_features(source_features, target_features, top_n=3,
                   similarity_fn=None, source_ids=None, target_ids=None):
    """Return ``{source_id: [best_target_id, ...]}`` using pairwise scores.

    ``source_features`` refers to the memorized input; ``target_features`` to
    the current input. IDs default to positions in the respective batches.
    Explicit IDs may be noncontiguous integers, e.g. superpixel labels.

    ``top_n`` is capped at the target batch size. An empty source gives ``{}``;
    an empty target gives an empty match list for every source. Ties follow
    NumPy's argsort ordering, reversed to select the largest scores first.
    """
    if (isinstance(top_n, (bool, np.bool_)) or
            not isinstance(top_n, numbers.Integral) or top_n <= 0):
        raise ValueError('top_n must be a positive integer')
    source_ids = _feature_ids(source_ids, len(source_features), 'source_ids')
    target_ids = _feature_ids(target_ids, len(target_features), 'target_ids')
    scores = feature_similarity_matrix(
        source_features, target_features, similarity_fn=similarity_fn)
    if not target_ids:
        return {source_id: [] for source_id in source_ids}
    actual_n = min(top_n, len(target_ids))
    top_indices = np.argsort(scores, axis=1)[:, -actual_n:][:, ::-1]
    return {
        source_id: [target_ids[index] for index in top_indices[row]]
        for row, source_id in enumerate(source_ids)
    }


def get_word_mapping(current, memory, nlp, top_n=3,
                     feature_similarity_fn=None):
    """Map memory token positions to matching current token positions.

    ``nlp`` tokenizes each input. Its tokens must expose ``vector`` for the
    default cosine score, or ``text`` when using a custom scorer. UTF-8 bytes
    are decoded before tokenization. A custom scorer receives lists of memory
    token strings followed by current token strings and returns a score matrix.
    Zero vectors have similarity zero.
    """
    if isinstance(current, bytes):
        current = current.decode()
    if isinstance(memory, bytes):
        memory = memory.decode()
    current_tokens = list(nlp(current))
    memory_tokens = list(nlp(memory))
    if feature_similarity_fn is not None:
        return match_features(
            [token.text for token in memory_tokens],
            [token.text for token in current_tokens], top_n=top_n,
            similarity_fn=feature_similarity_fn)

    current_vectors = [token.vector for token in current_tokens]
    memory_vectors = [token.vector for token in memory_tokens]
    return match_features(memory_vectors, current_vectors, top_n=top_n)


def _segment_crops(image, segments):
    image = np.asarray(image)
    segments = np.asarray(segments)
    if (image.ndim < 2 or segments.ndim != 2 or
            segments.shape != image.shape[:2]):
        raise ValueError('segments must be a two-dimensional map matching the image')
    if segments.dtype.kind not in 'iu':
        raise ValueError('segments must contain integer feature IDs')
    labels = np.unique(segments)
    crops = []
    for label in labels:
        coords = np.argwhere(segments == label)
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        crop = image[y_min:y_max + 1, x_min:x_max + 1].copy()
        mask = segments[y_min:y_max + 1, x_min:x_max + 1] == label
        crop[~mask] = 0
        crops.append(crop)
    return crops, labels.tolist()


def get_image_mapping(current, memory, segmentation_fn, top_n=3,
                      feature_similarity_fn=None, embedding_fn=None,
                      current_segments=None, memory_segments=None):
    """Map memory segment IDs to matching current segment IDs.

    ``segmentation_fn(image)`` returns a two-dimensional integer label map.
    Supplied ``current_segments`` or ``memory_segments`` bypass segmentation
    of that image, so existing predicate IDs can be reused. Each segment is
    cropped to its bounding box with pixels outside the segment set to zero.

    A custom scorer receives memory crops followed by current crops and
    returns a finite ``(n_memory, n_current)`` score matrix. Otherwise,
    ``embedding_fn(crops)`` must return a vector per crop; cosine similarity
    uses ``dot(a, b) / (norm(a) * norm(b) + 1e-8)``. Segment IDs are preserved,
    including noncontiguous IDs. Larger scores indicate better matches.
    """
    if feature_similarity_fn is None and not callable(embedding_fn):
        raise TypeError('embedding_fn must be callable when no custom scorer is supplied')
    if current_segments is None:
        current_segments = segmentation_fn(current)
    if memory_segments is None:
        memory_segments = segmentation_fn(memory)
    current_crops, current_ids = _segment_crops(current, current_segments)
    memory_crops, memory_ids = _segment_crops(memory, memory_segments)

    if feature_similarity_fn is not None or not current_ids or not memory_ids:
        return match_features(
            memory_crops, current_crops, top_n=top_n,
            similarity_fn=feature_similarity_fn,
            source_ids=memory_ids, target_ids=current_ids)

    current_vectors = _real_matrix(embedding_fn(current_crops), 'current embeddings')
    memory_vectors = _real_matrix(embedding_fn(memory_crops), 'memory embeddings')
    if current_vectors.shape[1] != memory_vectors.shape[1]:
        raise ValueError('source and target feature-vector dimensions must match')

    def cosine_scores(source, target):
        denominator = (np.linalg.norm(source, axis=1)[:, None] *
                       np.linalg.norm(target, axis=1)[None, :] + 1e-8)
        return np.dot(source, target.T) / denominator

    return match_features(
        memory_vectors, current_vectors, top_n=top_n,
        similarity_fn=cosine_scores,
        source_ids=memory_ids, target_ids=current_ids)
