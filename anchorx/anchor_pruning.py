"""Backward elimination using fixed-size empirical precision tests.

Precision is estimated only from fresh samples conditioned on the candidate
being tested. Search samples conditioned on a stronger rule are not evidence
for a rule with fewer predicates.
"""

import copy
import math
import numbers
import time

import numpy as np
from scipy.stats import beta


def validate_pruning_options(threshold, delta, batch_size,
                             max_samples_per_candidate, max_samples_total,
                             min_predicates):
    """Validate options before any model predictions are requested.

    Sample counts must be positive integers, and empty rules are excluded.
    ``max_samples_total`` is a legacy argument accepted for compatibility.
    """
    for name, value in (('threshold', threshold), ('delta', delta)):
        if (isinstance(value, (bool, np.bool_)) or
                not isinstance(value, numbers.Real) or
                not math.isfinite(value)):
            raise ValueError('%s must be a finite real number' % name)
    if not 0 < threshold <= 1:
        raise ValueError('threshold must be in (0, 1]')
    if not 0 < delta < 1:
        raise ValueError('delta must be in (0, 1)')
    for name, value in (
            ('batch_size', batch_size),
            ('max_samples_per_candidate', max_samples_per_candidate),
            ('min_predicates', min_predicates)):
        if (isinstance(value, (bool, np.bool_)) or
                not isinstance(value, numbers.Integral)):
            raise ValueError('%s must be an integer' % name)
        if value <= 0:
            raise ValueError('%s must be positive' % name)
    if max_samples_total is not None and (
            isinstance(max_samples_total, (bool, np.bool_)) or
            not isinstance(max_samples_total, numbers.Integral)):
        raise ValueError('max_samples_total must be an integer or None')


def _last_or(values, default):
    return float(values[-1]) if len(values) else float(default)


def skipped_pruning_info(anchor, stop_reason):
    """Return the same diagnostic schema for searches that cannot be pruned."""
    features = list(anchor['feature'])
    precision = _last_or(anchor.get('precision', []),
                         anchor.get('all_precision', 0))
    coverage = _last_or(anchor.get('coverage', []), 1)
    return {
        'original_features': list(features),
        'final_features': list(features),
        'removed_features': [],
        'original_predicate_count': len(features),
        'final_predicate_count': len(features),
        'original_precision': precision,
        'final_precision': precision,
        'original_coverage': coverage,
        'final_coverage': coverage,
        'final_lower_bound': None,
        'extra_samples': 0,
        'prefix_samples': 0,
        'elapsed_seconds': 0.0,
        'stop_reason': stop_reason,
        'candidates': [],
        'confidence_budget': None,
    }


def _examples(raw_data, labels):
    """Build the existing explanation example format without dtype coercion."""
    def subset(data):
        if data.shape[0] == 0:
            return data.copy()
        indices = np.random.choice(
            data.shape[0], min(10, data.shape[0]), replace=False)
        return data[indices]

    return {
        'covered': subset(raw_data),
        'covered_true': subset(raw_data[labels == 1]),
        'covered_false': subset(raw_data[labels == 0]),
        'uncovered_true': np.array([]),
        'uncovered_false': np.array([]),
    }


def prune_final_anchor(sample_fn, anchor, coverage_data, threshold, delta=0.05,
                       batch_size=100, max_samples_per_candidate=100,
                       max_samples_total=None, min_predicates=1):
    """Return ``(anchor_copy, diagnostics)`` after empirical elimination.

    Candidates are tried in decreasing empirical coverage, breaking ties by
    the position of the removed predicate. An accepted deletion restarts the
    procedure at the shorter rule. Each candidate receives exactly
    ``max_samples_per_candidate`` fresh samples, in batches of at most
    ``batch_size``. Delete a predicate when the resulting rule's sample mean
    is strictly greater than ``threshold``. Equality keeps the predicate.

    There is no cumulative sampling limit. The legacy ``max_samples_total``
    argument is ignored. ``prune=False`` at the explainer disables pruning.
    Clopper-Pearson bounds use ``delta / (2 * max_candidates)`` per tail and
    are reported as diagnostics. Acceptance depends only on the sample mean.

    Rebuilding explanation prefixes can require additional samples, which
    are included in ``extra_samples``. A prefix reuses cached samples
    only when those samples were conditioned on exactly that predicate set.
    The existing anchor and memory search state are never modified.
    """
    validate_pruning_options(
        threshold, delta, batch_size, max_samples_per_candidate,
        max_samples_total, min_predicates)
    started = time.perf_counter()
    result = copy.deepcopy(anchor)
    info = skipped_pruning_info(anchor, 'min_predicates')
    original = tuple(anchor['feature'])
    current = original
    final_stats = None

    def finish(reason):
        info['stop_reason'] = reason
        info['final_features'] = list(current)
        info['removed_features'] = [f for f in original if f not in current]
        info['final_predicate_count'] = len(current)
        info['final_precision'] = _last_or(
            result.get('precision', []), result.get('all_precision', 0))
        info['final_coverage'] = _last_or(result.get('coverage', []), 1)
        result['num_preds'] = (
            anchor.get('num_preds', 0) + info['extra_samples'])
        info['elapsed_seconds'] = time.perf_counter() - started
        return result, info

    if len(current) <= min_predicates:
        return finish('min_predicates')
    max_candidates = sum(range(min_predicates + 1, len(original) + 1))
    tail_probability = delta / (2 * max_candidates)
    info['confidence_budget'] = {
        'delta': float(delta),
        'max_candidates': max_candidates,
        'max_checks_per_candidate': 1,
        'one_sided_error_per_check': float(tail_probability),
        'reserved_prefix_samples': 0,
    }

    coverage_data = np.asarray(coverage_data)
    if coverage_data.ndim != 2 or coverage_data.shape[0] == 0:
        raise ValueError('coverage_data must be a nonempty two-dimensional array')
    if len(set(original)) != len(original):
        raise ValueError('anchor features must be unique predicate indices')
    for feature in original:
        if (isinstance(feature, (bool, np.bool_)) or
                not isinstance(feature, numbers.Integral) or
                not 0 <= feature < coverage_data.shape[1]):
            raise ValueError('anchor features must index coverage_data columns')

    coverage_cache = {}
    # This cache contains only samples collected in this post-processing step.
    sample_cache = {}

    def key(features):
        return tuple(sorted(features))

    def coverage(features):
        normalized = key(features)
        if normalized not in coverage_cache:
            coverage_cache[normalized] = float(np.mean(np.all(
                coverage_data[:, list(normalized)] != 0, axis=1)))
        return coverage_cache[normalized]

    def sample(features, n_samples):
        raw_data, _, labels = sample_fn(list(features), n_samples)
        raw_data = np.asarray(raw_data)
        labels = np.asarray(labels).reshape(-1)
        if (raw_data.ndim < 1 or raw_data.shape[0] != n_samples or
                labels.shape[0] != n_samples):
            raise ValueError('sample_fn must return the requested number of samples')
        if not np.all((labels == 0) | (labels == 1)):
            raise ValueError('sample_fn labels must be binary prediction agreements')
        info['extra_samples'] += n_samples
        return raw_data, labels

    stop_reason = 'no_further_deletion'
    while len(current) > min_predicates:
        candidates = [
            (current[:i] + current[i + 1:], i)
            for i in range(len(current))]
        candidates.sort(key=lambda item: (-coverage(item[0]), item[1]))
        accepted = False
        for candidate, removed_index in candidates:
            diagnostics = {
                'features': list(candidate),
                'removed_feature': current[removed_index],
                'coverage': coverage(candidate),
                'n_samples': 0,
                'successes': 0,
                'mean': None,
                'lower_bound': None,
                'upper_bound': None,
                'status': 'rejected',
            }
            raw_batches, label_batches = [], []
            while diagnostics['n_samples'] < max_samples_per_candidate:
                n_samples = min(
                    batch_size,
                    max_samples_per_candidate - diagnostics['n_samples'])
                raw_data, labels = sample(candidate, n_samples)
                raw_batches.append(raw_data)
                label_batches.append(labels)
                diagnostics['n_samples'] += n_samples
                diagnostics['successes'] += int(labels.sum())
            n = diagnostics['n_samples']
            successes = diagnostics['successes']
            lower = (0.0 if successes == 0 else float(beta.ppf(
                tail_probability, successes, n - successes + 1)))
            # isf avoids cancellation in 1 - tail_probability.
            upper = (1.0 if successes == n else float(beta.isf(
                tail_probability, successes + 1, n - successes)))
            diagnostics.update({
                'mean': float(successes) / n,
                'lower_bound': lower,
                'upper_bound': upper,
            })
            if diagnostics['mean'] > threshold:
                diagnostics['status'] = 'accepted'
            info['candidates'].append(diagnostics)
            sample_cache[key(candidate)] = (
                np.concatenate(raw_batches, axis=0),
                np.concatenate(label_batches, axis=0))
            if diagnostics['status'] == 'accepted':
                current = candidate
                final_stats = diagnostics
                accepted = True
                break
        if not accepted:
            break
    else:
        stop_reason = 'min_predicates'

    if final_stats is not None:
        result.update({
            'feature': list(current), 'mean': [], 'precision': [],
            'coverage': [], 'examples': [],
        })
        for prefix_length in range(1, len(current) + 1):
            prefix = current[:prefix_length]
            normalized = key(prefix)
            if normalized not in sample_cache:
                n_samples = min(batch_size, max_samples_per_candidate)
                sample_cache[normalized] = sample(prefix, n_samples)
                info['prefix_samples'] += n_samples
            raw_data, labels = sample_cache[normalized]
            mean = float(labels.mean())
            result['mean'].append(mean)
            result['precision'].append(mean)
            result['coverage'].append(coverage(prefix))
            result['examples'].append(_examples(raw_data, labels))
        info['final_lower_bound'] = final_stats['lower_bound']
    return finish(stop_reason)
